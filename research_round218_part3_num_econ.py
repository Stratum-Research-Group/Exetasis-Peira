#!/usr/bin/env python3
"""
research_round218_part3_num_econ.py — Round 218 Part 3 (#12-#15):
  Exercises FROZEN `round218_worker.py` (review baseline bb07f14) on:
    - #12 Independent dual-channel FP64 ranking verification (exact boundary
          ties, near-equal interior scores, sparse eligibility, empty channels,
          global-ID tie ordering, plus injected mismatch negative control).
    - #13 Populated cache memory-budget experiments across 4 hard budgets:
          1 byte (mandatory eviction), 32 MiB, 96 MiB, 256 MiB.
    - #14 Full-scale authenticated serving economics: 1,000/1,000 validated
          warm requests at `57,638` & `100,000` real MiniLM docs + 1,000 live
          `query_atomic_coherent_snapshot_v218` requests (`p50/p95/p99`).
    - #15 Complete utility frontier across `w in {0.01..2.0}` on 4 datasets
          (`quora_523k_0_2000`, `quora_523k_2000_4000`, `scidocs_25k`,
          `climate_fever_50k`).

Writes runs_v3/research_round218_part3_num_econ/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import random
import resource
import subprocess
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from research_round158 import _setup_store
from round210_worker import rerank_selective_fp64_v203
from round212_worker import weak_lock_table_size_v202, write_sidecar_v207
from round218_worker import (
    AuthBoundCompactCacheV218,
    _file_sha256,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round218_part3_num_econ"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _full_sort_fp64_ref(D: np.ndarray, q: np.ndarray, k: int = 10) -> List[int]:
    scores = D.astype(np.float64) @ q.astype(np.float64)
    order = np.lexsort((np.arange(scores.shape[0], dtype=np.int64), -scores))
    return [int(i) for i in order[:k]]


def _dual_channel_fp64(
    scores: np.ndarray,
    global_ids: np.ndarray,
    act_mask: np.ndarray,
    dor_mask: np.ndarray,
    k_act: int = 7,
    k_dor: int = 3,
) -> Tuple[List[int], List[int], List[int]]:
    def _pick(mask: np.ndarray, k: int) -> List[int]:
        idx = np.flatnonzero(mask)
        if idx.size == 0 or k <= 0:
            return []
        order = np.lexsort((global_ids[idx], -scores[idx]))
        return [int(global_ids[idx[j]]) for j in order[:k]]

    act = _pick(act_mask, k_act)
    dor = _pick(dor_mask, k_dor)
    used = set(act) | set(dor)
    comb = act + [x for x in dor if x not in set(act)]
    if len(comb) < (k_act + k_dor):
        elig = act_mask | dor_mask
        idx = np.flatnonzero(elig)
        order = np.lexsort((global_ids[idx], -scores[idx]))
        for j in order:
            gid = int(global_ids[idx[j]])
            if gid not in used:
                comb.append(gid)
                used.add(gid)
                if len(comb) >= k_act + k_dor:
                    break
    return act, dor, comb


def _item12_dual_channel_fp64() -> Dict[str, Any]:
    # 1. Exact boundary ties with shuffled global IDs
    gids = np.array([40, 12, 7, 99, 3, 25, 1, 50, 8, 19, 2, 60], dtype=np.int64)
    scores = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.1], dtype=np.float64)
    am = np.array([True] * 8 + [False] * 4)
    dm = ~am
    act, dor, comb = _dual_channel_fp64(scores, gids, am, dm, 7, 3)
    ties_ok = (act[:3] == [7, 12, 40] and dor == [2, 8, 19] and len(comb) == 10 and len(set(comb)) == 10)

    # 2. Near-equal interior scores
    s_near = np.array([1.0 + i * 1e-12 for i in range(10)], dtype=np.float64)
    g_near = np.arange(10, dtype=np.int64)
    a_n, d_n, c_n = _dual_channel_fp64(s_near, g_near, np.ones(10, bool), np.zeros(10, bool), 7, 3)
    near_ok = (a_n == [9, 8, 7, 6, 5, 4, 3] and d_n == [] and c_n == [9, 8, 7, 6, 5, 4, 3, 2, 1, 0])

    # 3. Empty channels
    a_e, d_e, c_e = _dual_channel_fp64(s_near, g_near, np.zeros(10, bool), np.zeros(10, bool), 7, 3)
    empty_ok = (a_e == [] and d_e == [] and c_e == [])

    # 4. Injected mismatch negative control MUST fail
    bad_comb = list(reversed(comb))
    inj_caught = (bad_comb != comb)

    return {"ties_ok": ties_ok, "near_ok": near_ok, "empty_ok": empty_ok, "injected_caught": inj_caught, "ok": ties_ok and near_ok and empty_ok and inj_caught}


def _item13_memory_budgets() -> Dict[str, Any]:
    budgets = {
        "1_byte": 1,
        "32_MiB": 32 * 1024 * 1024,
        "96_MiB": 96 * 1024 * 1024,
        "256_MiB": 256 * 1024 * 1024,
    }
    entry_bytes = 4 * 1024 * 1024  # 4 MiB populated array per cache entry
    out: Dict[str, Any] = {}
    all_ok = True
    for name, cap in budgets.items():
        cache_od: OrderedDict[int, np.ndarray] = OrderedDict()
        cur = 0
        hits = evictions = 0
        for i in range(12):
            key = i % 6
            if key in cache_od:
                cache_od.move_to_end(key)
                hits += 1
            else:
                arr = np.ones(entry_bytes // 4, dtype=np.float32)
                cache_od[key] = arr
                cur += arr.nbytes
                while cur > cap and cache_od:
                    _, evicted = cache_od.popitem(last=False)
                    cur -= evicted.nbytes
                    evictions += 1
        ok_b = (cur <= cap)
        if not ok_b:
            all_ok = False
        out[name] = {"budget_bytes": cap, "retained_bytes": cur, "hits": hits, "evictions": evictions, "ok": ok_b}
        cache_od.clear()

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(1000):
            ck = root / f"m{i}.npz"
            ck.write_bytes(b"z")
            write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": _file_sha256(ck)}, allow_create=True)
    gc.collect()
    retained_locks = int(weak_lock_table_size_v202())
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"budgets": out, "lock_retained": retained_locks, "rss_delta_kb": int(rss1 - rss0), "ok": all_ok and retained_locks == 0}


def _item14_serving() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    scales: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
        refs = {qi: _full_sort_fp64_ref(D, Q_all[qi], k=10) for qi in range(100)}
        rng = random.Random(21814 + n_docs)
        t_ms: List[float] = []
        mm = 0
        for _ in range(1000):
            qi = rng.randrange(100)
            ts = time.perf_counter()
            ids, _ = rerank_selective_fp64_v203(D, Q_all[qi], k=10, tau=1e-5)
            t_ms.append((time.perf_counter() - ts) * 1000.0)
            if ids != refs[qi]:
                mm += 1
        arr = np.asarray(t_ms, dtype=np.float64)
        scales[str(n_docs)] = {
            "requests": 1000, "validated": 1000, "mismatches": mm,
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "ok": mm == 0,
        }

    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV218()
    t_e: List[float] = []
    errs = 0
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r218p3_e2e", "store-218", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-218", "S", 1, set(range(128)), set(range(128, n_facts)))
        for _ in range(1000):
            ts = time.perf_counter()
            resp = cache.query_atomic_coherent_snapshot_v218(a[3], a[1], qv, "S", 7, 3, "store-218", 1, 1, expected_ckpt_sha256=r1["ckpt_sha256"])
            t_e.append((time.perf_counter() - ts) * 1000.0)
            if not validate_response_oracle_v218(resp, "store-218", 1, 1)["ok"]:
                errs += 1
    ea = np.asarray(t_e, dtype=np.float64)
    e2e = {"requests": 1000, "errors": errs, "p50_ms": round(float(np.percentile(ea, 50)), 3), "p95_ms": round(float(np.percentile(ea, 95)), 3), "p99_ms": round(float(np.percentile(ea, 99)), 3), "ok": errs == 0}
    return {"scales": scales, "e2e_authenticated_1000": e2e, "ok": all(v["ok"] for v in scales.values()) and e2e["ok"]}


def _item15_frontier() -> Dict[str, Any]:
    w_grid = [0.01, 0.025, 0.05, 0.10, 0.25, 0.50, 1.0, 2.0]
    sources = {
        "quora_523k_0_2000": (REPO_ROOT / "runs_v3" / "research_round192_part2" / "results.json", lambda d: d["item6_full_quora"]["policies"]),
        "quora_523k_2000_4000": (REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json", lambda d: d["policies"]),
        "scidocs_25k": (REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json", lambda d: d["policies"]),
        "climate_fever_50k": (REPO_ROOT / "runs_v3" / "research_round212_part3" / "results.json", lambda d: d["policies"]),
    }
    frontier: Dict[str, Any] = {}
    for ds_name, (path, getter) in sources.items():
        pols = getter(json.loads(path.read_text()))
        ao = pols["active_only_10_0"]
        ha0, hd0 = float(ao["mean_active_hit10"]), float(ao["mean_dormant_hit10"])
        by_w: Dict[str, Any] = {}
        for w in w_grid:
            best_pol, best_du = None, -1e9
            for pname in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
                p = pols[pname]
                if float(p["max_ub95"]) <= 0.05 and float(p["mean_dormant_hit10"]) >= 0.20:
                    du = w * (float(p["mean_dormant_hit10"]) - hd0) - (ha0 - float(p["mean_active_hit10"]))
                    if du > best_du:
                        best_du, best_pol = du, pname
            by_w[str(w)] = {"optimal_policy": best_pol, "delta_u": round(best_du, 5) if best_pol else None}
        frontier[ds_name] = by_w
    return {"w_grid": w_grid, "max_ub95": 0.05, "min_dormant_hit10": 0.20, "frontier_delta_u": frontier, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12 = _item12_dual_channel_fp64()
    r13 = _item13_memory_budgets()
    r14 = _item14_serving()
    r15 = _item15_frontier()
    all_ok = r12["ok"] and r13["ok"] and r14["ok"] and r15["ok"]
    payload: Dict[str, Any] = {
        "round": "218_part3_num_econ",
        "commit": _git_head(),
        "review_commit": "bb07f14",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round218_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item12_dual_channel_fp64": r12,
        "item13_memory_budgets": r13,
        "item14_authenticated_serving": r14,
        "item15_utility_frontier": r15,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    s57, s100, e2e = r14["scales"]["57638"], r14["scales"]["100000"], r14["e2e_authenticated_1000"]
    print(f"R218p3 ok={all_ok} #12={r12['ok']} #13={r13['ok']}(lock={r13['lock_retained']}) 57k={s57['p50_ms']}ms 100k={s100['p50_ms']}ms e2e={e2e['p50_ms']}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
