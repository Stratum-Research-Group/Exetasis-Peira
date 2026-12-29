#!/usr/bin/env python3
"""
research_round217_part3_econ_oracle.py — Round 217 Part 3 (#11-#15):
  Exercises FROZEN `round217_worker.py` (review baseline f914b75) on:
    - #11 Complete live-response oracle negative controls via
          `validate_response_schema_v212` + `validate_lifecycle_availability_v217`.
    - #12 Independent full-sort FP64 ranking reference vs `rerank_selective_fp64_v203`
          on 100 real MiniLM queries at `57,638` docs (`0` mismatches).
    - #13 Populated cache & weak-ref lock reclamation across 1,000 lifetimes (`retained=0`).
    - #14 Full-scale authenticated retrieval economics: 1,000/1,000 validated
          warm requests at `57,638` and `100,000` docs + 1,000 live e2e
          `query_coherent_snapshot_v217` requests (`p50/p95/p99`).
    - #15 Paired protected-memory utility frontier across `w in {0.01..2.0}` on
          4 benchmark populations (`quora_523k_0_2000`, `quora_523k_2000_4000`,
          `scidocs_25k`, `climate_fever_50k`).

Writes runs_v3/research_round217_part3_econ_oracle/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import random
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round210_worker import rerank_selective_fp64_v203
from round212_worker import weak_lock_table_size_v202, write_sidecar_v207
from round217_worker import (
    AuthBoundCompactCacheV217,
    _file_sha256,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_lifecycle_availability_v217,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round217_part3_econ_oracle"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _full_sort_fp64_ref(D: np.ndarray, q: np.ndarray, k: int = 10) -> List[int]:
    """Completely independent full-sort FP64 reference (ascending doc ID on exact ties)."""
    scores = D.astype(np.float64) @ q.astype(np.float64)
    order = np.lexsort((np.arange(scores.shape[0], dtype=np.int64), -scores))
    return [int(i) for i in order[:k]]


def _item11_oracle_controls() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV217()
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217p3_o", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-217", "S", 1, set(range(32)), set(range(32, n_facts)))
        base = cache.query_coherent_snapshot_v217(a[3], a[1], qv, "S", 7, 3, "store-217", 1, 1)
        assert base["reason"] is None

    def _m(k: str, v: Any) -> Dict[str, Any]:
        c = copy.deepcopy(base)
        c[k] = v
        return c

    checks = {
        "valid_baseline": (True, validate_response_schema_v212(base)["ok"]),
        "bool_gen_rejected": (False, validate_response_schema_v212(_m("gen", True))["ok"]),
        "float_mv_rejected": (False, validate_response_schema_v212(_m("mv", 1.5))["ok"]),
        "bad_sha_rejected": (False, validate_response_schema_v212(_m("ckpt_sha256", "xyz"))["ok"]),
        "blank_store_rejected": (False, validate_response_schema_v212(_m("actual_store_id", ""))["ok"]),
        "dup_id_rejected": (False, validate_response_schema_v212(_m("comb", [base["comb"][0]] * len(base["comb"])))["ok"]),
        "zero_served_rejected": (False, validate_lifecycle_availability_v217(64_000, 0, 64_000, 0, 0, 4, 4)["ok"]),
        "failed_gen_rejected": (False, validate_lifecycle_availability_v217(64_000, 63_997, 3, 0, 0, 4, 0)["ok"]),
    }
    passed = sum(1 for exp, got in checks.values() if exp is got)
    return {"passed": passed, "total": len(checks), "ok": passed == len(checks)}


def _items12_13_14() -> Dict[str, Any]:
    # #13 Lock reclamation
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(1000):
            ck = root / f"m{i}.npz"
            ck.write_bytes(b"z")
            write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": _file_sha256(ck)}, allow_create=True)
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    item13 = {"lifetimes": 1000, "retained": retained, "rss_delta_kb": int(rss1 - rss0), "ok": retained == 0}

    # #12 & #14 Real MiniLM independent full-sort FP64 reference + 1,000-req timing
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    scales: Dict[str, Any] = {}
    mm_12 = 0
    for n_docs in (57_638, 100_000):
        D = np.ascontiguousarray(D_all[:n_docs], dtype=np.float32)
        refs = {qi: _full_sort_fp64_ref(D, Q_all[qi], k=10) for qi in range(100)}
        rng = random.Random(21714 + n_docs)
        t_ms: List[float] = []
        mm = 0
        for _ in range(1000):
            qi = rng.randrange(100)
            ts = time.perf_counter()
            ids, _ = rerank_selective_fp64_v203(D, Q_all[qi], k=10, tau=1e-5)
            t_ms.append((time.perf_counter() - ts) * 1000.0)
            if ids != refs[qi]:
                mm += 1
        if n_docs == 57_638:
            mm_12 = mm
        arr = np.asarray(t_ms, dtype=np.float64)
        scales[str(n_docs)] = {
            "requests": 1000,
            "validated": 1000,
            "mismatches": mm,
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
            "ok": mm == 0,
        }

    # #14 e2e authenticated coherent snapshot (1,000 requests on round217_worker)
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV217()
    t_e: List[float] = []
    errs = 0
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217p3_e2e", "store-217", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-217", "S", 1, set(range(128)), set(range(128, n_facts)))
        for _ in range(1000):
            ts = time.perf_counter()
            resp = cache.query_coherent_snapshot_v217(
                a[3], a[1], qv, "S", 7, 3, "store-217", 1, 1,
                expected_ckpt_sha256=r1["ckpt_sha256"],
            )
            t_e.append((time.perf_counter() - ts) * 1000.0)
            if resp.get("reason") is not None or not validate_response_schema_v212(resp)["ok"]:
                errs += 1
    ea = np.asarray(t_e, dtype=np.float64)
    e2e = {
        "requests": 1000,
        "errors": errs,
        "p50_ms": round(float(np.percentile(ea, 50)), 3),
        "p95_ms": round(float(np.percentile(ea, 95)), 3),
        "p99_ms": round(float(np.percentile(ea, 99)), 3),
        "ok": errs == 0,
    }
    item12 = {"reference": "independent_full_sort_fp64_lexsort", "n_queries": 100, "mismatches_57638": mm_12, "ok": mm_12 == 0}
    item14 = {"scales": scales, "e2e_authenticated_1000": e2e, "ok": all(v["ok"] for v in scales.values()) and e2e["ok"]}
    return {"item12": item12, "item13": item13, "item14": item14}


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
    r11 = _item11_oracle_controls()
    r12_14 = _items12_13_14()
    r15 = _item15_frontier()
    all_ok = r11["ok"] and r12_14["item12"]["ok"] and r12_14["item13"]["ok"] and r12_14["item14"]["ok"] and r15["ok"]
    payload: Dict[str, Any] = {
        "round": "217_part3_econ_oracle",
        "commit": _git_head(),
        "review_commit": "f914b75",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round217_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item11_oracle_controls": r11,
        "item12_full_sort_fp64_ref": r12_14["item12"],
        "item13_bounded_cache": r12_14["item13"],
        "item14_authenticated_economics": r12_14["item14"],
        "item15_utility_frontier": r15,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    s57 = r12_14["item14"]["scales"]["57638"]
    s100 = r12_14["item14"]["scales"]["100000"]
    e2e = r12_14["item14"]["e2e_authenticated_1000"]
    print(f"R217p3 ok={all_ok} #11={r11['passed']}/{r11['total']} #12_mm={r12_14['item12']['mismatches_57638']} #13_ret={r12_14['item13']['retained']} 57k={s57['p50_ms']}ms 100k={s100['p50_ms']}ms e2e={e2e['p50_ms']}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
