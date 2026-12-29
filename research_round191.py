#!/usr/bin/env python3
"""
research_round191.py — Round 191 verification (review commit 80efbdb):
  - #1 Physical-memory ownership accounting (`unique_backing_bytes_v191`):
       * 4 views of one 1,024-byte allocation -> ALL report exact 1,024 B:
         (a) first byte only, (b) even+odd slices, (c) original+reversed,
         (d) broadcast view.
       * 2-view holder (`64 B` direct + `128 B` shared backing) -> exact 192 B.
       * `AuthBoundCompactCacheV191(max_bytes=1)` -> exact 0 B.
  - #2 Strict response metadata type validation (`validate_live_response_v191`):
       * Rejects bool / np.bool_ / float / str / None for gen, ar, mv, and
         elements of comb & revs; rejects non-str store_id and non-list
         comb/revs; accepts clean strict response.
  - #3 Full-scale 64,000-request two-store concurrent validation:
       * 32,000 reads on store-A + 32,000 reads on store-B across 4 threads,
         every response validated by `validate_live_response_v191` against the
         independently computed `(exp_comb, exp_revs, store_id, gen, ar, mv)`.
  - #4 Isolate centroid overlap (`gamma = c_1^T c_i`) from query projection
       (`q^T c_i`) on GPU: sweep `gamma` across 4 values while holding
       `q^T c_2 = q^T c_3 = p_proj` EXACTLY constant, confirming survival
       matches the projection-specific PGF regardless of `gamma`.
  - #6 Full-scale authenticated serving economics (64k validated live run:
       p50/p95/p99 latency, QPS, cache hits vs loads, exact owning bytes).

Writes runs_v3/research_round191/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import beta as beta_dist  # type: ignore

from research_round158 import _setup_store
from research_round184_phase2 import _pgf_survival_truncated
from round191_worker import (
    AuthBoundCompactCacheV191,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    unique_backing_bytes_v191,
    update_eligibility_atomic_v166,
    validate_live_response_v191,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round191"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_1_ownership_accounting(root: Path) -> Dict[str, Any]:
    buf = np.arange(1024, dtype=np.uint8)

    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    first_byte = _Box(buf[:1])
    even_odd = _Box(buf[::2], buf[1::2])
    orig_rev = _Box(buf, buf[::-1])
    broadcast = _Box(np.broadcast_to(buf, (4, 1024)))

    b_first = unique_backing_bytes_v191(first_byte)
    b_even_odd = unique_backing_bytes_v191(even_odd)
    b_orig_rev = unique_backing_bytes_v191(orig_rev)
    b_broadcast = unique_backing_bytes_v191(broadcast)

    class _Holder:
        def __init__(self) -> None:
            self.direct_arr = np.zeros(16, dtype=np.float32)  # 64 B owning
            shared = np.zeros(32, dtype=np.float32)           # 128 B owning
            self.v1 = shared[:16]
            self.v2 = shared[8:24]

    got_holder = unique_backing_bytes_v191(_Holder())

    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r191m", "store-m", origin=0.0, n_facts=16)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "store-m", "S", 1, set(range(0, 10)), set(range(10, 16)))

    c_zero = AuthBoundCompactCacheV191(max_entries=4, max_bytes=1)
    c_zero.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="store-m",
        expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    zero_b = c_zero.backing_ownership_bytes()

    ok = (
        b_first == 1024
        and b_even_odd == 1024
        and b_orig_rev == 1024
        and b_broadcast == 1024
        and got_holder == 192
        and zero_b == 0
    )
    return {
        "first_byte_only": b_first,
        "even_and_odd_slices": b_even_odd,
        "orig_and_reversed": b_orig_rev,
        "broadcast_view": b_broadcast,
        "holder_expected_192_got": got_holder,
        "max_bytes_1_backing_bytes": zero_b,
        "ok": bool(ok),
    }


def test_2_strict_metadata_types() -> Dict[str, Any]:
    exp_comb = [2, 0, 1, 3, 4, 5, 6, 7, 8, 9]
    exp_revs = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    kw = dict(exp_comb=exp_comb, exp_revs=exp_revs, exp_store_id="S", exp_gen=1, exp_min_ar=1, exp_mv=1)

    cases = {
        "clean": (validate_live_response_v191(exp_comb, exp_revs, 1, 1, 1, "S", **kw)["passed"], True),
        "gen_bool": (validate_live_response_v191(exp_comb, exp_revs, True, 1, 1, "S", **kw)["passed"], False),
        "gen_float": (validate_live_response_v191(exp_comb, exp_revs, 1.0, 1, 1, "S", **kw)["passed"], False),
        "ar_bool": (validate_live_response_v191(exp_comb, exp_revs, 1, True, 1, "S", **kw)["passed"], False),
        "ar_float": (validate_live_response_v191(exp_comb, exp_revs, 1, 1.0, 1, "S", **kw)["passed"], False),
        "mv_bool": (validate_live_response_v191(exp_comb, exp_revs, 1, 1, True, "S", **kw)["passed"], False),
        "mv_float": (validate_live_response_v191(exp_comb, exp_revs, 1, 1, 1.0, "S", **kw)["passed"], False),
        "comb_elem_bool": (validate_live_response_v191([2, False, 1, 3, 4, 5, 6, 7, 8, 9], exp_revs, 1, 1, 1, "S", **kw)["passed"], False),
        "comb_elem_float": (validate_live_response_v191([2.0, 0, 1, 3, 4, 5, 6, 7, 8, 9], exp_revs, 1, 1, 1, "S", **kw)["passed"], False),
        "revs_elem_bool": (validate_live_response_v191(exp_comb, [True, 0, 0, 0, 0, 0, 0, 0, 0, 0], 1, 1, 1, "S", **kw)["passed"], False),
        "revs_elem_float": (validate_live_response_v191(exp_comb, [1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 1, 1, 1, "S", **kw)["passed"], False),
        "store_id_bytes": (validate_live_response_v191(exp_comb, exp_revs, 1, 1, 1, b"S", **kw)["passed"], False),
        "store_id_int": (validate_live_response_v191(exp_comb, exp_revs, 1, 1, 1, 1, **kw)["passed"], False),
        "comb_tuple": (validate_live_response_v191(tuple(exp_comb), exp_revs, 1, 1, 1, "S", **kw)["passed"], False),
        "revs_tuple": (validate_live_response_v191(exp_comb, tuple(exp_revs), 1, 1, 1, "S", **kw)["passed"], False),
        "np_bool_gen": (validate_live_response_v191(exp_comb, exp_revs, np.bool_(True), 1, 1, "S", **kw)["passed"], False),
    }
    ok = all(got == exp for got, exp in cases.values())
    return {
        "n_cases": len(cases),
        "n_passed": sum(1 for got, exp in cases.values() if got == exp),
        "results": {k: (got == exp) for k, (got, exp) in cases.items()},
        "ok": bool(ok),
    }


def _expected_oracle_for_store(
    Ya: np.ndarray, qv: np.ndarray, act_set: set[int], doc2_rev: int
) -> Tuple[List[int], List[int]]:
    n = int(Ya.shape[0])
    scores = Ya.astype(np.float64) @ qv.astype(np.float64)
    # Exact independent dual-channel 7+3 score-merged reference (ties broken by lowest doc ID)
    act_cands = sorted(
        [(float(scores[i]), -i, i) for i in range(n) if i in act_set],
        reverse=True,
    )[:7]
    dor_cands = sorted(
        [(float(scores[i]), -i, i) for i in range(n) if i not in act_set],
        reverse=True,
    )[:3]
    merged = sorted(act_cands + dor_cands, reverse=True)
    exp_comb = [int(i) for _, _, i in merged]
    exp_revs = [int(doc2_rev) if cid == 2 else 0 for cid in exp_comb]
    return exp_comb, exp_revs


def test_3_and_6_concurrent_64k_and_economics(root: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    stores = {}
    for label, sid, score2 in (("A", "store-A", 0.35), ("B", "store-B", 0.45)):
        a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r191_{label}", sid, origin=0.0, n_facts=n_facts)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, score2 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        act_set = set(range(0, 128))
        dor_set = set(range(128, n_facts))
        publish_membership_snapshot_v179(a[1], sid, "S", 1, act_set, dor_set)
        Ya_comm = np.asarray(np.load(a[3])["Y"], dtype=np.float64)
        exp_comb, exp_revs = _expected_oracle_for_store(Ya_comm, qv, act_set, doc2_rev=1)
        stores[label] = {
            "a": a,
            "sid": sid,
            "ar": ar,
            "exp_comb": exp_comb,
            "exp_revs": exp_revs,
        }

    cache = AuthBoundCompactCacheV191(max_entries=4)
    n_total = 64_000
    n_threads = 4
    per_thread = n_total // n_threads
    lock = threading.Lock()
    stats = {"served": 0, "validated": 0, "refused": 0, "oracle_errors": 0, "disclosures": 0}
    lat_samples: List[float] = []

    def worker_fn(tid: int) -> List[float]:
        local_lats: List[float] = []
        l_served = 0
        l_val = 0
        l_ref = 0
        l_err = 0
        l_disc = 0
        st_key = "A" if (tid % 2 == 0) else "B"
        st = stores[st_key]
        a = st["a"]
        sid = st["sid"]
        ar = st["ar"]
        exp_comb = st["exp_comb"]
        exp_revs = st["exp_revs"]
        for i in range(per_thread):
            t1 = time.perf_counter()
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            dt_ms = (time.perf_counter() - t1) * 1000.0
            if (i & 7) == 0:
                local_lats.append(dt_ms)
            if reason is not None:
                l_ref += 1
                continue
            l_served += 1
            v = validate_live_response_v191(
                comb.tolist(), list(gr), int(gg), int(gar), int(gmv), sid,
                exp_comb=exp_comb, exp_revs=exp_revs,
                exp_store_id=sid, exp_gen=1, exp_min_ar=ar, exp_mv=1,
                revoked_ids=set(),
            )
            if v["passed"]:
                l_val += 1
            else:
                l_err += 1
                if "revoked_id_disclosed" in v["errors"]:
                    l_disc += 1
        with lock:
            stats["served"] += l_served
            stats["validated"] += l_val
            stats["refused"] += l_ref
            stats["oracle_errors"] += l_err
            stats["disclosures"] += l_disc
        return local_lats

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        for part in ex.map(worker_fn, range(n_threads)):
            lat_samples.extend(part)
    wall_s = time.perf_counter() - t_start

    la = np.asarray(lat_samples, dtype=np.float64)
    snap = cache.inspect_actual_cached_bytes()
    own_bytes = cache.backing_ownership_bytes()

    r3 = {
        "n_requests": n_total,
        "n_threads": n_threads,
        "stores": ["store-A", "store-B"],
        "served": stats["served"],
        "validated_passed": stats["validated"],
        "refused": stats["refused"],
        "oracle_errors": stats["oracle_errors"],
        "disclosures": stats["disclosures"],
        "ok": bool(stats["validated"] == n_total and stats["oracle_errors"] == 0 and stats["disclosures"] == 0),
    }
    r6 = {
        "n_requests": n_total,
        "wall_s": round(wall_s, 3),
        "throughput_qps": round(n_total / max(wall_s, 1e-9), 1),
        "sample_count": int(la.size),
        "p50_ms": round(float(np.percentile(la, 50)), 4),
        "p95_ms": round(float(np.percentile(la, 95)), 4),
        "p99_ms": round(float(np.percentile(la, 99)), 4),
        "y_cache_loads": snap["y_cache_loads"],
        "y_cache_hits": snap["y_cache_hits"],
        "slice_cache_len": snap["slice_cache_len"],
        "store_id_map_len": snap["store_id_map_len"],
        "unique_backing_bytes_v191": own_bytes,
        "ok": bool(snap["y_cache_loads"] == 2 and stats["validated"] == n_total),
    }
    return r3, r6


@torch.no_grad()
def test_4_isolate_overlap_from_projection() -> Dict[str, Any]:
    """
    Holds query projections `q^T c_1 = s` and `q^T c_2 = q^T c_3 = p_proj`
    EXACTLY constant while sweeping centroid overlap `gamma = c_1^T c_i`.
    Confirms survival depends on `q^T c_i` (constant PGF prediction), NOT on `gamma`.
    """
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(19104)
    d, s, p_proj, k, trials = 384, 0.62, 0.59, 3, 400
    spec = [(30_000, 0.72), (15_000, 0.88), (5_000, 0.93)]

    c1 = torch.zeros(d, device=device, dtype=torch.float32)
    c1[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    # Unit vector u1 orthogonal to q in the (e0, e1) plane
    u1 = (c1 - s * q) / math.sqrt(1.0 - s * s)
    e2 = torch.zeros(d, device=device, dtype=torch.float32)
    e2[2] = 1.0
    e3 = torch.zeros(d, device=device, dtype=torch.float32)
    e3[3] = 1.0

    def p_gt_proj(rho: float, s_eff: float) -> float:
        a_param = (d - 2) / 2.0
        denom = math.sqrt((1.0 - rho * rho) * (1.0 - s_eff * s_eff))
        z_crit = (s - rho * s_eff) / denom
        if z_crit >= 1.0:
            return 0.0
        if z_crit <= -1.0:
            return 1.0
        return float(beta_dist.sf(0.5 * (z_crit + 1.0), a_param, a_param))

    from scipy.optimize import brentq  # type: ignore

    def surv_for_p_proj(pp: float) -> float:
        return _pgf_survival_truncated(
            [
                (spec[0][0], p_gt_proj(spec[0][1], s)),
                (spec[1][0], p_gt_proj(spec[1][1], pp)),
                (spec[2][0], p_gt_proj(spec[2][1], pp)),
            ],
            k=k,
        )

    p_proj = float(brentq(lambda pp: surv_for_p_proj(pp) - 0.50, 0.55, s, xtol=1e-6))
    pred_surv = surv_for_p_proj(p_proj)

    rows = []
    errs = []
    for alpha in (-0.90, 0.0, 0.50, 0.95):
        sa = math.sqrt(1.0 - alpha * alpha)
        w2 = alpha * u1 + sa * e2
        w3 = alpha * u1 + sa * e3
        sp = math.sqrt(1.0 - p_proj * p_proj)
        c2 = p_proj * q + sp * w2
        c3 = p_proj * q + sp * w3
        gamma_actual = float((c1 @ c2).item())
        proj2_actual = float((q @ c2).item())
        centroids = [c1, c2, c3]

        hits = 0
        for _ in range(trials):
            top_all = None
            for (N_i, rho_i), ci in zip(spec, centroids):
                U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ ci).unsqueeze(1) * ci.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho_i * ci.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
                bt = torch.topk(Y @ q, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits += 1
        emp = hits / trials
        err = abs(pred_surv - emp)
        errs.append(err)
        rows.append({
            "alpha": alpha,
            "gamma_c1_c2": round(gamma_actual, 6),
            "q_dot_c2": round(proj2_actual, 6),
            "pred_surv": round(pred_surv, 5),
            "gpu_emp": round(emp, 4),
            "abs_err": round(err, 4),
        })

    emps = [r["gpu_emp"] for r in rows]
    spread = max(emps) - min(emps)
    mae = float(np.mean(errs))
    # All 4 gammas share the exact same projection so empirical survival should track pred_surv tightly
    return {
        "fixed_q_dot_c1": s,
        "fixed_q_dot_c2_c3": p_proj,
        "constant_pgf_pred": round(pred_surv, 5),
        "trials_per_gamma": trials,
        "mae": round(mae, 4),
        "emp_spread": round(spread, 4),
        "rows": rows,
        "ok": bool(mae < 0.05 and spread < 0.12),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r1 = test_1_ownership_accounting(root)
        r2 = test_2_strict_metadata_types()
        r3, r6 = test_3_and_6_concurrent_64k_and_economics(root)
    r4 = test_4_isolate_overlap_from_projection()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"] and r6["ok"])
    payload = {
        "round": "191",
        "commit": _git_head(),
        "review_commit": "80efbdb",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round191_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_ownership_accounting": r1,
        "item2_strict_metadata_types": r2,
        "item3_concurrent_64k": r3,
        "item4_overlap_vs_projection": r4,
        "item6_serving_economics": r6,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R191 #1 ownership     ok={r1['ok']} first={r1['first_byte_only']}B eo={r1['even_and_odd_slices']}B or={r1['orig_and_reversed']}B bc={r1['broadcast_view']}B holder={r1['holder_expected_192_got']}B max_b1={r1['max_bytes_1_backing_bytes']}B")
    print(f"R191 #2 strict_types  ok={r2['ok']} passed={r2['n_passed']}/{r2['n_cases']}")
    print(f"R191 #3 conc_64k      ok={r3['ok']} val={r3['validated_passed']}/{r3['n_requests']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    print(f"R191 #4 overlap_proj  ok={r4['ok']} pred={r4['constant_pgf_pred']} mae={r4['mae']} spread={r4['emp_spread']}")
    print(f"R191 #6 economics     ok={r6['ok']} qps={r6['throughput_qps']} p50={r6['p50_ms']}ms p99={r6['p99_ms']}ms loads={r6['y_cache_loads']} hits={r6['y_cache_hits']} bytes={r6['unique_backing_bytes_v191']}B")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
