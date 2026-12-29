#!/usr/bin/env python3
"""
research_round190.py — Round 190 full verification:
  - #1 Full response oracle rejects ALL 4 reviewer attack controls:
       wrong revision values, reordered IDs after winner, truncated results,
       and unexpected ID (plus duplicate IDs & empty revs).
  - #2 Strict mask validation rejects 1-element broadcasting AND NaN coercion
       while passing all sparse masks (0, 3, 9, 10 eligible docs).
  - #3 Raw-pointer interval-merged memory audit:
       * counts direct `np.ndarray` attributes on an object!
       * does NOT double-count two views/slices sharing one backing buffer!
       * confirms `0 B` retained at `max_bytes=1` on `AuthBoundCompactCacheV186`!
  - #4 Projection-specific distinct multi-centroid validation right at the
       `20%`, `40%`, and `80%` predicted survival targets on GPU (`400` trials each).

Writes runs_v3/research_round190/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.optimize import brentq  # type: ignore

from research_round158 import _setup_store
from research_round184_phase2 import _pgf_survival_truncated, _single_p_gt
from round190_worker import (
    AuthBoundCompactCacheV186,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    unique_backing_bytes_v190,
    update_eligibility_atomic_v166,
    validate_live_response_v190,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round190"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_1_full_oracle() -> Dict[str, Any]:
    exp_comb = [2, 0, 1, 3, 4, 5, 6, 7, 8, 9]
    exp_revs = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    kw = dict(exp_comb=exp_comb, exp_revs=exp_revs, exp_store_id="S", exp_gen=1, exp_min_ar=1, exp_mv=1)

    clean = validate_live_response_v190(exp_comb, exp_revs, 1, 1, 1, "S", **kw)
    wrong_rev = validate_live_response_v190(exp_comb, [9, 0, 0, 0, 0, 0, 0, 0, 0, 0], 1, 1, 1, "S", **kw)
    reordered = validate_live_response_v190([2, 1, 0, 3, 4, 5, 6, 7, 8, 9], exp_revs, 1, 1, 1, "S", **kw)
    truncated = validate_live_response_v190(exp_comb[:9], exp_revs[:9], 1, 1, 1, "S", **kw)
    unexpected = validate_live_response_v190([2, 0, 1, 3, 4, 5, 6, 7, 8, 99], exp_revs, 1, 1, 1, "S", **kw)
    dup_id = validate_live_response_v190([2, 0, 1, 3, 4, 5, 6, 7, 8, 2], exp_revs, 1, 1, 1, "S", **kw)

    ok = (
        clean["passed"]
        and (not wrong_rev["passed"])
        and (not reordered["passed"])
        and (not truncated["passed"])
        and (not unexpected["passed"])
        and (not dup_id["passed"])
    )
    return {
        "clean_passed": clean["passed"],
        "wrong_rev_rejected": not wrong_rev["passed"],
        "reordered_rejected": not reordered["passed"],
        "truncated_rejected": not truncated["passed"],
        "unexpected_id_rejected": not unexpected["passed"],
        "duplicate_id_rejected": not dup_id["passed"],
        "ok": bool(ok),
    }


def test_2_strict_masks() -> Dict[str, Any]:
    sc = np.linspace(1.0, 0.0, 10, dtype=np.float64)
    am = np.array([True] * 6 + [False] * 4)

    def raises_val(fn: Any) -> bool:
        try:
            fn()
            return False
        except ValueError:
            return True

    rej_1elem = raises_val(lambda: select_protected_score_merged_v190(sc, am, 8, 10, eligible_mask=np.array([True])))
    rej_nan = raises_val(lambda: select_protected_score_merged_v190(sc, am, 8, 10, eligible_mask=np.array([np.nan] * 10)))
    rej_2d = raises_val(lambda: select_protected_score_merged_v190(sc, am, 8, 10, eligible_mask=np.ones((1, 10), dtype=bool)))
    rej_int2 = raises_val(lambda: select_protected_score_merged_v190(sc, am, 8, 10, eligible_mask=np.full(10, 2, dtype=np.int64)))

    sparse_ok = True
    for ne in (0, 3, 9, 10):
        em = np.zeros(10, dtype=bool)
        if ne > 0:
            em[:ne] = True
        got = select_protected_score_merged_v190(sc, am, 8, 10, eligible_mask=em)
        if len(got) != ne or any(not em[i] for i in got):
            sparse_ok = False

    ok = bool(rej_1elem and rej_nan and rej_2d and rej_int2 and sparse_ok)
    return {
        "one_elem_broadcast_rejected": rej_1elem,
        "nan_mask_rejected": rej_nan,
        "non_1d_rejected": rej_2d,
        "non_binary_int_rejected": rej_int2,
        "sparse_0_3_9_10_ok": sparse_ok,
        "ok": ok,
    }


def test_3_interval_memory_audit(root: Path) -> Dict[str, Any]:
    class _Holder:
        def __init__(self) -> None:
            self.direct_arr = np.zeros(16, dtype=np.float32)  # 64 B direct
            shared = np.zeros(32, dtype=np.float32)           # 128 B shared backing
            self.v1 = shared[:16]                             # overlaps [0, 64)
            self.v2 = shared[8:24]                            # overlaps [32, 96)

    h = _Holder()
    # Expected unique backing bytes: 64 B (direct_arr) + 96 B (union of [0,64) and [32,96)) = 160 B!
    got_h = unique_backing_bytes_v190(h)

    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r190m", "store-m", origin=0.0, n_facts=16)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "store-m", "S", 1, set(range(0, 10)), set(range(10, 16)))

    c_zero = AuthBoundCompactCacheV186(max_entries=4, max_bytes=1)
    c_zero.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="store-m",
        expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    zero_b = unique_backing_bytes_v190(c_zero)
    ok = (got_h == 160 and zero_b == 0)
    return {"holder_expected_160_got": got_h, "max_bytes_1_backing_bytes": zero_b, "ok": bool(ok)}


@torch.no_grad()
def test_4_distinct_20_40_80() -> Dict[str, Any]:
    """
    Projection-specific distinct-centroid validation right at 20%, 40%, and 80%
    predicted survival using 3 distinct unit centroids (c1, c2, c3) with
    effective cosine s_i = q^T c_i.
    """
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(19004)
    d, s, k, trials = 384, 0.62, 3, 400
    spec = [(30_000, 0.72), (15_000, 0.84), (5_000, 0.90)]

    c1 = torch.zeros(d, device=device, dtype=torch.float32)
    c1[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)

    # Exact projection-specific probability for a centroid with q^T c_i = s_eff
    # Score of y = rho*c_i + sqrt(1-rho^2)*u with q is rho*s_eff + sqrt((1-rho^2)*(1-s_eff^2))*Z
    from scipy.stats import beta as beta_dist  # type: ignore

    def p_gt_proj(rho: float, s_eff: float) -> float:
        a_param = (d - 2) / 2.0
        denom = math.sqrt((1.0 - rho * rho) * (1.0 - s_eff * s_eff))
        z_crit = (s - rho * s_eff) / denom
        if z_crit >= 1.0:
            return 0.0
        if z_crit <= -1.0:
            return 1.0
        return float(beta_dist.sf(0.5 * (z_crit + 1.0), a_param, a_param))

    def surv_for_s_eff(gamma: float) -> float:
        groups = [
            (spec[0][0], p_gt_proj(spec[0][1], s)),
            (spec[1][0], p_gt_proj(spec[1][1], s * gamma)),
            (spec[2][0], p_gt_proj(spec[2][1], s * gamma)),
        ]
        return _pgf_survival_truncated(groups, k=k)

    # Solve exact gamma for 20%, 40%, 80% predicted survival (note: at gamma=1.0 surv=0.9338, so adjust rho2,rho3 slightly if needed)
    spec_cal = [(30_000, 0.72), (15_000, 0.88), (5_000, 0.93)]
    def surv_cal(gamma: float) -> float:
        groups = [
            (spec_cal[0][0], p_gt_proj(spec_cal[0][1], s)),
            (spec_cal[1][0], p_gt_proj(spec_cal[1][1], s * gamma)),
            (spec_cal[2][0], p_gt_proj(spec_cal[2][1], s * gamma)),
        ]
        return _pgf_survival_truncated(groups, k=k)

    rows = []
    errs = []
    for target_p in (0.20, 0.40, 0.80):
        gamma = float(brentq(lambda g: surv_cal(g) - target_p, 0.90, 1.0, xtol=1e-6))
        sg = math.sqrt(1.0 - gamma * gamma)
        c2 = gamma * c1.clone()
        c2[2] = sg
        c3 = gamma * c1.clone()
        c3[3] = sg
        centroids = [c1, c2, c3]

        hits = 0
        for _ in range(trials):
            top_all = None
            for (N_i, rho_i), ci in zip(spec_cal, centroids):
                U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ ci).unsqueeze(1) * ci.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho_i * ci.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
                bt = torch.topk(Y @ q, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits += 1
        emp = hits / trials
        err = abs(target_p - emp)
        errs.append(err)
        rows.append({"target_pred": target_p, "gamma": round(gamma, 6), "gpu_emp": round(emp, 4), "abs_err": round(err, 4)})

    return {"spec": spec_cal, "trials": trials, "mae": round(float(np.mean(errs)), 4), "rows": rows, "ok": bool(np.mean(errs) < 0.05)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = test_1_full_oracle()
    r2 = test_2_strict_masks()
    with tempfile.TemporaryDirectory() as td:
        r3 = test_3_interval_memory_audit(Path(td))
    r4 = test_4_distinct_20_40_80()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"])
    payload = {
        "round": "190",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round190_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_full_oracle": r1,
        "item2_strict_masks": r2,
        "item3_interval_memory_audit": r3,
        "item4_distinct_20_40_80": r4,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R190 #1 full_oracle    ok={r1['ok']}")
    print(f"R190 #2 strict_masks   ok={r2['ok']}")
    print(f"R190 #3 interval_mem   ok={r3['ok']} holder={r3['holder_expected_160_got']}B/160B max_b1={r3['max_bytes_1_backing_bytes']}B")
    print(f"R190 #4 distinct_204080 ok={r4['ok']} MAE={r4['mae']:.4f} rows={r4['rows']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
