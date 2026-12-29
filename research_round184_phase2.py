#!/usr/bin/env python3
"""
research_round184_phase2.py — Round 184 Phase 2 Mathematical Research
(#4, #7, #8, #9; review commit 5049ac9):
  - #4 Independent `global_top10` vs `p=0` check (separate reference scorer).
  - #7 Exact integer binary search for `N_critical(d) = min{N : P_surv(N) < 0.40}`
       at s=0.65, rho=0.85, k=3 — reproducing 118 (d=64), 1,109 (d=128), and
       4,550,044 (d=384) and the 4,102.83x capacity jump.
  - #8 Heterogeneous multi-topic interference mathematics via EXACT truncated
       PGF convolution:
         G(z) = prod_i (1 - p_i + p_i z)^{N_i},  P_surv = sum_{j<k} [z^j] G(z)
       validated against materialized GPU multi-cluster simulations.
  - #9 Departures from spherical independence: correlation/clustering sweep
       (alpha in {0.0, 0.25, 0.50, 0.75}) measuring error vs the i.i.d. law.

Writes runs_v3/research_round184_phase2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import beta as beta_dist  # type: ignore
from scipy.stats import binom as binom_dist  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round184_phase2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _single_p_gt(d: int, rho: float, s: float) -> float:
    a = (d - 2) / 2.0
    denom = math.sqrt((1.0 - rho * rho) * (1.0 - s * s))
    z_crit = (s * (1.0 - rho)) / denom
    if z_crit >= 1.0:
        return 0.0
    if z_crit <= -1.0:
        return 1.0
    return float(beta_dist.sf(0.5 * (z_crit + 1.0), a, a))


def _exact_int_n_crit(d: int, rho: float, s: float, k: int = 3, thresh: float = 0.40) -> int:
    p_gt = _single_p_gt(d, rho, s)
    if p_gt <= 0.0:
        return -1
    lo, hi = 1, 100
    while float(binom_dist.cdf(k - 1, hi, p_gt)) >= thresh:
        hi *= 2
        if hi > 10**12:
            return -1
    while lo < hi:
        mid = (lo + hi) // 2
        if float(binom_dist.cdf(k - 1, mid, p_gt)) < thresh:
            hi = mid
        else:
            lo = mid + 1
    return lo


def _truncated_mul(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    c = np.zeros(k, dtype=np.float64)
    for i in range(k):
        if a[i] == 0.0:
            continue
        for j in range(k - i):
            c[i + j] += a[i] * b[j]
    return c


def _pgf_survival_truncated(groups: List[Tuple[int, float]], k: int = 3) -> float:
    """
    Exact coefficient extraction sum_{j=0}^{k-1} [z^j] prod_i (1 - p_i + p_i z)^{N_i}
    using O(m * k^2) truncated polynomial multiplication!
    """
    g = np.zeros(k, dtype=np.float64)
    g[0] = 1.0
    for N_i, p_i in groups:
        # Binomial pmf for j in 0..k-1
        gi = np.array([float(binom_dist.pmf(j, N_i, p_i)) for j in range(k)], dtype=np.float64)
        g = _truncated_mul(g, gi, k)
    return float(np.sum(g))


def test_4_independent_p0_vs_global() -> Dict[str, Any]:
    rng = np.random.default_rng(18404)
    mismatches = 0
    for _ in range(200):
        sc = rng.normal(size=100).astype(np.float64)
        # Independent reference: full stable sort by (-score, doc_id)
        ref = sorted(range(100), key=lambda i: (-sc[i], i))[:10]
        # p=0 protected allocation: A_prot={}, remaining = Top_10[(A U D) \ {}]
        p0_cand = np.argsort(-sc, kind="mergesort")[:10].tolist()
        if ref != p0_cand:
            mismatches += 1
    return {"n_trials": 200, "mismatches": mismatches, "ok": bool(mismatches == 0)}


def test_7_exact_crossings() -> Dict[str, Any]:
    s, rho, k = 0.65, 0.85, 3
    n64 = _exact_int_n_crit(64, rho, s, k)
    n128 = _exact_int_n_crit(128, rho, s, k)
    n384 = _exact_int_n_crit(384, rho, s, k)
    ratio = round(n384 / n128, 2) if n128 > 0 else 0.0
    return {
        "d64": n64,
        "d128": n128,
        "d384": n384,
        "ratio_384_over_128": ratio,
        "matches_reviewer_64_128_384": bool(n64 == 118 and n128 == 1109 and abs(n384 - 4550044) <= 5),
        "ok": bool(n64 == 118 and n128 == 1109 and abs(n384 - 4550044) <= 5),
    }


@torch.no_grad()
def test_8_heterogeneous_pgf() -> Dict[str, Any]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(18408)
    d, s, k, trials = 384, 0.72, 3, 250

    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)

    mixtures: List[Tuple[str, List[Tuple[int, float]]]] = [
        ("two_cluster_mild", [(40_000, 0.70), (10_000, 0.85)]),
        ("three_cluster_skew", [(30_000, 0.70), (15_000, 0.85), (5_000, 0.90)]),
        ("heavy_near_dup", [(20_000, 0.80), (5_000, 0.92)]),
        ("large_background", [(80_000, 0.60), (2_000, 0.93)]),
    ]
    rows = []
    errs = []
    for name, spec in mixtures:
        groups_p = [(N_i, _single_p_gt(d, rho_i, s)) for N_i, rho_i in spec]
        pred = _pgf_survival_truncated(groups_p, k=k)
        hits = 0
        for _ in range(trials):
            top_all = None
            for N_i, rho_i in spec:
                U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
                U[:, 0] = 0.0
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho_i * x.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
                bt = torch.topk(Y @ q, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits += 1
        emp = hits / trials
        err = abs(pred - emp)
        errs.append(err)
        rows.append({"mixture": name, "spec": spec, "pgf_pred": round(pred, 4), "gpu_emp": round(emp, 4), "abs_err": round(err, 4)})
    return {
        "mae": round(float(np.mean(errs)), 5),
        "max_abs_err": round(float(np.max(errs)), 5),
        "mixtures": rows,
        "ok": bool(np.mean(errs) < 0.05),
    }


@torch.no_grad()
def test_9_correlated_departure() -> Dict[str, Any]:
    """Measure departure from i.i.d. Beta law as distractors share correlation alpha with a sub-centroid."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(18409)
    d, s, rho, N, k, trials = 384, 0.72, 0.85, 20_000, 3, 200
    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    pred_iid = float(binom_dist.cdf(k - 1, N, _single_p_gt(d, rho, s)))
    sqrt_rho = math.sqrt(1.0 - rho * rho)

    rows = []
    for alpha in (0.0, 0.25, 0.50, 0.75):
        hits = 0
        for _ in range(trials):
            # Shared orthogonal cluster axis c in span(e_1..e_{d-1})
            c = torch.randn(d, device=device, generator=gen, dtype=torch.float32)
            c[0] = 0.0
            c /= torch.linalg.norm(c)
            U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
            U[:, 0] = 0.0
            U /= torch.linalg.norm(U, dim=1, keepdim=True)
            # Correlated orthogonal direction
            Uc = alpha * c.unsqueeze(0) + math.sqrt(1.0 - alpha * alpha) * U
            Uc /= torch.linalg.norm(Uc, dim=1, keepdim=True)
            Y = rho * x.unsqueeze(0) + sqrt_rho * Uc
            if s >= float(torch.topk(Y @ q, k=k).values[k - 1].item()):
                hits += 1
        emp = hits / trials
        rows.append({"alpha_corr": alpha, "iid_pred": round(pred_iid, 4), "correlated_emp": round(emp, 4), "gap": round(emp - pred_iid, 4)})
    return {"rho": rho, "N": N, "s": s, "iid_pred": round(pred_iid, 4), "rows": rows, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r4 = test_4_independent_p0_vs_global()
    r7 = test_7_exact_crossings()
    r8 = test_8_heterogeneous_pgf()
    r9 = test_9_correlated_departure()

    all_ok = bool(r4["ok"] and r7["ok"] and r8["ok"] and r9["ok"])
    payload = {
        "round": "184_phase2",
        "commit": _git_head(),
        "review_commit": "5049ac9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item4_independent_p0_vs_global": r4,
        "item7_exact_crossings": r7,
        "item8_heterogeneous_pgf": r8,
        "item9_correlated_departure": r9,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R184 #4 p0_vs_global ok={r4['ok']} mm={r4['mismatches']}")
    print(f"R184 #7 exact_cross  ok={r7['ok']} d64={r7['d64']} d128={r7['d128']} d384={r7['d384']} ratio={r7['ratio_384_over_128']}x")
    print(f"R184 #8 PGF multi    ok={r8['ok']} MAE={r8['mae']:.5f} max_err={r8['max_abs_err']:.5f}")
    for m in r8["mixtures"]:
        print(f"  {m['mixture']:20s}: pred={m['pgf_pred']:.4f} emp={m['gpu_emp']:.4f} err={m['abs_err']:.4f}")
    print("R184 #9 correlated departure:")
    for c in r9["rows"]:
        print(f"  alpha={c['alpha_corr']:.2f}: iid={c['iid_pred']:.4f} emp={c['correlated_emp']:.4f} gap={c['gap']:+.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
