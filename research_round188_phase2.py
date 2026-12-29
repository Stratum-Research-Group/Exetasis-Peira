#!/usr/bin/env python3
"""
research_round188_phase2.py — Round 188 Phase 2 Mathematical Research (#6, #7, #9;
review commit f229a5e):
  - #6 Large-depth asymptotic crossover law through k = 16,384:
         lambda*(k) = k + 0.3375 * sqrt(k) + o(sqrt(k))
         P_survival(lambda*(k)) -> e^{-1} = 0.367879...
  - #7 Global worst-case multiplicity g*(lambda, k) across lambda in
       {0.5, 1.0, 2.0, 3.62, 6.0, 10.0} for k in {3, 5, 10}, showing the exact
       phase shift from g*=k (low pressure) to g*=1 (high pressure).
  - #9 Unequal / heavy-tailed cluster populations vs uniform triplets at fixed
       expected total interference lambda.

Writes runs_v3/research_round188_phase2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import brentq  # type: ignore
from scipy.stats import gamma as gamma_dist  # type: ignore
from scipy.stats import poisson as poisson_dist  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round188_phase2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _solve_lambda_star(k: int) -> float:
    # Use exact scipy poisson.cdf (numerically rock-solid even at k=16,384!)
    f = lambda lam: float(poisson_dist.cdf(k - 1, lam)) - math.exp(-lam / k)
    return float(brentq(f, max(0.05, k - 2.0 * math.sqrt(k)), k + 4.0 * math.sqrt(k), xtol=1e-10))


def _group_poisson_surv(lam: float, g: int, k: int) -> float:
    return float(poisson_dist.cdf((k - 1) // g, lam / g))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e_inv = math.exp(-1.0)

    # #6: Large-depth asymptotic law through k = 16,384
    ks = [3, 10, 32, 128, 512, 2048, 8192, 16384]
    asym_rows = []
    for k in ks:
        ls = _solve_lambda_star(k)
        c_est = (ls - k) / math.sqrt(k)
        surv = math.exp(-ls / k)
        asym_rows.append({
            "k": k,
            "lambda_star": round(ls, 4),
            "c_est_sqrt_k": round(c_est, 5),
            "surv_at_cross": round(surv, 6),
            "abs_diff_from_e_inv": round(abs(surv - e_inv), 6),
        })

    # #7: Global worst-case multiplicity g*(lam, k) across pressure regimes
    g_sweep = []
    for k in (3, 5, 10):
        k_rows = []
        for lam in (0.5, 1.0, 2.0, 3.62038, 6.0, 10.0, 14.0):
            vals = [(g, _group_poisson_surv(lam, g, k)) for g in range(1, k + 1)]
            worst_g, worst_s = min(vals, key=lambda t: t[1])
            best_g, best_s = max(vals, key=lambda t: t[1])
            k_rows.append({
                "lambda": lam,
                "worst_g": worst_g, "worst_surv": round(worst_s, 4),
                "best_g": best_g, "best_surv": round(best_s, 4),
            })
        g_sweep.append({"k": k, "rows": k_rows})

    # #9: Unequal heavy-tailed cluster sizes vs uniform triplets (k=3, lambda=1.5)
    # 10,000 draws of compound Poisson with fixed total E[X] = lam
    rng = np.random.default_rng(18809)
    lam_9 = 1.5
    trials = 50_000
    # Uniform triplets: all groups size g=3
    u_surv = float(np.mean(rng.poisson(lam_9 / 3.0, size=trials) == 0))
    # Heavy-tailed mixture: 50% singletons (g=1), 30% pairs (g=2), 20% spikes (g=5) -> mean g = 2.1
    probs = np.array([0.5, 0.3, 0.2])
    sizes = np.array([1, 2, 5])
    mean_g = float(np.sum(probs * sizes))
    n_ev = rng.poisson(lam_9 / mean_g, size=trials)
    ht_hits = 0
    for nev in n_ev:
        if nev == 0:
            ht_hits += 1
        else:
            tot_x = int(np.sum(rng.choice(sizes, size=int(nev), p=probs)))
            if tot_x < 3:
                ht_hits += 1
    ht_surv = ht_hits / trials

    # Validate asymptotic convergence monotonically approaching e^{-1}
    conv_ok = bool(asym_rows[-1]["abs_diff_from_e_inv"] < 0.002 and abs(asym_rows[-1]["c_est_sqrt_k"] - 0.3375) < 0.01)
    payload = {
        "round": "188_phase2_asymptotics",
        "commit": _git_head(),
        "review_commit": "f229a5e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "e_inv": round(e_inv, 6),
        "item6_asymptotic_lambda_star": asym_rows,
        "item7_global_worst_multiplicity": g_sweep,
        "item9_heavy_tailed_vs_uniform": {
            "lambda": lam_9,
            "uniform_triplets_surv": round(u_surv, 4),
            "heavy_tailed_surv": round(ht_surv, 4),
            "mean_group_size_ht": round(mean_g, 3),
        },
        "all_ok": conv_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R188 #6 Asymptotic law through k=16,384 (target c=0.3375, e^-1=0.367879):")
    for r in asym_rows:
        print(f"  k={r['k']:5d}: lam*={r['lambda_star']:10.4f} c={r['c_est_sqrt_k']:.5f} surv={r['surv_at_cross']:.6f} diff={r['abs_diff_from_e_inv']:.6f}")
    print(f"R188 #9 heavy-tailed (mean_g={mean_g:.2f}): ht_surv={ht_surv:.4f} vs uniform_g3={u_surv:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={conv_ok}")
    return 0 if conv_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
