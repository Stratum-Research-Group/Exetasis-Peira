#!/usr/bin/env python3
"""
a5_t_exponent.py — High-seed geometric T-ladder test for secular drift exponent alpha.

Fixes dt*sqrt(kappa) = 0.52 (kappa = 1e3, gap = 1e-6) and measures max_rel_energy_err
across 5 geometrically spaced physical intervals T in [1, 3.162, 10, 31.62, 100] with
100 DISJOINT seeds per T (500 independent trajectories total; no overlapping spans).

Estimates:
  - med_E(T) and bootstrap 95% CI (2000 resamples)
  - C(T) = med_E(T) / (dt*sqrt(kappa))^2
  - log-log exponent alpha in med_E(T) ~ A * T^alpha (with standard error)

Writes to runs_v3/A5_t_exponent/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_t_exponent"
DIM = 6
KAPPA = 1e3
GAP = 1e-6
LAM = 1.0
DSK = 0.52
DT = DSK / math.sqrt(KAPPA)
T_LADDER = [1.0, 10.0 ** 0.5, 10.0, 10.0 ** 1.5, 100.0]
SEEDS_PER_T = 100


def _run_one_T(args: Tuple[int, float]) -> Dict[str, Any]:
    t_idx, T = args
    steps = max(20, int(round(T / DT)))
    actual_T = steps * DT
    seed_start = t_idx * SEEDS_PER_T
    seeds = list(range(seed_start, seed_start + SEEDS_PER_T))

    cls = v2.load_clutch()
    K = v2.build_K_stiff_gap(DIM, kappa=KAPPA, gap=GAP)
    vals = []
    c_vals = []
    n_pass = n_degrade = n_fail = 0
    for seed in seeds:
        rng = np.random.default_rng(700000 + seed)
        z0 = rng.normal(size=2 * DIM)
        cl = v2.build_clutch(cls, DIM, DT, mode="unit", seed=seed)
        p_c, q_c, c_err = v2.run_clutch(cl, z0, DT, steps, K, LAM)
        m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, LAM, DT, clutch_norm_rel_err=c_err, include_series=False)
        e = m_c["energy_full"]["max_rel_err"]
        if not m_c["finite"] or e is None:
            n_fail += 1
        else:
            vals.append(float(e))
            c_vals.append(float(e / (DSK ** 2)))
            if e <= 5e-2:
                n_pass += 1
            elif e <= 1.0:
                n_degrade += 1
            else:
                n_fail += 1

    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    rng_b = np.random.default_rng(999 + t_idx)
    boots = np.array([np.median(rng_b.choice(arr, size=arr.size, replace=True)) for _ in range(2000)])
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    boot_se_log = float(np.std(np.log(boots)))
    return {
        "t_idx": t_idx,
        "T_target": float(T),
        "actual_T": float(actual_T),
        "steps_N": steps,
        "seed_range": f"{seed_start}-{seed_start + SEEDS_PER_T - 1}",
        "n_valid": int(arr.size),
        "n_pass": n_pass,
        "n_degrade": n_degrade,
        "n_fail": n_fail,
        "med_E": med,
        "med_E_ci95_lo": ci_lo,
        "med_E_ci95_hi": ci_hi,
        "med_E_rel_half_ci": float(0.5 * (ci_hi - ci_lo) / med),
        "med_C": float(med / (DSK ** 2)),
        "mean_E": float(np.mean(arr)),
        "std_E": float(np.std(arr)),
        "q25_E": float(np.percentile(arr, 25)),
        "q75_E": float(np.percentile(arr, 75)),
        "log_med_E_se": boot_se_log,
        "values": vals,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_run_one_T, list(enumerate(T_LADDER))))
    results.sort(key=lambda r: r["T_target"])

    for r in results:
        print(
            f"T={r['actual_T']:6.2f} (N={r['steps_N']:4d}, seeds {r['seed_range']}) | "
            f"med_E={r['med_E']:.4e} [{r['med_E_ci95_lo']:.4e}, {r['med_E_ci95_hi']:.4e}] "
            f"(±{100*r['med_E_rel_half_ci']:.1f}%) | C={r['med_C']:.4f} | "
            f"P/D/F={r['n_pass']}/{r['n_degrade']}/{r['n_fail']}",
            flush=True,
        )

    # Weighted least-squares log-log fit: log(med_E) = alpha * log(T) + beta
    x = np.array([math.log(r["actual_T"]) for r in results], dtype=np.float64)
    y = np.array([math.log(r["med_E"]) for r in results], dtype=np.float64)
    se = np.array([r["log_med_E_se"] for r in results], dtype=np.float64)
    w = 1.0 / (se ** 2)
    X = np.column_stack([x, np.ones_like(x)])
    XtWX = X.T @ (w[:, None] * X)
    cov = np.linalg.inv(XtWX)
    beta = cov @ (X.T @ (w * y))
    alpha, intercept = float(beta[0]), float(beta[1])
    alpha_se, intercept_se = float(math.sqrt(cov[0, 0])), float(math.sqrt(cov[1, 1]))
    # Chi-square goodness of fit
    resid = y - (alpha * x + intercept)
    chi2 = float(np.sum((resid / se) ** 2))
    dof = len(results) - 2

    fit = {
        "model": "log(med_E) = alpha * log(T) + intercept (WLS with bootstrap SE on disjoint seeds)",
        "alpha": alpha,
        "alpha_se": alpha_se,
        "alpha_ci95": [alpha - 1.96 * alpha_se, alpha + 1.96 * alpha_se],
        "intercept": intercept,
        "intercept_se": intercept_se,
        "chi2": chi2,
        "dof": dof,
        "t_stat_vs_zero": float(alpha / alpha_se) if alpha_se > 0 else None,
        "t_stat_vs_half": float((alpha - 0.5) / alpha_se) if alpha_se > 0 else None,
    }
    print("\nWLS log-log fit:", json.dumps(fit, indent=2))

    # Save compact CSV (without raw values array)
    csv_cols = [
        "T_target", "actual_T", "steps_N", "seed_range", "n_valid",
        "n_pass", "n_degrade", "n_fail", "med_E", "med_E_ci95_lo",
        "med_E_ci95_hi", "med_E_rel_half_ci", "med_C", "q25_E", "q75_E",
        "log_med_E_se",
    ]
    with open(OUT_DIR / "t_exponent.csv", "w", newline="", encoding="utf-8") as fh:
        w_csv = csv.DictWriter(fh, fieldnames=csv_cols)
        w_csv.writeheader()
        for r in results:
            w_csv.writerow({k: r[k] for k in csv_cols})

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a5-t-exponent",
        "kappa": KAPPA, "gap": GAP, "dt_sqrt_kappa": DSK, "dt": DT,
        "seeds_per_T": SEEDS_PER_T, "disjoint_seeds": True,
        "T_ladder": T_LADDER,
        "results": [{k: v for k, v in r.items() if k != "values"} for r in results],
        "fit": fit,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit": v2.git_commit(v2.REPO_ROOT),
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nresults.json sha256: {res_sha}")
    print(f"elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
