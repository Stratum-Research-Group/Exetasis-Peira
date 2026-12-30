#!/usr/bin/env python3
"""
research_round261_part8_math_evt_interference.py — Round 261 Part 8 (#46–#47)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch E mathematical items #46 and #47 from review c1fd54b:
  - #46 Finite-population extreme-value theory: compares empirical `E[max]`
        under sampling without replacement from a finite spherical/unit-norm
        cosine pool against:
          (a) Gaussian asymptotic EVT prediction `mu + sigma * (sqrt(2 ln m) - ...)`,
          (b) Cornish-Fisher skewness-adjusted quantile prediction, and
          (c) Empirical finite-population order-statistic upper bound (`max(pop)`).
  - #47 Correlated semantic interference: holds marginal exceedance probability
        `p = P(X_i > t)` approximately constant while varying duplicate-cluster
        multiplicity `c in {1, 2, 4, 8}` (high intra-cluster correlation),
        measuring actual `P(max_i X_i > t)` and effective independent count
        `N_eff = ln(1 - P_emp) / ln(1 - p)`.

Writes runs_v3/research_round261_part8_math_evt_interference/results.json
and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part8_math_evt_interference"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_evt_finite_population() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(26108)
    # Build a skewed bounded cosine-like population of N_pop = 8192 vectors in R^64
    d = 64
    N_pop = 8192
    # Slightly anisotropic unit vectors (realistic embedding cone)
    mean_dir = np.zeros(d, dtype=np.float64)
    mean_dir[0] = 1.0
    raw = rng.standard_normal((N_pop, d)) * 0.55 + mean_dir * 0.65
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    # Query vector aligned slightly off-axis
    q = mean_dir.copy()
    q[1] = 0.25
    q /= np.linalg.norm(q)
    pop_scores = raw @ q

    mu = float(np.mean(pop_scores))
    sd = float(np.std(pop_scores))
    skew = float(np.mean(((pop_scores - mu) / sd) ** 3))
    pop_max = float(np.max(pop_scores))

    rows: List[Dict[str, Any]] = []
    M_trials = 600
    for m in (64, 256, 1024, 4096):
        maxima = np.empty(M_trials, dtype=np.float64)
        for t in range(M_trials):
            idx = rng.choice(N_pop, size=m, replace=False)
            maxima[t] = float(np.max(pop_scores[idx]))
        emp_mean = float(np.mean(maxima))
        emp_p95 = float(np.percentile(maxima, 95))

        # Standard Gaussian EVT expected max approximation:
        # E[max_m] ~ mu + sd * (a_m + gamma / a_m), a_m = sqrt(2 ln m) - (ln ln m + ln(4 pi)) / (2 sqrt(2 ln m))
        lnm = math.log(m)
        s2 = math.sqrt(2.0 * lnm)
        a_m = s2 - (math.log(lnm) + math.log(4.0 * math.pi)) / (2.0 * s2)
        z_evt = a_m + 0.5772156649 / s2
        gauss_pred = mu + sd * z_evt
        # Cornish-Fisher skewness adjustment on z_evt
        z_cf = z_evt + (skew / 6.0) * (z_evt * z_evt - 1.0)
        cf_pred = mu + sd * z_cf
        # Bounded finite-pop capped Cornish-Fisher
        bounded_cf_pred = min(cf_pred, pop_max)

        rows.append({
            "sample_m": m,
            "sample_frac_of_pop": round(m / N_pop, 4),
            "pop_mu": round(mu, 4),
            "pop_sd": round(sd, 4),
            "pop_skew": round(skew, 4),
            "pop_max_cap": round(pop_max, 4),
            "emp_max_mean": round(emp_mean, 4),
            "emp_max_p95": round(emp_p95, 4),
            "gauss_evt_pred": round(gauss_pred, 4),
            "cf_pred": round(cf_pred, 4),
            "bounded_cf_pred": round(bounded_cf_pred, 4),
            "abs_err_gauss": round(abs(gauss_pred - emp_mean), 4),
            "abs_err_bounded_cf": round(abs(bounded_cf_pred - emp_mean), 4),
        })
    return rows


def _run_correlated_interference() -> List[Dict[str, Any]]:
    """Vary duplicate-cluster multiplicity c while holding marginal p fixed."""
    rng = np.random.default_rng(261082)
    n_items = 64
    n_trials = 4000
    threshold = 2.05  # marginal P(N(0,1) > 2.05) ~ 0.02018
    # Exact empirical marginal exceedance check
    rows: List[Dict[str, Any]] = []
    for mult in (1, 2, 4, 8):
        n_clusters = n_items // mult
        # Intra-cluster correlation ~ 0.98 (shared latent + tiny jitter)
        shared_sd = math.sqrt(0.98)
        noise_sd = math.sqrt(0.02)
        z = rng.standard_normal((n_trials, n_clusters))
        eps = rng.standard_normal((n_trials, n_clusters, mult))
        x = (shared_sd * z[:, :, None] + noise_sd * eps).reshape(n_trials, n_items)
        marginal_p = float(np.mean(x > threshold))
        emp_any_exceed = float(np.mean(np.max(x, axis=1) > threshold))
        iid_pred = 1.0 - (1.0 - marginal_p) ** n_items
        n_eff = math.log(max(1.0 - emp_any_exceed, 1e-12)) / math.log(max(1.0 - marginal_p, 1e-12))
        rows.append({
            "cluster_multiplicity": mult,
            "n_clusters": n_clusters,
            "n_items_total": n_items,
            "marginal_exceed_p": round(marginal_p, 5),
            "iid_pred_any_exceed": round(iid_pred, 4),
            "emp_any_exceed": round(emp_any_exceed, 4),
            "effective_n_indep": round(n_eff, 2),
        })
    return rows


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    evt_rows = _run_evt_finite_population()
    corr_rows = _run_correlated_interference()

    # Check scientific sanity: bounded CF improves on raw Gaussian at high skew/cap,
    # and N_eff decreases monotonically as cluster multiplicity increases.
    n_effs = [r["effective_n_indep"] for r in corr_rows]
    monotonic_neff = all(n_effs[i] > n_effs[i + 1] for i in range(len(n_effs) - 1))
    mean_err_gauss = float(np.mean([r["abs_err_gauss"] for r in evt_rows]))
    mean_err_bcf = float(np.mean([r["abs_err_bounded_cf"] for r in evt_rows]))

    out = {
        "round": "261_part8_math_evt_interference",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "evt_finite_population_46": evt_rows,
        "evt_summary": {
            "mean_abs_err_gauss": round(mean_err_gauss, 4),
            "mean_abs_err_bounded_cf": round(mean_err_bcf, 4),
            "bounded_cf_beats_gauss": mean_err_bcf < mean_err_gauss,
        },
        "correlated_interference_47": corr_rows,
        "monotonic_neff_decrease": monotonic_neff,
        "all_ok": monotonic_neff and (mean_err_bcf <= mean_err_gauss + 0.02),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if out["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
