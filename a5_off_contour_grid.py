#!/usr/bin/env python3
"""
a5_off_contour_grid.py — Predictive off-contour (dt*sqrt(kappa), g) grid test.

Spec:
  1. Fixed model: kappa=1e3, gap=1e-6, n=6, lambda=1.0, T=10.0, 30 seeds (0-29),
     reusing a5_c_generalize.py seeding:
         300000 + n * 1000 + int(lam * 100) * 10 + seed
  2. Grid: dt*sqrt(kappa) in {0.15, 0.25, 0.35, 0.45, 0.55, 0.65}
           x g in {0.01, 0.02, 0.05, 0.10}  (6 x 4 = 24 cells, 30 seeds each)
  3. Pass rule defined here (does NOT use _classify_a5_run):
         pass iff finite and max_rel_energy_err <= g
  4. Outputs:
     - Per-dsk C = med_E / (dt*sqrt(kappa))^2 with 95% bootstrap CI
     - Dedicated `contour_prediction_vs_observed` block in results.json comparing
       observed 50/50 crossing against predicted sqrt(g / Cbar) (and prior C_REF=0.1801)
       for each g.

Writes to runs_v3/A5_off_contour_grid/.
"""
from __future__ import annotations

import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_off_contour_grid"
DIM = 6
KAPPA = 1e3
GAP = 1e-6
LAM = 1.0
PHYSICAL_T = 10.0
SEEDS = list(range(30))

DSK_GRID = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
G_GRID = [0.01, 0.02, 0.05, 0.10]

# Prior C from 5 independent T points at dsk=0.52, g=0.05 (A5_t_exponent), for out-of-sample comparison
C_PRIOR_REF = 0.1801


def _run_one_dsk(args: Tuple[int, float]) -> Dict[str, Any]:
    idx, dsk = args
    dt = dsk / math.sqrt(KAPPA)
    steps = int(round(PHYSICAL_T / dt))
    actual_T = steps * dt

    cls = v2.load_clutch()
    K = v2.build_K_stiff_gap(DIM, kappa=KAPPA, gap=GAP)
    vals = []
    n_nonfinite = 0
    for seed in SEEDS:
        # Exact seeding from a5_c_generalize.py
        rng = np.random.default_rng(300000 + DIM * 1000 + int(LAM * 100) * 10 + seed)
        z0 = rng.normal(size=2 * DIM)
        cl = v2.build_clutch(cls, DIM, dt, mode="unit", seed=seed)
        p_c, q_c, c_err = v2.run_clutch(cl, z0, dt, steps, K, LAM)
        m_c, _ = v2.compute_trajectory_metrics(
            p_c, q_c, K, LAM, dt, clutch_norm_rel_err=c_err, include_series=False
        )
        e = m_c["energy_full"]["max_rel_err"]
        if not m_c["finite"] or e is None:
            n_nonfinite += 1
        else:
            vals.append(float(e))

    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    rng_b = np.random.default_rng(42)
    boots = np.array([np.median(rng_b.choice(arr, size=arr.size, replace=True)) for _ in range(2000)])
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    c_est = med / (dsk ** 2)
    c_lo, c_hi = ci_lo / (dsk ** 2), ci_hi / (dsk ** 2)

    # Pass rule: finite and max_rel_energy_err <= g (non-finite counts as fail)
    pass_by_g = {}
    for g in G_GRID:
        n_pass = int(np.sum(arr <= g))
        pass_by_g[f"{g:.2f}"] = {
            "n_pass": n_pass,
            "n_total": len(SEEDS),
            "pass_frac": float(n_pass / len(SEEDS)),
        }

    return {
        "dsk_idx": idx,
        "dt_sqrt_kappa": float(dsk),
        "dt": float(dt),
        "steps_N": steps,
        "actual_T": float(actual_T),
        "n_seeds": len(SEEDS),
        "n_valid": int(arr.size),
        "n_nonfinite": n_nonfinite,
        "med_E": med,
        "med_E_ci95_lo": ci_lo,
        "med_E_ci95_hi": ci_hi,
        "C": float(c_est),
        "C_ci95_lo": float(c_lo),
        "C_ci95_hi": float(c_hi),
        "pass_by_g": pass_by_g,
        "raw_max_rel_energy_err": [float(x) for x in arr],
    }


def _interp_50_crossing(dsks: List[float], pfs: List[float]) -> Dict[str, Any]:
    for i in range(len(dsks) - 1):
        p0, p1 = pfs[i], pfs[i + 1]
        if p0 >= 0.5 and p1 <= 0.5:
            if p0 == p1:
                x = 0.5 * (dsks[i] + dsks[i + 1])
            else:
                t = (0.5 - p0) / (p1 - p0)
                x = dsks[i] + t * (dsks[i + 1] - dsks[i])
            return {"bracket": [dsks[i], dsks[i + 1]], "obs_50_interp": float(x)}
    # Check if strictly above 0.5 everywhere (contour above grid max)
    if all(p > 0.5 for p in pfs):
        return {"bracket": [dsks[-1], None], "obs_50_interp": None}
    if all(p < 0.5 for p in pfs):
        return {"bracket": [None, dsks[0]], "obs_50_interp": None}
    return {"bracket": None, "obs_50_interp": None}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=min(len(DSK_GRID), 6)) as ex:
        dsk_rows = list(ex.map(_run_one_dsk, list(enumerate(DSK_GRID))))
    dsk_rows.sort(key=lambda r: r["dt_sqrt_kappa"])

    c_vals = np.array([r["C"] for r in dsk_rows], dtype=np.float64)
    c_bar = float(np.mean(c_vals))
    c_std = float(np.std(c_vals, ddof=1))
    c_bar_med = float(np.median(c_vals))
    # Check if all 95% CIs overlap a common value (max of lows <= min of highs)
    max_ci_lo = float(max(r["C_ci95_lo"] for r in dsk_rows))
    min_ci_hi = float(min(r["C_ci95_hi"] for r in dsk_rows))
    all_cis_overlap = bool(max_ci_lo <= min_ci_hi)

    print("=== Output 1: C = med_E / (dt*sqrt(kappa))^2 across grid ===")
    print(f"{'dsk':>6} {'N':>5} | {'med_E':>10} | {'C [95% bootstrap CI]':>24} | "
          + " ".join(f"g={g:.2f}" for g in G_GRID))
    for r in dsk_rows:
        pfs_s = " ".join(f"{r['pass_by_g'][f'{g:.2f}']['pass_frac']:6.2f}" for g in G_GRID)
        print(
            f"{r['dt_sqrt_kappa']:>6.2f} {r['steps_N']:>5d} | {r['med_E']:>10.3e} | "
            f"{r['C']:.4f} [{r['C_ci95_lo']:.4f}, {r['C_ci95_hi']:.4f}] | {pfs_s}"
        )
    print(
        f"\nCbar (mean of 6 dsk) = {c_bar:.4f} +/- {c_std:.4f} (median={c_bar_med:.4f}) | "
        f"all 95% CIs overlap: {all_cis_overlap} ([{max_ci_lo:.4f}, {min_ci_hi:.4f}]) | "
        f"prior C_REF (A5_t_exponent) = {C_PRIOR_REF}"
    )

    print("\n=== Output 2: Predicted sqrt(g/Cbar) vs Observed 50/50 Contour ===")
    print(f"{'g':>6} | {'pred_Cbar':>9} {'pred_Cref':>9} | {'obs_50':>8} {'bracket':>14} | {'err_Cbar':>9} {'in_brk':>6}")
    dsks = [r["dt_sqrt_kappa"] for r in dsk_rows]
    contour_rows = []
    n_in_bracket = 0
    n_bracketed = 0
    for g in G_GRID:
        pfs = [r["pass_by_g"][f"{g:.2f}"]["pass_frac"] for r in dsk_rows]
        cross = _interp_50_crossing(dsks, pfs)
        obs = cross["obs_50_interp"]
        brk = cross["bracket"]
        pred_cbar = math.sqrt(g / c_bar)
        pred_cref = math.sqrt(g / C_PRIOR_REF)
        in_brk = False
        if brk is not None and brk[0] is not None and brk[1] is not None:
            n_bracketed += 1
            in_brk = bool(brk[0] <= pred_cbar <= brk[1])
            if in_brk:
                n_in_bracket += 1
        err_cbar = ((obs - pred_cbar) / pred_cbar) if obs is not None else None
        err_cref = ((obs - pred_cref) / pred_cref) if obs is not None else None
        obs_s = f"{obs:.4f}" if obs is not None else "above_grid"
        err_s = f"{err_cbar:+.2%}" if err_cbar is not None else "n/a"
        print(
            f"{g:>6.2f} | {pred_cbar:>9.4f} {pred_cref:>9.4f} | {obs_s:>8} {str(brk):>14} | "
            f"{err_s:>9} {str(in_brk):>6}"
        )
        contour_rows.append({
            "g": float(g),
            "pred_dsk_from_Cbar": float(pred_cbar),
            "pred_dsk_from_C_prior_0p1801": float(pred_cref),
            "obs_50_dsk_interp": obs,
            "obs_50_bracket": brk,
            "pred_Cbar_in_obs_bracket": in_brk,
            "rel_err_obs_vs_pred_Cbar": err_cbar,
            "rel_err_obs_vs_pred_C_prior": err_cref,
            "pass_frac_by_dsk": {f"{d:.2f}": pf for d, pf in zip(dsks, pfs)},
        })

    verdict = (
        "PREDICTIVE"
        if n_bracketed > 0 and n_in_bracket == n_bracketed
        else "PARTIAL_OR_DRIFT"
    )
    contour_block = {
        "verdict": verdict,
        "Cbar_mean": c_bar,
        "Cbar_std": c_std,
        "Cbar_median": c_bar_med,
        "C_prior_ref_from_A5_t_exponent": C_PRIOR_REF,
        "all_dsk_95ci_overlap": all_cis_overlap,
        "common_95ci_intersection": [max_ci_lo, min_ci_hi] if all_cis_overlap else None,
        "n_g_bracketed_inside_grid": n_bracketed,
        "n_pred_Cbar_inside_obs_bracket": n_in_bracket,
        "per_g": contour_rows,
    }

    # Build flat 24-cell table (6 dsk x 4 g)
    cells_24 = []
    for r in dsk_rows:
        for g in G_GRID:
            pg = r["pass_by_g"][f"{g:.2f}"]
            cells_24.append({
                "dt_sqrt_kappa": r["dt_sqrt_kappa"],
                "g": float(g),
                "n_pass": pg["n_pass"],
                "n_total": pg["n_total"],
                "pass_frac": pg["pass_frac"],
                "med_E": r["med_E"],
                "C": r["C"],
                "C_ci95_lo": r["C_ci95_lo"],
                "C_ci95_hi": r["C_ci95_hi"],
            })

    csv_path = OUT_DIR / "off_contour_grid.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells_24[0].keys()))
        w.writeheader()
        w.writerows(cells_24)

    payload = {
        "protocol": "exetasis-peira-protocol-v3-off-contour-grid",
        "pass_rule": "finite and max_rel_energy_err <= g (does not use _classify_a5_run)",
        "seeding": "np.random.default_rng(300000 + n * 1000 + int(lam * 100) * 10 + seed)",
        "kappa": KAPPA,
        "gap": GAP,
        "n": DIM,
        "lam": LAM,
        "physical_T": PHYSICAL_T,
        "seeds": SEEDS,
        "dsk_grid": DSK_GRID,
        "g_grid": G_GRID,
        "n_cells": len(cells_24),
        "contour_prediction_vs_observed": contour_block,
        "per_dsk": dsk_rows,
        "cells_24": cells_24,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nVERDICT: {verdict} ({n_in_bracket}/{n_bracketed} bracketed g values matched)")
    print(f"results.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
