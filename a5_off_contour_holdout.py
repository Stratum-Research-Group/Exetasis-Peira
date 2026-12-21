#!/usr/bin/env python3
"""
a5_off_contour_holdout.py — Out-of-sample cross-seed predictive test.

Fits nothing on seeds 30-59. Uses:
  - Cbar_train = 0.150739... (read directly from runs_v3/A5_off_contour_grid/results.json, seeds 0-29)
  - C_prior    = 0.1801      (from runs_v3/A5_t_exponent/results.json, 500 disjoint seeds)

Evaluates the exact same 6 dsk points ({0.15, 0.25, 0.35, 0.45, 0.55, 0.65})
and 4 g thresholds ({0.01, 0.02, 0.05, 0.10}) on HELD-OUT seeds 30-59,
reusing a5_c_generalize.py's seeding formula.

Writes to runs_v3/A5_off_contour_holdout/.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_off_contour_holdout"
TRAIN_JSON = v2.REPO_ROOT / "runs_v3" / "A5_off_contour_grid" / "results.json"

DIM = 6
KAPPA = 1e3
GAP = 1e-6
LAM = 1.0
PHYSICAL_T = 10.0
SEEDS_HOLDOUT = list(range(30, 60))

DSK_GRID = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
G_GRID = [0.01, 0.02, 0.05, 0.10]
C_PRIOR = 0.1801


def _run_one_dsk(args: Tuple[int, float]) -> Dict[str, Any]:
    idx, dsk = args
    dt = dsk / math.sqrt(KAPPA)
    steps = int(round(PHYSICAL_T / dt))
    cls = v2.load_clutch()
    K = v2.build_K_stiff_gap(DIM, kappa=KAPPA, gap=GAP)
    vals = []
    n_nonfinite = 0
    for seed in SEEDS_HOLDOUT:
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
    rng_b = np.random.default_rng(99)
    boots = np.array([np.median(rng_b.choice(arr, size=arr.size, replace=True)) for _ in range(2000)])
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    pass_by_g = {
        f"{g:.2f}": {
            "n_pass": int(np.sum(arr <= g)),
            "n_total": len(SEEDS_HOLDOUT),
            "pass_frac": float(np.mean(arr <= g)),
        }
        for g in G_GRID
    }
    return {
        "dsk_idx": idx,
        "dt_sqrt_kappa": float(dsk),
        "dt": float(dt),
        "steps_N": steps,
        "n_valid": int(arr.size),
        "n_nonfinite": n_nonfinite,
        "med_E": med,
        "C": float(med / (dsk ** 2)),
        "C_ci95_lo": float(ci_lo / (dsk ** 2)),
        "C_ci95_hi": float(ci_hi / (dsk ** 2)),
        "pass_by_g": pass_by_g,
        "raw_max_rel_energy_err": [float(x) for x in arr],
    }


def _interp_50_crossing(dsks: List[float], pfs: List[float]) -> Dict[str, Any]:
    for i in range(len(dsks) - 1):
        p0, p1 = pfs[i], pfs[i + 1]
        if p0 >= 0.5 and p1 <= 0.5:
            t = 0.5 if p0 == p1 else (0.5 - p0) / (p1 - p0)
            return {"bracket": [dsks[i], dsks[i + 1]], "obs_50_interp": float(dsks[i] + t * (dsks[i + 1] - dsks[i]))}
    if all(p > 0.5 for p in pfs):
        return {"bracket": [dsks[-1], None], "obs_50_interp": None}
    return {"bracket": None, "obs_50_interp": None}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    train = json.loads(TRAIN_JSON.read_text())
    c_train = float(train["contour_prediction_vs_observed"]["Cbar_mean"])
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=min(len(DSK_GRID), 6)) as ex:
        rows = list(ex.map(_run_one_dsk, list(enumerate(DSK_GRID))))
    rows.sort(key=lambda r: r["dt_sqrt_kappa"])

    c_vals = np.array([r["C"] for r in rows], dtype=np.float64)
    c_holdout_mean = float(np.mean(c_vals))
    c_holdout_std = float(np.std(c_vals, ddof=1))

    print(f"Train Cbar (seeds 0-29) = {c_train:.4f} | Holdout Cbar (seeds 30-59) = {c_holdout_mean:.4f} +/- {c_holdout_std:.4f} | C_prior (500 seeds) = {C_PRIOR}")
    print(f"{'dsk':>6} | {'C_holdout [95% CI]':>24} | " + " ".join(f"g={g:.2f}" for g in G_GRID))
    for r in rows:
        pfs_s = " ".join(f"{r['pass_by_g'][f'{g:.2f}']['pass_frac']:6.2f}" for g in G_GRID)
        print(f"{r['dt_sqrt_kappa']:>6.2f} | {r['C']:.4f} [{r['C_ci95_lo']:.4f}, {r['C_ci95_hi']:.4f}] | {pfs_s}")

    print("\n=== Out-of-Sample Contour Prediction on Seeds 30-59 ===")
    print(f"{'g':>6} | {'pred_0_29':>9} {'pred_0p18':>9} | {'obs_50':>8} {'bracket':>14} | {'err_0_29':>8} {'err_0p18':>8} | {'in_brk':>6}")
    dsks = [r["dt_sqrt_kappa"] for r in rows]
    per_g = []
    n_brk = n_in_train = n_in_prior = 0
    for g in G_GRID:
        pfs = [r["pass_by_g"][f"{g:.2f}"]["pass_frac"] for r in rows]
        cross = _interp_50_crossing(dsks, pfs)
        obs = cross["obs_50_interp"]
        brk = cross["bracket"]
        p_tr = math.sqrt(g / c_train)
        p_pr = math.sqrt(g / C_PRIOR)
        in_tr = in_pr = False
        if brk is not None and brk[0] is not None and brk[1] is not None:
            n_brk += 1
            in_tr = brk[0] <= p_tr <= brk[1]
            in_pr = brk[0] <= p_pr <= brk[1]
            n_in_train += int(in_tr)
            n_in_prior += int(in_pr)
        e_tr = ((obs - p_tr) / p_tr) if obs is not None else None
        e_pr = ((obs - p_pr) / p_pr) if obs is not None else None
        print(
            f"{g:>6.2f} | {p_tr:>9.4f} {p_pr:>9.4f} | "
            f"{(f'{obs:.4f}' if obs is not None else 'above'):>8} {str(brk):>14} | "
            f"{(f'{e_tr:+.2%}' if e_tr is not None else 'n/a'):>8} "
            f"{(f'{e_pr:+.2%}' if e_pr is not None else 'n/a'):>8} | {str(in_tr):>6}"
        )
        per_g.append({
            "g": float(g),
            "pred_from_C_train_0_29": float(p_tr),
            "pred_from_C_prior_0p1801": float(p_pr),
            "obs_50_dsk_interp": obs,
            "obs_50_bracket": brk,
            "rel_err_vs_C_train": e_tr,
            "rel_err_vs_C_prior": e_pr,
            "pred_train_in_bracket": bool(in_tr),
            "pred_prior_in_bracket": bool(in_pr),
        })

    # Combined 60-seed estimate at dsk=0.55 (closest to 0.52) and overall across 6 dsk
    c_combined_60 = 0.5 * (c_train + c_holdout_mean)
    payload = {
        "protocol": "exetasis-peira-protocol-v3-off-contour-holdout",
        "train_artifact": "runs_v3/A5_off_contour_grid/results.json",
        "train_artifact_sha256": v2.sha256_file(TRAIN_JSON),
        "seeds_holdout": SEEDS_HOLDOUT,
        "C_train_0_29": c_train,
        "C_holdout_30_59_mean": c_holdout_mean,
        "C_holdout_30_59_std": c_holdout_std,
        "C_combined_60_seeds_mean": c_combined_60,
        "C_prior_500_seeds": C_PRIOR,
        "ratio_holdout_to_train": c_holdout_mean / c_train,
        "ratio_holdout_to_prior": c_holdout_mean / C_PRIOR,
        "out_of_sample_contour_check": {
            "n_bracketed": n_brk,
            "n_pred_train_in_bracket": n_in_train,
            "n_pred_prior_in_bracket": n_in_prior,
            "per_g": per_g,
        },
        "per_dsk": rows,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nCombined 60-seed Cbar = {c_combined_60:.4f} | holdout/train = {c_holdout_mean/c_train:.3f} | holdout/prior = {c_holdout_mean/C_PRIOR:.3f}")
    print(f"OOS in bracket: train={n_in_train}/{n_brk}, prior={n_in_prior}/{n_brk}")
    print(f"results.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
