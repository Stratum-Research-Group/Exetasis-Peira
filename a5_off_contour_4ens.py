#!/usr/bin/env python3
"""
a5_off_contour_4ens.py — 4-ensemble check of C constancy and OOS contour prediction.

Reuses committed ensembles:
  - Ensemble 1 (seeds 0-29):  runs_v3/A5_off_contour_grid/results.json
  - Ensemble 2 (seeds 30-59): runs_v3/A5_off_contour_holdout/results.json
Runs fresh held-out ensembles:
  - Ensemble 3 (seeds 60-89)
  - Ensemble 4 (seeds 90-119)

Evaluates all 4 independent 30-seed ensembles against C_prior = 0.1801
(from A5_t_exponent, 500 disjoint seeds) across g in {0.01, 0.02, 0.05}
(g = 0.10 sits above dsk=0.65 ceiling and is reported as unbracketed).

Writes to runs_v3/A5_off_contour_4ens/.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_off_contour_4ens"
ENS1_JSON = v2.REPO_ROOT / "runs_v3" / "A5_off_contour_grid" / "results.json"
ENS2_JSON = v2.REPO_ROOT / "runs_v3" / "A5_off_contour_holdout" / "results.json"

DIM = 6
KAPPA = 1e3
GAP = 1e-6
LAM = 1.0
PHYSICAL_T = 10.0
DSK_GRID = [0.15, 0.25, 0.35, 0.45, 0.55, 0.65]
G_GRID = [0.01, 0.02, 0.05, 0.10]
C_PRIOR = 0.1801


def _run_one_dsk(args: Tuple[int, float, int, int]) -> Dict[str, Any]:
    idx, dsk, s0, s1 = args
    dt = dsk / math.sqrt(KAPPA)
    steps = int(round(PHYSICAL_T / dt))
    seeds = list(range(s0, s1))
    cls = v2.load_clutch()
    K = v2.build_K_stiff_gap(DIM, kappa=KAPPA, gap=GAP)
    vals = []
    n_nonfinite = 0
    for seed in seeds:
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
    rng_b = np.random.default_rng(1000 + s0 + idx)
    boots = np.array([np.median(rng_b.choice(arr, size=arr.size, replace=True)) for _ in range(2000)])
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    pass_by_g = {
        f"{g:.2f}": {
            "n_pass": int(np.sum(arr <= g)),
            "n_total": len(seeds),
            "pass_frac": float(np.mean(arr <= g)),
        }
        for g in G_GRID
    }
    return {
        "dt_sqrt_kappa": float(dsk),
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


def _summarize_ensemble(name: str, seed_range: str, dsk_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    dsk_rows = sorted(dsk_rows, key=lambda r: r["dt_sqrt_kappa"])
    dsks = [r["dt_sqrt_kappa"] for r in dsk_rows]
    c_vals = np.array([r["C"] for r in dsk_rows], dtype=np.float64)
    c_mean = float(np.mean(c_vals))
    c_std = float(np.std(c_vals, ddof=1))
    cv_pct = float(100.0 * c_std / c_mean)
    per_g = []
    n_brk = n_in = 0
    errs = []
    for g in G_GRID:
        pfs = [r["pass_by_g"][f"{g:.2f}"]["pass_frac"] for r in dsk_rows]
        cross = _interp_50_crossing(dsks, pfs)
        obs = cross["obs_50_interp"]
        brk = cross["bracket"]
        pred = math.sqrt(g / C_PRIOR)
        in_brk = False
        if brk is not None and brk[0] is not None and brk[1] is not None:
            n_brk += 1
            in_brk = bool(brk[0] <= pred <= brk[1])
            n_in += int(in_brk)
        err = ((obs - pred) / pred) if obs is not None else None
        if err is not None:
            errs.append(err)
        per_g.append({
            "g": float(g),
            "pred_C_prior": float(pred),
            "obs_50_interp": obs,
            "bracket": brk,
            "in_bracket": in_brk,
            "rel_err": err,
        })
    return {
        "ensemble": name,
        "seed_range": seed_range,
        "C_mean": c_mean,
        "C_within_std": c_std,
        "C_within_cv_pct": cv_pct,
        "ratio_to_C_prior": c_mean / C_PRIOR,
        "n_bracketed": n_brk,
        "n_prior_in_bracket": n_in,
        "rel_errs_pct": [round(100.0 * e, 2) for e in errs],
        "per_g": per_g,
        "per_dsk": dsk_rows,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    t0 = time.time()

    e1_data = json.loads(ENS1_JSON.read_text())
    e2_data = json.loads(ENS2_JSON.read_text())

    with ProcessPoolExecutor(max_workers=6) as ex:
        rows_3 = list(ex.map(_run_one_dsk, [(i, d, 60, 90) for i, d in enumerate(DSK_GRID)]))
        rows_4 = list(ex.map(_run_one_dsk, [(i, d, 90, 120) for i, d in enumerate(DSK_GRID)]))

    ensembles = [
        _summarize_ensemble("ens1", "0-29", e1_data["per_dsk"]),
        _summarize_ensemble("ens2", "30-59", e2_data["per_dsk"]),
        _summarize_ensemble("ens3", "60-89", rows_3),
        _summarize_ensemble("ens4", "90-119", rows_4),
    ]

    c_ens = np.array([e["C_mean"] for e in ensembles], dtype=np.float64)
    c_120_mean = float(np.mean(c_ens))
    c_120_std = float(np.std(c_ens, ddof=1))
    c_120_se = float(c_120_std / math.sqrt(len(ensembles)))

    print(f"C_prior (A5_t_exponent, 500 seeds) = {C_PRIOR}")
    print(f"{'ens':>4} {'seeds':>7} | {'C_mean':>7} {'CV_in':>6} {'/prior':>6} | {'in_brk':>6} | {'rel_err (g=0.01, 0.02, 0.05)'}")
    for e in ensembles:
        print(
            f"{e['ensemble']:>4} {e['seed_range']:>7} | {e['C_mean']:>7.4f} {e['C_within_cv_pct']:>5.1f}% "
            f"{e['ratio_to_C_prior']:>6.3f} | {e['n_prior_in_bracket']}/{e['n_bracketed']:>4} | "
            + ", ".join(f"{x:+.2f}%" for x in e["rel_errs_pct"])
        )

    total_in = sum(e["n_prior_in_bracket"] for e in ensembles)
    total_brk = sum(e["n_bracketed"] for e in ensembles)
    all_errs = [100.0 * pg["rel_err"] for e in ensembles for pg in e["per_g"] if pg["rel_err"] is not None]
    print(
        f"\n4-ensemble (120 seeds): C = {c_120_mean:.4f} +/- {c_120_std:.4f} (SE={c_120_se:.4f}, "
        f"ratio to prior = {c_120_mean/C_PRIOR:.3f})"
    )
    print(f"Total in bracket across 4 ensembles: {total_in}/{total_brk}")
    print(f"All 12 rel_errs: min={min(all_errs):+.2f}%, max={max(all_errs):+.2f}%, mean={np.mean(all_errs):+.2f}%, std={np.std(all_errs, ddof=1):.2f}%")

    # Store compact per_dsk (drop raw arrays for ens1/ens2 since already committed)
    payload = {
        "protocol": "exetasis-peira-protocol-v3-off-contour-4ens",
        "C_prior_500_seeds": C_PRIOR,
        "source_artifacts": {
            "ens1": {"path": "runs_v3/A5_off_contour_grid/results.json", "sha256": v2.sha256_file(ENS1_JSON)},
            "ens2": {"path": "runs_v3/A5_off_contour_holdout/results.json", "sha256": v2.sha256_file(ENS2_JSON)},
        },
        "summary_120_seeds": {
            "C_mean_of_4_ensembles": c_120_mean,
            "C_between_ensemble_std": c_120_std,
            "C_between_ensemble_se": c_120_se,
            "ratio_to_C_prior": c_120_mean / C_PRIOR,
            "total_prior_in_bracket": f"{total_in}/{total_brk}",
            "all_12_rel_err_pct_min": float(min(all_errs)),
            "all_12_rel_err_pct_max": float(max(all_errs)),
            "all_12_rel_err_pct_mean": float(np.mean(all_errs)),
            "all_12_rel_err_pct_std": float(np.std(all_errs, ddof=1)),
        },
        "ensembles": [
            {k: v for k, v in e.items() if k != "per_dsk"}
            | {
                "per_dsk": [
                    {dk: dv for dk, dv in r.items() if dk != "raw_max_rel_energy_err"}
                    for r in e["per_dsk"]
                ]
            }
            for e in ensembles
        ],
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"results.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
