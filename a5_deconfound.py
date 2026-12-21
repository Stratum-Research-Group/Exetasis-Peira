#!/usr/bin/env python3
"""
a5_deconfound.py — Orthogonal deconfounding experiment for A5.

Breaks the collinearity between stiffness/stepping (dt*sqrt(kappa)) and matrix
conditioning (cond_K = kappa) by holding kappa FIXED and sweeping dt across
dt*sqrt(kappa) in [0.10, 10.0] at two conditioning levels:
  - kappa = 1e4 (cond_K = 1e4 fixed, dt in [1e-3, 1e-1])
  - kappa = 1e3 (cond_K = 1e3 fixed, dt in [3.162e-3, 3.162e-1])

Seeds 0-9 (matching A1, A2, A3). Writes to runs_v3/A5_deconfound/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import harness as v2
import harness_v3 as v3

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_deconfound"
DIM = 6
GAP = 1e-6
LAM = 1.0
PHYSICAL_T = 10.0   # Hold physical integration interval constant: N = round(T / dt)
SEEDS = list(range(10))
DT_SQRT_K_GRID = np.geomspace(0.10, 10.0, 12)
KAPPAS = [1e3, 1e4]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    cls = v2.load_clutch()
    t0 = time.time()

    rows_csv: List[Dict[str, Any]] = []
    slice_summaries: Dict[str, Any] = {}

    for kappa in KAPPAS:
        K = v2.build_K_stiff_gap(DIM, kappa=kappa, gap=GAP)
        cond_K = float(np.linalg.cond(K))
        om_K = np.block([[np.zeros((DIM, DIM)), -K], [np.eye(DIM), np.zeros((DIM, DIM))]])
        dt_grid = DT_SQRT_K_GRID / math.sqrt(kappa)
        print(f"\n=== Fixed kappa={kappa:.0e} (cond_K={cond_K:.3e}, gap={GAP:.0e}) ===", flush=True)

        statuses = np.empty((len(dt_grid), len(SEEDS)), dtype=object)
        grid_records = []
        for i, (dsk, dt) in enumerate(zip(DT_SQRT_K_GRID, dt_grid)):
            dsk_f, dt_f = float(dsk), float(dt)
            steps_i = max(20, int(round(PHYSICAL_T / dt_f)))
            actual_T = steps_i * dt_f
            c_J = v2.cayley_conditioning(v2.omega_matrix(DIM, "unit"), dt_f)
            c_K = v2.cayley_conditioning(om_K, dt_f)
            seed_recs = []
            for s_idx, seed in enumerate(SEEDS):
                rng = np.random.default_rng(90000 + int(math.log10(kappa)) * 1000 + i * 20 + seed)
                z0 = rng.normal(size=2 * DIM)
                cl = v2.build_clutch(cls, DIM, dt_f, mode="unit", seed=seed)
                p_c, q_c, c_err = v2.run_clutch(cl, z0, dt_f, steps_i, K, LAM)
                m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, LAM, dt_f, clutch_norm_rel_err=c_err, include_series=False)
                p_v, q_v = v2.run_verlet(z0, dt_f, steps_i, K, LAM)
                m_v, _ = v2.compute_trajectory_metrics(p_v, q_v, K, LAM, dt_f, include_series=False)
                st = v3._classify_a5_run(m_c, m_v)
                statuses[i, s_idx] = st
                seed_recs.append({
                    "seed": seed, "status": st,
                    "clutch_energy_max_rel": m_c["energy_full"]["max_rel_err"],
                    "verlet_energy_max_rel": m_v["energy_full"]["max_rel_err"],
                    "finite": m_c["finite"],
                })
            s_list = [r["status"] for r in seed_recs]
            n_p, n_d, n_f = s_list.count("pass"), s_list.count("degrade"), s_list.count("fail")
            cell_status = "pass" if n_p == len(SEEDS) else ("fail" if n_f > 0 else "degrade")
            rec = {
                "kappa": kappa, "gap": GAP, "cond_K": cond_K,
                "dt": dt_f, "steps_N": steps_i, "actual_T": actual_T,
                "dt_sqrt_kappa": dsk_f,
                "J_cond_lhs_fixed_ref": c_J["cond_lhs"],
                "J_min_dist_to_minus_one_fixed_ref": c_J["min_dist_to_minus_one"],
                "Omega_K_cond_lhs": c_K["cond_lhs"],
                "Omega_K_min_dist_to_minus_one": c_K["min_dist_to_minus_one"],
                "n_pass": n_p, "n_degrade": n_d, "n_fail": n_f,
                "status": cell_status,
                "runs": seed_recs,
            }
            grid_records.append(rec)
            rows_csv.append({k: rec[k] for k in [
                "kappa", "gap", "cond_K", "dt", "steps_N", "actual_T", "dt_sqrt_kappa",
                "J_cond_lhs_fixed_ref", "J_min_dist_to_minus_one_fixed_ref",
                "Omega_K_cond_lhs", "Omega_K_min_dist_to_minus_one",
                "n_pass", "n_degrade", "n_fail", "status",
            ]})
            print(
                f"  dt={dt_f:.5f}  N={steps_i:5d} (T={actual_T:5.2f})  dt*sqrt(k)={dsk_f:5.3f}  "
                f"cond_K={cond_K:.3e}  P/D/F={n_p:2d}/{n_d:2d}/{n_f:2d}  [{cell_status.upper()}]",
                flush=True,
            )

        # Per-seed P -> (D/F) brackets with honest discrete bracket half-width
        seed_brackets = []
        for s_idx, seed in enumerate(SEEDS):
            col = list(statuses[:, s_idx])
            p_idx = [j for j, st in enumerate(col) if st == "pass"]
            np_idx = [j for j, st in enumerate(col) if st != "pass"]
            if p_idx and np_idx:
                j_lo = max(p_idx)
                above = [j for j in np_idx if j > j_lo]
                j_hi = min(above) if above else max(np_idx)
                lo_val = float(DT_SQRT_K_GRID[j_lo])
                hi_val = float(DT_SQRT_K_GRID[j_hi])
                mid_val = math.sqrt(lo_val * hi_val)
                hw_log10 = 0.5 * (math.log10(hi_val) - math.log10(lo_val))
                seed_brackets.append({
                    "seed": seed,
                    "dt_sqrt_kappa_pass_max": lo_val,
                    "dt_sqrt_kappa_nonpass_min": hi_val,
                    "dt_sqrt_kappa_mid": mid_val,
                    "bracket_half_width_log10": hw_log10,
                })
        mids = [b["dt_sqrt_kappa_mid"] for b in seed_brackets]
        hws = [b["bracket_half_width_log10"] for b in seed_brackets]
        slice_summaries[f"kappa_{kappa:.0e}"] = {
            "kappa": kappa,
            "cond_K": cond_K,
            "n_seeds_bracketed": len(seed_brackets),
            "dt_sqrt_kappa_mid_mean": float(np.mean(mids)) if mids else None,
            "dt_sqrt_kappa_mid_std": float(np.std(mids)) if mids else None,
            "dt_sqrt_kappa_mid_min": float(np.min(mids)) if mids else None,
            "dt_sqrt_kappa_mid_max": float(np.max(mids)) if mids else None,
            "bracket_half_width_log10": float(np.median(hws)) if hws else None,
            "seed_brackets": seed_brackets,
            "grid": grid_records,
        }

    csv_path = OUT_DIR / "deconfound.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a5-deconfound",
        "seeds": SEEDS,
        "gap": GAP,
        "physical_T": PHYSICAL_T,
        "dt_sqrt_kappa_grid": DT_SQRT_K_GRID.tolist(),
        "slices": slice_summaries,
        "previous_v3_a5_bracket": {
            "kappa_pass_max": 1668.1005372000557,
            "kappa_degrade_min": 12915.496650148827,
            "factor": 12915.496650148827 / 1668.1005372000557,
            "bracket_half_width_log10_kappa": 0.5 * (math.log10(12915.496650148827) - math.log10(1668.1005372000557)),
        },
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
