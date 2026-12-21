#!/usr/bin/env python3
"""
a5_t_scaling.py — Physical-time T scaling test for the P -> D threshold (~0.433).

Tests whether the P -> D boundary at fixed kappa = 1e3 (gap = 1e-6, seeds 0-9)
scales as 1/sqrt(T) (accumulated error per unit time: ~1.37 at T=1, ~0.433 at T=10,
~0.137 at T=100) or stays constant at ~0.433 across all three T (per-step property).

Writes to runs_v3/A5_t_scaling/.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_t_scaling"
DIM = 6
KAPPA = 1e3
GAP = 1e-6
LAM = 1.0
SEEDS = list(range(10))
T_VALUES = [1.0, 10.0, 100.0]
DSK_GRID = np.array([0.08, 0.11, 0.15, 0.20, 0.28, 0.38, 0.52, 0.72, 1.00, 1.35, 1.80], dtype=np.float64)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    cls = v2.load_clutch()
    K = v2.build_K_stiff_gap(DIM, kappa=KAPPA, gap=GAP)
    t0 = time.time()

    rows_csv: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}

    for T in T_VALUES:
        print(f"\n=== T = {T:g} (kappa={KAPPA:.0e}, gap={GAP:.0e}, seeds 0-9) ===", flush=True)
        statuses = np.empty((len(DSK_GRID), len(SEEDS)), dtype=object)
        for i, dsk in enumerate(DSK_GRID):
            dsk_f = float(dsk)
            dt_f = dsk_f / math.sqrt(KAPPA)
            steps_i = max(20, int(round(T / dt_f)))
            actual_T = steps_i * dt_f
            n_p = n_d = n_f = 0
            c_errs = []
            for s_idx, seed in enumerate(SEEDS):
                rng = np.random.default_rng(150000 + int(T) * 1000 + i * 20 + seed)
                z0 = rng.normal(size=2 * DIM)
                cl = v2.build_clutch(cls, DIM, dt_f, mode="unit", seed=seed)
                p_c, q_c, c_err = v2.run_clutch(cl, z0, dt_f, steps_i, K, LAM)
                m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, LAM, dt_f, clutch_norm_rel_err=c_err, include_series=False)
                p_v, q_v = v2.run_verlet(z0, dt_f, steps_i, K, LAM)
                m_v, _ = v2.compute_trajectory_metrics(p_v, q_v, K, LAM, dt_f, include_series=False)
                st = v3._classify_a5_run(m_c, m_v)
                statuses[i, s_idx] = st
                if m_c["energy_full"]["max_rel_err"] is not None:
                    c_errs.append(m_c["energy_full"]["max_rel_err"])
                if st == "pass":
                    n_p += 1
                elif st == "degrade":
                    n_d += 1
                else:
                    n_f += 1
            cell_status = "pass" if n_p == len(SEEDS) else ("fail" if n_f > 0 else "degrade")
            med_err = float(np.median(c_errs)) if c_errs else None
            rows_csv.append({
                "T_target": T, "actual_T": actual_T, "dt_sqrt_kappa": dsk_f,
                "dt": dt_f, "steps_N": steps_i,
                "n_pass": n_p, "n_degrade": n_d, "n_fail": n_f,
                "median_clutch_energy_max_rel": med_err,
                "status": cell_status,
            })
            med_s = "None" if med_err is None else f"{med_err:.3e}"
            print(f"  dt*sqrt(k)={dsk_f:4.2f}  N={steps_i:5d}  P/D/F={n_p:2d}/{n_d:2d}/{n_f:2d}  med_E={med_s}  [{cell_status.upper()}]", flush=True)

        seed_brackets = []
        for s_idx, seed in enumerate(SEEDS):
            col = list(statuses[:, s_idx])
            p_idx = [j for j, st in enumerate(col) if st == "pass"]
            np_idx = [j for j, st in enumerate(col) if st != "pass"]
            if p_idx and np_idx:
                j_lo = max(p_idx)
                above = [j for j in np_idx if j > j_lo]
                j_hi = min(above) if above else max(np_idx)
                lo_v, hi_v = float(DSK_GRID[j_lo]), float(DSK_GRID[j_hi])
                seed_brackets.append({
                    "seed": seed,
                    "dsk_pass_max": lo_v,
                    "dsk_nonpass_min": hi_v,
                    "dsk_mid": math.sqrt(lo_v * hi_v),
                    "half_width_log10": 0.5 * (math.log10(hi_v) - math.log10(lo_v)),
                })
        mids = [b["dsk_mid"] for b in seed_brackets]
        hws = [b["half_width_log10"] for b in seed_brackets]
        summaries[f"T_{T:g}"] = {
            "T": T,
            "n_seeds_bracketed": len(seed_brackets),
            "dsk_mid_mean": float(np.mean(mids)) if mids else None,
            "dsk_mid_std": float(np.std(mids)) if mids else None,
            "dsk_mid_min": float(np.min(mids)) if mids else None,
            "dsk_mid_max": float(np.max(mids)) if mids else None,
            "median_half_width_log10": float(np.median(hws)) if hws else None,
            "seed_brackets": seed_brackets,
        }

    csv_path = OUT_DIR / "t_scaling.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a5-t-scaling",
        "kappa": KAPPA, "gap": GAP, "seeds": SEEDS,
        "T_values": T_VALUES, "dsk_grid": DSK_GRID.tolist(),
        "summaries": summaries,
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
