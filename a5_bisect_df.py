#!/usr/bin/env python3
"""
a5_bisect_df.py — Fine bisection of the D -> F stability boundary in dt*sqrt(kappa)
around [1.85, 2.25] (fixed T=10.0, gap=1e-6, seeds 0-9) for kappa=1e3 and 1e4.

Tests directly whether the D -> F failure boundary lands on the Stormer-Verlet
stability limit dt*sqrt(kappa) = 2.0, keeping the P -> D degradation threshold (~0.43)
separate. Writes to runs_v3/A5_bisect_df/.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_bisect_df"
DIM = 6
GAP = 1e-6
LAM = 1.0
PHYSICAL_T = 10.0
SEEDS = list(range(10))
KAPPAS = [1e3, 1e4]
DSK_GRID = np.round(np.arange(1.85, 2.301, 0.025), 4)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    cls = v2.load_clutch()
    t0 = time.time()

    rows_csv: List[Dict[str, Any]] = []
    summaries: Dict[str, Any] = {}

    for kappa in KAPPAS:
        K = v2.build_K_stiff_gap(DIM, kappa=kappa, gap=GAP)
        cond_K = float(np.linalg.cond(K))
        print(f"\n=== D->F Bisection: kappa={kappa:.0e} (cond_K={cond_K:.3e}, T={PHYSICAL_T}) ===", flush=True)
        statuses = np.empty((len(DSK_GRID), len(SEEDS)), dtype=object)

        for i, dsk in enumerate(DSK_GRID):
            dsk_f = float(dsk)
            dt_f = dsk_f / math.sqrt(kappa)
            steps_i = max(20, int(round(PHYSICAL_T / dt_f)))
            actual_T = steps_i * dt_f
            n_p = n_d = n_f = 0
            for s_idx, seed in enumerate(SEEDS):
                rng = np.random.default_rng(120000 + int(math.log10(kappa)) * 1000 + i * 20 + seed)
                z0 = rng.normal(size=2 * DIM)
                cl = v2.build_clutch(cls, DIM, dt_f, mode="unit", seed=seed)
                p_c, q_c, c_err = v2.run_clutch(cl, z0, dt_f, steps_i, K, LAM)
                m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, LAM, dt_f, clutch_norm_rel_err=c_err, include_series=False)
                p_v, q_v = v2.run_verlet(z0, dt_f, steps_i, K, LAM)
                m_v, _ = v2.compute_trajectory_metrics(p_v, q_v, K, LAM, dt_f, include_series=False)
                st = v3._classify_a5_run(m_c, m_v)
                statuses[i, s_idx] = st
                if st == "pass":
                    n_p += 1
                elif st == "degrade":
                    n_d += 1
                else:
                    n_f += 1
            cell_status = "pass" if n_p == len(SEEDS) else ("fail" if n_f > 0 else "degrade")
            rows_csv.append({
                "kappa": kappa, "cond_K": cond_K, "dt": dt_f, "steps_N": steps_i,
                "actual_T": actual_T, "dt_sqrt_kappa": dsk_f,
                "n_pass": n_p, "n_degrade": n_d, "n_fail": n_f, "status": cell_status,
            })
            print(f"  dt*sqrt(k)={dsk_f:.3f}  dt={dt_f:.5f}  N={steps_i:3d}  P/D/F={n_p:2d}/{n_d:2d}/{n_f:2d}  [{cell_status.upper()}]", flush=True)

        # Per-seed D -> F bracket
        seed_brackets = []
        for s_idx, seed in enumerate(SEEDS):
            col = list(statuses[:, s_idx])
            f_idx = [j for j, st in enumerate(col) if st == "fail"]
            nonf_idx = [j for j, st in enumerate(col) if st != "fail"]
            if f_idx and nonf_idx:
                j_hi = min(f_idx)
                below = [j for j in nonf_idx if j < j_hi]
                j_lo = max(below) if below else max(nonf_idx)
                lo_v, hi_v = float(DSK_GRID[j_lo]), float(DSK_GRID[j_hi])
                seed_brackets.append({
                    "seed": seed,
                    "dsk_nonfail_max": lo_v,
                    "dsk_fail_min": hi_v,
                    "dsk_mid": 0.5 * (lo_v + hi_v),
                    "half_width": 0.5 * (hi_v - lo_v),
                })
        mids = [b["dsk_mid"] for b in seed_brackets]
        summaries[f"kappa_{kappa:.0e}"] = {
            "kappa": kappa, "cond_K": cond_K,
            "n_seeds_bracketed": len(seed_brackets),
            "dsk_mid_mean": float(np.mean(mids)) if mids else None,
            "dsk_mid_std": float(np.std(mids)) if mids else None,
            "dsk_nonfail_max_all": float(max(b["dsk_nonfail_max"] for b in seed_brackets)) if seed_brackets else None,
            "dsk_fail_min_all": float(min(b["dsk_fail_min"] for b in seed_brackets)) if seed_brackets else None,
            "grid_half_width": 0.0125,
            "seed_brackets": seed_brackets,
        }

    csv_path = OUT_DIR / "bisect_df.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a5-bisect-df",
        "seeds": SEEDS, "gap": GAP, "physical_T": PHYSICAL_T,
        "dsk_grid": DSK_GRID.tolist(),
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
