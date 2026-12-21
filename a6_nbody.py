#!/usr/bin/env python3
"""
a6_nbody.py — Arm A6: n-body coupled oscillator regime map across n and coupling lambda.

Closes the README / prior-art-matrix open item 8 scope gap with full controls:
  - n in [2, 4, 8, 16] oscillators (joint state dim 2n = 4, 8, 16, 32)
  - quartic coupling lambda in [0.01, 0.1, 1.0, 10.0]
  - fixed physical time T = 10.0, dt = 0.01 (N = 1,000 steps), seeds 0-9
  - positive control: velocity Verlet
  - negative control: explicit Euler

Writes to runs_v3/A6_nbody/.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import harness as v2
import harness_v3 as v3

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A6_nbody"
DT = 0.01
STEPS = 1000   # T = 10.0
SEEDS = list(range(10))
N_GRID = [2, 4, 8, 16]
LAM_GRID = [0.01, 0.1, 1.0, 10.0]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    cls = v2.load_clutch()
    t0 = time.time()

    rows: List[Dict[str, Any]] = []
    pos_all = 0
    neg_all = 0
    total_runs = len(N_GRID) * len(LAM_GRID) * len(SEEDS)

    for n in N_GRID:
        K = v2.build_K_a2(n)
        for lam in LAM_GRID:
            c_errs = []
            v_errs = []
            n_p = n_d = n_f = 0
            pos_ok = 0
            neg_ok = 0
            for seed in SEEDS:
                rng = np.random.default_rng(600000 + n * 1000 + int(lam * 100) * 10 + seed)
                z0 = rng.normal(size=2 * n)
                cl = v2.build_clutch(cls, n, DT, mode="unit", seed=seed)
                p_c, q_c, c_err = v2.run_clutch(cl, z0, DT, STEPS, K, lam)
                m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, lam, DT, clutch_norm_rel_err=c_err, include_series=False)
                p_v, q_v = v2.run_verlet(z0, DT, STEPS, K, lam)
                m_v, _ = v2.compute_trajectory_metrics(p_v, q_v, K, lam, DT, include_series=False)
                p_e, q_e = v2.run_euler(z0, DT, STEPS, K, lam)
                m_e, _ = v2.compute_trajectory_metrics(p_e, q_e, K, lam, DT, include_series=False)

                st = v3._classify_a5_run(m_c, m_v)
                if st == "pass":
                    n_p += 1
                elif st == "degrade":
                    n_d += 1
                else:
                    n_f += 1

                if m_c["energy_full"]["max_rel_err"] is not None:
                    c_errs.append(m_c["energy_full"]["max_rel_err"])
                if m_v["energy_full"]["max_rel_err"] is not None:
                    v_errs.append(m_v["energy_full"]["max_rel_err"])

                if m_v["finite"] and m_v["energy_full"]["max_rel_err"] is not None:
                    pos_ok += 1
                    pos_all += 1
                c_e_val = m_c["energy_full"]["max_rel_err"]
                e_e_val = m_e["energy_full"]["max_rel_err"]
                if (not m_e["finite"]) or e_e_val is None or (c_e_val is not None and e_e_val > 10.0 * max(c_e_val, 1e-12)):
                    neg_ok += 1
                    neg_all += 1

            cell_status = "pass" if n_p == len(SEEDS) else ("fail" if n_f > 0 else "degrade")
            med_c = float(np.median(c_errs)) if c_errs else None
            med_v = float(np.median(v_errs)) if v_errs else None
            print(
                f"  n={n:2d} (2n={2*n:2d}) lam={lam:5.2f} | P/D/F={n_p:2d}/{n_d:2d}/{n_f:2d} "
                f"| med_clutch={'None' if med_c is None else f'{med_c:.3e}'} "
                f"| med_verlet={'None' if med_v is None else f'{med_v:.3e}'} "
                f"| ctrl_pos={pos_ok}/10 neg={neg_ok}/10 [{cell_status.upper()}]",
                flush=True,
            )
            rows.append({
                "n": n, "joint_dim": 2 * n, "lam": lam,
                "dt": DT, "steps_N": STEPS, "physical_T": DT * STEPS,
                "n_pass": n_p, "n_degrade": n_d, "n_fail": n_f,
                "median_clutch_energy_max_rel": med_c,
                "median_verlet_energy_max_rel": med_v,
                "pos_ctrl_pass": pos_ok, "neg_ctrl_fail": neg_ok,
                "status": cell_status,
                "per_seed_clutch_energy_max_rel": [float(x) for x in c_errs],
                "per_seed_verlet_energy_max_rel": [float(x) for x in v_errs],
            })

    csv_path = OUT_DIR / "nbody_map.csv"
    csv_cols = [k for k in rows[0].keys() if not k.startswith("per_seed_")]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in csv_cols})

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a6-nbody",
        "n_grid": N_GRID, "lam_grid": LAM_GRID, "seeds": SEEDS,
        "dt": DT, "steps_N": STEPS, "physical_T": DT * STEPS,
        "cells": rows,
        "controls": {
            "pos_verlet_finite_fraction": pos_all / total_runs,
            "neg_euler_failed_fraction": neg_all / total_runs,
        },
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
        "provenance_note": "hash is the parent commit; this artifact is committed in the following commit",
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nresults.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
