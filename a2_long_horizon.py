#!/usr/bin/env python3
"""
a2_long_horizon.py — Prior-art matrix opening #5: long-horizon G2 test for A2.

Runs the 6-oscillator quartic coupled system (K = build_K_a2(6), lam = 1.0) at
dt = 0.05 (25x larger oscillation amplitude than dt = 0.01) over:
  - T = 1,000 (N = 20,000 steps), seeds 0-9: clutch vs Verlet (plus Euler negative control)
  - T = 5,000 (N = 100,000 steps), seed 0: deep-horizon probe for clutch and Verlet

Reports two-half ratio R, max_rel_energy_err, clutch_step_norm_max_rel_err, and
direct final-state Jacobian symplectic 2-form error ||M^T J M - J||.

Writes to runs_v3/A2_long_horizon/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import harness as v2
import harness_v3 as v3

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A2_long_horizon"
DIM = 6
DT = 0.05
LAM = 1.0
STEPS_1000 = 20_000   # T = 1,000
STEPS_5000 = 100_000  # T = 5,000
SEEDS = list(range(10))


def _run_seed(seed: int) -> Dict[str, Any]:
    cls = v2.load_clutch()
    K = v2.build_K_a2(DIM)
    om_unit = v2.omega_matrix(DIM, "unit")
    rng = np.random.default_rng(seed)
    z0 = rng.normal(size=2 * DIM)
    cl = v2.build_clutch(cls, DIM, DT, mode="unit", seed=seed)

    p_c, q_c, c_err = v2.run_clutch(cl, z0, DT, STEPS_1000, K, LAM)
    m_c, arr_c = v2.compute_trajectory_metrics(p_c, q_c, K, LAM, DT, clutch_norm_rel_err=c_err, include_series=True)
    th_c = v3.two_half_ratio(arr_c["energy_full"])

    p_v, q_v = v2.run_verlet(z0, DT, STEPS_1000, K, LAM)
    m_v, arr_v = v2.compute_trajectory_metrics(p_v, q_v, K, LAM, DT, include_series=True)
    th_v = v3.two_half_ratio(arr_v["energy_full"])

    p_e, q_e = v2.run_euler(z0, DT, 200, K, LAM)
    m_e, _ = v2.compute_trajectory_metrics(p_e, q_e, K, LAM, DT, include_series=False)

    z_end = np.concatenate([p_c[-1], q_c[-1]]) if m_c["finite"] else z0
    J_end = v2.kick_clutch_kick_jacobian(om_unit, DT, K, LAM, z_end)
    symp_err = v2.check_map_structure(J_end)["symplectic_form_err"]

    return {
        "seed": seed,
        "clutch_finite": m_c["finite"],
        "clutch_energy_max_rel": m_c["energy_full"]["max_rel_err"],
        "clutch_two_half_ratio": th_c["ratio"],
        "clutch_step_norm_max_rel": m_c["clutch_step_norm"]["max_rel_err"],
        "clutch_jacobian_symp_err": symp_err,
        "verlet_finite": m_v["finite"],
        "verlet_energy_max_rel": m_v["energy_full"]["max_rel_err"],
        "verlet_two_half_ratio": th_v["ratio"],
        "euler_200step_failed": bool(not m_e["finite"] or (m_e["energy_full"]["max_rel_err"] or float("inf")) > 1e-1),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=5) as ex:
        per_seed = list(ex.map(_run_seed, SEEDS))
    per_seed.sort(key=lambda r: r["seed"])

    for r in per_seed:
        print(
            f"  T=1000 seed {r['seed']}: clutch_E={r['clutch_energy_max_rel']:.3e} "
            f"R={r['clutch_two_half_ratio']:.3f} norm_step={r['clutch_step_norm_max_rel']:.2e} "
            f"symp={r['clutch_jacobian_symp_err']:.2e} | verlet_E={r['verlet_energy_max_rel']:.3e} "
            f"R={r['verlet_two_half_ratio']:.3f} | euler_fail={r['euler_200step_failed']}",
            flush=True,
        )

    # Deep probe: T = 5,000 (N = 100,000 steps) on seed 0
    cls = v2.load_clutch()
    K = v2.build_K_a2(DIM)
    z0 = np.random.default_rng(0).normal(size=2 * DIM)
    cl = v2.build_clutch(cls, DIM, DT, mode="unit", seed=0)
    p_c, q_c, c_err = v2.run_clutch(cl, z0, DT, STEPS_5000, K, LAM)
    m_c, arr_c = v2.compute_trajectory_metrics(p_c, q_c, K, LAM, DT, clutch_norm_rel_err=c_err, include_series=True)
    th_c = v3.two_half_ratio(arr_c["energy_full"])
    p_v, q_v = v2.run_verlet(z0, DT, STEPS_5000, K, LAM)
    m_v, arr_v = v2.compute_trajectory_metrics(p_v, q_v, K, LAM, DT, include_series=True)
    th_v = v3.two_half_ratio(arr_v["energy_full"])
    deep_probe = {
        "seed": 0, "T": STEPS_5000 * DT, "steps_N": STEPS_5000, "dt": DT,
        "clutch_finite": m_c["finite"],
        "clutch_energy_max_rel": m_c["energy_full"]["max_rel_err"],
        "clutch_two_half_ratio": th_c["ratio"],
        "clutch_step_norm_max_rel": m_c["clutch_step_norm"]["max_rel_err"],
        "verlet_finite": m_v["finite"],
        "verlet_energy_max_rel": m_v["energy_full"]["max_rel_err"],
        "verlet_two_half_ratio": th_v["ratio"],
    }
    print(
        f"\n  Deep probe T=5000 seed 0: clutch_E={deep_probe['clutch_energy_max_rel']:.3e} "
        f"R={deep_probe['clutch_two_half_ratio']:.3f} norm_step={deep_probe['clutch_step_norm_max_rel']:.2e} "
        f"| verlet_E={deep_probe['verlet_energy_max_rel']:.3e} R={deep_probe['verlet_two_half_ratio']:.3f}",
        flush=True,
    )

    csv_path = OUT_DIR / "long_horizon_T1000.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_seed[0].keys()))
        w.writeheader()
        w.writerows(per_seed)

    bounded_ok = all(r["clutch_finite"] and r["clutch_two_half_ratio"] <= 2.0 for r in per_seed) and (
        deep_probe["clutch_finite"] and deep_probe["clutch_two_half_ratio"] <= 2.0
    )
    euler_ok = all(r["euler_200step_failed"] for r in per_seed)
    payload = {
        "protocol": "exetasis-peira-opening-5-a2-long-horizon",
        "dt": DT, "lam": LAM, "steps_T1000": STEPS_1000, "steps_T5000": STEPS_5000,
        "seeds": SEEDS,
        "T1000_per_seed": per_seed,
        "T5000_deep_probe": deep_probe,
        "all_bounded_R_le_2": bounded_ok,
        "all_euler_failed": euler_ok,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
        "provenance_note": "hash is the parent commit; this artifact is committed in the following commit",
    }
    sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"results.json sha256: {sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0 if (bounded_ok and euler_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
