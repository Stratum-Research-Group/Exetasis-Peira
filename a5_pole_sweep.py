#!/usr/bin/env python3
"""
a5_pole_sweep.py — Prior-art matrix opening #9: eigenvalue -1 pole proximity on Omega_K.

Sweeps dt*sqrt(kappa) from 0.5 to 200.0 at fixed kappa=1e3 (gap=1e-6) and kappa=1e5
(gap=1e-8) and evaluates the compiled SM 12.0 float64 CUDA kernel
(clutch.cuda_clutch_op.fused_cayley_solve_batched) against numpy:
  - min_dist_to_minus_one = min |eig(Cay(Omega_K, dt)) + 1|
  - cond(I - dt/2*Omega_K)
  - defining residual ||(I - X)R - (I + X)||
  - symplectic 2-form residual ||R^T J R - J||
  - 1-step parity (batch=64) vs numpy float64

Writes to runs_v3/A5_pole_sweep/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

import clutch.cuda_clutch_op as cop
import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_pole_sweep"
DIM = 6
DSK_GRID = np.geomspace(0.5, 200.0, 12)
CASES = [(1e3, 1e-6), (1e5, 1e-8)]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    assert cop.SOLVE_BATCHED_PATH == "cuda", cop.SOLVE_BATCHED_PATH
    t0 = time.time()

    J = v2.symplectic_matrix(DIM)
    eye = np.eye(2 * DIM, dtype=np.float64)
    eye_t = torch.tensor(eye, dtype=torch.float64, device="cuda")
    Z = np.random.default_rng(909).normal(size=(64, 2 * DIM))
    zt = torch.tensor(Z, dtype=torch.float64, device="cuda")

    rows: List[Dict[str, Any]] = []
    for kappa, gap in CASES:
        K = v2.build_K_stiff_gap(DIM, kappa=kappa, gap=gap)
        om = np.block([[np.zeros((DIM, DIM)), -K], [np.eye(DIM), np.zeros((DIM, DIM))]])
        ot = torch.tensor(om, dtype=torch.float64, device="cuda")
        print(f"\n=== Pole Sweep: kappa={kappa:.0e}, gap={gap:.0e} ===", flush=True)
        for dsk in DSK_GRID:
            dsk_f = float(dsk)
            dt = dsk_f / math.sqrt(kappa)
            X = 0.5 * dt * om
            cond_lhs = float(np.linalg.cond(eye - X))
            Cn = v2.cayley_np(om, dt)
            eigs = np.linalg.eigvals(Cn)
            min_d = float(np.min(np.abs(eigs + 1.0)))

            with torch.no_grad():
                R = cop.fused_cayley_solve_batched(eye_t, ot, dt).cpu().numpy().T
                got = cop.fused_cayley_solve_batched(zt, ot, dt).cpu().numpy()

            res_def = float(np.max(np.abs((eye - X) @ R - (eye + X))))
            res_symp = float(np.max(np.abs(R.T @ J @ R - J)))
            parity_err = float(np.max(np.abs(got - Z @ Cn.T)))
            print(
                f"  dsk={dsk_f:7.2f} dt={dt:.5f} | d(-1)={min_d:.4e} | cond={cond_lhs:.3e} "
                f"| def={res_def:.2e} symp={res_symp:.2e} parity={parity_err:.2e}",
                flush=True,
            )
            rows.append({
                "kappa": kappa, "gap": gap, "dt_sqrt_kappa": dsk_f, "dt": dt,
                "min_dist_to_minus_one": min_d, "cond_I_minus_dt2_Omega_K": cond_lhs,
                "res_def": res_def, "res_symp": res_symp, "cuda_vs_np_1step": parity_err,
            })

    csv_path = OUT_DIR / "pole_sweep.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    payload = {
        "protocol": "exetasis-peira-opening-9-pole-sweep",
        "solve_batched_path": cop.SOLVE_BATCHED_PATH,
        "device": torch.cuda.get_device_name(0),
        "cases": [{"kappa": k, "gap": g} for k, g in CASES],
        "dsk_grid": DSK_GRID.tolist(),
        "rows": rows,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
        "provenance_note": "hash is the parent commit; this artifact is committed in the following commit",
    }
    sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nresults.json sha256: {sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
