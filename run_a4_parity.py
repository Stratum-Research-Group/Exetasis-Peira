#!/usr/bin/env python3
"""
run_a4_parity.py — Standalone GPU batched Cayley parity check (Arm A4 / Gate G5).

Uses cuda_cayley_ref.fused_cayley_solve_batched (one LU per step, batched RHS on
CUDA float64) and compares against numpy on identical inputs:
  - Single-step parity (batch=256, D=12)
  - 1,000-step multi-step parity (batch=10, seeds 0-9, D=12, dt=0.01)
  - Positive control: numpy vs numpy (<= 1e-10)
  - Negative control: flipped -dt (must disagree > 1e-10)
  - Conditioning-aware budget: cond_lhs * N * eps (Higham 2002)

Writes to runs_v3/A4_gpu_ref/. Does NOT modify vendor/ or runs_v3/A4/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

import harness as v2
from cuda_cayley_ref import fused_cayley_solve_batched

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A4_gpu_ref"
DIM = 6
DT = 0.01
BATCH_1STEP = 256
STEPS_MULTI = 1000
TOL_ABS = 1e-10
EPS_F64 = float(np.finfo(np.float64).eps)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_vendored()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")

    if not torch.cuda.is_available():
        print("BLOCKED: CUDA not available")
        return 4

    device = torch.device("cuda")
    device_name = torch.cuda.get_device_name(0)
    t0 = time.time()

    om = v2.omega_matrix(DIM, "unit")
    Cn = v2.cayley_np(om, DT)
    cond_info = v2.cayley_conditioning(om, DT)

    # 1. Single-step parity (batch=256)
    rng = np.random.default_rng(4242)
    Z = rng.normal(size=(BATCH_1STEP, 2 * DIM))
    Z_ref = Z @ Cn.T

    # Positive control must be able to fail. cayley_np() is itself
    # np.linalg.solve(eye - dt/2*om, eye + dt/2*om), so re-solving the same
    # system detects nothing. Check the computed matrix against the equation
    # it must satisfy, against orthogonality, and against an independent
    # series; then assert each check rejects a 1e-8 perturbation.
    X = 0.5 * DT * om
    eye_full = np.eye(2 * DIM)
    A_imp = eye_full - X
    B_imp = eye_full + X
    res_def = float(np.max(np.abs(A_imp @ Cn - B_imp)))
    res_orth = float(np.max(np.abs(Cn.T @ Cn - eye_full)))
    S_ser = eye_full.copy()
    P_ser = eye_full.copy()
    for _ in range(40):
        P_ser = P_ser @ X
        S_ser = S_ser + 2.0 * P_ser
    res_ser = float(np.max(np.abs(S_ser - Cn)))
    TOL_CTRL = 1e-12
    Cn_pert = Cn + 1e-8
    sens_def = float(np.max(np.abs(A_imp @ Cn_pert - B_imp)))
    sens_orth = float(np.max(np.abs(Cn_pert.T @ Cn_pert - eye_full)))
    sens_ok = (sens_def > TOL_CTRL) and (sens_orth > TOL_CTRL)
    pos_err = max(res_def, res_orth, res_ser)
    pos_ok = (pos_err <= TOL_CTRL) and sens_ok
    neg_err = float(np.max(np.abs((Z @ v2.cayley_np(om, -DT).T) - Z_ref)))
    neg_ok = neg_err > TOL_ABS

    zt = torch.tensor(Z, dtype=torch.float64, device=device)
    ot = torch.tensor(om, dtype=torch.float64, device=device)
    with torch.no_grad():
        got_1 = fused_cayley_solve_batched(zt, ot, DT).cpu().numpy()
    err_1step = float(np.max(np.abs(got_1 - Z_ref)))
    step1_ok = err_1step <= TOL_ABS

    # 2. Multi-step parity (1,000 steps, batch=10 seeds 0-9)
    Z10 = np.stack([np.random.default_rng(s).normal(size=2 * DIM) for s in range(10)], axis=0)
    z_np = Z10.copy()
    z_gpu = torch.tensor(Z10, dtype=torch.float64, device=device)
    max_err_multi = 0.0
    max_norm_drift_gpu = 0.0
    n0_gpu = np.linalg.norm(Z10, axis=1)
    with torch.no_grad():
        for _ in range(STEPS_MULTI):
            z_np = z_np @ Cn.T
            z_gpu = fused_cayley_solve_batched(z_gpu, ot, DT)
            zg = z_gpu.cpu().numpy()
            max_err_multi = max(max_err_multi, float(np.max(np.abs(zg - z_np))))
            drift = np.max(np.abs(np.linalg.norm(zg, axis=1) - n0_gpu) / n0_gpu)
            max_norm_drift_gpu = max(max_norm_drift_gpu, float(drift))

    cond_budget = 10.0 * cond_info["cond_lhs"] * STEPS_MULTI * EPS_F64
    multi_ok = max_err_multi <= min(TOL_ABS, cond_budget)

    # Also test a skew generator with larger cond_lhs
    om_skew = v2.omega_matrix(DIM, "skew", seed=0)
    Cn_s = v2.cayley_np(om_skew, DT)
    ot_s = torch.tensor(om_skew, dtype=torch.float64, device=device)
    with torch.no_grad():
        got_s = fused_cayley_solve_batched(zt, ot_s, DT).cpu().numpy()
    err_skew_1step = float(np.max(np.abs(got_s - (Z @ Cn_s.T))))

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a4-gpu-ref",
        "implementation": "cuda_cayley_ref.fused_cayley_solve_batched (reference LU, NOT upstream imf.cuda_clutch_op)",
        "upstream_imf_gate_G5_status": "BLOCKED (imf.cuda_clutch_op absent in vendor/VENDORED.json)",
        "device": device_name,
        "dtype": "float64",
        "dt": DT,
        "dim_state": 2 * DIM,
        "cond_lhs_unit": cond_info["cond_lhs"],
        "single_step": {
            "batch": BATCH_1STEP,
            "max_abs_diff": err_1step,
            "max_abs_diff_skew": err_skew_1step,
            "tol": TOL_ABS,
            "pass": step1_ok,
        },
        "multi_step": {
            "batch": 10,
            "steps": STEPS_MULTI,
            "max_abs_diff": max_err_multi,
            "tol": TOL_ABS,
            "conditioning_aware_budget": cond_budget,
            "max_rel_norm_drift_gpu": max_norm_drift_gpu,
            "pass": multi_ok,
        },
        "controls": {
            "G7_pos_residual": {"max_abs_diff": res_def, "tol": TOL_CTRL, "pass": res_def <= TOL_CTRL},
            "G7_pos_orthogonality": {"max_abs_diff": res_orth, "tol": TOL_CTRL, "pass": res_orth <= TOL_CTRL},
            "G7_pos_series": {"max_abs_diff": res_ser, "tol": TOL_CTRL, "pass": res_ser <= TOL_CTRL},
            "G7_pos_sensitivity_1e8": {"residual": sens_def, "orthogonality": sens_orth, "pass": sens_ok},
            "G7_neg_flipped_dt": {"max_abs_diff": neg_err, "failed_as_expected": neg_ok},
        },
        "reference_parity_pass": bool(step1_ok and multi_ok and pos_ok and neg_ok),
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "kernel_ref_sha256": v2.sha256_file(v2.REPO_ROOT / "cuda_cayley_ref.py"),
        "vendored_sha256": g8["vendored_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
        "provenance_note": "hash is the parent commit; this artifact is committed in the following commit",
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(json.dumps(payload, indent=2))
    print(f"results.json sha256: {res_sha}")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0 if payload["reference_parity_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
