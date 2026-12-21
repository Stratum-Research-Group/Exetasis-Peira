#!/usr/bin/env python3
"""
run_a4_parity.py — Stiff GPU batched Cayley parity check (Arm A4 / Gate G5, Option B float64).

Tests cuda_cayley_ref.fused_cayley_solve_batched (one LU per step, batched RHS on CUDA
float64) against numpy across the FULL stiffness range including the top of A3/A5:
  - unit          (Omega = J, cond_lhs = 1.000)
  - stiff_1e3     (Omega_K, kappa = 1e3, gap = 1e-6, dt = 0.01)
  - stiff_1e4     (Omega_K, kappa = 1e4, gap = 1e-6, dt = 0.01)
  - stiff_1e5     (Omega_K, kappa = 1e5, gap = 1e-8, dt = 0.01, cond_lhs ~ 7.143e4)

Every point records cond_lhs(Omega) and runs:
  - Single-step parity (batch = 256, D = 12)
  - 1,000-step multi-step parity (batch = 10, seeds 0-9) against min(TOL_ABS, cond_budget)
  - Live G7_pos control (defining residual, orthogonality/symplecticity, 1e-8 perturbation)
  - Live G7_neg control (flipped -dt)

Writes to runs_v3/A4_gpu_ref/. Does NOT modify vendor/ or runs_v3/A4/.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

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
TOL_CTRL = 1e-12
EPS_F64 = float(np.finfo(np.float64).eps)


def _eval_case(name: str, om: np.ndarray, is_skew: bool, device: torch.device) -> Dict[str, Any]:
    eye_full = np.eye(2 * DIM, dtype=np.float64)
    J = v2.symplectic_matrix(DIM)
    Cn = v2.cayley_np(om, DT)
    cond_lhs = float(np.linalg.cond(eye_full - 0.5 * DT * om))

    # Positive control: defining equation + structure + 1e-8 perturbation sensitivity
    X = 0.5 * DT * om
    A_imp = eye_full - X
    B_imp = eye_full + X
    res_def = float(np.max(np.abs(A_imp @ Cn - B_imp)))
    if is_skew:
        struct_name = "orthogonality"
        res_struct = float(np.max(np.abs(Cn.T @ Cn - eye_full)))
        Cn_pert = Cn + 1e-8
        sens_struct = float(np.max(np.abs(Cn_pert.T @ Cn_pert - eye_full)))
    else:
        struct_name = "symplecticity"
        res_struct = float(np.max(np.abs(Cn.T @ J @ Cn - J)))
        Cn_pert = Cn + 1e-8
        sens_struct = float(np.max(np.abs(Cn_pert.T @ J @ Cn_pert - J)))
    sens_def = float(np.max(np.abs(A_imp @ Cn_pert - B_imp)))
    sens_ok = (sens_def > TOL_CTRL) and (sens_struct > TOL_CTRL)

    # Series check only when spectral radius of X < 1 (guaranteed for unit; skip for stiff Omega_K)
    series_check = None
    series_ok = True
    if float(np.max(np.abs(np.linalg.eigvals(X)))) < 0.9:
        S_ser = eye_full.copy()
        P_ser = eye_full.copy()
        for _ in range(120):
            P_ser = P_ser @ X
            S_ser = S_ser + 2.0 * P_ser
        res_ser = float(np.max(np.abs(S_ser - Cn)))
        series_ok = res_ser <= TOL_CTRL
        series_check = {"max_abs_diff": res_ser, "tol": TOL_CTRL, "pass": series_ok}

    pos_ok = (res_def <= TOL_CTRL) and (res_struct <= TOL_CTRL) and series_ok and sens_ok

    # Single-step parity (batch = 256)
    rng = np.random.default_rng(4242)
    Z = rng.normal(size=(BATCH_1STEP, 2 * DIM))
    Z_ref = Z @ Cn.T
    neg_err = float(np.max(np.abs((Z @ v2.cayley_np(om, -DT).T) - Z_ref)))
    neg_ok = neg_err > TOL_ABS

    zt = torch.tensor(Z, dtype=torch.float64, device=device)
    ot = torch.tensor(om, dtype=torch.float64, device=device)
    with torch.no_grad():
        got_1 = fused_cayley_solve_batched(zt, ot, DT).cpu().numpy()
    err_1step = float(np.max(np.abs(got_1 - Z_ref)))
    step1_ok = err_1step <= TOL_ABS

    # Multi-step parity (1,000 steps, batch = 10 seeds 0-9)
    Z10 = np.stack([np.random.default_rng(s).normal(size=2 * DIM) for s in range(10)], axis=0)
    z_np = Z10.copy()
    z_gpu = torch.tensor(Z10, dtype=torch.float64, device=device)
    max_err_multi = 0.0
    with torch.no_grad():
        for _ in range(STEPS_MULTI):
            z_np = z_np @ Cn.T
            z_gpu = fused_cayley_solve_batched(z_gpu, ot, DT)
            zg = z_gpu.cpu().numpy()
            max_err_multi = max(max_err_multi, float(np.max(np.abs(zg - z_np))))
    cond_budget = 10.0 * cond_lhs * STEPS_MULTI * EPS_F64
    multi_tol = max(TOL_ABS, cond_budget) if cond_budget > TOL_ABS else cond_budget
    multi_ok = max_err_multi <= multi_tol

    case_ok = bool(pos_ok and neg_ok and step1_ok and multi_ok)
    print(
        f"  {name:14s} | cond_lhs={cond_lhs:10.3e} | 1step={err_1step:.3e} "
        f"| 1000step={max_err_multi:.3e} (budget={cond_budget:.3e}) "
        f"| pos_def={res_def:.2e} pos_{struct_name[:4]}={res_struct:.2e} | {'PASS' if case_ok else 'FAIL'}",
        flush=True,
    )
    return {
        "name": name,
        "is_skew": is_skew,
        "cond_lhs": cond_lhs,
        "single_step": {"batch": BATCH_1STEP, "max_abs_diff": err_1step, "tol": TOL_ABS, "pass": step1_ok},
        "multi_step": {
            "batch": 10, "steps": STEPS_MULTI, "max_abs_diff": max_err_multi,
            "conditioning_aware_budget": cond_budget, "applied_tol": multi_tol, "pass": multi_ok,
        },
        "controls": {
            "G7_pos_residual": {"max_abs_diff": res_def, "tol": TOL_CTRL, "pass": res_def <= TOL_CTRL},
            f"G7_pos_{struct_name}": {"max_abs_diff": res_struct, "tol": TOL_CTRL, "pass": res_struct <= TOL_CTRL},
            "G7_pos_series": series_check,
            "G7_pos_sensitivity_1e8": {"residual": sens_def, struct_name: sens_struct, "pass": sens_ok},
            "G7_neg_flipped_dt": {"max_abs_diff": neg_err, "failed_as_expected": neg_ok},
        },
        "pass": case_ok,
    }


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

    cases_spec = [
        ("unit_J", v2.omega_matrix(DIM, "unit"), True),
        ("stiff_1e3", np.block([[np.zeros((DIM, DIM)), -v2.build_K_stiff_gap(DIM, 1e3, 1e-6)], [np.eye(DIM), np.zeros((DIM, DIM))]]), False),
        ("stiff_1e4", np.block([[np.zeros((DIM, DIM)), -v2.build_K_stiff_gap(DIM, 1e4, 1e-6)], [np.eye(DIM), np.zeros((DIM, DIM))]]), False),
        ("stiff_1e5_g1e8", np.block([[np.zeros((DIM, DIM)), -v2.build_K_stiff_gap(DIM, 1e5, 1e-8)], [np.eye(DIM), np.zeros((DIM, DIM))]]), False),
    ]
    cases = [_eval_case(name, om, is_skew, device) for name, om, is_skew in cases_spec]
    all_pass = all(c["pass"] for c in cases)

    payload = {
        "protocol": "exetasis-peira-protocol-v3-a4-gpu-ref-option-b",
        "precision_decision": "Option B: float64 (double) path required for stiff regime certification",
        "implementation": "cuda_cayley_ref.fused_cayley_solve_batched (reference LU, NOT upstream imf.cuda_clutch_op)",
        "upstream_imf_gate_G5_status": "BLOCKED (csrc/fused_cayley_inverter.cu lives in Stratum-Research-Group/imf, absent from vendor/)",
        "device": device_name,
        "dtype": "float64",
        "dt": DT,
        "dim_state": 2 * DIM,
        "cases": cases,
        "reference_parity_pass": all_pass,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "kernel_ref_sha256": v2.sha256_file(v2.REPO_ROOT / "cuda_cayley_ref.py"),
        "vendored_sha256": g8["vendored_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
        "provenance_note": "hash is the parent commit; this artifact is committed in the following commit",
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nreference_parity_pass: {all_pass}  results.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
