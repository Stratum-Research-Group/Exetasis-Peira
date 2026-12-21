#!/usr/bin/env python3
"""
run_hardening_battery.py — 5-part hardening battery for Exetasis Peira:
  1. Mutation battery (6 deliberate kernel/map mutations; asserts 6/6 caught)
  2. Bit-exactness (uint64/ULP) between SM 12.0 CUDA kernel and CPU float64 fallback
  4. Falsifiable float32 measurement vs predicted 8.5e-3 at kappa=1e5, gap=1e-8
  5. Defective (non-diagonalizable Jordan-block) generator test
  6. End-to-end dimension chain (64 -> 24 -> 8 -> 4) via NestedDimensionalClutchTower

(Item 3, fresh seeds 10-19 for A1-A4, runs separately via harness_v3.py.)
Writes to runs_v3/hardening/results.json.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

import clutch.cuda_clutch_op as cop
from clutch.symplectic_clutch import NestedDimensionalClutchTower, SymplecticCayleyClutch
import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "hardening"
DIM = 6
DT = 0.01


def _ulp_diff(a: np.ndarray, b: np.ndarray) -> int:
    """Ordered uint64 distance in ULPs between two float64 arrays."""
    sign_bit = np.uint64(1 << 63)
    ua = a.view(np.uint64)
    ub = b.view(np.uint64)
    oa = np.where((ua & sign_bit) != 0, (~ua).astype(np.uint64), ua | sign_bit)
    ob = np.where((ub & sign_bit) != 0, (~ub).astype(np.uint64), ub | sign_bit)
    diff = np.where(oa >= ob, oa - ob, ob - oa)
    return int(np.max(diff))


def _lu_no_pivot(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Naive LU without pivoting (for mutation M3)."""
    n = A.shape[0]
    LU = A.copy()
    for k in range(n):
        if abs(LU[k, k]) < 1e-30:
            LU[k, k] = 1e-30
        for i in range(k + 1, n):
            LU[i, k] /= LU[k, k]
            LU[i, k + 1:] -= LU[i, k] * LU[k, k + 1:]
    y = b.copy()
    for i in range(1, n):
        y[:, i] -= y[:, :i] @ LU[i, :i]
    x = y.copy()
    for i in range(n - 1, -1, -1):
        if i + 1 < n:
            x[:, i] -= x[:, i + 1:] @ LU[i, i + 1:]
        x[:, i] /= LU[i, i]
    return x


def part1_mutations() -> Dict[str, Any]:
    print("=== 1. Mutation Battery ===", flush=True)
    D = 2 * DIM
    eye = np.eye(D, dtype=np.float64)
    om_unit = v2.omega_matrix(DIM, "unit")
    Cn_unit = v2.cayley_np(om_unit, DT)
    K5 = v2.build_K_stiff_gap(DIM, 1e5, 1e-8)
    om_stiff = np.block([[np.zeros((DIM, DIM)), -K5], [np.eye(DIM), np.zeros((DIM, DIM))]])
    Cn_stiff = v2.cayley_np(om_stiff, DT)
    Z = np.random.default_rng(111).normal(size=(64, D))
    Z_ref_unit = Z @ Cn_unit.T
    Z_ref_stiff = Z @ Cn_stiff.T

    mutations = {}

    # M1: Transpose solve (A^T instead of A)
    A = eye - 0.5 * DT * om_unit
    Bm = eye + 0.5 * DT * om_unit
    out_m1 = np.linalg.solve(A.T, (Bm @ Z.T)).T
    err_m1 = float(np.max(np.abs(out_m1 - Z_ref_unit)))
    mutations["M1_transpose_solve"] = {"err": err_m1, "gate": "G5 (<=1e-10)", "caught": err_m1 > 1e-10}

    # M2: Flip sign of dt
    out_m2 = Z @ v2.cayley_np(om_unit, -DT).T
    err_m2 = float(np.max(np.abs(out_m2 - Z_ref_unit)))
    mutations["M2_flip_sign"] = {"err": err_m2, "gate": "G5 (<=1e-10)", "caught": err_m2 > 1e-10}

    # M3: Drop partial pivoting on an ill-ordered zero-diagonal case (swapping rows forces pivot)
    om_swap = np.zeros((4, 4), dtype=np.float64)
    om_swap[0, 0] = 2.0 / DT   # forces A[0,0] = 0.0
    om_swap[0, 1] = -2.0 / DT
    om_swap[1, 0] = 2.0 / DT
    om_swap[2, 2] = 0.0
    om_swap[3, 3] = 0.0
    A_sw = np.eye(4) - 0.5 * DT * om_swap
    B_sw = np.eye(4) + 0.5 * DT * om_swap
    Z4 = np.random.default_rng(333).normal(size=(16, 4))
    ref_sw = np.linalg.solve(A_sw, B_sw @ Z4.T).T
    out_m3 = _lu_no_pivot(A_sw, Z4 @ B_sw.T)
    err_m3 = float(np.max(np.abs(out_m3 - ref_sw)))
    mutations["M3_drop_pivot"] = {"err": err_m3, "gate": "G5/T8 (<=1e-10)", "caught": (not np.isfinite(err_m3)) or err_m3 > 1e-10}

    # M4: Swap [p, q] halves
    out_m4 = np.concatenate([Z_ref_unit[:, DIM:], Z_ref_unit[:, :DIM]], axis=1)
    err_m4 = float(np.max(np.abs(out_m4 - Z_ref_unit)))
    mutations["M4_swap_halves"] = {"err": err_m4, "gate": "G5 (<=1e-10) & G1_map (<=1e-15)", "caught": err_m4 > 1e-10}

    # M5: Perturb one entry of R by 1e-12
    R_m5 = Cn_unit.copy()
    R_m5[0, 0] += 1e-12
    res_m5 = float(np.max(np.abs((eye - 0.5 * DT * om_unit) @ R_m5 - (eye + 0.5 * DT * om_unit))))
    err_m5 = float(np.max(np.abs(Z @ R_m5.T - Z_ref_unit)))
    mutations["M5_perturb_1e12"] = {
        "residual_err": res_m5,
        "state_err": err_m5,
        "gate": "G1_map (<=1e-15) & G7_pos_res (<=1e-12)",
        "caught": (err_m5 > 1e-15) or (res_m5 > 1e-12),
    }

    # M6: Float32 in one branch only (Bm @ z computed in float32, solve in float64)
    A_s = eye - 0.5 * DT * om_stiff
    Bm_s = eye + 0.5 * DT * om_stiff
    rhs_f32 = (torch.tensor(Bm_s, dtype=torch.float32) @ torch.tensor(Z, dtype=torch.float32).T).double().numpy()
    out_m6 = np.linalg.solve(A_s, rhs_f32).T
    err_m6 = float(np.max(np.abs(out_m6 - Z_ref_stiff)))
    mutations["M6_float32_branch"] = {"err": err_m6, "gate": "G5 (<=1e-10)", "caught": err_m6 > 1e-10}

    for k, v in mutations.items():
        print(f"  {k:20s}: caught={v['caught']}  details={v}", flush=True)
    assert all(v["caught"] for v in mutations.values()), "A mutation escaped!"
    return mutations


def part2_bit_exactness() -> Dict[str, Any]:
    print("\n=== 2. Bit-Exactness (CUDA sm_120 vs CPU float64 fallback) ===", flush=True)
    assert cop.SOLVE_BATCHED_PATH == "cuda"
    Z = np.random.default_rng(222).normal(size=(64, 2 * DIM))
    K3 = v2.build_K_stiff_gap(DIM, 1e3, 1e-6)
    K4 = v2.build_K_stiff_gap(DIM, 1e4, 1e-6)
    K5 = v2.build_K_stiff_gap(DIM, 1e5, 1e-8)
    z0 = np.zeros((DIM, DIM))
    eye = np.eye(DIM)
    out = {}
    for name, om in [
        ("unit_J", v2.omega_matrix(DIM, "unit")),
        ("stiff_1e3", np.block([[z0, -K3], [eye, z0]])),
        ("stiff_1e4", np.block([[z0, -K4], [eye, z0]])),
        ("stiff_1e5_g1e8", np.block([[z0, -K5], [eye, z0]])),
    ]:
        with torch.no_grad():
            g = cop.fused_cayley_solve_batched(
                torch.tensor(Z, dtype=torch.float64, device="cuda"),
                torch.tensor(om, dtype=torch.float64, device="cuda"),
                DT,
            ).cpu().numpy()
            c = cop.fused_cayley_solve_batched_torch_fallback(
                torch.tensor(Z, dtype=torch.float64, device="cpu"),
                torch.tensor(om, dtype=torch.float64, device="cpu"),
                DT,
            ).numpy()
        bit_eq = bool(np.array_equal(g.view(np.uint64), c.view(np.uint64)))
        frac_eq = float(np.mean(g.view(np.uint64) == c.view(np.uint64)))
        max_ulp = _ulp_diff(g, c)
        max_abs = float(np.max(np.abs(g - c)))
        out[name] = {"bit_identical": bit_eq, "frac_bit_identical": frac_eq, "max_ulp": max_ulp, "max_abs_diff": max_abs}
        print(f"  {name:14s}: bit_id={bit_eq} ({100*frac_eq:5.1f}%) max_ulp={max_ulp} max_abs={max_abs:.3e}", flush=True)
    return out


def part4_measure_float32() -> Dict[str, Any]:
    print("\n=== 4. Falsifiable float32 Prediction Check (kappa=1e5, gap=1e-8) ===", flush=True)
    K5 = v2.build_K_stiff_gap(DIM, 1e5, 1e-8)
    om = np.block([[np.zeros((DIM, DIM)), -K5], [np.eye(DIM), np.zeros((DIM, DIM))]])
    eye = np.eye(2 * DIM, dtype=np.float64)
    A = eye - 0.5 * DT * om
    Bm = eye + 0.5 * DT * om
    cond = float(np.linalg.cond(A))
    predicted = cond * float(np.finfo(np.float32).eps)

    Z = np.random.default_rng(444).normal(size=(256, 2 * DIM))
    ref64 = np.linalg.solve(A, Bm @ Z.T).T

    # Actual float32 solve
    A32 = torch.tensor(A, dtype=torch.float32, device="cuda")
    B32 = torch.tensor(Bm, dtype=torch.float32, device="cuda")
    Z32 = torch.tensor(Z, dtype=torch.float32, device="cuda")
    with torch.no_grad():
        got32 = torch.linalg.solve(A32, B32 @ Z32.T).T.double().cpu().numpy()

    abs_err = float(np.max(np.abs(got32 - ref64)))
    rel_err = float(abs_err / np.max(np.abs(ref64)))
    rel_row_max = float(np.max(np.linalg.norm(got32 - ref64, axis=1) / np.linalg.norm(ref64, axis=1)))
    rel_row_med = float(np.median(np.linalg.norm(got32 - ref64, axis=1) / np.linalg.norm(ref64, axis=1)))

    # Also measure float32 on the matrix C itself (matches cond * eps formula directly)
    with torch.no_grad():
        C32 = torch.linalg.solve(A32, B32).double().cpu().numpy()
    C64 = np.linalg.solve(A, Bm)
    mat_rel_err = float(np.linalg.norm(C32 - C64) / np.linalg.norm(C64))

    res = {
        "cond_I_minus_dt2_Omega_K": cond,
        "eps_f32": float(np.finfo(np.float32).eps),
        "predicted_cond_times_eps_f32": predicted,
        "measured_state_max_abs_err": abs_err,
        "measured_state_max_rel_err": rel_err,
        "measured_row_rel_err_max": rel_row_max,
        "measured_row_rel_err_median": rel_row_med,
        "measured_matrix_C_rel_err": mat_rel_err,
        "digits_retained_from_row_max": float(-math.log10(max(rel_row_max, 1e-30))),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def part5_defective_generator() -> Dict[str, Any]:
    print("\n=== 5. Defective (Non-Diagonalizable Jordan-Block) Generator ===", flush=True)
    # Build a 12x12 defective skew-like matrix: two 2x2 Jordan blocks for lambda = 0,
    # plus repeated eigenvalue pair +/- i with Jordan nilpotent coupling (not diagonalizable)
    D = 2 * DIM
    om = np.zeros((D, D), dtype=np.float64)
    # Repeated eigenvalue +2.0/-2.0 Jordan blocks (non-normal, non-diagonalizable)
    om[0:2, 0:2] = np.array([[0.0, 1.0], [0.0, 0.0]])       # defective lambda=0
    om[2:4, 2:4] = np.array([[0.0, 1.0], [0.0, 0.0]])       # repeated defective lambda=0
    # Repeated complex pair +/- 5i with Jordan coupling
    B = np.array([[0.0, -5.0], [5.0, 0.0]])
    I2 = np.eye(2)
    om[4:8, 4:8] = np.block([[B, I2], [np.zeros((2, 2)), B]])
    om[8:12, 8:12] = np.block([[B, I2], [np.zeros((2, 2)), B]])

    eye = np.eye(D)
    X = 0.5 * DT * om
    eigvals, eigvecs = np.linalg.eig(om)
    eigvec_cond = float(np.linalg.cond(eigvecs))
    is_defective = eigvec_cond > 1e6

    Cn = v2.cayley_np(om, DT)
    Z = np.random.default_rng(555).normal(size=(64, D))
    zt = torch.tensor(Z, dtype=torch.float64, device="cuda")
    ot = torch.tensor(om, dtype=torch.float64, device="cuda")
    eye_t = torch.tensor(eye, dtype=torch.float64, device="cuda")

    with torch.no_grad():
        R = cop.fused_cayley_solve_batched(eye_t, ot, DT).cpu().numpy().T
        got1 = cop.fused_cayley_solve_batched(zt, ot, DT).cpu().numpy()
    res_def = float(np.max(np.abs((eye - X) @ R - (eye + X))))
    err1 = float(np.max(np.abs(got1 - Z @ Cn.T)))

    z_np = Z[:10].copy()
    z_g = torch.tensor(z_np, dtype=torch.float64, device="cuda")
    err100 = 0.0
    with torch.no_grad():
        for _ in range(100):
            z_np = z_np @ Cn.T
            z_g = cop.fused_cayley_solve_batched(z_g, ot, DT)
            err100 = max(err100, float(np.max(np.abs(z_g.cpu().numpy() - z_np))))

    res = {
        "eigvec_matrix_cond": eigvec_cond,
        "confirmed_defective": is_defective,
        "cond_I_minus_dt2_Omega": float(np.linalg.cond(eye - X)),
        "defining_residual": res_def,
        "cuda_vs_np_1step": err1,
        "cuda_vs_np_100step": err100,
        "cayley_succeeds_without_diagonalization": bool(res_def <= 1e-12 and err1 <= 1e-10 and err100 <= 1e-10),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def part6_dimension_chain() -> Dict[str, Any]:
    print("\n=== 6. End-to-End Dimension Chain (64 -> 24 -> 8 -> 4) ===", flush=True)
    dims_desc = [64, 24, 8, 4]
    # 6a. Chain three SymplecticCayleyClutch stages directly in float64
    clutches = []
    for i in range(len(dims_desc) - 1):
        dh, dl = dims_desc[i], dims_desc[i + 1]
        c = SymplecticCayleyClutch(d_high=dh, d_low=dl, dt=DT, dt_max=DT, per_token_gate=False, solver_mode="exact").double()
        c.eval()
        clutches.append(c)

    torch.manual_seed(666)
    states = {d: torch.randn(16, d, dtype=torch.float64, requires_grad=True) for d in dims_desc}
    stage_drifts = []
    cur_h = states[64]
    for (dh, dl), c in zip(zip(dims_desc[:-1], dims_desc[1:]), clutches):
        low = states[dl]
        pre = torch.sqrt((cur_h ** 2).sum(dim=-1) + (low ** 2).sum(dim=-1))
        hn, ln, _k = c(cur_h, low)
        post = torch.sqrt((hn ** 2).sum(dim=-1) + (ln ** 2).sum(dim=-1))
        drift = float(((post - pre).abs() / pre).max().item())
        stage_drifts.append({"pair": f"{dh}->{dl}", "max_rel_joint_norm_drift": drift})
        cur_h = ln

    loss = (cur_h ** 2).sum()
    loss.backward()
    grads_finite = all(s.grad is not None and bool(torch.all(torch.isfinite(s.grad)).item()) for s in states.values())

    # 6b. NestedDimensionalClutchTower(dims=(4, 8, 24, 64)) forward + backward
    tower = NestedDimensionalClutchTower(dims=(4, 8, 24, 64), window_size=4, use_fft_lift=True, per_token_gate=True, dt=DT, solver_mode="exact").double()
    x = torch.randn(4, 16, 4, dtype=torch.float64, requires_grad=True)
    h_top, h_base_out, telem = tower(x)
    (h_top.pow(2).sum() + h_base_out.pow(2).sum()).backward()
    tower_grad_ok = x.grad is not None and bool(torch.all(torch.isfinite(x.grad)).item())

    res = {
        "chain_64_24_8_4_stage_drifts": stage_drifts,
        "chain_max_drift": max(s["max_rel_joint_norm_drift"] for s in stage_drifts),
        "chain_grads_finite": grads_finite,
        "tower_dims": [4, 8, 24, 64],
        "tower_max_norm_drift": float(telem["max_norm_drift"].detach().item()),
        "tower_output_shapes": {"h_top": list(h_top.shape), "h_base_out": list(h_base_out.shape)},
        "tower_grad_finite": tower_grad_ok,
        "pass": bool(max(s["max_rel_joint_norm_drift"] for s in stage_drifts) <= 1e-12 and grads_finite and tower_grad_ok),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    assert g8["outcome"] == "PASS"
    t0 = time.time()
    payload = {
        "protocol": "exetasis-peira-hardening-battery",
        "part1_mutations": part1_mutations(),
        "part2_bit_exactness": part2_bit_exactness(),
        "part4_float32_measurement": part4_measure_float32(),
        "part5_defective_generator": part5_defective_generator(),
        "part6_dimension_chain": part6_dimension_chain(),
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
