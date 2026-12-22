#!/usr/bin/env python3
"""
generator_probe.py — Stage 2 arbitrary-generator probe for Exetasis-Peira.

Accepts any square generator matrix Omega (real or complex), computes its
exact mathematical invariants automatically (reusing schema v1 from
build_invariant_ledger.py), evaluates preconditions without assuming them,
runs defining/symmetry/structure/CUDA-parity/control gates, and emits
schema-v1 invariant-keyed ledger rows.

Handles generator classes the original v3 builders could not construct:
  - indefinite Hamiltonian (mixed hyperbolic + elliptic spectrum)
  - defective / non-diagonalizable Jordan blocks
  - complex-spectrum / complex-valued generators
  - general non-skew (dissipative / asymmetric) generators
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from build_invariant_ledger import (
    KEY_TUPLE_FIELDS,
    SCHEMA_FIELDS,
    compute_invariant_key_sha256,
)

try:
    import torch
    from clutch import cuda_cayley_solve_d as _cuda_mod
    _CUDA_AVAILABLE = (_cuda_mod.SOLVE_BATCHED_PATH == "cuda") and torch.cuda.is_available()
except Exception:  # noqa: BLE001
    torch = None
    _cuda_mod = None
    _CUDA_AVAILABLE = False


def _fmt(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.6e}"


def cayley_exact(omega: np.ndarray, dt: float) -> np.ndarray:
    """Exact Cayley map C = (I - dt/2*Omega)^-1 (I + dt/2*Omega) in float64/complex128."""
    dtype = np.complex128 if np.iscomplexobj(omega) else np.float64
    om = np.asarray(omega, dtype=dtype)
    D = om.shape[0]
    eye = np.eye(D, dtype=dtype)
    A = eye - 0.5 * dt * om
    B = eye + 0.5 * dt * om
    return np.linalg.solve(A, B)


def _symplectic_form(D: int, dtype) -> Optional[np.ndarray]:
    if D % 2 != 0:
        return None
    n = D // 2
    Z = np.zeros((n, n), dtype=dtype)
    I = np.eye(n, dtype=dtype)
    return np.block([[Z, -I], [I, Z]])


def analyze_generator(omega: np.ndarray, dt: float) -> Dict[str, Any]:
    """Compute invariants and classify an arbitrary square generator."""
    is_complex = bool(np.iscomplexobj(omega))
    dtype = np.complex128 if is_complex else np.float64
    om = np.asarray(omega, dtype=dtype)
    if om.ndim != 2 or om.shape[0] != om.shape[1] or om.shape[0] < 1:
        raise ValueError(f"Generator must be non-empty square 2D array, got shape {om.shape}")
    D = int(om.shape[0])
    eye = np.eye(D, dtype=dtype)
    lhs = eye - 0.5 * dt * om

    cond_omega = float(np.linalg.cond(om))
    cond_lhs = float(np.linalg.cond(lhs))
    eigvals_om, eigvecs_om = np.linalg.eig(om)
    cond_eigvecs = float(np.linalg.cond(eigvecs_om))
    is_defective = bool(cond_eigvecs > 1e6 or not math.isfinite(cond_eigvecs))

    # Symmetry classification
    skew_err = float(np.linalg.norm(om + om.T, ord="fro"))
    skew_herm_err = float(np.linalg.norm(om + om.conj().T, ord="fro"))
    J = _symplectic_form(D, dtype)
    ham_err = float(np.linalg.norm((J @ om) - (J @ om).T, ord="fro")) if J is not None else float("inf")
    # Indefinite check for Hamiltonian block [[0, -K], [I, 0]]
    is_hamiltonian = (J is not None) and (ham_err < 1e-10 * max(1.0, float(np.linalg.norm(om, ord="fro"))))
    is_skew = skew_err < 1e-10 * max(1.0, float(np.linalg.norm(om, ord="fro")))
    is_skew_herm = skew_herm_err < 1e-10 * max(1.0, float(np.linalg.norm(om, ord="fro")))

    if is_defective:
        sym_class = "defective_jordan"
    elif is_complex:
        sym_class = "complex_skew_hermitian" if is_skew_herm else "complex_general"
    elif is_skew and is_hamiltonian:
        sym_class = "skew_symplectic"
    elif is_skew:
        sym_class = "skew_non_hamiltonian"
    elif is_hamiltonian:
        # Check if any real eigenvalue -> indefinite Hamiltonian
        if float(np.max(np.abs(np.real(eigvals_om)))) > 1e-8:
            sym_class = "indefinite_hamiltonian"
        else:
            sym_class = "hamiltonian_non_normal"
    else:
        sym_class = "general_non_skew"

    # Spectrum classification
    max_real = float(np.max(np.abs(np.real(eigvals_om))))
    max_imag = float(np.max(np.abs(np.imag(eigvals_om))))
    if is_defective:
        spec_class = "repeated_defective"
    elif is_complex:
        spec_class = "complex_general"
    elif max_real < 1e-10 and max_imag > 0:
        spec_class = "pure_imaginary"
    elif max_real > 0 and max_imag > 0:
        spec_class = "mixed_real_imag"
    else:
        spec_class = "real_general"

    # Cayley map properties
    C = cayley_exact(om, dt)
    C_inv_dt = cayley_exact(om, -dt)
    eig_C = np.linalg.eigvals(C)
    min_dist_m1 = float(np.min(np.abs(eig_C + 1.0)))

    reversibility_err = float(np.max(np.abs(C_inv_dt @ C - eye)))
    is_palindromic = bool(reversibility_err <= 1e-12)
    def_res = float(np.max(np.abs(lhs @ C - (eye + 0.5 * dt * om))))
    orth_err = float(np.max(np.abs(C.conj().T @ C - eye)))
    symp_err = float(np.max(np.abs(C.T @ J @ C - J))) if J is not None else None

    return {
        "dim": D,
        "is_complex": is_complex,
        "symmetry_class": sym_class,
        "spectrum_class": spec_class,
        "is_skew": is_skew,
        "is_skew_hermitian": is_skew_herm,
        "is_hamiltonian": is_hamiltonian,
        "is_defective": is_defective,
        "cond_omega": cond_omega,
        "cond_lhs": cond_lhs,
        "cond_eigvecs": cond_eigvecs,
        "min_dist_to_minus_one": min_dist_m1,
        "reversibility_err": reversibility_err,
        "is_palindromic": is_palindromic,
        "cayley_defining_residual": def_res,
        "orthogonality_err": orth_err,
        "symplectic_err": symp_err,
        "spectral_radius_C": float(np.max(np.abs(eig_C))),
    }


def probe_generator(
    omega: np.ndarray,
    dt: float = 0.01,
    generator_id: str = "custom",
    steps_N: int = 100,
    seed: int = 0,
    use_cuda: bool = True,
    cond_warn_threshold: float = 1e12,
) -> Dict[str, Any]:
    """Run the standard gate battery on an arbitrary generator matrix."""
    inv = analyze_generator(omega, dt)
    D = inv["dim"]
    is_complex = inv["is_complex"]
    op_norm_half = 0.5 * abs(dt) * float(np.linalg.norm(np.asarray(omega), ord=2))
    eps = np.finfo(np.float64).eps
    # Scale defining-equation budget by ||dt*Omega/2|| (lhs @ C - rhs grows with operand norm)
    def_budget = max(1e-12, 100.0 * inv["cond_lhs"] * eps * max(1.0, op_norm_half))
    struct_budget = max(1e-12, 100.0 * inv["cond_lhs"] * eps)

    # Gates
    gates: Dict[str, Dict[str, Any]] = {
        "G_def": {
            "outcome": "PASS" if inv["cayley_defining_residual"] <= def_budget else "FAIL",
            "metric": "cayley_defining_residual",
            "value": inv["cayley_defining_residual"],
            "threshold": def_budget,
        },
        "G_sym": {
            "outcome": "PASS" if inv["is_palindromic"] else "FAIL",
            "metric": "reversibility_err",
            "value": inv["reversibility_err"],
            "threshold": 1e-12,
        },
        "G_orth": {
            "outcome": (
                ("PASS" if inv["orthogonality_err"] <= struct_budget else "FAIL")
                if (inv["is_skew"] or inv["is_skew_hermitian"])
                else "NOT_APPLICABLE"
            ),
            "metric": "orthogonality_err",
            "value": inv["orthogonality_err"],
            "threshold": struct_budget if (inv["is_skew"] or inv["is_skew_hermitian"]) else None,
        },
        "G_symp": {
            "outcome": (
                ("PASS" if (inv["symplectic_err"] is not None and inv["symplectic_err"] <= struct_budget) else "FAIL")
                if inv["is_hamiltonian"]
                else "NOT_APPLICABLE"
            ),
            "metric": "symplectic_err",
            "value": inv["symplectic_err"],
            "threshold": struct_budget if inv["is_hamiltonian"] else None,
        },
        "G_pole_guard": {
            "outcome": "PASS" if inv["min_dist_to_minus_one"] >= 1e-3 else "WARN",
            "metric": "min_dist_to_minus_one",
            "value": inv["min_dist_to_minus_one"],
            "threshold": 1e-3,
        },
        "G_cond_guard": {
            "outcome": "PASS" if inv["cond_lhs"] < cond_warn_threshold else "WARN",
            "metric": "cond_lhs",
            "value": inv["cond_lhs"],
            "threshold": cond_warn_threshold,
        },
    }

    # Negative control: flipped -dt
    C_pos = cayley_exact(omega, dt)
    C_neg = cayley_exact(omega, -dt)
    neg_diff = float(np.max(np.abs(C_pos - C_neg)))
    gates["G_neg_flipped_dt"] = {
        "outcome": "PASS" if neg_diff > 1e-10 else "FAIL",
        "metric": "neg_flipped_dt_max_abs_diff",
        "value": neg_diff,
        "threshold": 1e-10,
    }

    # Optional CUDA sm_120 float64 parity check (real generators with D <= 32)
    if use_cuda and _CUDA_AVAILABLE and (not is_complex) and D <= 32:
        rng = np.random.default_rng(seed)
        Z = rng.normal(size=(32, D)).astype(np.float64)
        zt = torch.tensor(Z, dtype=torch.float64, device="cuda")
        ot = torch.tensor(np.asarray(omega, dtype=np.float64), dtype=torch.float64, device="cuda")
        with torch.no_grad():
            got = _cuda_mod.fused_cayley_solve_batched(zt, ot, float(dt)).cpu().numpy()
        ref = Z @ C_pos.T
        parity = float(np.max(np.abs(got - ref)))
        parity_budget = max(1e-10, 100.0 * inv["cond_lhs"] * eps * max(1.0, float(np.max(np.abs(ref)))))
        gates["G_cuda_parity"] = {
            "outcome": "PASS" if parity <= parity_budget else "FAIL",
            "metric": "cuda_vs_cpu_1step_max_abs_diff",
            "value": parity,
            "threshold": parity_budget,
        }
    else:
        reason = "complex_generator" if is_complex else ("dim_gt_32" if D > 32 else "cuda_disabled_or_unavailable")
        gates["G_cuda_parity"] = {
            "outcome": "SKIPPED",
            "metric": "cuda_vs_cpu_1step_max_abs_diff",
            "value": None,
            "reason": reason,
        }

    # Build schema-v1 invariant-keyed ledger rows
    ledger_rows: List[Dict[str, str]] = []
    for gname, ginfo in gates.items():
        row = {k: "" for k in SCHEMA_FIELDS}
        row.update({
            "generator_id": generator_id,
            "dim": str(inv["dim"]),
            "symmetry_class": inv["symmetry_class"],
            "spectrum_class": inv["spectrum_class"],
            "kappa": "",
            "gap": "",
            "lam_quartic": "0.000000e+00",
            "cond_omega": _fmt(inv["cond_omega"]),
            "cond_lhs": _fmt(inv["cond_lhs"]),
            "cond_eigvecs": _fmt(inv["cond_eigvecs"]),
            "is_defective": str(inv["is_defective"]).lower(),
            "min_dist_to_minus_one": _fmt(inv["min_dist_to_minus_one"]),
            "dt": _fmt(dt),
            "steps_N": str(steps_N),
            "dt_sqrt_kappa": "",
            "physical_T": _fmt(dt * steps_N),
            "sweep_spec": "",
            "gate": gname,
            "control": "negative" if gname == "G_neg_flipped_dt" else "main",
            "outcome": ginfo["outcome"],
            "metric": ginfo["metric"],
            "value": "" if ginfo["value"] is None else f"{ginfo['value']:.6e}",
            "threshold": "" if ginfo.get("threshold") is None else f"{ginfo['threshold']:.6e}",
            "arm": "instrument_probe",
            "seed_set": f"{seed}-{seed}",
            "invariants_source": "recomputed_from_generator",
            "is_current": "true",
            "supersedes_artifact_sha256": "",
        })
        row["invariant_key_sha256"] = compute_invariant_key_sha256(row)
        ledger_rows.append(row)

    return {
        "generator_id": generator_id,
        "dt": float(dt),
        "steps_N": int(steps_N),
        "invariants": inv,
        "invariant_key_sha256": ledger_rows[0]["invariant_key_sha256"],
        "gates": gates,
        "ledger_rows": ledger_rows,
    }


# ---------------------------------------------------------------------------
# Built-in generator library covering all 4 new classes + reference J
# ---------------------------------------------------------------------------

def make_reference_J(D: int = 12) -> np.ndarray:
    assert D % 2 == 0
    return _symplectic_form(D, np.float64)


def make_indefinite_hamiltonian(D: int = 12) -> np.ndarray:
    """Block [[0, -K], [I, 0]] with indefinite K (mixed hyperbolic + elliptic modes)."""
    assert D % 2 == 0
    n = D // 2
    eigs = np.array([-10.0, -1.0, 1.0, 5.0, 20.0, 100.0][:n], dtype=np.float64)
    if eigs.size < n:
        eigs = np.linspace(-10.0, 10.0, n)
    K = np.diag(eigs)
    Z = np.zeros((n, n), dtype=np.float64)
    I = np.eye(n, dtype=np.float64)
    return np.block([[Z, -K], [I, Z]])


def make_defective_jordan(D: int = 12) -> np.ndarray:
    """Repeated Jordan-block generator (non-diagonalizable)."""
    om = np.zeros((D, D), dtype=np.float64)
    if D >= 4:
        om[0:2, 0:2] = np.array([[0.0, 1.0], [0.0, 0.0]])
        om[2:4, 2:4] = np.array([[0.0, 1.0], [0.0, 0.0]])
    if D >= 12:
        B = np.array([[0.0, -5.0], [5.0, 0.0]])
        I2 = np.eye(2)
        om[4:8, 4:8] = np.block([[B, I2], [np.zeros((2, 2)), B]])
        om[8:12, 8:12] = np.block([[B, I2], [np.zeros((2, 2)), B]])
    return om


def make_complex_spectrum(D: int = 12, seed: int = 7) -> np.ndarray:
    """Complex-valued skew-Hermitian generator (non-real entries, imaginary spectrum)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D, D)) + 1j * rng.standard_normal((D, D))
    return 0.5 * (A - A.conj().T)


def make_non_skew(D: int = 12, seed: int = 11) -> np.ndarray:
    """General asymmetric non-skew real generator (damping + oscillation)."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((D, D))
    return A - 0.5 * np.eye(D)


BUILTIN_GENERATORS = {
    "J_so12": make_reference_J,
    "indefinite_hamiltonian_d12": make_indefinite_hamiltonian,
    "defective_jordan_d12": make_defective_jordan,
    "complex_skew_hermitian_d12": make_complex_spectrum,
    "non_skew_d12": make_non_skew,
}
