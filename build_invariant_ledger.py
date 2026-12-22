#!/usr/bin/env python3
"""
build_invariant_ledger.py — Stage 1 invariant-keyed ledger adapter & backfill.

Reads runs_v3/ledger.csv READ-ONLY, reconstructs the exact generator matrix
for each historical row, recomputes mathematical invariants directly from the
generator (cond_omega, cond_lhs, cond_eigvecs, is_defective,
min_dist_to_minus_one), and writes the keyed sidecar:
    runs_v3/ledger_invariants.csv
    runs_v3/ledger_invariants.MANIFEST.sha256

Never modifies runs_v3/ledger.csv.
"""
from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

import harness as v2

REPO_ROOT = v2.REPO_ROOT
SRC_LEDGER = REPO_ROOT / "runs_v3" / "ledger.csv"
OUT_LEDGER = REPO_ROOT / "runs_v3" / "ledger_invariants.csv"
OUT_MANIFEST = REPO_ROOT / "runs_v3" / "ledger_invariants.MANIFEST.sha256"

SCHEMA_FIELDS = [
    # 1. Mathematical invariant key
    "generator_id",
    "dim",
    "symmetry_class",
    "spectrum_class",
    "kappa",
    "gap",
    "lam_quartic",
    "cond_omega",
    "cond_lhs",
    "cond_eigvecs",
    "is_defective",
    "min_dist_to_minus_one",
    "dt",
    "steps_N",
    "dt_sqrt_kappa",
    "physical_T",
    # 2. Gate & measurement
    "gate",
    "control",
    "outcome",
    "metric",
    "value",
    # 3. Provenance (secondary)
    "arm",
    "seed_set",
    "artifact",
    "artifact_sha256",
    "script_sha256",
    "provenance_sha256",
    "source_commit",
    "commit",
    "command",
    "settings_sha256",
    "invariants_source",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(val: float) -> str:
    if not math.isfinite(val):
        return "inf"
    return f"{val:.6e}"


def compute_generator_invariants(omega: np.ndarray, dt: float) -> Dict[str, Any]:
    """Compute exact mathematical invariants for any square real/complex generator."""
    omega = np.asarray(omega, dtype=np.float64)
    D = omega.shape[0]
    eye = np.eye(D, dtype=np.float64)
    lhs = eye - 0.5 * dt * omega

    cond_omega = float(np.linalg.cond(omega))
    cond_lhs = float(np.linalg.cond(lhs))
    eigvals_om, eigvecs_om = np.linalg.eig(omega)
    cond_eigvecs = float(np.linalg.cond(eigvecs_om))
    is_defective = bool(cond_eigvecs > 1e6 or not math.isfinite(cond_eigvecs))

    C = v2.cayley_np(omega, dt)
    eig_C = np.linalg.eigvals(C)
    min_dist_m1 = float(np.min(np.abs(eig_C + 1.0)))

    # Classify symmetry & spectrum
    skew_err = float(np.linalg.norm(omega + omega.T, ord="fro"))
    sym_class = "skew_symplectic" if skew_err < 1e-10 else "general_non_skew"

    max_real = float(np.max(np.abs(np.real(eigvals_om))))
    max_imag = float(np.max(np.abs(np.imag(eigvals_om))))
    if is_defective:
        spec_class = "repeated_defective"
    elif max_real < 1e-10 and max_imag > 0:
        spec_class = "pure_imaginary"
    elif max_real > 0 and max_imag > 0:
        spec_class = "mixed_real_imag"
    else:
        spec_class = "real_general"

    return {
        "dim": D,
        "symmetry_class": sym_class,
        "spectrum_class": spec_class,
        "cond_omega": _fmt(cond_omega),
        "cond_lhs": _fmt(cond_lhs),
        "cond_eigvecs": _fmt(cond_eigvecs),
        "is_defective": str(is_defective).lower(),
        "min_dist_to_minus_one": _fmt(min_dist_m1),
    }


def _build_omega_K(n: int, kappa: float, gap: float) -> np.ndarray:
    K = v2.build_K_stiff_gap(n, kappa=kappa, gap=gap)
    Z = np.zeros((n, n), dtype=np.float64)
    I = np.eye(n, dtype=np.float64)
    return np.block([[Z, -K], [I, Z]])


def _build_J(n: int) -> np.ndarray:
    Z = np.zeros((n, n), dtype=np.float64)
    I = np.eye(n, dtype=np.float64)
    return np.block([[Z, -I], [I, Z]])


def _build_defective_jordan_12() -> np.ndarray:
    om = np.zeros((12, 12), dtype=np.float64)
    om[0:2, 0:2] = np.array([[0.0, 1.0], [0.0, 0.0]])
    om[2:4, 2:4] = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0, -5.0], [5.0, 0.0]])
    I2 = np.eye(2)
    om[4:8, 4:8] = np.block([[B, I2], [np.zeros((2, 2)), B]])
    om[8:12, 8:12] = np.block([[B, I2], [np.zeros((2, 2)), B]])
    return om


def _backfill_row(row: Dict[str, str]) -> Dict[str, str]:
    arm = row["arm"]
    gate = row["gate"]
    out: Dict[str, str] = {k: "" for k in SCHEMA_FIELDS}
    # Copy gate + provenance fields verbatim
    for k in (
        "gate", "control", "outcome", "metric", "value",
        "arm", "seed_set", "artifact", "artifact_sha256",
        "script_sha256", "provenance_sha256", "source_commit",
        "commit", "command", "settings_sha256",
    ):
        out[k] = row.get(k, "")

    def _fill_from_matrix(
        gen_id: str, omega: np.ndarray, dt: float, steps_N: Any,
        kappa: str, gap: str, lam: str, sym_override: str | None = None,
    ) -> None:
        inv = compute_generator_invariants(omega, dt)
        out["generator_id"] = gen_id
        out["dim"] = str(inv["dim"])
        out["symmetry_class"] = sym_override or inv["symmetry_class"]
        out["spectrum_class"] = inv["spectrum_class"]
        out["kappa"] = kappa
        out["gap"] = gap
        out["lam_quartic"] = lam
        out["cond_omega"] = inv["cond_omega"]
        out["cond_lhs"] = inv["cond_lhs"]
        out["cond_eigvecs"] = inv["cond_eigvecs"]
        out["is_defective"] = inv["is_defective"]
        out["min_dist_to_minus_one"] = inv["min_dist_to_minus_one"]
        out["dt"] = f"{dt:g}"
        out["steps_N"] = str(steps_N)
        out["dt_sqrt_kappa"] = f"{dt * math.sqrt(float(kappa)):.6g}" if kappa not in ("", "n/a") else "n/a"
        out["physical_T"] = f"{dt * float(steps_N):.6g}" if str(steps_N).isdigit() else "n/a"
        out["invariants_source"] = "recomputed_from_generator"

    def _fill_meta(gen_id: str, dim: str = "n/a", sym: str = "meta_integrity", src: str = "not_applicable_meta") -> None:
        out["generator_id"] = gen_id
        out["dim"] = dim
        out["symmetry_class"] = sym
        out["spectrum_class"] = "n/a"
        for k in ("kappa", "gap", "lam_quartic", "cond_omega", "cond_lhs", "cond_eigvecs",
                  "is_defective", "min_dist_to_minus_one", "dt", "steps_N", "dt_sqrt_kappa", "physical_T"):
            out[k] = "n/a"
        out["invariants_source"] = src

    # Integrity / provenance gate rows
    if gate == "G8":
        _fill_meta(f"provenance_{arm}", dim="n/a", sym="meta_integrity", src="not_applicable_meta")
        return out

    # A1 / A1_fresh: unit J on R^12, dt=0.01, N=100000
    if arm in ("A1", "A1_fresh"):
        _fill_from_matrix("J_so12", _build_J(6), 0.01, 100000, "1.0", "n/a", "0.0", sym_override="skew_symplectic")
        return out

    # A2 / A2_fresh: unit J + quartic lambda=1.0, dt in {0.01, 0.005, 0.0025}, N=10000
    if arm in ("A2", "A2_fresh"):
        dt_rep = 0.01
        inv = compute_generator_invariants(_build_J(6), dt_rep)
        sym = "skew_non_hamiltonian" if gate == "G7_skew_ctrl" else "hamiltonian_non_normal"
        out.update({
            "generator_id": "OmegaK_d12_k1_lam1" if gate != "G7_skew_ctrl" else "skew_ctrl_d12",
            "dim": "12",
            "symmetry_class": sym,
            "spectrum_class": inv["spectrum_class"],
            "kappa": "1.0",
            "gap": "n/a",
            "lam_quartic": "1.0",
            "cond_omega": inv["cond_omega"],
            "cond_lhs": inv["cond_lhs"],
            "cond_eigvecs": inv["cond_eigvecs"],
            "is_defective": inv["is_defective"],
            "min_dist_to_minus_one": inv["min_dist_to_minus_one"],
            "dt": "0.01,0.005,0.0025",
            "steps_N": "10000",
            "dt_sqrt_kappa": "0.01,0.005,0.0025",
            "physical_T": "100,50,25",
            "invariants_source": "recomputed_from_generator",
        })
        return out

    # A3 / A3_fresh: stiff Omega_K kappa=1e5, gap=1e-6, dt=0.01, N=10000
    if arm in ("A3", "A3_fresh"):
        dt_a3 = 0.1 if gate == "G7_neg" else 0.01
        _fill_from_matrix(
            "OmegaK_d12_k1e5_g1e6", _build_omega_K(6, 1e5, 1e-6), dt_a3, 10000,
            "1e5", "1e-6", "1.0", sym_override="hamiltonian_non_normal",
        )
        return out

    # A4 / A4_fresh: unit J parity check, dt=0.01, N=1
    if arm in ("A4", "A4_fresh"):
        dt_a4 = -0.01 if gate == "G7_neg" else 0.01
        _fill_from_matrix("J_so12", _build_J(6), dt_a4, 1, "1.0", "n/a", "0.0", sym_override="skew_symplectic")
        return out

    # A4_cuda_d: stiff_1e5_g1e8, dt=0.01, N=1000
    if arm == "A4_cuda_d":
        _fill_from_matrix(
            "OmegaK_d12_k1e5_g1e8", _build_omega_K(6, 1e5, 1e-8), 0.01, 1000,
            "1e5", "1e-8", "0.0", sym_override="hamiltonian_non_normal",
        )
        return out

    # A5 coarse sweep
    if arm == "A5":
        _fill_meta("OmegaK_d12_sweep_k1e-3_1e5", dim="12", sym="hamiltonian_non_normal", src="sweep_range")
        out.update({"spectrum_class": "pure_imaginary", "kappa": "[1e-3, 1e5]", "gap": "[1e-8, 1e-1]",
                    "lam_quartic": "1.0", "dt": "0.01", "steps_N": "10000", "physical_T": "100"})
        return out

    # A2_long_horizon: dt=0.05, lam=1.0, T=1000/5000
    if arm == "A2_long_horizon":
        _fill_from_matrix("J_so12_lam1_long", _build_J(6), 0.05, 20000, "1.0", "n/a", "1.0", sym_override="hamiltonian_non_normal")
        out["physical_T"] = "1000,5000"
        out["steps_N"] = "20000,100000"
        return out

    # A5_deconfound
    if arm == "A5_deconfound":
        _fill_meta("OmegaK_d12_deconfound_k1e3_1e4", dim="12", sym="hamiltonian_non_normal", src="sweep_range")
        out.update({"spectrum_class": "pure_imaginary", "kappa": "1e3,1e4", "gap": "1e-6",
                    "lam_quartic": "1.0", "dt_sqrt_kappa": "[0.1, 10.0]", "physical_T": "10.0"})
        return out

    # A5_bisect_df
    if arm == "A5_bisect_df":
        _fill_meta("OmegaK_d12_bisect_df_k1e3_1e4", dim="12", sym="hamiltonian_non_normal", src="sweep_range")
        out.update({"spectrum_class": "pure_imaginary", "kappa": "1e3,1e4", "gap": "1e-6",
                    "lam_quartic": "1.0", "dt_sqrt_kappa": "[1.90, 2.10]", "physical_T": "10.0"})
        return out

    # A5_t_exponent: kappa=1e3, gap=1e-6, dt*sqrt(k)=0.52, T in [1, 100]
    if arm == "A5_t_exponent":
        dt_te = 0.52 / math.sqrt(1e3)
        _fill_from_matrix(
            "OmegaK_d12_k1e3_g1e6", _build_omega_K(6, 1e3, 1e-6), dt_te, "61..6081",
            "1e3", "1e-6", "1.0", sym_override="hamiltonian_non_normal",
        )
        out["physical_T"] = "[1.0, 100.0]"
        return out

    # A5_c_generalize
    if arm == "A5_c_generalize":
        _fill_meta("OmegaK_c_generalize_k1e3", dim="4,6,8,12", sym="hamiltonian_non_normal", src="sweep_range")
        out.update({"spectrum_class": "pure_imaginary", "kappa": "1e3", "gap": "1e-6",
                    "lam_quartic": "[0.0, 10.0]", "dt_sqrt_kappa": "0.25", "physical_T": "10.0"})
        return out

    # A5_pole_sweep: extreme corner kappa=1e5, gap=1e-8, dt*sqrt(k)=200
    if arm == "A5_pole_sweep":
        dt_ps = 200.0 / math.sqrt(1e5)
        _fill_from_matrix(
            "OmegaK_d12_k1e5_g1e8", _build_omega_K(6, 1e5, 1e-8), dt_ps, 1,
            "1e5", "1e-8", "0.0", sym_override="hamiltonian_non_normal",
        )
        return out

    # A6_nbody
    if arm == "A6_nbody":
        _fill_meta("nbody_sweep_n2_4_8_16", dim="4,8,16,32", sym="hamiltonian_non_normal", src="sweep_range")
        out.update({"spectrum_class": "pure_imaginary", "lam_quartic": "0.01,0.1,1.0,10.0",
                    "dt": "0.01", "physical_T": "10.0"})
        return out

    # Hardening battery rows
    if arm == "hardening":
        if gate == "defective_generator":
            _fill_from_matrix(
                "defective_jordan_d12", _build_defective_jordan_12(), 0.01, 100,
                "n/a", "0.0", "0.0", sym_override="defective_jordan",
            )
            return out
        if gate == "float32_empirical":
            _fill_from_matrix(
                "OmegaK_d12_k1e5_g1e8", _build_omega_K(6, 1e5, 1e-8), 0.01, 1,
                "1e5", "1e-8", "0.0", sym_override="hamiltonian_non_normal",
            )
            return out
        if gate == "dimension_tower_64_to_4":
            _fill_meta("tower_64_24_8_4", dim="64,24,8,4", sym="tower_composition", src="not_applicable_meta")
            return out
        if gate in ("mutation_battery", "bit_exactness_ulp"):
            _fill_meta(f"hardening_{gate}", dim="12", sym="meta_integrity", src="not_applicable_meta")
            return out

    # Throughput benchmark
    if arm == "bench_throughput":
        _fill_meta("bench_cuda_f64_multi_D_B", dim="8,12,24", sym="skew_symplectic", src="sweep_range")
        out["dt"] = "0.01"
        return out

    _fill_meta(f"unclassified_{arm}", dim="n/a", sym="meta_integrity", src="not_applicable_meta")
    return out


def main() -> int:
    src_sha_before = _sha256(SRC_LEDGER)
    with open(SRC_LEDGER, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    out_rows = [_backfill_row(r) for r in rows]
    with open(OUT_LEDGER, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA_FIELDS)
        w.writeheader()
        w.writerows(out_rows)

    src_sha_after = _sha256(SRC_LEDGER)
    assert src_sha_before == src_sha_after, "Source ledger was unexpectedly modified!"

    counts: Dict[str, int] = {}
    for r in out_rows:
        s = r["invariants_source"]
        counts[s] = counts.get(s, 0) + 1

    out_sha = _sha256(OUT_LEDGER)
    OUT_MANIFEST.write_text(f"{out_sha}  {OUT_LEDGER.name}\n", encoding="utf-8")

    print(f"Source ledger untouched: {SRC_LEDGER.name} ({len(rows)} rows, sha256={src_sha_after[:16]}...)")
    print(f"Sidecar written:         {OUT_LEDGER.name} ({len(out_rows)} rows, sha256={out_sha})")
    print(f"invariants_source:       {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
