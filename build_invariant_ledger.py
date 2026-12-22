#!/usr/bin/env python3
"""
build_invariant_ledger.py — Stage 1 invariant-keyed ledger adapter & backfill.

Reads runs_v3/ledger.csv READ-ONLY, reconstructs the exact generator matrix
for each historical row, recomputes mathematical invariants directly from the
generator, hashes the canonical invariant tuple into `invariant_key_sha256`
(the primary key; `generator_id` is a human label only), keeps every numeric
key column strictly typed (float/int or empty null, never range strings), and
writes:
    runs_v3/ledger_invariants.csv
    runs_v3/ledger_invariants.MANIFEST.sha256

Never modifies runs_v3/ledger.csv.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
SRC_LEDGER = REPO_ROOT / "runs_v3" / "ledger.csv"
OUT_LEDGER = REPO_ROOT / "runs_v3" / "ledger_invariants.csv"
OUT_MANIFEST = REPO_ROOT / "runs_v3" / "ledger_invariants.MANIFEST.sha256"

KEY_TUPLE_FIELDS = [
    "dim",
    "symmetry_class",
    "spectrum_class",
    "kappa",
    "gap",
    "lam_quartic",
    "cond_omega",
    "cond_lhs",
    # cond_eigvecs is recorded but not keyed: for a defective generator the
    # eigenvector matrix is numerically singular, so its condition number is
    # undefined rather than merely ill-conditioned and it differs between
    # LAPACK builds (3.237605e+33, 2.162707e+33 and blank across three). The
    # stable boolean is_defective below carries the same information.
    "is_defective",
    "min_dist_to_minus_one",
    "dt",
    "steps_N",
    "dt_sqrt_kappa",
    "physical_T",
]

SCHEMA_FIELDS = [
    "invariant_key_sha256",
    "generator_id",
    *KEY_TUPLE_FIELDS,
    "cond_eigvecs",
    "sweep_spec",
    # 2. Gate & measurement
    "gate",
    "control",
    "outcome",
    "metric",
    "value",
    "threshold",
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
    "is_current",
    "supersedes_artifact_sha256",
    "numpy_blas",
]


def _numpy_blas_stamp() -> str:
    """Compact provenance string identifying the numpy + BLAS/LAPACK build."""
    blas_name = "unknown"
    try:
        info = np.show_config(mode="dicts")
        bd = info.get("Build Dependencies", {})
        blas_info = bd.get("blas", {}) or bd.get("lapack", {})
        if isinstance(blas_info, dict):
            blas_name = str(blas_info.get("name", "unknown"))
            ver = blas_info.get("version")
            if ver:
                blas_name = f"{blas_name}-{ver}"
    except Exception:  # noqa: BLE001
        pass
    return f"numpy={np.__version__};blas={blas_name}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fmt(val: Optional[float]) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.6e}"


def compute_invariant_key_sha256(row: Dict[str, str]) -> str:
    """Deterministic SHA-256 over the canonical invariant tuple."""
    if row.get("invariants_source") != "recomputed_from_generator":
        return ""
    tup = {k: (None if row.get(k, "") == "" else row[k]) for k in KEY_TUPLE_FIELDS}
    canonical = json.dumps(tup, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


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

    C = np.linalg.solve(lhs, eye + 0.5 * dt * omega)
    eig_C = np.linalg.eigvals(C)
    min_dist_m1 = float(np.min(np.abs(eig_C + 1.0)))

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


def _build_K_stiff_gap(n: int, kappa: float, gap: float) -> np.ndarray:
    """Pure-numpy copy of harness.build_K_stiff_gap (keeps backfill CLI torch-free)."""
    rng = np.random.default_rng(20260401)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = np.geomspace(1.0, max(kappa, 1.0 + 2.0 * gap), n) if kappa >= 1.0 else np.geomspace(kappa, 1.0, n)
    eigs = np.sort(eigs)
    mid = n // 2 - 1 if n >= 2 else 0
    if n >= 2:
        eigs[mid + 1] = eigs[mid] + gap
    return (Q * eigs) @ Q.T


def _build_omega_K(n: int, kappa: float, gap: float) -> np.ndarray:
    K = _build_K_stiff_gap(n, kappa=kappa, gap=gap)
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
    for k in (
        "gate", "control", "outcome", "metric", "value",
        "arm", "seed_set", "artifact", "artifact_sha256",
        "script_sha256", "provenance_sha256", "source_commit",
        "commit", "command", "settings_sha256",
    ):
        out[k] = row.get(k, "")

    def _fill_from_matrix(
        gen_id: str,
        omega: np.ndarray,
        dt: Optional[float],
        steps_N: Optional[int],
        kappa: Optional[float],
        gap: Optional[float],
        lam: Optional[float],
        sym_override: Optional[str] = None,
        dt_for_inv: Optional[float] = None,
        sweep_spec: str = "",
    ) -> None:
        d_inv = dt if dt is not None else (dt_for_inv if dt_for_inv is not None else 0.01)
        inv = compute_generator_invariants(omega, d_inv)
        out["generator_id"] = gen_id
        out["dim"] = str(inv["dim"])
        out["symmetry_class"] = sym_override or inv["symmetry_class"]
        out["spectrum_class"] = inv["spectrum_class"]
        out["kappa"] = _fmt(kappa)
        out["gap"] = _fmt(gap)
        out["lam_quartic"] = _fmt(lam)
        out["cond_omega"] = inv["cond_omega"]
        out["cond_lhs"] = inv["cond_lhs"]
        out["cond_eigvecs"] = inv["cond_eigvecs"]
        out["is_defective"] = inv["is_defective"]
        out["min_dist_to_minus_one"] = inv["min_dist_to_minus_one"]
        out["dt"] = _fmt(dt)
        out["steps_N"] = "" if steps_N is None else str(steps_N)
        out["dt_sqrt_kappa"] = _fmt(dt * math.sqrt(kappa)) if (dt is not None and kappa is not None) else ""
        out["physical_T"] = _fmt(dt * steps_N) if (dt is not None and steps_N is not None) else ""
        out["sweep_spec"] = sweep_spec
        out["invariants_source"] = "recomputed_from_generator"

    def _fill_meta(gen_id: str, sym: str, src: str, sweep_spec: str = "", dim: Optional[int] = None) -> None:
        out["generator_id"] = gen_id
        out["dim"] = "" if dim is None else str(dim)
        out["symmetry_class"] = sym
        out["spectrum_class"] = "multi_sweep" if src == "sweep_range" else "n/a"
        out["sweep_spec"] = sweep_spec
        out["invariants_source"] = src

    if gate == "G8":
        _fill_meta(f"provenance_{arm}", sym="meta_integrity", src="not_applicable_meta")
    elif arm in ("A1", "A1_fresh"):
        _fill_from_matrix("J_so12", _build_J(6), 0.01, 100000, 1.0, None, 0.0, sym_override="skew_symplectic")
    elif arm in ("A2", "A2_fresh"):
        sym = "skew_non_hamiltonian" if gate == "G7_skew_ctrl" else "hamiltonian_non_normal"
        gid = "skew_ctrl_d12" if gate == "G7_skew_ctrl" else "OmegaK_d12_k1_lam1"
        _fill_from_matrix(
            gid, _build_J(6), None, 10000, 1.0, None, 1.0,
            sym_override=sym, dt_for_inv=0.01, sweep_spec="dt in {0.01, 0.005, 0.0025}; T in {100, 50, 25}",
        )
    elif arm in ("A3", "A3_fresh"):
        dt_a3 = 0.1 if gate == "G7_neg" else 0.01
        _fill_from_matrix(
            "OmegaK_d12_k1e5_g1e6", _build_omega_K(6, 1e5, 1e-6), dt_a3, 10000,
            1e5, 1e-6, 1.0, sym_override="hamiltonian_non_normal",
        )
    elif arm in ("A4", "A4_fresh"):
        dt_a4 = -0.01 if gate == "G7_neg" else 0.01
        _fill_from_matrix("J_so12", _build_J(6), dt_a4, 1, 1.0, None, 0.0, sym_override="skew_symplectic")
    elif arm == "A4_cuda_d":
        _fill_from_matrix(
            "OmegaK_d12_k1e5_g1e8", _build_omega_K(6, 1e5, 1e-8), 0.01, 1000,
            1e5, 1e-8, 0.0, sym_override="hamiltonian_non_normal",
        )
    elif arm == "A5":
        _fill_meta(
            "OmegaK_d12_sweep_k1e-3_1e5", sym="hamiltonian_non_normal", src="sweep_range", dim=12,
            sweep_spec="kappa in [1e-3, 1e5]; gap in [1e-8, 1e-1]; lam=1.0; dt=0.01; N=10000",
        )
    elif arm == "A2_long_horizon":
        _fill_from_matrix(
            "J_so12_lam1_long", _build_J(6), 0.05, None, 1.0, None, 1.0,
            sym_override="hamiltonian_non_normal", sweep_spec="N in {20000, 100000}; T in {1000, 5000}",
        )
    elif arm == "A5_deconfound":
        _fill_meta(
            "OmegaK_d12_deconfound_k1e3_1e4", sym="hamiltonian_non_normal", src="sweep_range", dim=12,
            sweep_spec="kappa in {1e3, 1e4}; gap=1e-6; lam=1.0; dt*sqrt(k) in [0.1, 10.0]; T=10.0",
        )
    elif arm == "A5_bisect_df":
        _fill_meta(
            "OmegaK_d12_bisect_df_k1e3_1e4", sym="hamiltonian_non_normal", src="sweep_range", dim=12,
            sweep_spec="kappa in {1e3, 1e4}; gap=1e-6; lam=1.0; dt*sqrt(k) in [1.90, 2.10]; T=10.0",
        )
    elif arm == "A5_t_exponent":
        dt_te = 0.52 / math.sqrt(1e3)
        _fill_from_matrix(
            "OmegaK_d12_k1e3_g1e6", _build_omega_K(6, 1e3, 1e-6), dt_te, None,
            1e3, 1e-6, 1.0, sym_override="hamiltonian_non_normal",
            sweep_spec="N in [61, 6081]; T in [1.0, 100.0]",
        )
    elif arm == "A5_c_generalize":
        _fill_meta(
            "OmegaK_c_generalize_k1e3", sym="hamiltonian_non_normal", src="sweep_range",
            sweep_spec="n in {4, 6, 8, 12}; kappa=1e3; gap=1e-6; lam in [0.0, 10.0]; dt*sqrt(k)=0.25; T=10.0",
        )
    elif arm == "A5_pole_sweep":
        dt_ps = 200.0 / math.sqrt(1e5)
        _fill_from_matrix(
            "OmegaK_d12_k1e5_g1e8", _build_omega_K(6, 1e5, 1e-8), dt_ps, 1,
            1e5, 1e-8, 0.0, sym_override="hamiltonian_non_normal",
        )
    elif arm == "A6_nbody":
        _fill_meta(
            "nbody_sweep_n2_4_8_16", sym="hamiltonian_non_normal", src="sweep_range",
            sweep_spec="n in {2, 4, 8, 16}; lam in {0.01, 0.1, 1.0, 10.0}; dt=0.01; T=10.0",
        )
    elif arm == "hardening":
        if gate == "defective_generator":
            _fill_from_matrix(
                "defective_jordan_d12", _build_defective_jordan_12(), 0.01, 100,
                None, 0.0, 0.0, sym_override="defective_jordan",
            )
        elif gate == "float32_empirical":
            _fill_from_matrix(
                "OmegaK_d12_k1e5_g1e8", _build_omega_K(6, 1e5, 1e-8), 0.01, 1,
                1e5, 1e-8, 0.0, sym_override="hamiltonian_non_normal",
            )
        elif gate == "dimension_tower_64_to_4":
            _fill_meta("tower_64_24_8_4", sym="tower_composition", src="not_applicable_meta",
                       sweep_spec="dims=(64, 24, 8, 4)")
        else:
            _fill_meta(f"hardening_{gate}", sym="meta_integrity", src="not_applicable_meta", dim=12)
    elif arm == "bench_throughput":
        _fill_meta("bench_cuda_f64_multi_D_B", sym="skew_symplectic", src="sweep_range",
                   sweep_spec="D in {8, 12, 24}; B in {1, 64, 1024, 16384}; dt=0.01")
    else:
        _fill_meta(f"unclassified_{arm}", sym="meta_integrity", src="not_applicable_meta")

    out["invariant_key_sha256"] = compute_invariant_key_sha256(out)
    return out


def main() -> int:
    src_sha_before = _sha256(SRC_LEDGER)
    with open(SRC_LEDGER, "r", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    out_rows = [_backfill_row(r) for r in rows]
    blas_stamp = _numpy_blas_stamp()
    for r in out_rows:
        r["numpy_blas"] = blas_stamp

    # Validate strict numeric typing on every key column
    numeric_cols = [
        "dim", "kappa", "gap", "lam_quartic", "cond_omega", "cond_lhs",
        "cond_eigvecs", "min_dist_to_minus_one", "dt", "steps_N", "dt_sqrt_kappa", "physical_T",
    ]
    for i, r in enumerate(out_rows):
        for col in numeric_cols:
            v = r[col]
            if v != "":
                float(v)  # raises ValueError if any range/string sneaked in

    # Enforce unique row identity: (invariant_key_sha256, gate, control, seed_set, commit)
    # and mark supersedes / is_current across (invariant_key_sha256, gate, control, seed_set).
    seen_identity = set()
    latest_by_group: Dict[tuple, int] = {}
    for i, r in enumerate(out_rows):
        r["is_current"] = "true"
        r["supersedes_artifact_sha256"] = ""
        if r["invariant_key_sha256"]:
            ident = (r["invariant_key_sha256"], r["gate"], r["control"], r["seed_set"], r["commit"], r.get("threshold", ""))
            if ident in seen_identity:
                raise ValueError(f"Duplicate row identity at index {i}: {ident}")
            seen_identity.add(ident)
            grp = (r["invariant_key_sha256"], r["gate"], r["control"], r["seed_set"])
            if grp in latest_by_group:
                prev_i = latest_by_group[grp]
                out_rows[prev_i]["is_current"] = "false"
                r["supersedes_artifact_sha256"] = out_rows[prev_i]["artifact_sha256"]
            latest_by_group[grp] = i

    n_superseded = sum(1 for r in out_rows if r["is_current"] == "false")

    with open(OUT_LEDGER, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SCHEMA_FIELDS)
        w.writeheader()
        w.writerows(out_rows)

    src_sha_after = _sha256(SRC_LEDGER)
    assert src_sha_before == src_sha_after, "Source ledger was modified!"

    counts: Dict[str, int] = {}
    unique_keys = set()
    for r in out_rows:
        s = r["invariants_source"]
        counts[s] = counts.get(s, 0) + 1
        if r["invariant_key_sha256"]:
            unique_keys.add(r["invariant_key_sha256"])

    out_sha = _sha256(OUT_LEDGER)
    OUT_MANIFEST.write_text(f"{out_sha}  {OUT_LEDGER.name}\n", encoding="utf-8")

    print(f"Source ledger untouched: {SRC_LEDGER.name} ({len(rows)} rows, sha256={src_sha_after[:16]}...)")
    print(f"Sidecar written:         {OUT_LEDGER.name} ({len(out_rows)} rows, sha256={out_sha})")
    print(f"invariants_source:       {counts}")
    print(f"unique invariant keys:   {len(unique_keys)} | superseded rows (is_current=false): {n_superseded}")
    print(f"unique row identities:   {len(seen_identity)}/{len(seen_identity)} keyed rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
