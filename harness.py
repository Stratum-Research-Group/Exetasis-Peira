#!/usr/bin/env python3
"""
harness.py — Exetasis Peira protocol v2 validation harness.

Structure-preservation validation and boundary mapping for the Symplectic
Cayley Clutch (clutch/symplectic_clutch.py).

Usage (from the repo root):
  python3 harness.py --arm A1 --out runs/A1 --seeds 0-9
  python3 harness.py --arm A2 --out runs/A2 --seeds 0-9 --dt 0.01,0.005,0.0025
  python3 harness.py --arm A3 --out runs/A3 --seeds 0-9
  python3 harness.py --arm A4 --out runs/A4 --seeds 0-9 --backend gpu
  python3 harness.py --arm A5 --out runs/A5 --seeds 0-2

Exit codes:
  0  all evaluated gates PASSED (no FAIL, no INCONCLUSIVE)
  1  one or more gates FAILED or INCONCLUSIVE
  2  G8 provenance hash mismatch or environment/import failure
  3  bad CLI arguments
  4  A4 BLOCKED (missing batched GPU Cayley kernel)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

# ----------------------------------------------------------------------------
# Constants & defaults (protocol v2, Section 3)
# ----------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
CLUTCH_DIR = REPO_ROOT / "clutch"
PROVENANCE_JSON = CLUTCH_DIR / "PROVENANCE.json"

PROTOCOL_VERSION = "exetasis-peira-protocol-v2"
DEFAULT_DIM = 6               # Six coupled oscillators -> 12D joint state [p, q]
DEFAULT_DT_SINGLE = 0.01
DEFAULT_DT_SCALING = [0.01, 0.005, 0.0025]
DEFAULT_STEPS_A1 = 100_000
DEFAULT_STEPS_A2 = 10_000
DEFAULT_STEPS_A3 = 10_000
DEFAULT_STEPS_A5 = 2_000
DEFAULT_LAM = 1.0
DEFAULT_GAMMA = -60.0
DEFAULT_TAU = 0.25
KERNEL_TOL = 1e-10
NORM_TOL_A1 = 1e-12
ORDER_LOW = 1.5
ORDER_HIGH = 2.5

LEDGER_COLUMNS = [
    "arm", "gate", "control", "seed_set", "outcome", "metric", "value",
    "artifact", "artifact_sha256", "script_sha256", "provenance_sha256",
    "source_commit", "commit", "command", "settings_sha256",
]


# ----------------------------------------------------------------------------
# Provenance helpers
# ----------------------------------------------------------------------------
def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git_commit(repo_root: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=15,
        )
        if r.returncode == 0:
            return r.stdout.strip()
        return f"unknown: {r.stderr.strip()[:200]}"
    except Exception as exc:  # noqa: BLE001
        return f"unknown: {exc!r}"


def exact_command() -> str:
    parts = [os.path.basename(sys.argv[0])] + sys.argv[1:]
    return " ".join(shlex.quote(p) if (" " in p or p == "") else p for p in parts)


def parse_seeds(spec: str) -> List[int]:
    spec = spec.strip()
    if "-" in spec:
        lo_s, hi_s = spec.split("-", 1)
        lo, hi = int(lo_s), int(hi_s)
        if lo > hi or lo < 0:
            raise ValueError(f"invalid seed range: {spec!r}")
        return list(range(lo, hi + 1))
    if "," in spec:
        return [int(x.strip()) for x in spec.split(",") if x.strip()]
    n = int(spec)
    if n < 0:
        raise ValueError(f"invalid seed: {spec!r}")
    return [n]


def parse_dt_list(spec: Optional[str], default: List[float]) -> List[float]:
    if not spec:
        return list(default)
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"invalid dt list: {spec!r}")
    return vals


# ----------------------------------------------------------------------------
# Gate G8: Clutch provenance hash verification
# ----------------------------------------------------------------------------
def verify_provenance() -> Dict[str, Any]:
    if not PROVENANCE_JSON.is_file():
        return {
            "outcome": "FAIL",
            "reason": f"missing {PROVENANCE_JSON}",
            "forked_from": "unknown",
            "source_commit": "unknown",
            "provenance_sha256": "missing",
            "files": [],
        }
    with open(PROVENANCE_JSON, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    checks = []
    all_ok = True
    primary_sha = "missing"
    for entry in meta.get("files", []):
        rel_path = entry.get("path") or entry.get("vendored_path")
        vpath = REPO_ROOT / rel_path
        expected = entry["sha256"]
        if not vpath.is_file():
            actual = "MISSING"
            ok = False
        else:
            actual = sha256_file(vpath)
            ok = (actual == expected)
        if rel_path.endswith("symplectic_clutch.py"):
            primary_sha = actual
        checks.append({
            "path": rel_path,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "match": ok,
        })
        all_ok = all_ok and ok
    return {
        "outcome": "PASS" if all_ok else "FAIL",
        "reason": None if all_ok else "clutch provenance sha256 mismatch",
        "forked_from": meta.get("forked_from", "unknown"),
        "source_commit": meta.get("source_commit", "unknown"),
        "provenance_sha256": primary_sha,
        "files": checks,
    }


def load_clutch():
    try:
        from clutch.symplectic_clutch import SymplecticCayleyClutch
        return SymplecticCayleyClutch
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({
            "status": "BLOCKED",
            "reason": f"cannot import clutch.symplectic_clutch: {exc!r}",
        }))
        sys.exit(2)


# ----------------------------------------------------------------------------
# Generator & Hamiltonian helpers
# ----------------------------------------------------------------------------
def build_clutch(cls, n: int, dt: float, mode: str = "unit", seed: int = 0):
    """Build vendored SymplecticCayleyClutch pinned to float64 and k = 1.

    mode="unit": Omega = J = [[0, -I], [I, 0]]. Harmonic invariant == 1/2 ||z||^2,
                 exact rotation angle per step is 2 * atan(dt / 2).
    mode="skew": Generic seeded skew blocks + coupling. Orthogonal (preserves ||z||^2),
                 NOT Hamiltonian unless J*Omega is symmetric.
    """
    m = cls(
        d_high=n, d_low=n, dt=dt, dt_max=dt, tau=DEFAULT_TAU,
        per_token_gate=False, solver_mode="exact",
    ).double()
    with torch.no_grad():
        m.raw_dt.fill_(60.0)             # sigmoid(60) == 1.0 -> dt == dt_max
        m.gamma.fill_(DEFAULT_GAMMA)     # k = sigmoid((cos + 60)/0.25) == 1.0 to 1e-15
        m.proj.weight.copy_(torch.eye(n, dtype=torch.float64))
        if mode == "unit":
            m.a_high.zero_()
            m.a_low.zero_()
            m.c_coupling.copy_(torch.eye(n, dtype=torch.float64))
        elif mode == "skew":
            rng = np.random.default_rng(10_000 + seed)
            a_h = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
            a_l = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
            c = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
            m.a_high.copy_(torch.tensor(0.5 * (a_h - a_h.T), dtype=torch.float64))
            m.a_low.copy_(torch.tensor(0.5 * (a_l - a_l.T), dtype=torch.float64))
            m.c_coupling.copy_(torch.tensor(c, dtype=torch.float64))
        else:
            raise ValueError(f"unknown mode: {mode!r}")
    m.eval()
    return m


def omega_matrix(n: int, mode: str = "unit", seed: int = 0) -> np.ndarray:
    om = np.zeros((2 * n, 2 * n), dtype=np.float64)
    if mode == "unit":
        om[:n, n:] = -np.eye(n)
        om[n:, :n] = np.eye(n)
    elif mode == "skew":
        rng = np.random.default_rng(10_000 + seed)
        a_h = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
        a_l = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
        c = rng.normal(size=(n, n)) * (0.2 / math.sqrt(n))
        om[:n, :n] = 0.5 * (a_h - a_h.T)
        om[n:, n:] = 0.5 * (a_l - a_l.T)
        om[:n, n:] = -c.T
        om[n:, :n] = c
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    return om


def check_symplecticity(om: np.ndarray, tol: float = 1e-12) -> Dict[str, Any]:
    """Protocol v2 Section 1 precondition: Cayley(Omega) is symplectic iff J*Omega symmetric."""
    n = om.shape[0] // 2
    J = np.block([[np.zeros((n, n)), np.eye(n)], [-np.eye(n), np.zeros((n, n))]])
    S = J @ om
    skew_err = float(np.max(np.abs(om + om.T)))
    sym_err = float(np.max(np.abs(S - S.T)))
    return {
        "skew_err": skew_err,
        "is_skew": bool(skew_err <= tol),
        "j_omega_sym_err": sym_err,
        "is_symplectic": bool(sym_err <= tol),
        "note": (
            "symplectic condition holds"
            if sym_err <= tol
            else "cannot prove symplecticity: J*Omega is not symmetric"
        ),
    }


def symplectic_matrix(n: int) -> np.ndarray:
    """Canonical symplectic form J = [[0, I], [-I, 0]] on R^{2n}."""
    return np.block([
        [np.zeros((n, n), dtype=np.float64), np.eye(n, dtype=np.float64)],
        [-np.eye(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)],
    ])


def check_map_structure(M: np.ndarray, tol: float = 1e-12) -> Dict[str, Any]:
    """Directly measure orthogonality ||M^T M - I|| and symplecticity ||M^T J M - J||
    for a tangent/linear step matrix M (Sanz-Serna 1992; Iserles et al. 2000).
    """
    d = M.shape[0]
    n = d // 2
    I = np.eye(d, dtype=np.float64)
    J = symplectic_matrix(n)
    orth_err = float(np.max(np.abs(M.T @ M - I)))
    symp_err = float(np.max(np.abs(M.T @ J @ M - J)))
    eigs = np.linalg.eigvals(M)
    min_dist_minus_one = float(np.min(np.abs(eigs + 1.0)))
    return {
        "orthogonality_err": orth_err,
        "is_orthogonal": bool(orth_err <= tol),
        "symplectic_form_err": symp_err,
        "is_symplectic_map": bool(symp_err <= tol),
        "min_dist_to_minus_one": min_dist_minus_one,
    }


def check_time_symmetry(om: np.ndarray, dt: float, tol: float = 1e-12) -> Dict[str, Any]:
    """Check palindromicity / time-symmetry of the Cayley step: Cay(-dt) @ Cay(+dt) == I
    (Iserles 2001). G3 (order-2 scaling) is only valid when the step is time-symmetric.
    """
    I = np.eye(om.shape[0], dtype=np.float64)
    C_fwd = cayley_np(om, dt)
    C_bwd = cayley_np(om, -dt)
    rev_err = float(np.max(np.abs(C_bwd @ C_fwd - I)))
    return {
        "reversibility_err": rev_err,
        "is_palindromic": bool(rev_err <= tol),
        "note": (
            "time-symmetric (palindromic); even order expected"
            if rev_err <= tol
            else "NOT time-symmetric; Iserles (2001) predicts even order may fail"
        ),
    }


def cayley_conditioning(om: np.ndarray, dt: float) -> Dict[str, float]:
    """Condition number of (I - 0.5*dt*Omega) and eigenvalue -1 proximity
    (Higham 2002; Helfrich, Willmott & Ye 2017).
    """
    I = np.eye(om.shape[0], dtype=np.float64)
    lhs = I - 0.5 * dt * om
    C = cayley_np(om, dt)
    eigs = np.linalg.eigvals(C)
    return {
        "cond_lhs": float(np.linalg.cond(lhs)),
        "min_dist_to_minus_one": float(np.min(np.abs(eigs + 1.0))),
    }


def kick_clutch_kick_jacobian(
    om: np.ndarray, dt: float, K: np.ndarray, lam: float, z: np.ndarray
) -> np.ndarray:
    """Exact tangent map (Jacobian) of one kick-clutch-kick step at state z = [p, q]."""
    n = z.shape[0] // 2
    I_n = np.eye(n, dtype=np.float64)
    K_m_I = K - I_n
    q0 = z[n:]
    # First half-kick: p1 = p0 - 0.5*dt*grad_V_rem(q0), q1 = q0
    H1 = K_m_I + np.diag(3.0 * lam * (q0 ** 2))
    K1 = np.block([[I_n, -0.5 * dt * H1], [np.zeros((n, n)), I_n]])
    # Linear clutch step
    C = cayley_np(om, dt)
    z1 = z.copy()
    z1[:n] = z[:n] - 0.5 * dt * grad_v_rem(q0, K_m_I, lam)
    z2 = C @ z1
    q2 = z2[n:]
    # Second half-kick
    H2 = K_m_I + np.diag(3.0 * lam * (q2 ** 2))
    K2 = np.block([[I_n, -0.5 * dt * H2], [np.zeros((n, n)), I_n]])
    return K2 @ C @ K1


def cayley_np(om: np.ndarray, dt: float) -> np.ndarray:
    eye = np.eye(om.shape[0], dtype=np.float64)
    return np.linalg.solve(eye - 0.5 * dt * om, eye + 0.5 * dt * om)


def exact_rotation_matrix(n: int, dt: float, substeps: int = 100) -> np.ndarray:
    """Exact rotation flow for Omega = J, computed via dt/substeps matrix power."""
    h = dt / substeps
    c, s = math.cos(h), math.sin(h)
    eye = np.eye(n, dtype=np.float64)
    R_sub = np.block([[c * eye, -s * eye], [s * eye, c * eye]])
    return np.linalg.matrix_power(R_sub, substeps)


def build_K_a2(n: int = 6) -> np.ndarray:
    """Symmetric positive-definite coupling matrix for six coupled oscillators."""
    K = np.eye(n, dtype=np.float64)
    for i in range(n - 1):
        K[i, i + 1] = -0.15
        K[i + 1, i] = -0.15
    # Ensure well-conditioned SPD
    return K


def build_K_stiff_gap(n: int, kappa: float, gap: float) -> np.ndarray:
    """Symmetric positive-definite K with condition scale `kappa` and a near-degenerate
    eigenvalue pair separated by `gap`.

    Uses a fixed deterministic orthogonal basis so modes are genuinely coupled.
    """
    rng = np.random.default_rng(20260401)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    eigs = np.geomspace(1.0, max(kappa, 1.0 + 2.0 * gap), n) if kappa >= 1.0 else np.geomspace(kappa, 1.0, n)
    # Pin two adjacent eigenvalues to differ by exact `gap`
    eigs = np.sort(eigs)
    mid = n // 2 - 1 if n >= 2 else 0
    if n >= 2:
        eigs[mid + 1] = eigs[mid] + gap
    return (Q * eigs) @ Q.T


def grad_v_rem(q: np.ndarray, K_minus_I: np.ndarray, lam: float) -> np.ndarray:
    """Gradient of V_rem(q) = 1/2 q^T (K - I) q + lam * 1/4 sum q_i^4."""
    return K_minus_I @ q + lam * (q ** 3)


def force_full(p: np.ndarray, q: np.ndarray, K: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    dp = -(K @ q) - lam * (q ** 3)
    dq = p
    return dp, dq


def is_isotropic_K(K: np.ndarray, tol: float = 1e-12) -> bool:
    n = K.shape[0]
    diag = np.diag(K)
    off = K - np.diag(diag)
    return bool(np.max(np.abs(off)) <= tol and (np.max(diag) - np.min(diag)) <= tol)


# ----------------------------------------------------------------------------
# Metrics & spectral analysis (protocol v2, Section 2)
# ----------------------------------------------------------------------------
def compute_trajectory_metrics(
    p_hist: np.ndarray,
    q_hist: np.ndarray,
    K: np.ndarray,
    lam: float,
    dt: float,
    clutch_norm_rel_err: Optional[np.ndarray] = None,
    include_series: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute full Section 2 metric set for a trajectory."""
    T1, n = p_hist.shape
    t = np.arange(T1, dtype=np.float64) * dt
    finite = bool(np.all(np.isfinite(p_hist)) and np.all(np.isfinite(q_hist)))

    norm2 = np.sum(p_hist ** 2 + q_hist ** 2, axis=1)
    K_diag = np.diag(K)
    mode_energy = 0.5 * (p_hist ** 2) + 0.5 * K_diag[None, :] * (q_hist ** 2)
    energy_quad = 0.5 * np.sum(p_hist ** 2, axis=1) + 0.5 * np.einsum("ti,ij,tj->t", q_hist, K, q_hist)
    energy_full = energy_quad + lam * 0.25 * np.sum(q_hist ** 4, axis=1)

    z_all = np.concatenate([p_hist, q_hist], axis=1)
    z_max = float(np.max(z_all)) if finite else None
    z_min = float(np.min(z_all)) if finite else None

    if is_isotropic_K(K) and n % 2 == 0 and finite:
        L = np.stack([
            q_hist[:, 2 * k] * p_hist[:, 2 * k + 1] - q_hist[:, 2 * k + 1] * p_hist[:, 2 * k]
            for k in range(n // 2)
        ], axis=1)
        L_reason = None
        L_max_err = float(np.max(np.abs(L - L[0:1, :])))
    else:
        L = None
        L_reason = (
            "non-finite trajectory"
            if not finite
            else ("K is not isotropic (no SO(2) rotational symmetry)" if not is_isotropic_K(K) else "odd oscillator count")
        )
        L_max_err = None

    def _series_stats(arr: np.ndarray) -> Dict[str, Any]:
        if not np.all(np.isfinite(arr)) or abs(float(arr[0])) == 0.0:
            return {
                "val0": float(arr[0]) if np.isfinite(arr[0]) else None,
                "max_abs_err": None,
                "max_rel_err": None,
                "drift_slope": None,
                "osc_amplitude": None,
                "reason": "non-finite values" if not np.all(np.isfinite(arr)) else "zero initial value",
            }
        v0 = float(arr[0])
        err = np.abs(arr - v0)
        run_max = np.maximum.accumulate(err)
        slope = float(np.polyfit(t, run_max, 1)[0]) if arr.size > 2 else 0.0
        osc = float(np.ptp(err))
        return {
            "val0": v0,
            "max_abs_err": float(err.max()),
            "max_rel_err": float(err.max() / abs(v0)),
            "drift_slope": slope,
            "osc_amplitude": osc,
            "reason": None,
        }

    # Spectral metrics via rFFT with Hann window
    if finite and T1 >= 16:
        win = np.hanning(T1)
        win_norm = np.sum(win ** 2)
        freqs = np.fft.rfftfreq(T1, d=dt)
        q_centered = (q_hist - np.mean(q_hist, axis=0, keepdims=True)) * win[:, None]
        spec = np.fft.rfft(q_centered, axis=0)
        psd = (np.abs(spec) ** 2) / max(win_norm, 1e-30)  # [F, n]
        peak_freq = []
        peak_width = []
        spectral_leak = []
        for i in range(n):
            col = psd[:, i]
            total = float(np.sum(col))
            if total <= 0.0 or not np.isfinite(total):
                peak_freq.append(None)
                peak_width.append(None)
                spectral_leak.append(None)
                continue
            idx = int(np.argmax(col))
            peak_freq.append(float(freqs[idx]))
            half = 0.5 * col[idx]
            above = np.where(col >= half)[0]
            peak_width.append(float(freqs[above[-1]] - freqs[above[0]]) if above.size >= 2 else float(freqs[1] - freqs[0]))
            lo = max(0, idx - 2)
            hi = min(col.size, idx + 3)
            in_band = float(np.sum(col[lo:hi]))
            spectral_leak.append(float(max(0.0, 1.0 - in_band / total)))
    else:
        freqs = np.array([], dtype=np.float64)
        psd = np.array([], dtype=np.float64)
        peak_freq = [None] * n
        peak_width = [None] * n
        spectral_leak = [None] * n

    clutch_stats: Dict[str, Any]
    if clutch_norm_rel_err is not None and np.all(np.isfinite(clutch_norm_rel_err)):
        clutch_stats = {
            "max_rel_err": float(np.max(clutch_norm_rel_err)),
            "mean_rel_err": float(np.mean(clutch_norm_rel_err)),
            "reason": None,
        }
    elif clutch_norm_rel_err is not None:
        clutch_stats = {"max_rel_err": None, "mean_rel_err": None, "reason": "non-finite clutch step"}
    else:
        clutch_stats = {"max_rel_err": None, "mean_rel_err": None, "reason": "not a clutch integrator"}

    summary = {
        "finite": finite,
        "steps": int(T1 - 1),
        "dt": float(dt),
        "norm2": _series_stats(norm2),
        "energy_quad": _series_stats(energy_quad),
        "energy_full": _series_stats(energy_full),
        "clutch_step_norm": clutch_stats,
        "angular_momentum": {
            "max_abs_err": L_max_err,
            "reason": L_reason,
        },
        "z_max": z_max,
        "z_min": z_min,
        "peak_freq": peak_freq,
        "peak_width": peak_width,
        "spectral_leak": spectral_leak,
        "spectrum_reason": None if (finite and T1 >= 16) else "insufficient or non-finite samples",
    }

    arrays: Dict[str, np.ndarray] = {}
    if include_series:
        arrays["q"] = q_hist
        arrays["p"] = p_hist
        arrays["mode_energy"] = mode_energy
        arrays["norm2"] = norm2
        arrays["energy_quad"] = energy_quad
        arrays["energy_full"] = energy_full
        arrays["freqs"] = freqs
        arrays["psd"] = psd
        if L is not None:
            arrays["angular_momentum"] = L
        if clutch_norm_rel_err is not None:
            arrays["clutch_norm_rel_err"] = clutch_norm_rel_err
    return summary, arrays


# ----------------------------------------------------------------------------
# Integrator runners
# ----------------------------------------------------------------------------
def run_clutch(
    clutch, z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float,
    substeps: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kick-clutch-kick using the vendored SymplecticCayleyClutch."""
    n = z0.shape[0] // 2
    p = z0[:n].copy()
    q = z0[n:].copy()
    K_m_I = K - np.eye(n, dtype=np.float64)
    has_rem = bool(np.any(K_m_I != 0.0) or lam != 0.0)
    h = dt / substeps

    p_hist = np.empty((steps + 1, n), dtype=np.float64)
    q_hist = np.empty((steps + 1, n), dtype=np.float64)
    c_err = np.zeros(steps + 1, dtype=np.float64)
    p_hist[0] = p
    q_hist[0] = q

    with torch.no_grad():
        for i in range(1, steps + 1):
            step_max_err = 0.0
            for _ in range(substeps):
                if has_rem:
                    p = p - 0.5 * h * grad_v_rem(q, K_m_I, lam)
                pre_n2 = float(np.dot(p, p) + np.dot(q, q))
                tp = torch.from_numpy(p).reshape(1, n)
                tq = torch.from_numpy(q).reshape(1, n)
                po, qo, _ = clutch(tp, tq)
                p = po.reshape(n).numpy().copy()
                q = qo.reshape(n).numpy().copy()
                post_n2 = float(np.dot(p, p) + np.dot(q, q))
                if math.isfinite(pre_n2) and pre_n2 > 0.0 and math.isfinite(post_n2):
                    rel = abs(post_n2 - pre_n2) / pre_n2
                    if rel > step_max_err:
                        step_max_err = rel
                else:
                    step_max_err = float("inf")
                if has_rem:
                    p = p - 0.5 * h * grad_v_rem(q, K_m_I, lam)
            p_hist[i] = p
            q_hist[i] = q
            c_err[i] = step_max_err
            if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.max(np.abs(p)) > 1e8 or np.max(np.abs(q)) > 1e8:
                p_hist[i + 1:] = np.nan
                q_hist[i + 1:] = np.nan
                c_err[i + 1:] = np.nan
                break
    return p_hist, q_hist, c_err


def run_verlet(
    z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float,
    substeps: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    n = z0.shape[0] // 2
    p = z0[:n].copy()
    q = z0[n:].copy()
    h = dt / substeps
    p_hist = np.empty((steps + 1, n), dtype=np.float64)
    q_hist = np.empty((steps + 1, n), dtype=np.float64)
    p_hist[0] = p
    q_hist[0] = q
    for i in range(1, steps + 1):
        for _ in range(substeps):
            dp, _ = force_full(p, q, K, lam)
            p = p + 0.5 * h * dp
            q = q + h * p
            dp, _ = force_full(p, q, K, lam)
            p = p + 0.5 * h * dp
        p_hist[i] = p
        q_hist[i] = q
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.max(np.abs(p)) > 1e8 or np.max(np.abs(q)) > 1e8:
            p_hist[i + 1:] = np.nan
            q_hist[i + 1:] = np.nan
            break
    return p_hist, q_hist


def run_midpoint(
    z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float,
    tol: float = 1e-13, itmax: int = 60,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    n = z0.shape[0] // 2
    p = z0[:n].copy()
    q = z0[n:].copy()
    p_hist = np.empty((steps + 1, n), dtype=np.float64)
    q_hist = np.empty((steps + 1, n), dtype=np.float64)
    p_hist[0] = p
    q_hist[0] = q
    all_conv = True
    for i in range(1, steps + 1):
        p1, q1 = p.copy(), q.copy()
        conv = False
        for _ in range(itmax):
            pm = 0.5 * (p + p1)
            qm = 0.5 * (q + q1)
            dp, dq = force_full(pm, qm, K, lam)
            pn = p + dt * dp
            qn = q + dt * dq
            err = max(float(np.max(np.abs(pn - p1))), float(np.max(np.abs(qn - q1))))
            scale = 1.0 + max(float(np.max(np.abs(p1))), float(np.max(np.abs(q1))))
            if err <= tol * scale:
                p1, q1 = pn, qn
                conv = True
                break
            p1, q1 = pn, qn
        all_conv = all_conv and conv
        p, q = p1, q1
        p_hist[i] = p
        q_hist[i] = q
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.max(np.abs(p)) > 1e8 or np.max(np.abs(q)) > 1e8:
            p_hist[i + 1:] = np.nan
            q_hist[i + 1:] = np.nan
            all_conv = False
            break
    return p_hist, q_hist, all_conv


def run_euler(
    z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n = z0.shape[0] // 2
    p = z0[:n].copy()
    q = z0[n:].copy()
    p_hist = np.empty((steps + 1, n), dtype=np.float64)
    q_hist = np.empty((steps + 1, n), dtype=np.float64)
    p_hist[0] = p
    q_hist[0] = q
    for i in range(1, steps + 1):
        dp, dq = force_full(p, q, K, lam)
        p = p + dt * dp
        q = q + dt * dq
        p_hist[i] = p
        q_hist[i] = q
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or np.max(np.abs(p)) > 1e8 or np.max(np.abs(q)) > 1e8:
            p_hist[i + 1:] = np.nan
            q_hist[i + 1:] = np.nan
            break
    return p_hist, q_hist


def run_exact_linear(
    z0: np.ndarray, dt: float, steps: int, substeps: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact linear rotation flow for Omega = J, evaluating the analytic phase at dt/substeps."""
    n = z0.shape[0] // 2
    p0 = z0[:n]
    q0 = z0[n:]
    # Analytic phase t_i = i * substeps * (dt / substeps) avoids rounding blowup from matrix_power
    h_sub = dt / substeps
    t = np.arange(steps + 1, dtype=np.float64) * (substeps * h_sub)
    c = np.cos(t)[:, None]
    s = np.sin(t)[:, None]
    p_hist = c * p0[None, :] - s * q0[None, :]
    q_hist = s * p0[None, :] + c * q0[None, :]
    return p_hist, q_hist


# ----------------------------------------------------------------------------
# Ledger writer
# ----------------------------------------------------------------------------
def append_ledger(path: Path, rows: List[Dict[str, Any]]) -> None:
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LEDGER_COLUMNS)
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow({col: r.get(col, "") for col in LEDGER_COLUMNS})


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
    return sha256_file(path)


# ----------------------------------------------------------------------------
# Arm A1 — linear sanity, with controls
# ----------------------------------------------------------------------------
def run_arm_a1(cls, seeds: List[int], n: int, dt: float, steps: int, out_dir: Path, log) -> Dict[str, Any]:
    K = np.eye(n, dtype=np.float64)
    om_unit = omega_matrix(n, "unit")
    pre_sym = check_symplecticity(om_unit)
    Cn = cayley_np(om_unit, dt)
    map_struct = check_map_structure(Cn)
    time_sym = check_time_symmetry(om_unit, dt)
    cond_info = cayley_conditioning(om_unit, dt)
    expected_angle = 2.0 * math.atan(dt / 2.0)

    per_seed = []
    saved_arrays: Dict[str, np.ndarray] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)
        cl = build_clutch(cls, n, dt, mode="unit", seed=seed)

        # Single-step map check against numpy Cayley
        with torch.no_grad():
            po, qo, gate_val = cl(
                torch.from_numpy(z0[:n]).reshape(1, n),
                torch.from_numpy(z0[n:]).reshape(1, n),
            )
        got = np.concatenate([po.reshape(n).numpy(), qo.reshape(n).numpy()])
        map_err = float(np.max(np.abs(got - Cn @ z0)))

        # Main run: vendored clutch
        p_c, q_c, c_err = run_clutch(cl, z0, dt, steps, K, lam=0.0)
        m_c, arr_c = compute_trajectory_metrics(p_c, q_c, K, 0.0, dt, clutch_norm_rel_err=c_err, include_series=(seed == seeds[0]))

        # Positive control: exact flow at dt/100
        p_pos, q_pos = run_exact_linear(z0, dt, steps, substeps=100)
        m_pos, _ = compute_trajectory_metrics(p_pos, q_pos, K, 0.0, dt, include_series=False)

        # Negative control: explicit Euler (must fail!)
        p_neg, q_neg = run_euler(z0, dt, steps, K, lam=0.0)
        m_neg, _ = compute_trajectory_metrics(p_neg, q_neg, K, 0.0, dt, include_series=False)

        if seed == seeds[0]:
            for k, v in arr_c.items():
                saved_arrays[f"seed{seed}_clutch_{k}"] = v

        ang_ref = np.array([math.cos(expected_angle), -math.sin(expected_angle), math.sin(expected_angle), math.cos(expected_angle)])
        ang_got = Cn[np.ix_([0, n], [0, n])].reshape(4)
        ang_err = float(np.max(np.abs(ang_ref - ang_got)))

        n_rel = m_c["norm2"]["max_rel_err"]
        pos_rel = m_pos["norm2"]["max_rel_err"]
        neg_rel = m_neg["norm2"]["max_rel_err"]

        per_seed.append({
            "seed": seed,
            "map_err": map_err,
            "angle_err": ang_err,
            "gate_k": float(gate_val),
            "clutch": m_c,
            "positive_control_exact_dt100": m_pos,
            "negative_control_euler": m_neg,
            "g1_pass": bool(n_rel is not None and n_rel <= NORM_TOL_A1),
            "pos_pass": bool(pos_rel is not None and pos_rel <= NORM_TOL_A1),
            "neg_fail": bool(neg_rel is None or neg_rel > NORM_TOL_A1),
        })
        log(f"  A1 seed {seed}: norm_rel={n_rel:.3e} map={map_err:.3e} pos={pos_rel:.3e} neg={'inf' if neg_rel is None else f'{neg_rel:.3e}'}")

    metrics_path = out_dir / "metrics.npz"
    np.savez_compressed(metrics_path, **saved_arrays)

    g1_max = max((p["clutch"]["norm2"]["max_rel_err"] or float("inf")) for p in per_seed)
    g1_ok = all(p["g1_pass"] for p in per_seed)
    pos_ok = all(p["pos_pass"] for p in per_seed)
    neg_ok = all(p["neg_fail"] for p in per_seed)
    g7_ok = pos_ok and neg_ok

    gates = {
        "G1": {
            "outcome": "PASS" if (g1_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "max_rel_norm2_err",
            "value": g1_max,
            "threshold": NORM_TOL_A1,
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_max_rel_norm2_err",
            "value": max((p["positive_control_exact_dt100"]["norm2"]["max_rel_err"] or float("inf")) for p in per_seed),
            "threshold": NORM_TOL_A1,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_euler_failed_as_expected",
            "value": sum(1 for p in per_seed if p["neg_fail"]) / len(per_seed),
            "threshold": 1.0,
            "control": "negative",
        },
    }
    return {
        "arm": "A1",
        "symplecticity_precondition": pre_sym,
        "map_structure": map_struct,
        "time_symmetry": time_sym,
        "conditioning": cond_info,
        "note": (
            "norm2 tests orthogonality on so(2n), not symplecticity (Iserles et al. 2000). "
            "map_structure.symplectic_form_err directly measures ||M^T J M - J|| (Sanz-Serna 1992). "
            "For linear problems Cayley(J) coincides with implicit midpoint (Dieci et al. 1994); "
            "only A2's quartic term separates them."
        ),
        "per_seed": per_seed,
        "gates": gates,
        "metrics_npz": metrics_path.name,
        "metrics_npz_sha256": sha256_file(metrics_path),
    }


# ----------------------------------------------------------------------------
# Arm A2 — nonlinear against references, with controls
# ----------------------------------------------------------------------------
def run_arm_a2(cls, seeds: List[int], n: int, dt_list: List[float], steps: int, lam: float, out_dir: Path, log) -> Dict[str, Any]:
    K = build_K_a2(n)
    om_unit = omega_matrix(n, "unit")
    pre_unit = check_symplecticity(om_unit)
    om_skew0 = omega_matrix(n, "skew", seed=seeds[0])
    pre_skew = check_symplecticity(om_skew0)
    time_sym = check_time_symmetry(om_unit, dt_list[0])
    # Direct symplectic 2-form check on the nonlinear kick-clutch-kick tangent map (Sanz-Serna 1992)
    z_probe = np.random.default_rng(seeds[0]).normal(size=2 * n)
    J_unit = kick_clutch_kick_jacobian(om_unit, dt_list[0], K, lam, z_probe)
    J_skew = kick_clutch_kick_jacobian(om_skew0, dt_list[0], K, lam, z_probe)
    tangent_struct_unit = check_map_structure(J_unit)
    tangent_struct_skew = check_map_structure(J_skew)

    per_dt: Dict[str, Any] = {}
    saved_arrays: Dict[str, np.ndarray] = {}

    for dt in dt_list:
        dt_key = f"{dt:g}"
        per_seed = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            z0 = rng.normal(size=2 * n)
            cl_unit = build_clutch(cls, n, dt, mode="unit", seed=seed)
            cl_skew = build_clutch(cls, n, dt, mode="skew", seed=seed)

            p_c, q_c, c_err = run_clutch(cl_unit, z0, dt, steps, K, lam)
            m_c, arr_c = compute_trajectory_metrics(p_c, q_c, K, lam, dt, clutch_norm_rel_err=c_err, include_series=(seed == seeds[0] and dt == dt_list[0]))

            p_m, q_m, m_conv = run_midpoint(z0, dt, steps, K, lam)
            m_m, _ = compute_trajectory_metrics(p_m, q_m, K, lam, dt, include_series=False)
            m_m["converged"] = m_conv

            p_v, q_v = run_verlet(z0, dt, steps, K, lam)
            m_v, _ = compute_trajectory_metrics(p_v, q_v, K, lam, dt, include_series=False)

            # Positive control (protocol v2 line 96): same splitting, generic seeded skew generator
            p_pos, q_pos, pos_c_err = run_clutch(cl_skew, z0, dt, steps, K, lam)
            m_pos, _ = compute_trajectory_metrics(p_pos, q_pos, K, lam, dt, clutch_norm_rel_err=pos_c_err, include_series=False)

            # Negative control: explicit Euler (must show secular drift)
            p_neg, q_neg = run_euler(z0, dt, steps, K, lam)
            m_neg, _ = compute_trajectory_metrics(p_neg, q_neg, K, lam, dt, include_series=False)

            if seed == seeds[0] and dt == dt_list[0]:
                for k, v in arr_c.items():
                    saved_arrays[f"seed{seed}_dt{dt_key}_clutch_{k}"] = v

            c_e_rel = m_c["energy_full"]["max_rel_err"]
            c_e_slope = m_c["energy_full"]["drift_slope"]
            c_n_err = m_c["clutch_step_norm"]["max_rel_err"]
            skew_n_err = m_pos["clutch_step_norm"]["max_rel_err"]
            skew_e_rel = m_pos["energy_full"]["max_rel_err"]
            neg_e_rel = m_neg["energy_full"]["max_rel_err"]
            neg_e_slope = m_neg["energy_full"]["drift_slope"]
            v_e_rel = m_v["energy_full"]["max_rel_err"]
            mp_e_rel = m_m["energy_full"]["max_rel_err"]

            # Negative control (Euler) must fail (blow up or >10x clutch energy error / clear upward drift)
            neg_failed = bool(
                not m_neg["finite"]
                or neg_e_rel is None
                or (c_e_rel is not None and neg_e_rel > 10.0 * max(c_e_rel, 1e-12))
                or (neg_e_slope is not None and neg_e_slope > 1e-3)
            )
            # Positive control (Verlet, known symplectic reference): finite & bounded energy
            pos_passed = bool(
                m_v["finite"]
                and v_e_rel is not None
                and v_e_rel <= 1e-2
            )
            # Protocol v2 generic skew generator: preserves clutch-step norm2 where finite,
            # but is NOT Hamiltonian (J*Omega asymmetric), so energy MUST degrade/diverge!
            skew_energy_failed = bool(
                (not m_pos["finite"])
                or skew_e_rel is None
                or (c_e_rel is not None and skew_e_rel > 10.0 * max(c_e_rel, 1e-12))
            )

            per_seed.append({
                "seed": seed,
                "clutch": m_c,
                "midpoint": m_m,
                "verlet": m_v,
                "control_skew": m_pos,
                "negative_control_euler": m_neg,
                "pos_pass": pos_passed,
                "neg_fail": neg_failed,
                "skew_energy_failed": skew_energy_failed,
            })

            def _fmt(v: Optional[float]) -> str:
                return "None" if v is None else f"{v:.3e}"

            log(
                f"  A2 dt={dt_key} seed {seed}: "
                f"clutch_E={_fmt(c_e_rel)} (slope={_fmt(c_e_slope)}, norm_step={_fmt(c_n_err)}) "
                f"| mid={_fmt(mp_e_rel)} | verlet={_fmt(v_e_rel)} "
                f"| skew_norm={_fmt(skew_n_err)} skew_E={_fmt(skew_e_rel)} "
                f"| neg_euler={_fmt(neg_e_rel)}"
            )
        per_dt[dt_key] = per_seed

    metrics_path = out_dir / "metrics.npz"
    np.savez_compressed(metrics_path, **saved_arrays)

    # Gate G2: bounded / non-growing error at the finest/primary dt (first dt in list)
    primary_runs = per_dt[f"{dt_list[0]:g}"]
    # Check both clutch-step norm2 conservation AND full Hamiltonian energy boundedness
    clutch_norm_max = max((p["clutch"]["clutch_step_norm"]["max_rel_err"] or float("inf")) for p in primary_runs)
    energy_bounded = all(
        p["clutch"]["finite"]
        and p["clutch"]["energy_full"]["max_rel_err"] is not None
        and p["verlet"]["energy_full"]["max_rel_err"] is not None
        and p["clutch"]["energy_full"]["max_rel_err"] <= 5.0 * max(p["verlet"]["energy_full"]["max_rel_err"], 1e-12)
        and (p["clutch"]["energy_full"]["drift_slope"] or 0.0) * (steps * dt_list[0]) <= 0.1 * max(p["clutch"]["energy_full"]["max_abs_err"] or 0.0, 1e-12)
        for p in primary_runs
    )
    norm2_runmax_slopes = [p["clutch"]["norm2"]["drift_slope"] for p in primary_runs if p["clutch"]["norm2"]["drift_slope"] is not None]
    energy_runmax_slopes = [p["clutch"]["energy_full"]["drift_slope"] for p in primary_runs if p["clutch"]["energy_full"]["drift_slope"] is not None]

    # Gate G3: order estimate from slope of log(max_abs_energy_err) vs log(dt)
    orders_per_seed = []
    if len(dt_list) >= 2:
        dts_arr = np.array(dt_list, dtype=np.float64)
        log_dt = np.log(dts_arr)
        for idx, seed in enumerate(seeds):
            errs = []
            for dt in dt_list:
                e = per_dt[f"{dt:g}"][idx]["clutch"]["energy_full"]["max_abs_err"]
                errs.append(e if e is not None and e > 0 else float("nan"))
            errs_arr = np.array(errs, dtype=np.float64)
            if np.all(np.isfinite(errs_arr)):
                slope, _ = np.polyfit(log_dt, np.log(errs_arr), 1)
                orders_per_seed.append(float(slope))
            else:
                orders_per_seed.append(float("nan"))
    valid_orders = [o for o in orders_per_seed if math.isfinite(o)]
    order_mean = float(np.mean(valid_orders)) if valid_orders else None
    order_std = float(np.std(valid_orders)) if valid_orders else None

    pos_ok = all(p["pos_pass"] for dt_runs in per_dt.values() for p in dt_runs)
    neg_ok = all(p["neg_fail"] for dt_runs in per_dt.values() for p in dt_runs)
    skew_energy_ok = all(p["skew_energy_failed"] for dt_runs in per_dt.values() for p in dt_runs)
    g7_ok = pos_ok and neg_ok

    g2_ok = bool(energy_bounded and clutch_norm_max <= NORM_TOL_A1)
    g3_ok = bool(order_mean is not None and ORDER_LOW <= order_mean <= ORDER_HIGH)
    g3_valid = bool(g7_ok and time_sym["is_palindromic"] and order_mean is not None)

    gates = {
        "G2": {
            "outcome": "PASS" if (g2_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "clutch_step_norm_max_rel_err_and_energy_bounded",
            "value": clutch_norm_max,
            "energy_full_runmax_slope_median": float(np.median(energy_runmax_slopes)) if energy_runmax_slopes else None,
            "norm2_runmax_slope_median": float(np.median(norm2_runmax_slopes)) if norm2_runmax_slopes else None,
            "control": "main",
        },
        "G3": {
            "outcome": (
                "INCONCLUSIVE" if not g3_valid
                else ("PASS" if g3_ok else "FAIL")
            ),
            "metric": "order_estimate",
            "value": order_mean,
            "std": order_std,
            "expected_range": [ORDER_LOW, ORDER_HIGH],
            "is_palindromic": time_sym["is_palindromic"],
            "reversibility_err": time_sym["reversibility_err"],
            "direct_symplectic_form_err": tangent_struct_unit["symplectic_form_err"],
            "note": (
                "order 2 is necessary, not sufficient for symplecticity (Sanz-Serna 1992); "
                "conditioned on time symmetry (Iserles 2001)"
            ),
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_verlet_bounded_fraction",
            "value": sum(1 for dt_runs in per_dt.values() for p in dt_runs if p["pos_pass"]) / (len(per_dt) * len(seeds)),
            "threshold": 1.0,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_euler_failed_as_expected",
            "value": sum(1 for dt_runs in per_dt.values() for p in dt_runs if p["neg_fail"]) / (len(per_dt) * len(seeds)),
            "threshold": 1.0,
            "control": "negative",
        },
        "G7_skew_ctrl": {
            "outcome": "PASS" if skew_energy_ok else "FAIL",
            "metric": "non_hamiltonian_skew_energy_failed_as_expected",
            "value": sum(1 for dt_runs in per_dt.values() for p in dt_runs if p["skew_energy_failed"]) / (len(per_dt) * len(seeds)),
            "threshold": 1.0,
            "control": "negative_skew",
            "note": (
                "Generic seeded skew Omega is orthogonal (preserves norm2 during clutch step "
                "where finite) but NOT Hamiltonian (J*Omega asymmetric); energy diverges as expected."
            ),
        },
    }
    return {
        "arm": "A2",
        "K": K.tolist(),
        "symplecticity_precondition_unit": pre_unit,
        "symplecticity_precondition_skew_ctrl": pre_skew,
        "time_symmetry": time_sym,
        "tangent_map_structure_unit": tangent_struct_unit,
        "tangent_map_structure_skew_ctrl": tangent_struct_skew,
        "order_per_seed": orders_per_seed,
        "per_dt": per_dt,
        "gates": gates,
        "metrics_npz": metrics_path.name,
        "metrics_npz_sha256": sha256_file(metrics_path),
        "note": (
            "In kick-clutch-kick splitting for coupled oscillators, the clutch step "
            "exactly conserves norm2 (||z||^2) to rounding level, while the full coupled "
            "step conserves the modified Hamiltonian energy_full (bounded O(dt^2) oscillation). "
            "Direct symplectic 2-form error ||M^T J M - J|| is reported separately from order."
        ),
    }


# ----------------------------------------------------------------------------
# Arm A3 — stiff and near-degenerate, with controls
# ----------------------------------------------------------------------------
def run_arm_a3(cls, seeds: List[int], n: int, dt: float, steps: int, lam: float, out_dir: Path, log) -> Dict[str, Any]:
    kappa = 100.0
    gap = 1e-6
    K = build_K_stiff_gap(n, kappa=kappa, gap=gap)
    max_eig = float(np.max(np.linalg.eigvalsh(K)))
    max_omega = math.sqrt(max(max_eig, 1.0))
    n_sub = max(2, int(math.ceil(max_omega * dt / 0.05)))
    dt_neg = 10.0 * dt
    eigs = np.sort(np.linalg.eigvalsh(K))

    per_seed = []
    saved_arrays: Dict[str, np.ndarray] = {}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        z0 = rng.normal(size=2 * n)

        cl_unreg = build_clutch(cls, n, dt, mode="unit", seed=seed)
        cl_reg = build_clutch(cls, n, dt / n_sub, mode="unit", seed=seed)
        cl_neg = build_clutch(cls, n, dt_neg, mode="unit", seed=seed)

        # Unregularized
        p_cu, q_cu, c_cu = run_clutch(cl_unreg, z0, dt, steps, K, lam, substeps=1)
        m_cu, _ = compute_trajectory_metrics(p_cu, q_cu, K, lam, dt, clutch_norm_rel_err=c_cu, include_series=False)

        p_vu, q_vu = run_verlet(z0, dt, steps, K, lam, substeps=1)
        m_vu, _ = compute_trajectory_metrics(p_vu, q_vu, K, lam, dt, include_series=False)

        p_mu, q_mu, mu_conv = run_midpoint(z0, dt, steps, K, lam)
        m_mu, _ = compute_trajectory_metrics(p_mu, q_mu, K, lam, dt, include_series=False)
        m_mu["converged"] = mu_conv

        # Regularized (positive control)
        p_cr, q_cr, c_cr = run_clutch(cl_reg, z0, dt, steps, K, lam, substeps=n_sub)
        m_cr, arr_cr = compute_trajectory_metrics(p_cr, q_cr, K, lam, dt, clutch_norm_rel_err=c_cr, include_series=(seed == seeds[0]))

        p_vr, q_vr = run_verlet(z0, dt, steps, K, lam, substeps=n_sub)
        m_vr, _ = compute_trajectory_metrics(p_vr, q_vr, K, lam, dt, include_series=False)

        # Negative control: dt forced 10x too large (must fail!)
        p_neg, q_neg, c_neg = run_clutch(cl_neg, z0, dt_neg, max(steps // 10, 500), K, lam, substeps=1)
        m_neg, _ = compute_trajectory_metrics(p_neg, q_neg, K, lam, dt_neg, clutch_norm_rel_err=c_neg, include_series=False)

        if seed == seeds[0]:
            for k, v in arr_cr.items():
                saved_arrays[f"seed{seed}_clutch_reg_{k}"] = v

        cr_e = m_cr["energy_full"]["max_rel_err"]
        vr_e = m_vr["energy_full"]["max_rel_err"]
        cu_e = m_cu["energy_full"]["max_rel_err"]
        vu_e = m_vu["energy_full"]["max_rel_err"]
        neg_e = m_neg["energy_full"]["max_rel_err"]

        within_2x = bool(
            cr_e is not None and vr_e is not None
            and cr_e <= 2.0 * max(vr_e, 1e-12) + 1e-8
        )
        pos_pass = bool(m_cr["finite"] and cr_e is not None and cr_e <= 1e-2)
        neg_fail = bool((not m_neg["finite"]) or neg_e is None or neg_e > 1e-1)
        unreg_stepping_fail = bool((not m_cu["finite"]) or (cu_e is not None and cu_e > 1e-2))

        per_seed.append({
            "seed": seed,
            "clutch_unreg": m_cu,
            "verlet_unreg": m_vu,
            "midpoint_unreg": m_mu,
            "clutch_reg": m_cr,
            "verlet_reg": m_vr,
            "negative_control_dt10x": m_neg,
            "within_2x_verlet": within_2x,
            "unreg_stepping_failure": unreg_stepping_fail,
            "pos_pass": pos_pass,
            "neg_fail": neg_fail,
        })
        log(
            f"  A3 seed {seed}: reg clutch={cr_e:.3e} verlet={vr_e:.3e} (<=2x:{within_2x}) "
            f"| unreg clutch={'inf' if cu_e is None else f'{cu_e:.2e}'} verlet={'inf' if vu_e is None else f'{vu_e:.2e}'} "
            f"| neg_10x={'inf' if neg_e is None else f'{neg_e:.2e}'}"
        )

    metrics_path = out_dir / "metrics.npz"
    np.savez_compressed(metrics_path, **saved_arrays)

    pos_ok = all(p["pos_pass"] for p in per_seed)
    neg_ok = all(p["neg_fail"] for p in per_seed)
    g7_ok = pos_ok and neg_ok
    g4_ok = all(p["pos_pass"] and p["within_2x_verlet"] for p in per_seed)

    gates = {
        "G4": {
            "outcome": "PASS" if (g4_ok and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "reg_max_rel_energy_err_within_2x_verlet",
            "value": max((p["clutch_reg"]["energy_full"]["max_rel_err"] or float("inf")) for p in per_seed),
            "substeps": n_sub,
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_regularized_max_rel_energy_err",
            "value": max((p["clutch_reg"]["energy_full"]["max_rel_err"] or float("inf")) for p in per_seed),
            "threshold": 1e-2,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_dt10x_failed_as_expected",
            "value": sum(1 for p in per_seed if p["neg_fail"]) / len(per_seed),
            "threshold": 1.0,
            "control": "negative",
        },
    }
    return {
        "arm": "A3",
        "kappa": kappa,
        "gap": gap,
        "eigenvalues": eigs.tolist(),
        "achieved_min_gap": float(np.min(np.diff(eigs))) if eigs.size >= 2 else None,
        "cond_K": float(np.linalg.cond(K)),
        "conditioning_unreg": cayley_conditioning(omega_matrix(n, "unit"), dt),
        "conditioning_reg": cayley_conditioning(omega_matrix(n, "unit"), dt / n_sub),
        "regularization_type": "uniform_fixed_substepping_from_max_eigenvalue_of_K",
        "regularization_note": (
            "Uniform fixed substepping preserves symplecticity at n_sub x cost. "
            "Not a potential-only adaptive step (Preto & Tremaine 1999)."
        ),
        "substeps": n_sub,
        "per_seed": per_seed,
        "gates": gates,
        "metrics_npz": metrics_path.name,
        "metrics_npz_sha256": sha256_file(metrics_path),
    }


# ----------------------------------------------------------------------------
# Arm A4 — kernel parity
# ----------------------------------------------------------------------------
def run_arm_a4(n: int, dt: float, out_dir: Path, backend: str, log) -> Dict[str, Any]:
    om = omega_matrix(n, "unit")
    Cn = cayley_np(om, dt)
    rng = np.random.default_rng(4242)
    Z = rng.normal(size=(256, 2 * n))
    Z_ref = Z @ Cn.T

    # Positive control: numpy against numpy
    Z_pos = Z @ cayley_np(om, dt).T
    pos_err = float(np.max(np.abs(Z_pos - Z_ref)))
    pos_ok = bool(pos_err <= KERNEL_TOL)

    # Negative control: sign of dt flipped (must disagree)
    Z_neg = Z @ cayley_np(om, -dt).T
    neg_err = float(np.max(np.abs(Z_neg - Z_ref)))
    neg_ok = bool(neg_err > KERNEL_TOL)

    log(f"  A4 controls: pos_err={pos_err:.3e} (pass={pos_ok}) | neg_err={neg_err:.3e} (fail_as_expected={neg_ok})")

    cuda_ok = bool(torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
    fn = None
    load_err = None
    try:
        from clutch.cuda_clutch_op import fused_cayley_solve_batched as _fn  # type: ignore
        fn = _fn
    except Exception as exc:  # noqa: BLE001
        load_err = repr(exc)

    if fn is None or (backend == "gpu" and not cuda_ok):
        status = "BLOCKED"
        log(f"  A4 BLOCKED: kernel={load_err or 'present'}, cuda={cuda_ok} ({device_name})")
        gates = {
            "G5": {
                "outcome": "INCONCLUSIVE",
                "status": "BLOCKED",
                "metric": "max_abs_diff_kernel_vs_numpy",
                "value": None,
                "reason": load_err if fn is None else "CUDA not available",
                "control": "main",
            },
            "G7_pos": {
                "outcome": "PASS" if pos_ok else "FAIL",
                "metric": "pos_numpy_vs_numpy_max_abs_diff",
                "value": pos_err,
                "threshold": KERNEL_TOL,
                "control": "positive",
            },
            "G7_neg": {
                "outcome": "PASS" if neg_ok else "FAIL",
                "metric": "neg_flipped_dt_max_abs_diff",
                "value": neg_err,
                "threshold": KERNEL_TOL,
                "control": "negative",
            },
        }
        return {
            "arm": "A4",
            "status": status,
            "cuda_available": cuda_ok,
            "device": device_name,
            "contract": "clutch.cuda_clutch_op.fused_cayley_solve_batched(z, omega, dt)",
            "kernel_resolved": False,
            "resolution_error": load_err,
            "positive_control_numpy_vs_numpy": {"max_abs_diff": pos_err, "pass": pos_ok},
            "negative_control_flipped_dt": {"max_abs_diff": neg_err, "failed_as_expected": neg_ok},
            "gates": gates,
        }

    # If kernel exists and CUDA is available, run parity check
    dev = torch.device("cuda" if cuda_ok else "cpu")
    zt = torch.tensor(Z, dtype=torch.float64, device=dev)
    ot = torch.tensor(om, dtype=torch.float64, device=dev)
    with torch.no_grad():
        out = fn(zt, ot, float(dt))
    got = out.detach().to(torch.float64).cpu().numpy()
    max_abs = float(np.max(np.abs(got - Z_ref)))
    g5_ok = bool(max_abs <= KERNEL_TOL)
    gates = {
        "G5": {
            "outcome": "PASS" if (g5_ok and pos_ok and neg_ok) else ("INCONCLUSIVE" if not (pos_ok and neg_ok) else "FAIL"),
            "metric": "max_abs_diff_kernel_vs_numpy",
            "value": max_abs,
            "threshold": KERNEL_TOL,
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "pos_numpy_vs_numpy_max_abs_diff",
            "value": pos_err,
            "threshold": KERNEL_TOL,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "neg_flipped_dt_max_abs_diff",
            "value": neg_err,
            "threshold": KERNEL_TOL,
            "control": "negative",
        },
    }
    return {
        "arm": "A4",
        "status": "COMPLETE",
        "cuda_available": cuda_ok,
        "device": device_name,
        "kernel_resolved": True,
        "max_abs_diff": max_abs,
        "gates": gates,
    }


# ----------------------------------------------------------------------------
# Arm A5 — boundary map (10 x 10 grid, 3 seeds = 300 runs)
# ----------------------------------------------------------------------------
def run_arm_a5(cls, seeds: List[int], n: int, dt: float, steps: int, lam: float, out_dir: Path, log) -> Dict[str, Any]:
    kappas = np.geomspace(1e-3, 1e3, 10)
    gaps = np.geomspace(1e-8, 1e-1, 10)

    cells_dir = out_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    cells = []
    boundary_points = []

    for ik, kappa in enumerate(kappas):
        kappa_f = float(kappa)
        row_statuses = []
        for ig, gap in enumerate(gaps):
            gap_f = float(gap)
            K = build_K_stiff_gap(n, kappa=kappa_f, gap=gap_f)
            seed_outcomes = []
            seed_records = []
            for seed in seeds:
                rng = np.random.default_rng(1000 * ik + 100 * ig + seed)
                z0 = rng.normal(size=2 * n)
                cl = build_clutch(cls, n, dt, mode="unit", seed=seed)

                p_c, q_c, c_err = run_clutch(cl, z0, dt, steps, K, lam)
                m_c, _ = compute_trajectory_metrics(p_c, q_c, K, lam, dt, clutch_norm_rel_err=c_err, include_series=False)

                p_v, q_v = run_verlet(z0, dt, steps, K, lam)
                m_v, _ = compute_trajectory_metrics(p_v, q_v, K, lam, dt, include_series=False)

                e_c = m_c["energy_full"]["max_rel_err"]
                e_v = m_v["energy_full"]["max_rel_err"]
                if not m_c["finite"] or e_c is None:
                    status = "fail"
                elif e_c <= 5e-2 and (e_v is None or e_c <= 2.0 * max(e_v, 1e-12) + 1e-8):
                    status = "pass"
                elif e_c <= 1.0:
                    status = "degrade"
                else:
                    status = "fail"

                seed_outcomes.append(status)
                seed_records.append({
                    "seed": seed,
                    "status": status,
                    "clutch_energy_max_rel": e_c,
                    "verlet_energy_max_rel": e_v,
                    "clutch_norm_step_max_rel": m_c["clutch_step_norm"]["max_rel_err"],
                    "finite": m_c["finite"],
                })

            if all(s == "pass" for s in seed_outcomes):
                cell_status = "pass"
            elif any(s == "fail" for s in seed_outcomes):
                cell_status = "fail"
            else:
                cell_status = "degrade"

            cond_info = cayley_conditioning(omega_matrix(n, "unit"), dt)
            cell_payload = {
                "ik": ik, "ig": ig,
                "kappa": kappa_f, "gap": gap_f,
                "cond_K": float(np.linalg.cond(K)),
                "cond_lhs": cond_info["cond_lhs"],
                "min_dist_to_minus_one": cond_info["min_dist_to_minus_one"],
                "status": cell_status,
                "runs": seed_records,
            }
            cell_path = cells_dir / f"cell_{ik:02d}_{ig:02d}.json"
            cell_sha = write_json(cell_path, cell_payload)
            cell_payload["artifact"] = f"cells/{cell_path.name}"
            cell_payload["artifact_sha256"] = cell_sha
            cells.append(cell_payload)
            row_statuses.append(cell_status)
        log(f"  A5 kappa={kappa_f:.3e}: " + " ".join(s[0].upper() for s in row_statuses))

    # Corner controls
    corner_indices = [(0, 0), (0, 9), (9, 0), (9, 9)]
    corners = []
    for ik, ig in corner_indices:
        kappa_f, gap_f = float(kappas[ik]), float(gaps[ig])
        K = build_K_stiff_gap(n, kappa=kappa_f, gap=gap_f)
        max_eig = float(np.max(np.linalg.eigvalsh(K)))
        n_sub = max(2, int(math.ceil(math.sqrt(max(max_eig, 1.0)) * dt / 0.05)))
        rng = np.random.default_rng(9000 + ik * 10 + ig)
        z0 = rng.normal(size=2 * n)
        cl_pos = build_clutch(cls, n, dt / n_sub, mode="unit", seed=0)
        p_pos, q_pos, c_pos = run_clutch(cl_pos, z0, dt, steps, K, lam, substeps=n_sub)
        m_pos, _ = compute_trajectory_metrics(p_pos, q_pos, K, lam, dt, clutch_norm_rel_err=c_pos, include_series=False)
        p_neg, q_neg = run_euler(z0, 10.0 * dt, max(steps // 10, 200), K, lam)
        m_neg, _ = compute_trajectory_metrics(p_neg, q_neg, K, lam, 10.0 * dt, include_series=False)
        pos_e = m_pos["energy_full"]["max_rel_err"]
        neg_e = m_neg["energy_full"]["max_rel_err"]
        corners.append({
            "kappa": kappa_f, "gap": gap_f,
            "pos_substeps": n_sub,
            "pos_energy_max_rel": pos_e,
            "pos_pass": bool(m_pos["finite"] and pos_e is not None and pos_e <= 5e-2),
            "neg_energy_max_rel": neg_e,
            "neg_fail": bool((not m_neg["finite"]) or neg_e is None or neg_e > 1e-1),
        })

    # Fit boundary curve: for each gap, find highest kappa with status == "pass" (or transition midpoint)
    for ig, gap in enumerate(gaps):
        col = [c for c in cells if c["ig"] == ig]
        col.sort(key=lambda c: c["kappa"])
        pass_k = [c["kappa"] for c in col if c["status"] == "pass"]
        nonpass_k = [c["kappa"] for c in col if c["status"] != "pass"]
        if pass_k and nonpass_k:
            k_lo = max(pass_k)
            k_hi = min(k for k in nonpass_k if k > k_lo) if any(k > k_lo for k in nonpass_k) else max(nonpass_k)
            k_mid = math.sqrt(k_lo * k_hi)
            boundary_points.append({"gap": float(gap), "log10_gap": math.log10(float(gap)), "log10_kappa_crit": math.log10(k_mid)})

    if len(boundary_points) >= 2:
        x = np.array([b["log10_gap"] for b in boundary_points], dtype=np.float64)
        y = np.array([b["log10_kappa_crit"] for b in boundary_points], dtype=np.float64)
        coef, cov = np.polyfit(x, y, 1, cov=True)
        fit = {
            "model": "log10(kappa_crit) = slope * log10(gap) + intercept",
            "slope": float(coef[0]),
            "slope_stderr": float(math.sqrt(max(cov[0, 0], 0.0))),
            "intercept": float(coef[1]),
            "intercept_stderr": float(math.sqrt(max(cov[1, 1], 0.0))),
            "n_points": len(boundary_points),
            "points": boundary_points,
        }
    else:
        fit = {
            "model": "log10(kappa_crit) = slope * log10(gap) + intercept",
            "slope": None,
            "intercept": None,
            "n_points": len(boundary_points),
            "points": boundary_points,
            "reason": "fewer than 2 transition points found on the grid",
        }

    # Save boundary_map.csv
    bmap_csv = out_dir / "boundary_map.csv"
    with open(bmap_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=[
                "ik", "ig", "kappa", "gap", "cond_K", "cond_lhs",
                "min_dist_to_minus_one", "status", "artifact", "artifact_sha256",
            ],
        )
        w.writeheader()
        for c in cells:
            w.writerow({
                k: c[k]
                for k in [
                    "ik", "ig", "kappa", "gap", "cond_K", "cond_lhs",
                    "min_dist_to_minus_one", "status", "artifact", "artifact_sha256",
                ]
            })

    all_hashed = all(bool(c.get("artifact_sha256")) for c in cells) and len(cells) == 100
    pos_ok = all(c["pos_pass"] for c in corners)
    neg_ok = all(c["neg_fail"] for c in corners)
    g7_ok = pos_ok and neg_ok

    gates = {
        "G6": {
            "outcome": "PASS" if (all_hashed and g7_ok) else ("INCONCLUSIVE" if not g7_ok else "FAIL"),
            "metric": "grid_cells_completed_with_hash",
            "value": len(cells),
            "expected": 100,
            "boundary_n_points": len(boundary_points),
            "control": "main",
        },
        "G7_pos": {
            "outcome": "PASS" if pos_ok else "FAIL",
            "metric": "corner_pos_controls_passed",
            "value": sum(1 for c in corners if c["pos_pass"]) / len(corners),
            "threshold": 1.0,
            "control": "positive",
        },
        "G7_neg": {
            "outcome": "PASS" if neg_ok else "FAIL",
            "metric": "corner_neg_controls_failed_as_expected",
            "value": sum(1 for c in corners if c["neg_fail"]) / len(corners),
            "threshold": 1.0,
            "control": "negative",
        },
    }
    return {
        "arm": "A5",
        "kappas": kappas.tolist(),
        "gaps": gaps.tolist(),
        "cells": cells,
        "boundary_fit": fit,
        "corner_controls": corners,
        "boundary_map_csv": bmap_csv.name,
        "boundary_map_csv_sha256": sha256_file(bmap_csv),
        "gates": gates,
    }


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Exetasis Peira protocol v2 harness")
    ap.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4", "A5", "a1", "a2", "a3", "a4", "a5"])
    ap.add_argument("--out", required=True, help="Output directory for run artifacts")
    ap.add_argument("--seeds", default=None, help="Seed range, e.g. 0-9 or 0-2")
    ap.add_argument("--dt", default=None, help="Step size(s), comma-separated")
    ap.add_argument("--steps", type=int, default=None, help="Override step count (recorded in settings.json)")
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM, help="Oscillator count n (joint state dim = 2n)")
    ap.add_argument("--lam", type=float, default=DEFAULT_LAM, help="Quartic potential coupling")
    ap.add_argument("--backend", default="gpu", choices=["cpu", "gpu"], help="A4 backend")
    args = ap.parse_args(argv)

    arm = args.arm.upper()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    logf = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    try:
        seeds_spec = args.seeds if args.seeds is not None else ("0-2" if arm == "A5" else "0-9")
        seeds = parse_seeds(seeds_spec)
        dt_list = parse_dt_list(args.dt, DEFAULT_DT_SCALING if arm == "A2" else [DEFAULT_DT_SINGLE])
    except ValueError as exc:
        log(f"ERROR: {exc}")
        logf.close()
        return 3

    default_steps = {
        "A1": DEFAULT_STEPS_A1,
        "A2": DEFAULT_STEPS_A2,
        "A3": DEFAULT_STEPS_A3,
        "A4": 1,
        "A5": DEFAULT_STEPS_A5,
    }[arm]
    steps = args.steps if args.steps is not None else default_steps

    # Gate G8: verify clutch provenance hashes BEFORE any run proceeds
    g8 = verify_provenance()
    script_sha = sha256_file(Path(__file__).resolve())
    commit = git_commit(REPO_ROOT)
    cmd = exact_command()
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Freeze settings BEFORE running the arm
    settings = {
        "protocol": PROTOCOL_VERSION,
        "arm": arm,
        "frozen_before_run": True,
        "seeds": seeds,
        "dtype": "float64",
        "dim_oscillators": args.dim,
        "joint_state_dim": 2 * args.dim,
        "dt_list": dt_list,
        "steps": steps,
        "lam": args.lam,
        "backend": args.backend,
        "cosine_gate": {"gamma": DEFAULT_GAMMA, "tau": DEFAULT_TAU, "per_token_gate": False},
        "kernel_tolerance": KERNEL_TOL,
        "norm_tolerance_a1": NORM_TOL_A1,
        "order_range": [ORDER_LOW, ORDER_HIGH],
        "provenance": g8,
        "script_sha256": script_sha,
        "commit": commit,
        "command": cmd,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "started_utc": utc,
    }
    settings_path = out_dir / "settings.json"
    settings_sha = write_json(settings_path, settings)
    with open(out_dir / "settings.sha256", "w", encoding="utf-8") as fh:
        fh.write(f"{settings_sha}  settings.json\n")

    log(f"{PROTOCOL_VERSION} | arm={arm} dim={args.dim} (2n={2*args.dim}) seeds={seeds_spec} dt={dt_list} steps={steps}")
    log(f"settings_sha256 {settings_sha}")
    log(f"script_sha256   {script_sha}")
    log(f"provenance_sha256 {g8['provenance_sha256']}")
    log(f"G8 provenance check: {g8['outcome']}")

    ledger_path = out_dir / "ledger.csv"
    if g8["outcome"] != "PASS":
        g8_art = out_dir / "gate_G8.json"
        g8_sha = write_json(g8_art, g8)
        append_ledger(ledger_path, [{
            "arm": arm, "gate": "G8", "control": "integrity", "seed_set": seeds_spec,
            "outcome": "FAIL", "metric": "provenance_sha256_match", "value": 0,
            "artifact": g8_art.name, "artifact_sha256": g8_sha,
            "script_sha256": script_sha, "provenance_sha256": g8["provenance_sha256"],
            "source_commit": g8["source_commit"], "commit": commit, "command": cmd,
            "settings_sha256": settings_sha,
        }])
        log("ABORTING: Gate G8 failed.")
        logf.close()
        return 2

    cls = load_clutch()
    t0 = time.time()
    if arm == "A1":
        res = run_arm_a1(cls, seeds, args.dim, dt_list[0], steps, out_dir, log)
    elif arm == "A2":
        res = run_arm_a2(cls, seeds, args.dim, dt_list, steps, args.lam, out_dir, log)
    elif arm == "A3":
        res = run_arm_a3(cls, seeds, args.dim, dt_list[0], steps, args.lam, out_dir, log)
    elif arm == "A4":
        res = run_arm_a4(args.dim, dt_list[0], out_dir, args.backend, log)
    elif arm == "A5":
        res = run_arm_a5(cls, seeds, args.dim, dt_list[0], steps, args.lam, out_dir, log)
    else:
        logf.close()
        return 3

    elapsed = time.time() - t0
    res["elapsed_seconds"] = elapsed
    res["settings_sha256"] = settings_sha
    res["script_sha256"] = script_sha
    res["provenance_sha256"] = g8["provenance_sha256"]
    res["source_commit"] = g8["source_commit"]
    res["commit"] = commit
    res["command"] = cmd
    res["gates"]["G8"] = {
        "outcome": "PASS",
        "metric": "provenance_sha256_match",
        "value": 1,
        "control": "integrity",
    }

    results_path = out_dir / "results.json"
    results_sha = write_json(results_path, res)

    ledger_rows = []
    for gname, gdata in res["gates"].items():
        g_art = out_dir / f"gate_{gname}.json"
        g_sha = write_json(g_art, gdata)
        ledger_rows.append({
            "arm": arm,
            "gate": gname,
            "control": gdata.get("control", "main"),
            "seed_set": seeds_spec,
            "outcome": gdata["outcome"],
            "metric": gdata.get("metric", ""),
            "value": gdata.get("value", ""),
            "artifact": g_art.name,
            "artifact_sha256": g_sha,
            "script_sha256": script_sha,
            "provenance_sha256": g8["provenance_sha256"],
            "source_commit": g8["source_commit"],
            "commit": commit,
            "command": cmd,
            "settings_sha256": settings_sha,
        })
    append_ledger(ledger_path, ledger_rows)

    # Manifest of all artifacts in out_dir
    log(f"results.json sha256: {results_sha}")
    for gname, gdata in res["gates"].items():
        log(f"  gate {gname:7s}: {gdata['outcome']} ({gdata.get('metric')}={gdata.get('value')})")
    log(f"elapsed: {elapsed:.2f}s")
    logf.close()

    with open(out_dir / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(out_dir.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{sha256_file(p)}  {p.name}\n")

    if arm == "A4" and res.get("status") == "BLOCKED":
        return 4
    outcomes = [g["outcome"] for g in res["gates"].values()]
    return 0 if all(o == "PASS" for o in outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
