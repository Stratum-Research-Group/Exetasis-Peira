#!/usr/bin/env python3
"""
research_answers.py — Quantitative verification for the 5 research questions:
  Q1: Analytical derivation & verification of C ≈ 0.180 error law
  Q2: Full stiff-generator Cayley split (Omega_K middle step) vs I-split & Verlet
  Q3: Geometric properties & exact nonlinear Jacobian of adaptive per-token clutch
  Q4: Equal-cost / equal-accuracy benchmark (Verlet, I-split, Omega_K-split,
      Implicit Midpoint, Yoshida-4, Exponential-flow splitting)
  Q5: External application tests (deep-sequence gradient conditioning vs
      DissipativeClutch/RNN; stiff nonlinear FPUT-like chain at large dt)

Writes structured JSON to runs_v3/research_answers/results.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import harness as v2
from clutch.symplectic_clutch import DissipativeClutch, SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_answers"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def _omega_K(K: np.ndarray) -> np.ndarray:
    n = K.shape[0]
    Z = np.zeros((n, n), dtype=np.float64)
    I = np.eye(n, dtype=np.float64)
    return np.block([[Z, -K], [I, Z]])


def _omega_J(n: int) -> np.ndarray:
    return _omega_K(np.eye(n, dtype=np.float64))


def _exp_omega_K(K: np.ndarray, dt: float) -> np.ndarray:
    """Exact matrix exponential exp(dt * [[0, -K], [I, 0]]) via eigendecomposition of SPD K."""
    eigs, Q = np.linalg.eigh(K)
    w = np.sqrt(eigs)
    cw = np.diag(np.cos(w * dt))
    sw = np.diag(np.sin(w * dt))
    w_inv_sw = np.diag(np.sin(w * dt) / w)
    w_sw = np.diag(w * np.sin(w * dt))
    C11 = Q @ cw @ Q.T
    C12 = -Q @ w_sw @ Q.T
    C21 = Q @ w_inv_sw @ Q.T
    C22 = Q @ cw @ Q.T
    return np.block([[C11, C12], [C21, C22]])


def _energy(p: np.ndarray, q: np.ndarray, K: np.ndarray, lam: float) -> float:
    return 0.5 * float(np.dot(p, p) + np.dot(q, K @ q)) + 0.25 * lam * float(np.sum(q ** 4))


# ---------------------------------------------------------------------------
# Q1: Analytical derivation & numerical verification of C ≈ 0.180
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Analytical Error Law for C ≈ 0.180 ===", flush=True)
    n, kappa, gap, dsk = 6, 1e3, 1e-6, 0.52
    dt = dsk / math.sqrt(kappa)
    K = v2.build_K_stiff_gap(n, kappa=kappa, gap=gap)
    eigs, Q = np.linalg.eigh(K)
    eigs = np.sort(eigs)

    # Exact 1-mode modified stiffness: k_tilde = k * (1 - dt^2 * (k - 1) / 4)
    # Multi-mode exact upper-envelope formula for z0 = (p0, q0) in eigenbasis:
    # Let ph = Q^T p0, qh = Q^T q0.
    # For each mode j, E_j = 0.5*(ph_j^2 + k_j*qh_j^2), delta_j = dt^2*(k_j-1)/4.
    # Mode j oscillates between -delta_j * (0.5*k_j*qh_j^2) [at q_j=0]
    # and +(delta_j/(1-delta_j)) * (0.5*ph_j^2) [at p_j=0].
    # Since k_max >> 1 and z0 ~ N(0, I), E_j is dominated by 0.5*k_j*qh_j^2, so
    # max_t |H(t)-E0|/E0 ≈ (dt^2/4) * sum_j k_j*(k_j-1)*0.5*qh_j^2 / E0  (in-phase lower bound from stiffest mode).
    def analytical_mode_bound(z0: np.ndarray, eigs_arr: np.ndarray, Q_mat: np.ndarray, h: float) -> Tuple[float, float, float]:
        p0, q0 = z0[:n], z0[n:]
        ph = Q_mat.T @ p0
        qh = Q_mat.T @ q0
        E_pot_j = 0.5 * eigs_arr * (qh ** 2)
        E_kin_j = 0.5 * (ph ** 2)
        E0 = float(np.sum(E_pot_j + E_kin_j))
        delta_j = 0.25 * (h ** 2) * (eigs_arr - 1.0)
        # Single-mode amplitude for each mode j (exact from 2x2 modified Hamiltonian)
        amp_j = np.maximum(delta_j * E_pot_j, (delta_j / (1.0 - delta_j)) * E_kin_j)
        # Worst-case coherent sum (all modes hit turning point simultaneously)
        worst_coherent = float(np.sum(amp_j) / E0)
        # Stiffest-mode-only exact amplitude
        stiff_only = float(amp_j[-1] / E0)
        # First-order formula using delta_j = h^2 * k_j / 4
        lead_order = float(0.25 * (h ** 2) * np.sum(eigs_arr * E_pot_j) / E0)
        return stiff_only, worst_coherent, lead_order

    # 500 seeds matching A5_t_exponent exact distribution
    rng_seeds = list(range(500))
    stiff_C, coh_C, lead_C = [], [], []
    sim_harm_C = []
    # Also simulate exact linear I-split kick-clutch-kick (lam=0) on 100 seeds for direct check
    om_J = _omega_J(n)
    C_J = v2.cayley_np(om_J, dt)
    KmI = K - np.eye(n)
    steps_sim = int(round(10.0 / dt))

    for s in rng_seeds:
        rng = np.random.default_rng(700000 + s)
        z0 = rng.normal(size=2 * n)
        a_s, a_c, a_l = analytical_mode_bound(z0, eigs, Q, dt)
        stiff_C.append(a_s / (dsk ** 2))
        coh_C.append(a_c / (dsk ** 2))
        lead_C.append(a_l / (dsk ** 2))
        if s < 100:
            p, q = z0[:n].copy(), z0[n:].copy()
            E0 = _energy(p, q, K, 0.0)
            max_e = 0.0
            for _ in range(steps_sim):
                p -= 0.5 * dt * (KmI @ q)
                z_out = C_J @ np.concatenate([p, q])
                p, q = z_out[:n], z_out[n:]
                p -= 0.5 * dt * (KmI @ q)
                rel = abs(_energy(p, q, K, 0.0) - E0) / E0
                if rel > max_e:
                    max_e = rel
            sim_harm_C.append(max_e / (dsk ** 2))

    # Compute exact theoretical mean energy share of each mode under z0 ~ N(0, I)
    mean_E_j = 0.5 * (eigs + 1.0)
    mean_E_tot = float(np.sum(mean_E_j))
    mean_C_exact_modes = float(0.25 * np.sum((eigs * (eigs - 1.0)) * 0.5) / (kappa * mean_E_tot))
    mean_C_stiff_only = float(0.25 * (eigs[-1] - 1.0) * 0.5 / mean_E_tot)

    # Check sensitivity to initial-condition distribution (100 seeds each)
    ic_tests = {}
    for label, make_z in [
        ("isotropic_N0I (repo)", lambda r: r.normal(size=2 * n)),
        ("equipartition_energy_modes", lambda r: np.concatenate([
            Q @ r.normal(size=n),
            Q @ (r.normal(size=n) / np.sqrt(eigs)),
        ])),
        ("stiff_mode_only", lambda r: np.concatenate([np.zeros(n), Q[:, -1]])),
        ("soft_mode_only", lambda r: np.concatenate([np.zeros(n), Q[:, 0]])),
        ("kinetic_only_z_p", lambda r: np.concatenate([r.normal(size=n), np.zeros(n)])),
    ]:
        cs = []
        for s in range(100):
            r = np.random.default_rng(12345 + s)
            z0 = make_z(r)
            p, q = z0[:n].copy(), z0[n:].copy()
            E0 = _energy(p, q, K, 0.0)
            max_e = 0.0
            for _ in range(steps_sim):
                p -= 0.5 * dt * (KmI @ q)
                z_out = C_J @ np.concatenate([p, q])
                p, q = z_out[:n], z_out[n:]
                p -= 0.5 * dt * (KmI @ q)
                rel = abs(_energy(p, q, K, 0.0) - E0) / E0
                if rel > max_e:
                    max_e = rel
            cs.append(max_e / (dsk ** 2))
        arr = np.array(cs)
        ic_tests[label] = {"median_C": float(np.median(arr)), "mean_C": float(np.mean(arr)), "std_C": float(np.std(arr))}

    # Also test spectrum dependence (linear vs geometric vs degenerate high mode)
    spec_tests = {}
    for label, eig_vec in [
        ("geom_1_to_1e3_gap (repo)", eigs),
        ("all_modes_at_1e3", np.full(n, 1e3)),
        ("one_stiff_1e3_rest_1", np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1e3])),
        ("linear_1_to_1e3", np.linspace(1.0, 1e3, n)),
    ]:
        K_s = (Q * eig_vec) @ Q.T
        KmI_s = K_s - np.eye(n)
        cs = []
        pred_cs = []
        for s in range(100):
            r = np.random.default_rng(54321 + s)
            z0 = r.normal(size=2 * n)
            _, a_c, _ = analytical_mode_bound(z0, eig_vec, Q, dt)
            pred_cs.append(a_c / (dsk ** 2))
            p, q = z0[:n].copy(), z0[n:].copy()
            E0 = _energy(p, q, K_s, 0.0)
            max_e = 0.0
            for _ in range(steps_sim):
                p -= 0.5 * dt * (KmI_s @ q)
                z_out = C_J @ np.concatenate([p, q])
                p, q = z_out[:n], z_out[n:]
                p -= 0.5 * dt * (KmI_s @ q)
                rel = abs(_energy(p, q, K_s, 0.0) - E0) / E0
                if rel > max_e:
                    max_e = rel
            cs.append(max_e / (dsk ** 2))
        spec_tests[label] = {
            "sim_median_C": float(np.median(cs)),
            "sim_mean_C": float(np.mean(cs)),
            "theory_coherent_median_C": float(np.median(pred_cs)),
            "theory_coherent_mean_C": float(np.mean(pred_cs)),
        }

    # Check exact single-step prediction correlation across the 100 simulated seeds
    arr_sim = np.array(sim_harm_C)
    arr_coh = np.array(coh_C[:100])
    corr_sim_theory = float(np.corrcoef(arr_sim, arr_coh)[0, 1])

    # Theoretical single-mode limit check: exact formula C_single = 0.25 * (k-1)/k
    # for pure potential IC q0 = Q[:, -1], p0 = 0:
    c_pure_stiff_pred = 0.25 * (eigs[-1] - 1.0) / eigs[-1]

    res = {
        "eigs_K": [float(x) for x in eigs],
        "expected_energy_share_stiffest_mode": float(mean_E_j[-1] / mean_E_tot),
        "theory_mean_C_stiff_only": mean_C_stiff_only,
        "theory_mean_C_all_modes_weighted": mean_C_exact_modes,
        "theory_median_C_500seeds_stiff_only": float(np.median(stiff_C)),
        "theory_median_C_500seeds_coherent": float(np.median(coh_C)),
        "theory_median_C_500seeds_leading": float(np.median(lead_C)),
        "sim_harmonic_median_C_100seeds": float(np.median(sim_harm_C)),
        "sim_vs_theory_coherent_pearson_r": corr_sim_theory,
        "pure_stiff_mode_formula_pred": float(c_pure_stiff_pred),
        "ic_distribution_sensitivity": ic_tests,
        "spectrum_sensitivity": spec_tests,
    }
    print(f"  Eigenvalues: {[round(x, 2) for x in eigs]}")
    print(f"  Stiffest mode energy share (mean): {res['expected_energy_share_stiffest_mode']:.4f}")
    print(f"  Theory median C (500 seeds): stiff_only={res['theory_median_C_500seeds_stiff_only']:.4f}, "
          f"coherent={res['theory_median_C_500seeds_coherent']:.4f}, leading={res['theory_median_C_500seeds_leading']:.4f}")
    print(f"  Sim harmonic median C (100 seeds): {res['sim_harmonic_median_C_100seeds']:.4f} | r(sim, theory)={corr_sim_theory:.6f}")
    print(f"  Pure stiff-mode check: sim={ic_tests['stiff_mode_only']['median_C']:.6f} vs theory={c_pure_stiff_pred:.6f}")
    return res


# ---------------------------------------------------------------------------
# Q2: Full stiff-generator Cayley split (Omega_K in Cayley, only lam*q^3 kicked)
# ---------------------------------------------------------------------------
def _run_omega_K_split(z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray, float]:
    n = z0.shape[0] // 2
    p, q = z0[:n].copy(), z0[n:].copy()
    C_K = v2.cayley_np(_omega_K(K), dt)
    E0 = _energy(p, q, K, lam)
    max_rel = 0.0
    for _ in range(steps):
        if lam != 0.0:
            p -= 0.5 * dt * lam * (q ** 3)
        z = C_K @ np.concatenate([p, q])
        p, q = z[:n], z[n:]
        if lam != 0.0:
            p -= 0.5 * dt * lam * (q ** 3)
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or max(np.max(np.abs(p)), np.max(np.abs(q))) > 1e8:
            return p, q, float("inf")
        rel = abs(_energy(p, q, K, lam) - E0) / E0
        if rel > max_rel:
            max_rel = rel
    return p, q, max_rel


def _run_I_split(z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray, float]:
    n = z0.shape[0] // 2
    p, q = z0[:n].copy(), z0[n:].copy()
    KmI = K - np.eye(n)
    C_J = v2.cayley_np(_omega_J(n), dt)
    E0 = _energy(p, q, K, lam)
    max_rel = 0.0
    for _ in range(steps):
        p -= 0.5 * dt * (KmI @ q + lam * (q ** 3))
        z = C_J @ np.concatenate([p, q])
        p, q = z[:n], z[n:]
        p -= 0.5 * dt * (KmI @ q + lam * (q ** 3))
        if not (np.all(np.isfinite(p)) and np.all(np.abs(q) < 1e8)) or not np.all(np.isfinite(q)) or np.max(np.abs(p)) > 1e8:
            return p, q, float("inf")
        rel = abs(_energy(p, q, K, lam) - E0) / E0
        if rel > max_rel:
            max_rel = rel
    return p, q, max_rel


def _run_verlet_fast(z0: np.ndarray, dt: float, steps: int, K: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray, float]:
    n = z0.shape[0] // 2
    p, q = z0[:n].copy(), z0[n:].copy()
    E0 = _energy(p, q, K, lam)
    max_rel = 0.0
    for _ in range(steps):
        p -= 0.5 * dt * (K @ q + lam * (q ** 3))
        q += dt * p
        p -= 0.5 * dt * (K @ q + lam * (q ** 3))
        if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or max(np.max(np.abs(p)), np.max(np.abs(q))) > 1e8:
            return p, q, float("inf")
        rel = abs(_energy(p, q, K, lam) - E0) / E0
        if rel > max_rel:
            max_rel = rel
    return p, q, max_rel


def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Full Stiff-Generator Cayley Split (Omega_K in Cayley) ===", flush=True)
    n, kappa, gap, T = 6, 1e5, 1e-6, 10.0
    K = v2.build_K_stiff_gap(n, kappa=kappa, gap=gap)
    omK = _omega_K(K)
    dsk_list = [0.5, 1.5, 2.0, 3.16, 10.0, 50.0, 100.0]
    rng = np.random.default_rng(42)
    z0 = rng.normal(size=2 * n)
    rows = []
    for dsk in dsk_list:
        dt = dsk / math.sqrt(kappa)
        steps = max(10, int(round(T / dt)))
        # Linear (lam=0) and nonlinear (lam=1.0)
        _, _, ok_lin = _run_omega_K_split(z0, dt, steps, K, 0.0)
        _, _, ok_nl = _run_omega_K_split(z0, dt, steps, K, 1.0)
        _, _, is_nl = _run_I_split(z0, dt, steps, K, 1.0)
        _, _, vl_nl = _run_verlet_fast(z0, dt, steps, K, 1.0)
        cond_lhs = float(np.linalg.cond(np.eye(2 * n) - 0.5 * dt * omK))
        row = {
            "dt_sqrt_kappa": dsk,
            "dt": dt,
            "steps": steps,
            "cond_lhs": cond_lhs,
            "omega_K_split_lam0_max_rel_E": ok_lin if math.isfinite(ok_lin) else "inf",
            "omega_K_split_lam1_max_rel_E": ok_nl if math.isfinite(ok_nl) else "inf",
            "I_split_lam1_max_rel_E": is_nl if math.isfinite(is_nl) else "inf",
            "verlet_lam1_max_rel_E": vl_nl if math.isfinite(vl_nl) else "inf",
        }
        rows.append(row)
        print(
            f"  dsk={dsk:6.2f} | cond_lhs={cond_lhs:.2e} | "
            f"OmK(lam=0)={ok_lin:.2e} | OmK(lam=1)={ok_nl:.2e} | "
            f"I-split={is_nl:.2e} | Verlet={vl_nl:.2e}",
            flush=True,
        )

    # Also quantify phase distortion at stiff mode: w_tilde = (2/dt) * atan(dt*w/2) vs w
    w_max = math.sqrt(kappa)
    phase_err = []
    for dsk in [0.5, 2.0, 3.16, 10.0, 50.0, 100.0]:
        dt = dsk / w_max
        w_tilde = (2.0 / dt) * math.atan(0.5 * dsk)
        phase_err.append({
            "dt_sqrt_kappa": dsk,
            "exact_omega": w_max,
            "cayley_effective_omega": w_tilde,
            "omega_ratio": w_tilde / w_max,
        })
    return {"kappa": kappa, "gap": gap, "T": T, "sweep": rows, "phase_distortion": phase_err}


# ---------------------------------------------------------------------------
# Q3: Geometric properties & full nonlinear Jacobian of adaptive clutch
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Geometric Properties of Adaptive Clutch (per_token_gate=True) ===", flush=True)
    d_high, d_low = 8, 4
    D = d_high + d_low
    J = v2.symplectic_matrix(D // 2)
    I = np.eye(D)

    def _measure(per_token: bool, tau: float = 0.25, dt: float = 0.1) -> Dict[str, Any]:
        torch.manual_seed(77)
        cl = SymplecticCayleyClutch(
            d_high=d_high, d_low=d_low, dt=dt, dt_max=0.5, tau=tau,
            per_token_gate=per_token, solver_mode="exact",
        ).double()
        cl.eval()
        # Use a fixed batch of 1 for true state-dependent mapping Phi: R^D -> R^D
        def phi_fn(z: torch.Tensor) -> torch.Tensor:
            hh = z[:d_high].unsqueeze(0)
            hl = z[d_high:].unsqueeze(0)
            hn, ln, _ = cl(hh, hl)
            return torch.cat([hn[0], ln[0]], dim=0)

        def phi_neg_dt(z: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                old_raw = cl.raw_dt.clone()
                # Manually call exact Cayley with -dt
                hh = z[:d_high].unsqueeze(0)
                hl = z[d_high:].unsqueeze(0)
                om_h = 0.5 * (cl.a_high - cl.a_high.T)
                om_l = 0.5 * (cl.a_low - cl.a_low.T)
                p_hh = torch.nn.functional.linear(hh, cl.proj.weight)
                cs = torch.nn.functional.cosine_similarity(p_hh, hl, dim=-1)
                kg = torch.sigmoid((cs - cl.gamma) / cl.tau)
                c_mat = cl._get_coupling_matrix(torch.float64)
                c_s = kg[0] * c_mat
                top = torch.cat([om_h, -c_s.T], dim=1)
                bot = torch.cat([c_s, om_l], dim=1)
                om = torch.cat([top, bot], dim=0)
                out = cl._cayley_step_mat(om, z.unsqueeze(0), -cl.dt)[0]
                cl.raw_dt.copy_(old_raw)
                return out

        rng = torch.Generator().manual_seed(123)
        norm_errs, symp_errs, det_errs, orth_errs, rev_errs, rank1_res = [], [], [], [], [], []
        for _ in range(10):
            z = torch.randn(D, dtype=torch.float64, generator=rng)
            z_out = phi_fn(z).detach().numpy()
            zn = z.numpy()
            norm_errs.append(abs(float(np.linalg.norm(z_out) - np.linalg.norm(zn))) / float(np.linalg.norm(zn)))
            rev_out = phi_neg_dt(torch.tensor(z_out, dtype=torch.float64)).numpy()
            rev_errs.append(float(np.max(np.abs(rev_out - zn))))
            # Exact nonlinear Jacobian via autograd
            Jac = torch.autograd.functional.jacobian(phi_fn, z).detach().numpy()
            symp_errs.append(float(np.max(np.abs(Jac.T @ J @ Jac - J))))
            orth_errs.append(float(np.max(np.abs(Jac.T @ Jac - I))))
            det_errs.append(abs(float(np.linalg.det(Jac)) - 1.0))

            # Compare against Cay(dt * Omega(z)) to verify rank-1 perturbation structure
            with torch.no_grad():
                hh = z[:d_high].unsqueeze(0)
                hl = z[d_high:].unsqueeze(0)
                om_h = 0.5 * (cl.a_high - cl.a_high.T)
                om_l = 0.5 * (cl.a_low - cl.a_low.T)
                p_hh = torch.nn.functional.linear(hh, cl.proj.weight)
                cs = torch.nn.functional.cosine_similarity(p_hh, hl, dim=-1)
                kg = torch.sigmoid((cs - cl.gamma) / cl.tau)[0]
                c_mat = cl._get_coupling_matrix(torch.float64)
                c_s = kg * c_mat
                top = torch.cat([om_h, -c_s.T], dim=1)
                bot = torch.cat([c_s, om_l], dim=1)
                om = torch.cat([top, bot], dim=0).numpy()
                C_frozen = v2.cayley_np(om, float(cl.dt.item()))
                diff = Jac - C_frozen
                sv = np.linalg.svd(diff, compute_uv=False)
                # Ratio of 2nd singular value to 1st measures exact rank-1-ness
                rank1_res.append(float(sv[1] / sv[0]) if sv[0] > 1e-14 else 0.0)

        return {
            "norm_preservation_max_rel_err": float(max(norm_errs)),
            "jacobian_orthogonality_max_err": float(max(orth_errs)),
            "jacobian_symplectic_max_err": float(max(symp_errs)),
            "jacobian_det_minus_1_max_abs": float(max(det_errs)),
            "reversibility_max_abs_err": float(max(rev_errs)),
            "diff_from_frozen_C_sv2_over_sv1": float(max(rank1_res)),
        }

    res_adapt = _measure(per_token=True, tau=0.25, dt=0.1)
    # Also measure fixed-k control (exact constant k, grad k = 0)
    torch.manual_seed(77)
    cl_fix = SymplecticCayleyClutch(d_high=d_high, d_low=d_low, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=False).double()
    om_h = 0.5 * (cl_fix.a_high - cl_fix.a_high.T).detach().numpy()
    om_l = 0.5 * (cl_fix.a_low - cl_fix.a_low.T).detach().numpy()
    c_s = 0.5 * cl_fix._get_coupling_matrix(torch.float64).detach().numpy()
    om_fix = np.block([[om_h, -c_s.T], [c_s, om_l]])
    C_fix = v2.cayley_np(om_fix, float(cl_fix.dt.item()))
    res_frozen = {
        "jacobian_orthogonality_max_err": float(np.max(np.abs(C_fix.T @ C_fix - I))),
        "jacobian_symplectic_max_err": float(np.max(np.abs(C_fix.T @ J @ C_fix - J))),
        "jacobian_det_minus_1_max_abs": abs(float(np.linalg.det(C_fix)) - 1.0),
        "reversibility_max_abs_err": float(np.max(np.abs(v2.cayley_np(om_fix, -float(cl_fix.dt.item())) @ C_fix - I))),
    }
    print(f"  Adaptive (per_token_gate=True):  norm={res_adapt['norm_preservation_max_rel_err']:.2e}, "
          f"orth={res_adapt['jacobian_orthogonality_max_err']:.2e}, symp={res_adapt['jacobian_symplectic_max_err']:.2e}, "
          f"|det-1|={res_adapt['jacobian_det_minus_1_max_abs']:.2e}, rev={res_adapt['reversibility_max_abs_err']:.2e}, "
          f"sv2/sv1={res_adapt['diff_from_frozen_C_sv2_over_sv1']:.2e}")
    print(f"  Frozen-k control (grad k = 0):   orth={res_frozen['jacobian_orthogonality_max_err']:.2e}, "
          f"|det-1|={res_frozen['jacobian_det_minus_1_max_abs']:.2e}, rev={res_frozen['reversibility_max_abs_err']:.2e}")
    return {"adaptive_per_token": res_adapt, "frozen_k_control": res_frozen}


# ---------------------------------------------------------------------------
# Q4: Work-precision benchmark against established alternatives
# ---------------------------------------------------------------------------
def _yoshida4_step(p: np.ndarray, q: np.ndarray, dt: float, K: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    cbrt2 = 2.0 ** (1.0 / 3.0)
    w1 = 1.0 / (2.0 - cbrt2)
    w0 = -cbrt2 / (2.0 - cbrt2)
    for w in (w1, w0, w1):
        h = w * dt
        p = p - 0.5 * h * (K @ q + lam * (q ** 3))
        q = q + h * p
        p = p - 0.5 * h * (K @ q + lam * (q ** 3))
    return p, q


def _implicit_midpoint_step(p: np.ndarray, q: np.ndarray, dt: float, K: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    n = p.shape[0]
    z = np.concatenate([p, q])
    z_next = z.copy()
    I2n = np.eye(2 * n)
    for _ in range(15):
        zm = 0.5 * (z + z_next)
        pm, qm = zm[:n], zm[n:]
        f = np.concatenate([-(K @ qm) - lam * (qm ** 3), pm])
        res = z_next - z - dt * f
        if np.max(np.abs(res)) < 1e-13:
            break
        J_f = np.block([[np.zeros((n, n)), -K - np.diag(3.0 * lam * (qm ** 2))], [np.eye(n), np.zeros((n, n))]])
        J_res = I2n - 0.5 * dt * J_f
        z_next -= np.linalg.solve(J_res, res)
    return z_next[:n], z_next[n:]


def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Work-Precision Benchmark (n=6, kappa=1e3, lam=1.0, T=10.0) ===", flush=True)
    n, kappa, gap, lam, T = 6, 1e3, 1e-6, 1.0, 10.0
    K = v2.build_K_stiff_gap(n, kappa=kappa, gap=gap)
    z0 = np.random.default_rng(101).normal(size=2 * n)
    E0 = _energy(z0[:n], z0[n:], K, lam)

    # Reference trajectory: tiny-step Yoshida4 (dt = 1e-4, 100,000 steps)
    dt_ref = 1e-4
    pr, qr = z0[:n].copy(), z0[n:].copy()
    for _ in range(int(round(T / dt_ref))):
        pr, qr = _yoshida4_step(pr, qr, dt_ref, K, lam)
    z_ref = np.concatenate([pr, qr])

    methods = ["verlet", "I_split", "omega_K_split", "implicit_midpoint", "yoshida4", "exponential_split"]
    dts = [0.002, 0.005, 0.01, 0.02, 0.05]
    results = []
    om_J = _omega_J(n)
    om_K = _omega_K(K)
    KmI = K - np.eye(n)

    for m in methods:
        for dt in dts:
            steps = int(round(T / dt))
            p, q = z0[:n].copy(), z0[n:].copy()
            max_rel_E = 0.0
            t0 = time.perf_counter()
            ok = True
            if m == "I_split":
                C = v2.cayley_np(om_J, dt)
            elif m == "omega_K_split":
                C = v2.cayley_np(om_K, dt)
            elif m == "exponential_split":
                C = _exp_omega_K(K, dt)
            for _ in range(steps):
                if m == "verlet":
                    p -= 0.5 * dt * (K @ q + lam * (q ** 3))
                    q += dt * p
                    p -= 0.5 * dt * (K @ q + lam * (q ** 3))
                elif m == "I_split":
                    p -= 0.5 * dt * (KmI @ q + lam * (q ** 3))
                    z = C @ np.concatenate([p, q])
                    p, q = z[:n], z[n:]
                    p -= 0.5 * dt * (KmI @ q + lam * (q ** 3))
                elif m in ("omega_K_split", "exponential_split"):
                    p -= 0.5 * dt * lam * (q ** 3)
                    z = C @ np.concatenate([p, q])
                    p, q = z[:n], z[n:]
                    p -= 0.5 * dt * lam * (q ** 3)
                elif m == "yoshida4":
                    p, q = _yoshida4_step(p, q, dt, K, lam)
                elif m == "implicit_midpoint":
                    p, q = _implicit_midpoint_step(p, q, dt, K, lam)
                if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or max(np.max(np.abs(p)), np.max(np.abs(q))) > 1e8:
                    ok = False
                    break
                rel = abs(_energy(p, q, K, lam) - E0) / E0
                if rel > max_rel_E:
                    max_rel_E = rel
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            end_err = float(np.max(np.abs(np.concatenate([p, q]) - z_ref))) if ok else float("inf")
            row = {
                "method": m, "dt": dt, "dt_sqrt_kappa": dt * math.sqrt(kappa),
                "steps": steps, "wall_ms": elapsed_ms,
                "max_rel_E": max_rel_E if ok else "inf",
                "endpoint_err": end_err if ok else "inf",
                "stable": ok,
            }
            results.append(row)
            if dt in (0.005, 0.02, 0.05):
                e_s = f"{max_rel_E:.2e}" if ok else "inf"
                z_s = f"{end_err:.2e}" if ok else "inf"
                print(f"  {m:18s} dt={dt:.3f} (dsk={dt*math.sqrt(kappa):.2f}) | {elapsed_ms:7.2f} ms | max_E={e_s:>9} | end_err={z_s:>9}", flush=True)

    return {"kappa": kappa, "gap": gap, "lam": lam, "T": T, "rows": results}


# ---------------------------------------------------------------------------
# Q5: External application advantage
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: External Application Tests ===", flush=True)
    # 5a. Deep-sequence gradient conditioning (L=128, 256, 512)
    # SymplecticCayleyClutch (per_token_gate=True) vs DissipativeClutch vs tanh-RNN
    d_h, d_l = 8, 4
    grad_results = {}
    for L in (64, 128, 256):
        torch.manual_seed(11)
        symp_cl = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, per_token_gate=True).double()
        diss_cl = DissipativeClutch(d_h, d_l, dt=0.1, gamma_c=1.5).double()
        w_rnn = torch.randn(d_h + d_l, d_h + d_l, dtype=torch.float64) * (1.2 / math.sqrt(d_h + d_l))

        h0_s = torch.randn(1, d_h, dtype=torch.float64, requires_grad=True)
        l0_s = torch.randn(1, d_l, dtype=torch.float64, requires_grad=True)
        hs, ls = h0_s, l0_s
        for _ in range(L):
            hs, ls, _ = symp_cl(hs, ls)
        n_ratio_s = float(torch.sqrt(hs.pow(2).sum() + ls.pow(2).sum()).item() / torch.sqrt(h0_s.pow(2).sum() + l0_s.pow(2).sum()).item())
        (hs.pow(2).sum() + ls.pow(2).sum()).backward()
        gnorm_s = float(torch.sqrt(h0_s.grad.pow(2).sum() + l0_s.grad.pow(2).sum()).item())

        h0_d = h0_s.detach().clone().requires_grad_(True)
        l0_d = l0_s.detach().clone().requires_grad_(True)
        hd, ld = h0_d, l0_d
        for _ in range(L):
            hd, ld, _ = diss_cl(hd, ld)
        n_ratio_d = float(torch.sqrt(hd.pow(2).sum() + ld.pow(2).sum()).item() / torch.sqrt(h0_d.pow(2).sum() + l0_d.pow(2).sum()).item())
        (hd.pow(2).sum() + ld.pow(2).sum()).backward()
        gnorm_d = float(torch.sqrt(h0_d.grad.pow(2).sum() + l0_d.grad.pow(2).sum()).item())

        z0_r = torch.cat([h0_s.detach(), l0_s.detach()], dim=-1).requires_grad_(True)
        zr = z0_r
        for _ in range(L):
            zr = torch.tanh(zr @ w_rnn.T)
        n_ratio_r = float(zr.norm().item() / z0_r.norm().item())
        zr.pow(2).sum().backward()
        gnorm_r = float(z0_r.grad.norm().item())

        grad_results[f"L={L}"] = {
            "symplectic_clutch": {"state_norm_ratio": n_ratio_s, "grad_norm": gnorm_s},
            "dissipative_clutch": {"state_norm_ratio": n_ratio_d, "grad_norm": gnorm_d},
            "tanh_rnn": {"state_norm_ratio": n_ratio_r, "grad_norm": gnorm_r},
        }
        print(f"  L={L:3d} | SympClutch: norm={n_ratio_s:.4f} grad={gnorm_s:.3e} | "
              f"DissClutch: norm={n_ratio_d:.2e} grad={gnorm_d:.2e} | "
              f"tanh-RNN: norm={n_ratio_r:.2e} grad={gnorm_r:.2e}", flush=True)

    # 5b. Physical simulation: Stiff nonlinear FPUT-like chain (n=16, kappa=1e4) at dt*sqrt(k)=5.0, 10.0
    n_f = 16
    k_stiff = 1e4
    K_f = np.eye(n_f) * 2.0 - np.eye(n_f, k=1) - np.eye(n_f, k=-1)
    K_f *= (k_stiff / np.max(np.linalg.eigvalsh(K_f)))
    # Add soft background trapping so min eig > 0
    K_f += np.eye(n_f)
    e_max_f = float(np.max(np.linalg.eigvalsh(K_f)))
    z0_f = np.random.default_rng(2026).normal(size=2 * n_f) * 0.1
    fput_res = []
    for dsk in [1.0, 2.5, 5.0, 10.0]:
        dt = dsk / math.sqrt(e_max_f)
        steps = int(round(5.0 / dt))
        _, _, e_ok = _run_omega_K_split(z0_f, dt, steps, K_f, 1.0)
        _, _, e_vl = _run_verlet_fast(z0_f, dt, steps, K_f, 1.0)
        # Yoshida4
        p, q = z0_f[:n_f].copy(), z0_f[n_f:].copy()
        E0_f = _energy(p, q, K_f, 1.0)
        e_y4 = 0.0
        for _ in range(steps):
            p, q = _yoshida4_step(p, q, dt, K_f, 1.0)
            if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))) or max(np.max(np.abs(p)), np.max(np.abs(q))) > 1e8:
                e_y4 = float("inf")
                break
            e_y4 = max(e_y4, abs(_energy(p, q, K_f, 1.0) - E0_f) / E0_f)
        fput_res.append({
            "dt_sqrt_kmax": dsk, "dt": dt, "steps": steps,
            "omega_K_split_max_rel_E": e_ok if math.isfinite(e_ok) else "inf",
            "verlet_max_rel_E": e_vl if math.isfinite(e_vl) else "inf",
            "yoshida4_max_rel_E": e_y4 if math.isfinite(e_y4) else "inf",
        })
        print(f"  FPUT(n=16, k={e_max_f:.0f}) dsk={dsk:4.1f} | OmK-split={e_ok:.2e} | Verlet={e_vl:.2e} | Yoshida4={e_y4:.2e}", flush=True)

    return {"deep_sequence_gradients": grad_results, "stiff_fput_chain": fput_res}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    payload = {
        "protocol": "exetasis-peira-5-questions-analysis",
        "commit": _git_head(),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "Q1_analytical_error_law": run_q1(),
        "Q2_full_omega_K_split": run_q2(),
        "Q3_adaptive_clutch_geometry": run_q3(),
        "Q4_work_precision_benchmark": run_q4(),
        "Q5_application_advantage": run_q5(),
        "elapsed_seconds": time.time() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    res_sha = _sha256(res_p)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{res_sha}  results.json\n", encoding="utf-8")
    print(f"\nresults.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
