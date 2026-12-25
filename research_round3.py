#!/usr/bin/env python3
"""
research_round3.py — Rigorous verification for Round 3 questions:
  Q1: Closed-form exact formula for the two non-unit singular values of DPhi = C(I + w v^T)
  Q2: Trainable genuinely symplectic adaptive Hamiltonians (separable Verlet & non-separable midpoint)
  Q3: Broadband frequency correction across [1.0, 31.62] (incl. low-mode overshoot verification)
  Q4: Equal-accuracy GPU benchmark with repeated timings/CIs, fwd+bwd, per-batch generators, D up to 64
  Q5: Actual unfrozen trained adaptive clutch at horizons 64..65,536 (with & without distractors,
      multiple seeds, orthogonal baseline, unchanged trained decoder)

Writes structured JSON to runs_v3/research_round3/results.json.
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
import torch.nn as nn
import torch.nn.functional as F

import harness as v2
from clutch import cuda_cayley_solve_d as csd
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round3"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Q1: Exact closed-form two exceptional singular values of DPhi = C(I + w v^T)
# ---------------------------------------------------------------------------
def exact_rank1_singular_values(w: np.ndarray, v: np.ndarray) -> Tuple[float, float]:
    """O(D) closed-form singular values (sigma_max, sigma_min) of I + w v^T on span(w, v)."""
    alpha = float(np.dot(w, v))
    nw = float(np.linalg.norm(w))
    nv = float(np.linalg.norm(v))
    beta = nw * nv
    tr2 = 2.0 + 2.0 * alpha + beta * beta
    det_abs = abs(1.0 + alpha)
    # Exact stable formula: (sigma_+ +/- sigma_-)^2 = tr2 +/- 2*|1+alpha|
    s_plus = math.sqrt(max(0.0, tr2 + 2.0 * det_abs))
    s_minus = math.sqrt(max(0.0, tr2 - 2.0 * det_abs))
    return 0.5 * (s_plus + s_minus), 0.5 * (s_plus - s_minus)


def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Exact Closed-Form Singular Values of DPhi = C(I + w v^T) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    rng = np.random.default_rng(2026)
    max_err_plus = 0.0
    max_err_minus = 0.0
    # 1. Verify on 50 random rank-1 updates (including 1 + alpha < 0!)
    for _ in range(50):
        Q, _ = np.linalg.qr(rng.normal(size=(D, D)))
        w = rng.normal(size=D) * 0.5
        v = rng.normal(size=D) * 0.5
        M = Q @ (np.eye(D) + np.outer(w, v))
        sv_full = np.linalg.svd(M, compute_uv=False)
        sp, sm = exact_rank1_singular_values(w, v)
        max_err_plus = max(max_err_plus, abs(sp - float(sv_full[0])))
        max_err_minus = max(max_err_minus, abs(sm - float(sv_full[-1])))

    # 2. Verify on actual adaptive SymplecticCayleyClutch Jacobian + ||P||_2 bound
    torch.manual_seed(77)
    cl = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).double()
    # Perturb proj weight away from orthogonal to explicitly test ||P||_2 != 1
    with torch.no_grad():
        cl.proj.weight.mul_(2.5)
    cl.eval()

    def phi(z: torch.Tensor) -> torch.Tensor:
        hn, ln, _ = cl(z[:d_h].unsqueeze(0), z[d_h:].unsqueeze(0))
        return torch.cat([hn[0], ln[0]], dim=0)

    z = torch.randn(D, dtype=torch.float64, generator=torch.Generator().manual_seed(123))
    Jac = torch.autograd.functional.jacobian(phi, z).detach().numpy()
    sv_jac = np.linalg.svd(Jac, compute_uv=False)

    with torch.no_grad():
        hh, hl = z[:d_h], z[d_h:]
        P = cl.proj.weight.numpy()
        p_norm = float(np.linalg.norm(P, ord=2))
        p_hh = P @ hh.numpy()
        hl_np = hl.numpy()
        om_h = 0.5 * (cl.a_high - cl.a_high.T).numpy()
        om_l = 0.5 * (cl.a_low - cl.a_low.T).numpy()
        c_mat = cl._get_coupling_matrix(torch.float64).numpy()
        cs = float(np.dot(p_hh, hl_np) / (np.linalg.norm(p_hh) * np.linalg.norm(hl_np)))
        kg = float(1.0 / (1.0 + math.exp(-(cs - float(cl.gamma.item())) / cl.tau)))
        dt_val = float(cl.dt.item())
        om = np.block([[om_h, -kg * c_mat.T], [kg * c_mat, om_l]])
        om_prime = np.block([[np.zeros((d_h, d_h)), -c_mat.T], [c_mat, np.zeros((d_l, d_l))]])
        I = np.eye(D)
        lhs = I - 0.5 * dt_val * om
        C = np.linalg.solve(lhs, I + 0.5 * dt_val * om)
        z_np = z.numpy()
        z_out = C @ z_np
        u = 0.5 * dt_val * np.linalg.solve(lhs, om_prime @ (z_np + z_out))
        w = C.T @ u
        # Exact gradient of k(z)
        dsig = kg * (1.0 - kg) / cl.tau
        na, nb = float(np.linalg.norm(p_hh)), float(np.linalg.norm(hl_np))
        g_a = (hl_np / (na * nb)) - (cs / (na * na)) * p_hh
        g_b = (p_hh / (na * nb)) - (cs / (nb * nb)) * hl_np
        v = dsig * np.concatenate([P.T @ g_a, g_b])

        sp_cl, sm_cl = exact_rank1_singular_values(w, v)
        err_cl_p = abs(sp_cl - float(sv_jac[0]))
        err_cl_m = abs(sm_cl - float(sv_jac[-1]))
        beta_with_P = (dt_val * float(np.linalg.norm(om_prime, ord=2)) / (4.0 * cl.tau)) * (
            p_norm * float(np.linalg.norm(z_np)) / na + float(np.linalg.norm(z_np)) / nb
        )

    res = {
        "random_50_max_err_sigma_max": max_err_plus,
        "random_50_max_err_sigma_min": max_err_minus,
        "clutch_P_norm_2": p_norm,
        "clutch_closed_form_sigma_max": sp_cl,
        "clutch_svd_sigma_max": float(sv_jac[0]),
        "clutch_closed_form_sigma_min": sm_cl,
        "clutch_svd_sigma_min": float(sv_jac[-1]),
        "clutch_err_sigma_max": err_cl_p,
        "clutch_err_sigma_min": err_cl_m,
        "bound_with_P_norm_2": 1.0 + beta_with_P,
        "bound_holds": bool(sv_jac[0] <= 1.0 + beta_with_P + 1e-12),
    }
    print(f"  50 random rank-1 updates: max |err_sp|={max_err_plus:.2e}, max |err_sm|={max_err_minus:.2e}")
    print(f"  Clutch (||P||_2={p_norm:.2f}): closed-form [{sm_cl:.6f}, {sp_cl:.6f}] vs SVD [{sv_jac[-1]:.6f}, {sv_jac[0]:.6f}] (err={max(err_cl_p, err_cl_m):.2e})")
    return res


# ---------------------------------------------------------------------------
# Q2: Train genuinely symplectic adaptive Hamiltonians inside a recurrent model
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Trainable Symplectic Adaptive Hamiltonians (L=32 recall) ===", flush=True)
    n = 6
    D = 2 * n
    L = 32
    J_np = v2.symplectic_matrix(n)

    def _train_ham(kind: str, steps: int = 80) -> Dict[str, Any]:
        torch.manual_seed(42)
        dt = 0.05
        K_base = torch.tensor(v2.build_K_stiff_gap(n, 20.0, 1e-3), dtype=torch.float64)
        w_gate = nn.Parameter(torch.randn(n, dtype=torch.float64) * 0.4)
        gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        c_raw = nn.Parameter(torch.randn(n, n, dtype=torch.float64) * 0.15)
        dec = nn.Linear(D, n, bias=False).double()
        opt = torch.optim.Adam([w_gate, gamma, c_raw, *dec.parameters()], lr=2e-2 if kind == "separable_verlet" else 5e-3)

        def step_fn(z: torch.Tensor) -> torch.Tensor:
            if kind == "separable_verlet":
                C_sym = 0.5 * (c_raw + c_raw.T)

                def V_tot(q: torch.Tensor) -> torch.Tensor:
                    # Batched (B, n)
                    wn = (q @ w_gate) / (q.norm(dim=-1) + 1e-6)
                    kg = torch.sigmoid((wn - gamma) / 0.5)
                    qCq = 0.5 * ((q @ C_sym) * q).sum(dim=-1)
                    qKq = 0.5 * ((q @ K_base) * q).sum(dim=-1)
                    return (qKq + kg * qCq).sum()

                p, q = z[:, :n], z[:, n:]
                g1 = torch.autograd.grad(V_tot(q), q, create_graph=True)[0]
                p1 = p - 0.5 * dt * g1
                q2 = q + dt * p1
                g2 = torch.autograd.grad(V_tot(q2), q2, create_graph=True)[0]
                p2 = p1 - 0.5 * dt * g2
                return torch.cat([p2, q2], dim=-1)
            else:
                # Non-separable learned Hamiltonian with differentiable implicit midpoint
                def H_tot(zc: torch.Tensor) -> torch.Tensor:
                    p, q = zc[:, :n], zc[:, n:]
                    cs = (p * q).sum(dim=-1) / (p.norm(dim=-1) * q.norm(dim=-1) + 1e-6)
                    kg = torch.sigmoid((cs - gamma) / 0.5)
                    pq = ((p @ c_raw) * q).sum(dim=-1)
                    h0 = 0.5 * p.pow(2).sum(dim=-1) + 0.5 * ((q @ K_base) * q).sum(dim=-1)
                    return (h0 + kg * pq).sum()

                def vf(zc: torch.Tensor) -> torch.Tensor:
                    g = torch.autograd.grad(H_tot(zc), zc, create_graph=True)[0]
                    return torch.cat([-g[:, n:], g[:, :n]], dim=-1)

                zn = z
                for _ in range(12):
                    zn = z + dt * vf(0.5 * (z + zn))
                return zn

        def check_symp_err() -> float:
            z1 = torch.randn(1, D, dtype=torch.float64, generator=torch.Generator().manual_seed(99), requires_grad=True)
            def one(zv: torch.Tensor) -> torch.Tensor:
                return step_fn(zv.unsqueeze(0))[0]
            Jac = torch.autograd.functional.jacobian(one, z1[0]).detach().numpy()
            return float(np.max(np.abs(Jac.T @ J_np @ Jac - J_np)))

        symp_start = check_symp_err()
        t0 = time.perf_counter()
        loss_val = 0.0
        for _ in range(steps):
            x0 = torch.randn(16, n, dtype=torch.float64)
            z = torch.cat([torch.zeros(16, n, dtype=torch.float64), x0], dim=-1).requires_grad_(True)
            opt.zero_grad()
            for _t in range(L):
                z = step_fn(z)
            pred = dec(z)
            loss = F.mse_loss(pred, x0)
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
        elapsed_ms = (time.perf_counter() - t0) * 1e3
        symp_end = check_symp_err()

        # Eval MSE, cosine sim, and full J_L cond on held-out
        x_te = torch.randn(32, n, dtype=torch.float64, generator=torch.Generator().manual_seed(555))
        z_te = torch.cat([torch.zeros(32, n, dtype=torch.float64), x_te], dim=-1).requires_grad_(True)
        zt = z_te
        for _t in range(L):
            zt = step_fn(zt)
        pred_te = dec(zt)
        ev_mse = float(F.mse_loss(pred_te, x_te).item())
        ev_cos = float(F.cosine_similarity(pred_te, x_te, dim=-1).mean().item())

        # Jacobian cond at L=16 (fast)
        z_j = z_te[:1].detach().clone().requires_grad_(True)
        def roll_16(zv: torch.Tensor) -> torch.Tensor:
            zc = zv.unsqueeze(0)
            for _t in range(16):
                zc = step_fn(zc)
            return zc[0]
        J16 = torch.autograd.functional.jacobian(roll_16, z_j[0]).detach().numpy()
        if np.all(np.isfinite(J16)):
            sv = np.linalg.svd(J16, compute_uv=False)
            j16_cond = float(sv[0] / max(sv[-1], 1e-30))
        else:
            j16_cond = float("inf")

        rec = {
            "train_steps": steps,
            "train_time_ms": elapsed_ms,
            "ms_per_step": elapsed_ms / steps,
            "eval_L32_mse": ev_mse,
            "eval_L32_cos": ev_cos,
            "symp_err_start": symp_start,
            "symp_err_end": symp_end,
            "jacobian_16_cond": j16_cond,
        }
        print(
            f"  {kind:22s} | MSE={ev_mse:.4e} cos={ev_cos:.4f} | "
            f"symp={symp_start:.2e}->{symp_end:.2e} | cond(J16)={rec['jacobian_16_cond']:.2f} | "
            f"{elapsed_ms/steps:.1f} ms/step",
            flush=True,
        )
        return rec

    return {
        "separable_verlet": _train_ham("separable_verlet", steps=80),
        "nonseparable_implicit_midpoint": _train_ham("nonseparable_implicit_midpoint", steps=40),
    }


# ---------------------------------------------------------------------------
# Q3: Broadband frequency correction across [1.0, 31.62]
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Broadband Frequency Correction (omega in [1.0, 31.62], dt=0.05) ===", flush=True)
    dt = 0.05
    omegas = np.geomspace(1.0, math.sqrt(1000.0), 200)
    w_lo, w_hi = float(omegas[0]), float(omegas[-1])

    def eff_freq_cayley(w: np.ndarray, h: float) -> np.ndarray:
        return (2.0 / h) * np.arctan(0.5 * h * w)

    def eff_freq_from_complex_map(z_vals: np.ndarray, h: float) -> np.ndarray:
        return np.angle(z_vals) / h

    # 1. Standard Cayley (Pade 1,1)
    w1 = eff_freq_cayley(omegas, dt)
    # 2. Pre-warped Cayley matching w_hi exactly
    dt_hat = (2.0 / w_hi) * math.tan(0.5 * dt * w_hi)
    w2 = (2.0 / dt) * np.arctan(0.5 * dt_hat * omegas)
    # 3. Diagonal Pade (2,2): R(i*h*w) = (1 + x/2 + x^2/12)/(1 - x/2 + x^2/12)
    x = 1j * dt * omegas
    w3 = eff_freq_from_complex_map((1.0 + 0.5 * x + (x ** 2) / 12.0) / (1.0 - 0.5 * x + (x ** 2) / 12.0), dt)
    # 4. Diagonal Pade (3,3): exact phase to O(h^6)
    num3 = 1.0 + x / 2.0 + (x ** 2) / 10.0 + (x ** 3) / 120.0
    den3 = 1.0 - x / 2.0 + (x ** 2) / 10.0 - (x ** 3) / 120.0
    w4 = eff_freq_from_complex_map(num3 / den3, dt)
    # 5. Substepped Cayley (2 equal half-steps: C(dt/2)^2)
    w5 = (4.0 / dt) * np.arctan(0.25 * dt * omegas)
    # 6. Yoshida-4 composition of Cayley steps (symplectic, rational, 3 solves)
    cbrt2 = 2.0 ** (1.0 / 3.0)
    a1 = 1.0 / (2.0 - cbrt2)
    a0 = -cbrt2 / (2.0 - cbrt2)
    phase_y4 = 2.0 * (2.0 * np.arctan(0.5 * a1 * dt * omegas) + np.arctan(0.5 * a0 * dt * omegas))
    w6 = phase_y4 / dt

    methods = {}
    for name, w_eff, solves in [
        ("cayley_pade11", w1, 1),
        ("prewarped_cayley_wmax", w2, 1),
        ("cayley_2substeps", w5, 2),
        ("pade22_symplectic", w3, 2),
        ("pade33_symplectic", w4, 3),
        ("yoshida4_cayley", w6, 3),
    ]:
        rel_err = np.abs(w_eff / omegas - 1.0)
        lo_shift_pct = float(100.0 * (w_eff[0] / omegas[0] - 1.0))
        hi_shift_pct = float(100.0 * (w_eff[-1] / omegas[-1] - 1.0))
        worst_pct = float(100.0 * np.max(rel_err))
        methods[name] = {
            "solves_per_step": solves,
            "worst_case_rel_freq_err_pct": worst_pct,
            "lowest_mode_shift_pct": lo_shift_pct,
            "highest_mode_shift_pct": hi_shift_pct,
        }
        print(
            f"  {name:24s} ({solves} solves) | worst={worst_pct:6.3f}% | "
            f"w_lo={lo_shift_pct:+7.3f}% | w_hi={hi_shift_pct:+7.3f}%",
            flush=True,
        )
    return {"dt": dt, "omega_range": [w_lo, w_hi], "methods": methods}


# ---------------------------------------------------------------------------
# Q4: Equal-accuracy GPU benchmark (repeated timings + CIs, fwd+bwd, per-batch gen, D=32,64)
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Equal-Accuracy GPU Benchmark (Repeated CIs, Fwd+Bwd, Per-Batch Gens) ===", flush=True)
    dt = 0.01
    n_repeats = 15

    def _time_stats(fn, warmup: int = 5, repeats: int = n_repeats) -> Dict[str, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(repeats):
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            ts.append(float(ev0.elapsed_time(ev1)))
        arr = np.array(ts, dtype=np.float64)
        med = float(np.median(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(repeats))
        return {"median_ms": med, "ci95_lo": med - 1.96 * se, "ci95_hi": med + 1.96 * se, "std_ms": float(np.std(arr, ddof=1))}

    # 4a. Distinct generator per batch element (B=256, D in {8, 12, 24, 32, 64}), fwd+bwd
    fwd_bwd_rows = []
    for D in (8, 12, 24, 32, 64):
        B = 256
        rng = torch.Generator(device="cuda").manual_seed(100 + D)
        M = torch.randn(B, D, D, dtype=torch.float64, device="cuda", generator=rng)
        Om_base = (0.5 * (M - M.transpose(-1, -2))).contiguous()
        z_base = torch.randn(B, D, dtype=torch.float64, device="cuda", generator=rng).contiguous()
        eye = torch.eye(D, dtype=torch.float64, device="cuda").unsqueeze(0)

        def cay_fwd():
            return torch.linalg.solve(eye - 0.5 * dt * Om_base, torch.bmm(eye + 0.5 * dt * Om_base, z_base.unsqueeze(-1))).squeeze(-1)

        def exp_fwd():
            return torch.bmm(torch.linalg.matrix_exp(dt * Om_base), z_base.unsqueeze(-1)).squeeze(-1)

        def cay_fb():
            om_l = Om_base.detach().requires_grad_(True)
            z_l = z_base.detach().requires_grad_(True)
            out = torch.linalg.solve(eye - 0.5 * dt * om_l, torch.bmm(eye + 0.5 * dt * om_l, z_l.unsqueeze(-1))).squeeze(-1)
            out.pow(2).sum().backward()

        def exp_fb():
            om_l = Om_base.detach().requires_grad_(True)
            z_l = z_base.detach().requires_grad_(True)
            out = torch.bmm(torch.linalg.matrix_exp(dt * om_l), z_l.unsqueeze(-1)).squeeze(-1)
            out.pow(2).sum().backward()

        with torch.no_grad():
            zc = cay_fwd()
            ze = exp_fwd()
            traj_diff = float((zc - ze).abs().max().item())

        t_cf = _time_stats(cay_fwd)
        t_ef = _time_stats(exp_fwd)
        t_cfb = _time_stats(cay_fb)
        t_efb = _time_stats(exp_fb)
        row = {
            "D": D, "B": B, "traj_diff_cay_vs_expm": traj_diff,
            "cay_fwd": t_cf, "expm_fwd": t_ef,
            "cay_fwd_bwd": t_cfb, "expm_fwd_bwd": t_efb,
            "speedup_fwd": t_ef["median_ms"] / t_cf["median_ms"],
            "speedup_fwd_bwd": t_efb["median_ms"] / t_cfb["median_ms"],
        }
        fwd_bwd_rows.append(row)
        print(
            f"  Per-batch D={D:2d} B={B} | fwd: {t_cf['median_ms']:.3f} vs {t_ef['median_ms']:.3f} ms ({row['speedup_fwd']:.2f}x) | "
            f"fwd+bwd: {t_cfb['median_ms']:.3f} vs {t_efb['median_ms']:.3f} ms ({row['speedup_fwd_bwd']:.2f}x) | "
            f"diff={traj_diff:.2e}",
            flush=True,
        )

    return {"device": torch.cuda.get_device_name(0), "dt": dt, "repeats": n_repeats, "per_batch_distinct_generators": fwd_bwd_rows}


# ---------------------------------------------------------------------------
# Q5: Actual UNFROZEN trained adaptive clutch at horizons 64..65,536
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Actual Unfrozen Adaptive Clutch (Horizons 64..65,536) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    horizons = [64, 256, 1024, 4096, 16384, 65536]
    # Note: full 65,536-step Python loop runs fast on CPU float64? Actually 65k x 12x12 numpy is ~0.5s!
    # We'll run the ACTUAL adaptive clutch in pure numpy float64 (identical math to PyTorch forward!)
    # for lightning-fast exact 65,536-step rollouts across 3 training seeds and with/without distractors!

    def _np_adaptive_step(z: np.ndarray, om_h: np.ndarray, om_l: np.ndarray, c_mat: np.ndarray,
                          P: np.ndarray, gamma: float, tau: float, dt_val: float) -> np.ndarray:
        hh, hl = z[:, :d_h], z[:, d_h:]
        p_hh = hh @ P.T
        na = np.linalg.norm(p_hh, axis=1) + 1e-12
        nb = np.linalg.norm(hl, axis=1) + 1e-12
        cs = np.sum(p_hh * hl, axis=1) / (na * nb)
        kg = 1.0 / (1.0 + np.exp(-np.clip((cs - gamma) / tau, -40.0, 40.0)))
        # Solve per sample (batched numpy solve)
        B = z.shape[0]
        I = np.eye(D, dtype=np.float64)[None, :, :]
        om = np.zeros((B, D, D), dtype=np.float64)
        om[:, :d_h, :d_h] = om_h
        om[:, d_h:, d_h:] = om_l
        c_b = kg[:, None, None] * c_mat[None, :, :]
        om[:, :d_h, d_h:] = -np.transpose(c_b, (0, 2, 1))
        om[:, d_h:, :d_h] = c_b
        rhs = ((I + 0.5 * dt_val * om) @ z[:, :, None])
        return np.linalg.solve(I - 0.5 * dt_val * om, rhs)[:, :, 0]

    def _run_seed(seed: int, distractor_std: float, orthogonal_baseline: bool = False) -> Dict[str, Any]:
        torch.manual_seed(seed)
        cell = SymplecticCayleyClutch(
            d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=(not orthogonal_baseline)
        ).cuda().double()
        dec = nn.Linear(D, d_l, bias=False).cuda().double()
        opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)

        for _ in range(150):
            x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
            h = torch.zeros(32, d_h, device="cuda", dtype=torch.float64)
            l = x0
            opt.zero_grad()
            for _t in range(64):
                if distractor_std > 0.0:
                    h = h + torch.randn_like(h) * distractor_std
                h, l, _ = cell(h, l)
            loss = F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0)
            loss.backward()
            opt.step()

        # Export exact trained parameters to numpy for fast 65,536-step unfrozen rollout
        with torch.no_grad():
            om_h = (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy()
            om_l = (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy()
            c_mat = cell._get_coupling_matrix(torch.float64).cpu().numpy()
            P = cell.proj.weight.cpu().numpy()
            gamma = float(cell.gamma.item())
            tau = float(cell.tau)
            dt_val = float(cell.dt.item())
            W_dec = dec.weight.cpu().numpy()

        # Fixed held-out test signals (B=32)
        rng = np.random.default_rng(9000 + seed)
        x_te = rng.normal(size=(32, d_l))
        z = np.concatenate([np.zeros((32, d_h)), x_te], axis=1)
        z_start = z.copy()
        n0 = np.linalg.norm(z_start, axis=1)

        # Fixed orthogonal C matrix for baseline
        I_d = np.eye(D)
        om_orth = np.block([[om_h, -0.5 * c_mat.T], [0.5 * c_mat, om_l]])
        C_orth = np.linalg.solve(I_d - 0.5 * dt_val * om_orth, I_d + 0.5 * dt_val * om_orth)

        metrics = {}
        d_rng = np.random.default_rng(777 + seed)
        for t in range(1, 65537):
            if distractor_std > 0.0:
                z[:, :d_h] += d_rng.normal(scale=distractor_std, size=(32, d_h))
            if orthogonal_baseline:
                z = z @ C_orth.T
            else:
                z = _np_adaptive_step(z, om_h, om_l, c_mat, P, gamma, tau, dt_val)
            if t in horizons:
                pred = z @ W_dec.T
                mse = float(np.mean((pred - x_te) ** 2))
                cos = float(np.mean(
                    np.sum(pred * x_te, axis=1) / ((np.linalg.norm(pred, axis=1) + 1e-12) * (np.linalg.norm(x_te, axis=1) + 1e-12))
                ))
                n_ratio = float(np.mean(np.linalg.norm(z, axis=1) / n0))
                metrics[str(t)] = {"mse": mse, "cos": cos, "norm_ratio": n_ratio}
        return metrics

    # Run 3 seeds for adaptive (no distractor), 1 seed with distractor=0.05, 1 seed orthogonal baseline
    out = {
        "adaptive_no_distractor_seeds": {f"seed_{s}": _run_seed(s, 0.0, False) for s in (0, 1, 2)},
        "adaptive_distractor_0p05_seed0": _run_seed(0, 0.05, False),
        "orthogonal_baseline_seed0": _run_seed(0, 0.0, True),
    }

    print("  Horizon | Adaptive (seed0, clean)     | Adaptive (distractor 0.05)  | Orthogonal baseline")
    for h in horizons:
        hs = str(h)
        a0 = out["adaptive_no_distractor_seeds"]["seed_0"][hs]
        ad = out["adaptive_distractor_0p05_seed0"][hs]
        ob = out["orthogonal_baseline_seed0"][hs]
        print(
            f"  {h:7d} | MSE={a0['mse']:.3e} cos={a0['cos']:+.3f} n={a0['norm_ratio']:.4f} | "
            f"MSE={ad['mse']:.3e} cos={ad['cos']:+.3f} | MSE={ob['mse']:.3e} cos={ob['cos']:+.3f}",
            flush=True,
        )
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    payload = {
        "protocol": "exetasis-peira-round3-verification",
        "commit": _git_head(),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "Q1_closed_form_sv": run_q1(),
        "Q2_trainable_symplectic_hamiltonians": run_q2(),
        "Q3_broadband_frequency_correction": run_q3(),
        "Q4_equal_accuracy_gpu_benchmark": run_q4(),
        "Q5_unfrozen_adaptive_65536": run_q5(),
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
