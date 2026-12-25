#!/usr/bin/env python3
"""
research_round6.py — Rigorous verification for Round 6 questions:
  Q1: Autonomous 65,536-step numerical inversion (NO stored gate history, NO checkpoint replacement)
      comparing fixed-point (4, 8, 16, 32 iters), adaptive tolerance (1e-12), and Newton inversion
  Q2: Corrected rectangular J_signal singular-value formula (S, P) verified across 5 regimes
      (zero, random, near-zero 5e-9, trained params, distractor trajectory) + 3-seed regularization
  Q3: Learning what to remember (STORE, NOISE, UPDATE/REPLACE, FORGET) without direct m=x0 init
  Q4: 6-way ablation isolating Cayley coupling in associative KV memory
      (raw outer, learned outer, gated outer, fixed Cayley query, state-dependent Cayley, attention)
  Q5: Memory capacity scaling sweep K in {1..128} x d_k in {8..128} against MSE = (K-1)/(d_k+K-1)
      comparing empirical outer-product, delta-rule fast weights, and attention

Writes structured JSON to runs_v3/research_round6/results.json and MANIFEST.sha256.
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
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round6"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def _mse_cos(pred: np.ndarray, target: np.ndarray) -> Tuple[float, float]:
    mse = float(np.mean((pred - target) ** 2))
    np_ = np.linalg.norm(pred, axis=1) + 1e-12
    nt = np.linalg.norm(target, axis=1) + 1e-12
    cos = float(np.mean(np.sum(pred * target, axis=1) / (np_ * nt)))
    return mse, cos


def _export_clutch(cell: SymplecticCayleyClutch) -> Dict[str, Any]:
    with torch.no_grad():
        return {
            "d_h": cell.d_high,
            "d_l": cell.d_low,
            "om_h": (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy(),
            "om_l": (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy(),
            "c_mat": cell._get_coupling_matrix(torch.float64).cpu().numpy(),
            "P": cell.proj.weight.cpu().numpy(),
            "gamma": float(cell.gamma.item()),
            "tau": float(cell.tau),
            "dt_val": float(cell.dt.item()),
        }


def _np_gate(z: np.ndarray, p: Dict[str, Any], eps: float = 1e-8) -> np.ndarray:
    d_h = p["d_h"]
    hh, hl = z[:, :d_h], z[:, d_h:]
    p_hh = hh @ p["P"].T
    na = np.maximum(np.linalg.norm(p_hh, axis=1), eps)
    nb = np.maximum(np.linalg.norm(hl, axis=1), eps)
    cs = np.sum(p_hh * hl, axis=1) / (na * nb)
    return 1.0 / (1.0 + np.exp(-np.clip((cs - p["gamma"]) / p["tau"], -40.0, 40.0)))


def _np_step_with_k(z: np.ndarray, kg: np.ndarray, p: Dict[str, Any], inverse: bool = False) -> np.ndarray:
    d_h = p["d_h"]
    D = d_h + p["d_l"]
    B = z.shape[0]
    I = np.eye(D, dtype=np.float64)[None, :, :]
    om = np.zeros((B, D, D), dtype=np.float64)
    om[:, :d_h, :d_h] = p["om_h"]
    om[:, d_h:, d_h:] = p["om_l"]
    c_b = kg[:, None, None] * p["c_mat"][None, :, :]
    om[:, :d_h, d_h:] = -np.transpose(c_b, (0, 2, 1))
    om[:, d_h:, :d_h] = c_b
    dt = p["dt_val"]
    if not inverse:
        return np.linalg.solve(I - 0.5 * dt * om, (I + 0.5 * dt * om) @ z[:, :, None])[:, :, 0]
    return np.linalg.solve(I + 0.5 * dt * om, (I - 0.5 * dt * om) @ z[:, :, None])[:, :, 0]


def _np_newton_step_inv(z_curr: np.ndarray, p: Dict[str, Any], tol: float = 1e-12, max_iter: int = 12) -> Tuple[np.ndarray, int, float]:
    """
    Solve G(z) = C(z) z - z_curr = 0 using exact rank-1 Newton (Sherman-Morrison on C(z)^T G(z) = 0):
    Actually, equivalently solve H(z) = z - C(z)^{-1} z_curr = 0 with exact rank-1 derivative
    d/dz [C(z)^{-1} z_curr] = -C(z)^{-1} w v^T, so J_H = I + C(z)^{-1} w v^T -> O(D) Sherman-Morrison!
    """
    d_h, d_l = p["d_h"], p["d_l"]
    D = d_h + d_l
    B = z_curr.shape[0]
    dt = p["dt_val"]
    om_h, om_l, c_mat, P = p["om_h"], p["om_l"], p["c_mat"], p["P"]
    gamma, tau = p["gamma"], p["tau"]
    eps = 1e-8
    I = np.eye(D, dtype=np.float64)[None, :, :]
    om_prime = np.zeros((D, D), dtype=np.float64)
    om_prime[:d_h, d_h:] = -c_mat.T
    om_prime[d_h:, :d_h] = c_mat

    zp = z_curr.copy()
    max_res = 0.0
    iters_used = 0
    for it in range(1, max_iter + 1):
        iters_used = it
        hh, hl = zp[:, :d_h], zp[:, d_h:]
        p_hh = hh @ P.T
        na_raw = np.linalg.norm(p_hh, axis=1, keepdims=True)
        nb_raw = np.linalg.norm(hl, axis=1, keepdims=True)
        na = np.maximum(na_raw, eps)
        nb = np.maximum(nb_raw, eps)
        prod = na * nb
        cs = np.sum(p_hh * hl, axis=1, keepdims=True) / prod
        kg = 1.0 / (1.0 + np.exp(-np.clip((cs - gamma) / tau, -40.0, 40.0)))

        om = np.zeros((B, D, D), dtype=np.float64)
        om[:, :d_h, :d_h] = om_h
        om[:, d_h:, d_h:] = om_l
        c_b = kg[:, :, None] * c_mat[None, :, :]
        om[:, :d_h, d_h:] = -np.transpose(c_b, (0, 2, 1))
        om[:, d_h:, :d_h] = c_b

        lhs_fwd = I - 0.5 * dt * om
        rhs_fwd = I + 0.5 * dt * om
        # z_target = C(zp)^{-1} z_curr = rhs_fwd^{-1} (lhs_fwd @ z_curr)
        z_inv = np.linalg.solve(rhs_fwd, lhs_fwd @ z_curr[:, :, None])[:, :, 0]
        # Residual H(zp) = zp - z_inv
        res = zp - z_inv
        max_res = float(np.max(np.abs(res)))
        if max_res < tol:
            break

        # Exact derivative of -z_inv = -C(zp)^{-1} z_curr w.r.t. k is:
        # d(C^{-1})/dk * z_curr = -0.5 * dt * rhs_fwd^{-1} * om' * (z_curr + z_inv)
        # So J_H = I + u v^T where u = 0.5 * dt * rhs_fwd^{-1} (om' (z_curr + z_inv))
        u = 0.5 * dt * np.linalg.solve(rhs_fwd, ((z_curr + z_inv) @ om_prime.T)[:, :, None])[:, :, 0]
        dsig = (kg * (1.0 - kg)) / tau
        ga = (hl / prod) - np.where(na_raw >= eps, (cs / (na * na)) * p_hh, 0.0)
        gb = (p_hh / prod) - np.where(nb_raw >= eps, (cs / (nb * nb)) * hl, 0.0)
        v = dsig * np.concatenate([ga @ P, gb], axis=1)

        # Sherman-Morrison: (I + u v^T)^{-1} res = res - u * (v^T res) / (1 + v^T u)
        vr = np.sum(v * res, axis=1, keepdims=True)
        vu = np.sum(v * u, axis=1, keepdims=True)
        denom = np.where(np.abs(1.0 + vu) < 1e-12, np.sign(1.0 + vu + 1e-30) * 1e-12, 1.0 + vu)
        step = res - u * (vr / denom)
        zp = zp - step
    return zp, iters_used, max_res


def _train_base_clutch(seed: int = 0, steps: int = 180) -> Dict[str, Any]:
    d_h, d_l = 8, 4
    D = d_h + d_l
    torch.manual_seed(seed)
    cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    for _ in range(steps):
        x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
        h = torch.zeros(32, d_h, device="cuda", dtype=torch.float64)
        l = x0
        opt.zero_grad()
        for _t in range(64):
            h, l, _ = cell(h, l)
        F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward()
        opt.step()
    return _export_clutch(cell)


# ---------------------------------------------------------------------------
# Q1: Autonomous 65,536-step numerical inversion (NO gate history, NO ckpts)
# ---------------------------------------------------------------------------
def run_q1(base_p: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== Q1: Autonomous 65,536-Step Numerical Inversion (0 stored history/ckpts) ===", flush=True)
    d_h, d_l = base_p["d_h"], base_p["d_l"]
    k0_exact = 1.0 / (1.0 + math.exp(base_p["gamma"] / base_p["tau"]))
    B = 8
    T_list = [4096, 16384, 65536]
    # Generate 1 seed batch for clean comparison across all solvers + 2nd seed at 16384/65536
    rng = np.random.default_rng(9000)
    x0 = rng.normal(size=(B, d_l))
    z0 = np.concatenate([np.zeros((B, d_h), dtype=np.float64), x0], axis=1)

    z = z0.copy()
    snaps: Dict[int, np.ndarray] = {}
    for t in range(1, max(T_list) + 1):
        z = _np_step_with_k(z, _np_gate(z, base_p), base_p, inverse=False)
        if t in T_list:
            snaps[t] = z.copy()

    # Solvers: fixed-point (4, 8, 16, 32), adaptive tol (1e-12, max 64), Newton (tol 1e-12, max 12)
    solvers = [
        ("fp_4", "fp", 4, 0.0),
        ("fp_8", "fp", 8, 0.0),
        ("fp_16", "fp", 16, 0.0),
        ("fp_32", "fp", 32, 0.0),
        ("fp_adaptive_1e-12", "fp_adapt", 64, 1e-12),
        ("newton_sherman_morrison", "newton", 12, 1e-12),
    ]
    out: Dict[str, Any] = {}
    for T in (16384, 65536):
        zT = snaps[T]
        t_res = {}
        for name, kind, max_it, tol in solvers:
            t0 = time.perf_counter()
            zr = zT.copy()
            max_res = 0.0
            total_iters = 0
            for t in range(T - 1, -1, -1):
                if t == 0:
                    zr = _np_step_with_k(zr, np.full(B, k0_exact), base_p, inverse=True)
                    total_iters += 1
                elif kind == "fp":
                    zp = zr.copy()
                    for _it in range(max_it):
                        zn = _np_step_with_k(zr, _np_gate(zp, base_p), base_p, inverse=True)
                        if _it == max_it - 1:
                            max_res = max(max_res, float(np.max(np.abs(zn - zp))))
                        zp = zn
                    zr = zp
                    total_iters += max_it
                elif kind == "fp_adapt":
                    zp = zr.copy()
                    used = 0
                    for it in range(1, max_it + 1):
                        used = it
                        zn = _np_step_with_k(zr, _np_gate(zp, base_p), base_p, inverse=True)
                        r = float(np.max(np.abs(zn - zp)))
                        zp = zn
                        if r < tol:
                            max_res = max(max_res, r)
                            break
                        if it == max_it:
                            max_res = max(max_res, r)
                    zr = zp
                    total_iters += used
                else:
                    zr, used, r = _np_newton_step_inv(zr, base_p, tol=tol, max_iter=max_it)
                    max_res = max(max_res, r)
                    total_iters += used
            elapsed_ms = (time.perf_counter() - t0) * 1e3
            mse, cos = _mse_cos(zr[:, d_h:], x0)
            sample_mses = np.mean((zr[:, d_h:] - x0) ** 2, axis=1)
            fail_rate = float(np.mean(sample_mses > 1e-6))
            t_res[name] = {
                "signal_mse": mse,
                "signal_cos": cos,
                "max_state_err": float(np.max(np.abs(zr - z0))),
                "max_step_residual": max_res,
                "mean_iters_per_step": total_iters / T,
                "failure_rate_gt_1e-6": fail_rate,
                "time_ms": elapsed_ms,
            }
            print(
                f"  T={T:5d} {name:24s} | MSE={mse:.2e} cos={cos:+.4f} "
                f"| res={max_res:.1e} | it={total_iters/T:.2f} | fail={fail_rate:.2f} | {elapsed_ms:.0f} ms",
                flush=True,
            )
        out[str(T)] = t_res
    return out


# ---------------------------------------------------------------------------
# Q2: Corrected rectangular J_signal SV formula (S, P) + 5-regime check + 3-seed study
# ---------------------------------------------------------------------------
def _exact_sv_full_torch(w: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    alpha = (w * v).sum(dim=-1)
    beta = w.norm(dim=-1) * v.norm(dim=-1)
    tr2 = 2.0 + 2.0 * alpha + beta * beta
    det_abs = (1.0 + alpha).abs()
    s_plus = torch.sqrt(torch.clamp(tr2 + 2.0 * det_abs, min=1e-30))
    s_minus = torch.sqrt(torch.clamp(tr2 - 2.0 * det_abs, min=0.0))
    return 0.5 * (s_plus + s_minus), 0.5 * (s_plus - s_minus)


def _exact_sv_rect_signal_torch(w: torch.Tensor, v: torch.Tensor, d_h: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact O(D) singular values of rectangular J_signal = C (E + w b^T) where E embeds the last d_l coords:
      a = E^T w,  b = E^T v
      S = 2 + 2 a^T b + ||w||^2 ||b||^2
      P = (1 + a^T b)^2 + (||w||^2 - ||a||^2) ||b||^2
      sigma_pm = sqrt( (S +/- sqrt(max(0, S^2 - 4P))) / 2 )
    """
    a = w[:, d_h:]
    b = v[:, d_h:]
    ab = (a * b).sum(dim=-1)
    w2 = (w * w).sum(dim=-1)
    a2 = (a * a).sum(dim=-1)
    b2 = (b * b).sum(dim=-1)
    S = 2.0 + 2.0 * ab + w2 * b2
    P = (1.0 + ab) ** 2 + (w2 - a2) * b2
    disc = torch.sqrt(torch.clamp(S * S - 4.0 * P, min=0.0))
    sp = torch.sqrt(torch.clamp(0.5 * (S + disc), min=0.0))
    sm = torch.sqrt(torch.clamp(0.5 * (S - disc), min=0.0))
    return sp, sm


def _clutch_sv_exact(
    cell: SymplecticCayleyClutch, h_h: torch.Tensor, h_l: torch.Tensor, rect_signal: bool = False, eps: float = 1e-8
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = h_h.shape[0]
    d_h, d_l = cell.d_high, cell.d_low
    D = d_h + d_l
    dtype, device = h_h.dtype, h_h.device
    P = cell.proj.weight
    p_hh = h_h @ P.T
    na_raw = p_hh.norm(dim=-1, keepdim=True)
    nb_raw = h_l.norm(dim=-1, keepdim=True)
    na = na_raw.clamp(min=eps)
    nb = nb_raw.clamp(min=eps)
    prod = na * nb
    cs = (p_hh * h_l).sum(dim=-1, keepdim=True) / prod
    kg = torch.sigmoid((cs - cell.gamma) / cell.tau)

    om_h = 0.5 * (cell.a_high - cell.a_high.T)
    om_l = 0.5 * (cell.a_low - cell.a_low.T)
    c_mat = cell._get_coupling_matrix(dtype)
    dt = cell.dt

    om = torch.zeros(B, D, D, dtype=dtype, device=device)
    om[:, :d_h, :d_h] = om_h
    om[:, d_h:, d_h:] = om_l
    c_b = kg.unsqueeze(-1) * c_mat.unsqueeze(0)
    om[:, :d_h, d_h:] = -c_b.transpose(-1, -2)
    om[:, d_h:, :d_h] = c_b

    om_prime = torch.zeros(D, D, dtype=dtype, device=device)
    om_prime[:d_h, d_h:] = -c_mat.T
    om_prime[d_h:, :d_h] = c_mat

    I = torch.eye(D, dtype=dtype, device=device).unsqueeze(0)
    lhs = I - 0.5 * dt * om
    rhs_m = I + 0.5 * dt * om
    z = torch.cat([h_h, h_l], dim=-1)
    z_out = torch.linalg.solve(lhs, torch.bmm(rhs_m, z.unsqueeze(-1))).squeeze(-1)
    u = 0.5 * dt * torch.linalg.solve(lhs, (z + z_out) @ om_prime.T).unsqueeze(-1)
    tmp = torch.linalg.solve(lhs.transpose(-1, -2), u)
    w = torch.bmm(rhs_m.transpose(-1, -2), tmp).squeeze(-1)

    dsig = (kg * (1.0 - kg)) / cell.tau
    g_a = (h_l / prod) - torch.where(na_raw >= eps, (cs / (na * na)) * p_hh, torch.zeros_like(p_hh))
    g_b = (p_hh / prod) - torch.where(nb_raw >= eps, (cs / (nb * nb)) * h_l, torch.zeros_like(h_l))
    v = dsig * torch.cat([g_a @ P, g_b], dim=-1)

    if rect_signal:
        return _exact_sv_rect_signal_torch(w, v, d_h)
    return _exact_sv_full_torch(w, v)


def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Corrected Rectangular J_signal SV Formula (S, P) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l

    torch.manual_seed(77)
    cl = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).double()
    cl.train()

    def _verify(name: str, model: SymplecticCayleyClutch, z_pt: torch.Tensor) -> Dict[str, float]:
        z_req = z_pt.clone().requires_grad_(True)
        Jac = torch.autograd.functional.jacobian(
            lambda zv: torch.cat(model(zv[:d_h].unsqueeze(0), zv[d_h:].unsqueeze(0))[:2], dim=-1)[0], z_req
        ).detach().numpy()
        sv_f = np.linalg.svd(Jac, compute_uv=False)
        sv_s = np.linalg.svd(Jac[:, d_h:], compute_uv=False)
        spf, smf = _clutch_sv_exact(model, z_pt[:d_h].unsqueeze(0), z_pt[d_h:].unsqueeze(0), rect_signal=False)
        sps, sms = _clutch_sv_exact(model, z_pt[:d_h].unsqueeze(0), z_pt[d_h:].unsqueeze(0), rect_signal=True)
        rec = {
            "full_rel_err_smax": abs(float(spf.item()) - float(sv_f[0])) / max(float(sv_f[0]), 1e-12),
            "rect_sig_mon_smax": float(sps.item()),
            "rect_sig_auto_smax": float(sv_s[0]),
            "rect_sig_mon_smin": float(sms.item()),
            "rect_sig_auto_smin": float(sv_s[-1]),
            "rect_sig_err_smax": abs(float(sps.item()) - float(sv_s[0])),
            "rect_sig_err_smin": abs(float(sms.item()) - float(sv_s[-1])),
        }
        print(
            f"  {name:18s} | full_rel={rec['full_rel_err_smax']:.2e} "
            f"| rect_smax={rec['rect_sig_mon_smax']:.6f} vs {rec['rect_sig_auto_smax']:.6f} (err={rec['rect_sig_err_smax']:.2e}) "
            f"| rect_smin={rec['rect_sig_mon_smin']:.6f} vs {rec['rect_sig_auto_smin']:.6f} (err={rec['rect_sig_err_smin']:.2e})",
            flush=True,
        )
        return rec

    gen = torch.Generator().manual_seed(123)
    x0 = torch.randn(d_l, dtype=torch.float64, generator=gen)
    # Build near-zero p_hh with ||p_hh|| = 5e-9 < 1e-8
    h_near = torch.randn(d_h, dtype=torch.float64, generator=gen)
    p_norm = (cl.proj.weight @ h_near).norm().item()
    h_near = h_near * (5e-9 / p_norm)
    # Trained-param perturbation
    cl_tr = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).double()
    with torch.no_grad():
        cl_tr.proj.weight.mul_(1.7)
        cl_tr.a_high.add_(0.3 * torch.randn_like(cl_tr.a_high, dtype=torch.float64))
    cl_tr.train()
    z_rand = torch.randn(D, dtype=torch.float64, generator=gen)
    z_dist = z_rand + torch.randn(D, dtype=torch.float64, generator=gen) * 0.15

    verify = {
        "zero_high_state": _verify("h_h=0", cl, torch.cat([torch.zeros(d_h, dtype=torch.float64), x0])),
        "nonzero_random": _verify("nonzero_random", cl, z_rand),
        "near_zero_5e-9": _verify("near_zero_5e-9", cl, torch.cat([h_near, x0])),
        "trained_params": _verify("trained_params", cl_tr, z_rand),
        "distractor_traj": _verify("distractor_traj", cl, z_dist),
    }

    # 3-seed regularization study with corrected rectangular formula
    configs = [
        ("unmonitored", 0.0, False),
        ("J_full_lam_0p01", 0.01, False),
        ("J_signal_rect_0p5", 0.5, True),
        ("J_signal_rect_5p0", 5.0, True),
    ]
    runs: Dict[str, Any] = {}
    for label, lam, rect_sig in configs:
        rows = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).cuda().double()
            dec = nn.Linear(D, d_l, bias=False).cuda().double()
            opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
            for _ in range(100):
                x0_b = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
                h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0_b
                opt.zero_grad()
                pen = torch.tensor(0.0, device="cuda", dtype=torch.float64)
                for _t in range(32):
                    if lam > 0.0:
                        sp, sm = _clutch_sv_exact(cell, h, l, rect_signal=rect_sig)
                        pen = pen + ((sp - sm) ** 2).mean()
                    h, l, _ = cell(h, l)
                loss = F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0_b)
                if lam > 0.0:
                    loss = loss + lam * (pen / 32.0)
                loss.backward()
                opt.step()

            x_te = torch.randn(16, d_l, device="cuda", dtype=torch.float64, generator=torch.Generator(device="cuda").manual_seed(555 + seed))
            h, l = torch.zeros(16, d_h, device="cuda", dtype=torch.float64), x_te
            with torch.no_grad():
                for _t in range(32):
                    h, l, _ = cell(h, l)
                pred = dec(torch.cat([h, l], dim=-1))
                ev_mse = float(F.mse_loss(pred, x_te).item())
                ev_cos = float(F.cosine_similarity(pred, x_te, dim=-1).mean().item())
            z_j = torch.cat([torch.zeros(d_h, device="cuda", dtype=torch.float64), x_te[0]], dim=0).requires_grad_(True)
            J32 = torch.autograd.functional.jacobian(
                lambda zv: torch.cat([cell(zv[:d_h].unsqueeze(0), zv[d_h:].unsqueeze(0))[0][0], cell(zv[:d_h].unsqueeze(0), zv[d_h:].unsqueeze(0))[1][0]]) if False else
                _roll_n(cell, zv, d_h, 32), z_j
            ).detach().cpu().numpy()
            sv_f = np.linalg.svd(J32, compute_uv=False)
            sv_s = np.linalg.svd(J32[:, d_h:], compute_uv=False)
            rows.append({
                "seed": seed, "eval_mse": ev_mse, "eval_cos": ev_cos,
                "cond_J32_full": float(sv_f[0] / max(sv_f[-1], 1e-30)),
                "cond_J32_sig": float(sv_s[0] / max(sv_s[-1], 1e-30)),
            })
        runs[label] = rows
        print(
            f"  Reg {label:18s} | med MSE={np.median([r['eval_mse'] for r in rows]):.2e} "
            f"| med cond_full={np.median([r['cond_J32_full'] for r in rows]):.2e} "
            f"| med cond_sig={np.median([r['cond_J32_sig'] for r in rows]):.4f}",
            flush=True,
        )
    return {"five_regime_verification": verify, "multi_seed_regularization": runs}


def _roll_n(cell: SymplecticCayleyClutch, zv: torch.Tensor, d_h: int, n: int) -> torch.Tensor:
    hc, lc = zv[:d_h].unsqueeze(0), zv[d_h:].unsqueeze(0)
    for _ in range(n):
        hc, lc, _ = cell(hc, lc)
    return torch.cat([hc[0], lc[0]], dim=0)


# ---------------------------------------------------------------------------
# Q3: Learning what to remember (STORE, NOISE, UPDATE, FORGET — NO m=x0 init!)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Learning What to Remember (STORE / NOISE / UPDATE / FORGET) ===", flush=True)
    dv = 4
    d_tok = 4  # one-hot [NOISE, STORE, UPDATE, FORGET]
    d_in = d_tok + dv
    dh = 16
    L_seq = 24

    def _sample_episode(B: int, scenario: str = "mixed", seed: int | None = None):
        gen = torch.Generator(device="cuda").manual_seed(seed) if seed is not None else None
        toks = torch.zeros(B, L_seq, d_tok, dtype=torch.float64, device="cuda")
        vals = torch.randn(B, L_seq, dv, dtype=torch.float64, device="cuda", generator=gen) * 0.5
        targets = torch.zeros(B, dv, dtype=torch.float64, device="cuda")

        toks[:, :, 0] = 1.0  # default NOISE
        for b in range(B):
            sc = scenario
            if sc == "mixed":
                r = torch.rand(1, device="cuda", generator=gen).item()
                sc = "store_noise" if r < 0.34 else ("store_update" if r < 0.67 else "store_forget")
            t_s = int(torch.randint(1, 5, (1,), device="cuda", generator=gen).item())
            x_s = torch.randn(dv, dtype=torch.float64, device="cuda", generator=gen)
            toks[b, t_s] = 0.0; toks[b, t_s, 1] = 1.0; vals[b, t_s] = x_s
            if sc == "store_noise":
                targets[b] = x_s
            elif sc == "store_update":
                t_u = int(torch.randint(10, 16, (1,), device="cuda", generator=gen).item())
                x_u = torch.randn(dv, dtype=torch.float64, device="cuda", generator=gen)
                toks[b, t_u] = 0.0; toks[b, t_u, 2] = 1.0; vals[b, t_u] = x_u
                targets[b] = x_u
            elif sc == "store_forget":
                t_f = int(torch.randint(10, 16, (1,), device="cuda", generator=gen).item())
                toks[b, t_f] = 0.0; toks[b, t_f, 3] = 1.0; vals[b, t_f] = 0.0
                targets[b] = 0.0
        return torch.cat([toks, vals], dim=-1), targets

    out: Dict[str, Any] = {}
    for arch in ("unrestricted_cayley_rnn", "gated_memory_cell", "adaptive_clutch_gated"):
        torch.manual_seed(0)
        w_in = nn.Linear(d_in, dh, dtype=torch.float64, device="cuda")
        a_skew = nn.Parameter(torch.randn(dh, dh, dtype=torch.float64, device="cuda") * 0.1)
        g_write = nn.Linear(d_in + dh, dh, dtype=torch.float64, device="cuda")
        g_forget = nn.Linear(d_in + dh, dh, dtype=torch.float64, device="cuda")
        nn.init.constant_(g_write.bias, -2.0)
        nn.init.constant_(g_forget.bias, 2.0)
        dec = nn.Linear(dh, dv, bias=False, dtype=torch.float64, device="cuda")
        I_h = torch.eye(dh, dtype=torch.float64, device="cuda")
        params = [*w_in.parameters(), a_skew, *g_write.parameters(), *g_forget.parameters(), *dec.parameters()]
        opt = torch.optim.Adam(params, lr=1.5e-2)

        def fwd(seq: torch.Tensor) -> torch.Tensor:
            B = seq.shape[0]
            h = torch.zeros(B, dh, dtype=torch.float64, device="cuda")
            om = 0.5 * (a_skew - a_skew.T)
            C = torch.linalg.solve(I_h - 0.04 * om, I_h + 0.04 * om)
            for t in range(L_seq):
                x_t = seq[:, t]
                if arch == "unrestricted_cayley_rnn":
                    h = h @ C.T + w_in(x_t)
                elif arch == "gated_memory_cell":
                    cat = torch.cat([x_t, h], dim=-1)
                    gw = torch.sigmoid(g_write(cat))
                    gf = torch.sigmoid(g_forget(cat))
                    h = gf * h + gw * w_in(x_t)
                else:
                    # Adaptive clutch: Cayley-rotated working-memory context drives write/forget gates
                    cat = torch.cat([x_t, h @ C.T], dim=-1)
                    gw = torch.sigmoid(g_write(cat))
                    gf = torch.sigmoid(g_forget(cat))
                    h = gf * h + gw * w_in(x_t)
            return dec(h)

        for _ in range(250):
            seq, tgt = _sample_episode(64, "mixed")
            opt.zero_grad()
            F.mse_loss(fwd(seq), tgt).backward()
            opt.step()

        sc_res = {}
        with torch.no_grad():
            for sc in ("store_noise", "store_update", "store_forget"):
                seq, tgt = _sample_episode(128, sc, seed=700 + hash(sc) % 100)
                pred = fwd(seq)
                mse = float(F.mse_loss(pred, tgt).item())
                cos = float(F.cosine_similarity(pred, tgt, dim=-1).mean().item()) if sc != "store_forget" else 0.0
                sc_res[sc] = {"mse": mse, "cos": cos}
        out[arch] = sc_res
        print(
            f"  {arch:24s} | noise: {sc_res['store_noise']['mse']:.2e} ({sc_res['store_noise']['cos']:+.3f}) "
            f"| update: {sc_res['store_update']['mse']:.2e} ({sc_res['store_update']['cos']:+.3f}) "
            f"| forget: {sc_res['store_forget']['mse']:.2e}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: 6-way ablation isolating Cayley coupling in associative KV memory
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: 6-Way Ablation Isolating Cayley Coupling in Associative KV ===", flush=True)
    K_pairs, dk, dv = 4, 8, 4
    train_delay = 16
    eval_delays = [16, 48, 96]

    def _batch(B: int, delay: int, seed: int | None = None):
        gen = torch.Generator(device="cuda").manual_seed(seed) if seed is not None else None
        keys = F.normalize(torch.randn(B, K_pairs, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
        vals = torch.randn(B, K_pairs, dv, dtype=torch.float64, device="cuda", generator=gen)
        q_idx = torch.randint(0, K_pairs, (B,), device="cuda", generator=gen)
        q_key = keys[torch.arange(B, device="cuda"), q_idx]
        tgt = vals[torch.arange(B, device="cuda"), q_idx]
        dists = torch.randn(B, delay, dk + dv, dtype=torch.float64, device="cuda", generator=gen) * 0.2
        return keys, vals, q_key, tgt, dists

    def _eval(name: str, fwd_fn, n_params: int, state_bytes: int) -> Dict[str, Any]:
        delays = {}
        with torch.no_grad():
            for d in eval_delays:
                keys, vals, q_key, tgt, dists = _batch(256, d, seed=900 + d)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred = fwd_fn(keys, vals, q_key, dists)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1e3
                delays[str(d)] = {
                    "mse": float(F.mse_loss(pred, tgt).item()),
                    "cos": float(F.cosine_similarity(pred, tgt, dim=-1).mean().item()),
                    "latency_ms": ms,
                }
        print(
            f"  {name:24s} ({n_params:4d}p, {state_bytes:3d}B) | d=16: {delays['16']['mse']:.3f} ({delays['16']['cos']:+.3f}) "
            f"| d=96: {delays['96']['mse']:.3f} ({delays['96']['cos']:+.3f})",
            flush=True,
        )
        return {"params": n_params, "state_bytes": state_bytes, "delays": delays}

    out: Dict[str, Any] = {}
    M_bytes = dv * dk * 8  # 4*8*8 = 256 bytes

    # 1. Raw outer-product memory (untrained, optimal scalar d_k/(d_k+K-1))
    scale = dk / (dk + K_pairs - 1)
    def raw_fwd(keys, vals, q_key, dists):
        M = torch.einsum("bkv,bkd->bvd", vals, keys)
        # No write gate -> distractors contaminate M directly
        M = M + torch.einsum("btv,btd->bvd", dists[:, :, dk:], dists[:, :, :dk])
        return scale * torch.bmm(M, q_key.unsqueeze(-1)).squeeze(-1)
    out["raw_outer_product"] = _eval("raw_outer_product", raw_fwd, 0, M_bytes)

    def _train_outer(mode: str):
        torch.manual_seed(0)
        wk = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
        wq = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
        wv = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
        dec = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
        g_w = nn.Linear(dk + dv, 1, dtype=torch.float64, device="cuda")
        nn.init.constant_(g_w.bias, -2.0)
        a_skew = nn.Parameter(torch.randn(dk, dk, dtype=torch.float64, device="cuda") * 0.1)
        gate_q = nn.Linear(dk + dv, 1, dtype=torch.float64, device="cuda")
        I_k = torch.eye(dk, dtype=torch.float64, device="cuda")

        params = [*wk.parameters(), *wq.parameters(), *wv.parameters(), *dec.parameters()]
        if mode in ("gated_outer", "fixed_cayley_query", "state_dep_cayley"):
            params += [*g_w.parameters()]
        if mode in ("fixed_cayley_query", "state_dep_cayley"):
            params += [a_skew]
        if mode == "state_dep_cayley":
            params += [*gate_q.parameters()]
        opt = torch.optim.Adam(params, lr=2e-2)

        def fwd(keys, vals, q_key, dists):
            M = torch.einsum("bkv,bkd->bvd", wv(vals), wk(keys))
            if mode == "learned_outer":
                M = M + torch.einsum("btv,btd->bvd", wv(dists[:, :, dk:]), wk(dists[:, :, :dk]))
            else:
                gd = torch.sigmoid(g_w(dists)).squeeze(-1)
                M = M + torch.einsum("bt,btv,btd->bvd", gd, wv(dists[:, :, dk:]), wk(dists[:, :, :dk]))
            q = wq(q_key)
            if mode == "fixed_cayley_query":
                om = 0.5 * (a_skew - a_skew.T)
                C = torch.linalg.solve(I_k - 0.04 * om, I_k + 0.04 * om)
                q = q @ C.T
            elif mode == "state_dep_cayley":
                om = 0.5 * (a_skew - a_skew.T)
                v_probe = torch.bmm(M, q.unsqueeze(-1)).squeeze(-1)
                kg = torch.sigmoid(gate_q(torch.cat([q, v_probe], dim=-1)))
                om_b = kg.unsqueeze(-1) * om.unsqueeze(0)
                Ib = I_k.unsqueeze(0)
                q = torch.linalg.solve(Ib - 0.04 * om_b, torch.bmm(Ib + 0.04 * om_b, q.unsqueeze(-1))).squeeze(-1)
            return dec(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1))

        for _ in range(180):
            keys, vals, q_key, tgt, dists = _batch(64, train_delay)
            opt.zero_grad()
            F.mse_loss(fwd(keys, vals, q_key, dists), tgt).backward()
            opt.step()
        return _eval(mode, fwd, sum(p.numel() for p in params), M_bytes)

    for m in ("learned_outer", "gated_outer", "fixed_cayley_query", "state_dep_cayley"):
        out[m] = _train_outer(m)

    # 6. Attention reference
    torch.manual_seed(0)
    wq = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
    wk = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
    wv = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
    temp = nn.Parameter(torch.tensor(2.0, dtype=torch.float64, device="cuda"))
    opt = torch.optim.Adam([*wq.parameters(), *wk.parameters(), *wv.parameters(), temp], lr=2e-2)
    def attn_fwd(keys, vals, q_key, dists):
        scores = torch.bmm(wq(q_key).unsqueeze(1), wk(keys).transpose(-1, -2)) * torch.exp(temp.clamp(-2.0, 3.0)) / math.sqrt(dk)
        return torch.bmm(torch.softmax(scores, dim=-1), wv(vals)).squeeze(1)
    for _ in range(180):
        keys, vals, q_key, tgt, dists = _batch(64, train_delay)
        opt.zero_grad()
        F.mse_loss(attn_fwd(keys, vals, q_key, dists), tgt).backward()
        opt.step()
    out["attention_kv"] = _eval("attention_kv", attn_fwd, sum(p.numel() for p in [*wq.parameters(), *wk.parameters(), *wv.parameters(), temp]), K_pairs * (dk + dv) * 8)
    return out


# ---------------------------------------------------------------------------
# Q5: Memory capacity scaling sweep (K in {1..128} x d_k in {8..128})
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Memory Capacity Scaling Sweep (K x d_k vs (K-1)/(d_k+K-1)) ===", flush=True)
    Ks = [1, 2, 4, 8, 16, 32, 64, 128]
    dks = [8, 16, 32, 64, 128]
    dv = 4
    B = 512
    grid = []
    with torch.no_grad():
        for dk in dks:
            for K in Ks:
                gen = torch.Generator(device="cuda").manual_seed(1000 * dk + K)
                keys = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                vals = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen)
                q_idx = torch.randint(0, K, (B,), device="cuda", generator=gen)
                q = keys[torch.arange(B, device="cuda"), q_idx]
                tgt = vals[torch.arange(B, device="cuda"), q_idx]

                mse_theory = (K - 1.0) / (dk + K - 1.0)
                opt_scale = dk / (dk + K - 1.0)

                # 1. Empirical outer-product memory (optimal scalar)
                M_out = torch.einsum("bkv,bkd->bvd", vals, keys)
                pred_out = opt_scale * torch.bmm(M_out, q.unsqueeze(-1)).squeeze(-1)
                mse_out = float(F.mse_loss(pred_out, tgt).item())

                # 2. Delta-rule associative fast weights (Widrow-Hoff: M <- M + (v - M k) k^T)
                M_del = torch.zeros(B, dv, dk, dtype=torch.float64, device="cuda")
                for i in range(K):
                    ki = keys[:, i]
                    vi = vals[:, i]
                    err = vi - torch.bmm(M_del, ki.unsqueeze(-1)).squeeze(-1)
                    M_del = M_del + torch.bmm(err.unsqueeze(-1), ki.unsqueeze(1))
                pred_del = torch.bmm(M_del, q.unsqueeze(-1)).squeeze(-1)
                mse_del = float(F.mse_loss(pred_del, tgt).item())

                # 3. Sharp softmax-attention reference (beta=20)
                scores = torch.bmm(q.unsqueeze(1), keys.transpose(-1, -2)) * 20.0
                pred_att = torch.bmm(torch.softmax(scores, dim=-1), vals).squeeze(1)
                mse_att = float(F.mse_loss(pred_att, tgt).item())

                ratio_del = mse_del / max(mse_theory, 1e-12)
                grid.append({
                    "dk": dk, "K": K,
                    "mse_theory": mse_theory,
                    "mse_outer_emp": mse_out,
                    "mse_delta_rule": mse_del,
                    "mse_attention_b20": mse_att,
                    "delta_over_theory_ratio": ratio_del,
                })
            # Print summary row per d_k
            row_d = [r for r in grid if r["dk"] == dk]
            s = " | ".join(f"K={r['K']:3d}: th={r['mse_theory']:.2f} del={r['mse_delta_rule']:.2f}" for r in row_d if r["K"] in (4, 16, 64, 128))
            print(f"  dk={dk:3d} -> {s}", flush=True)
    return {"Ks": Ks, "dks": dks, "dv": dv, "B": B, "grid": grid}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    print("Training base adaptive clutch (fixed_64, seed 0)...", flush=True)
    base_p = _train_base_clutch(seed=0, steps=180)

    q1 = run_q1(base_p)
    q2 = run_q2()
    q3 = run_q3()
    q4 = run_q4()
    q5 = run_q5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round6_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_autonomous_65536_inversion": q1,
        "Q2_corrected_rect_signal_sv": q2,
        "Q3_learned_admission_and_forgetting": q3,
        "Q4_cayley_kv_6way_ablation": q4,
        "Q5_memory_capacity_scaling": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
