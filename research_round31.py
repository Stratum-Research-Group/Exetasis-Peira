#!/usr/bin/env python3
"""
research_round31.py — Focused Round 31 completing Q5B, Q5D, exact-order Q1, & profiled Q3:
  - Q5B (PRIORITY): Smoothed-covariance adaptive retention gamma_t across 4 regimes
    (noisy_stationary, abrupt_90deg, noisy_abrupt_45deg, gradual_rotation), 40 seeds each,
    retaining every individual seed overlap.
  - Q5D (PRIORITY): Huber-weighted autonomous PCA geometric memory (zero true projector)
    vs raw_adaptive, hedge_per_out, R30b baseline, and true-subspace oracle across 30 seeds.
  - Q1: Exact reverse-time ordered causal sensitivity M_t = M_{t-1} @ J_t^{-1}
    compared directly against the wrong left-multiplied J_t^{-1} P J_t^{-T} order
    through H=16,384 (D=12, f32), discarding full trajectory before reconstruction.
  - Q3: Full per-stage millisecond profile of the 6-stage N=10,000,000 (d=384, batch=64)
    pipeline comparing exact torch.topk vs two-pass block-max top-k (+ top-1 agreement).

Writes structured JSON to runs_v3/research_round31/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round31"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _log_e_alpha(V: float, R: float, alpha: float = 1.0) -> float:
    av = max(alpha * V, 1e-300)
    r2 = max(2.0 * R * R, 1e-300)
    x = math.log(av) - math.log(r2)
    lae = (x + math.log1p(math.exp(-x))) if x > 0.0 else math.log1p(math.exp(x))
    return 0.5 * (math.log(av) - lae)


# ---------------------------------------------------------------------------
# Q5B: Smoothed-covariance adaptive retention gamma_t (4 regimes, 40 seeds)
# ---------------------------------------------------------------------------
def run_q5b() -> Dict[str, Any]:
    print("\n=== Q5B: Smoothed-Covariance Adaptive Retention gamma_t (4 Regimes, 40 Seeds) ===", flush=True)
    dv = 8
    regimes = [
        ("noisy_stationary", "static", 0.0, 1.5),
        ("abrupt_90deg", "abrupt", 90.0, 0.1),
        ("noisy_abrupt_45deg", "abrupt", 45.0, 0.5),
        ("gradual_2deg_step", "gradual", 2.0, 0.3),
    ]
    out = {}
    for rname, mode, ang_deg, noise in regimes:
        th = math.radians(ang_deg)
        ovs = {k: [] for k in ("g_0p50", "g_0p85", "g_0p95", "adapt_r30b", "adapt_smoothed")}
        for seed in range(40):
            g = torch.Generator(device="cuda").manual_seed(31500 + seed * 31 + hash(rname) % 997)
            Q, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
            Q0 = Q[:, :4]; Qo = Q[:, 4:]
            Q1 = Q0.clone()
            Q1[:, 0] = math.cos(th) * Q0[:, 0] + math.sin(th) * Qo[:, 0]
            Q1, _ = torch.linalg.qr(Q1)
            # Pre-generate exact same data sequence for all 5 methods
            seq_E, seq_Qt = [], []
            for t in range(60):
                if mode == "static": Qt = Q0
                elif mode == "abrupt": Qt = Q0 if t < 30 else Q1
                else:
                    ang_t = math.radians(ang_deg * t)
                    Qt = Q0.clone()
                    Qt[:, 0] = math.cos(ang_t) * Q0[:, 0] + math.sin(ang_t) * Qo[:, 0]
                    Qt, _ = torch.linalg.qr(Qt)
                X = torch.randn(32, dv, device="cuda", generator=g)
                E = (X @ Qt @ Qt.T) + noise * torch.randn(32, dv, device="cuda", generator=g)
                seq_E.append(E); seq_Qt.append(Qt)
            Q_target = seq_Qt[-1]

            for key in ovs:
                C = torch.zeros(dv, dv, device="cuda")
                C_fast = torch.zeros(dv, dv, device="cuda")
                Q_prev = Q0.clone()
                for t in range(60):
                    E = seq_E[t]; Cb = (E.T @ E) / 32.0
                    if key == "g_0p50": gam = 0.50
                    elif key == "g_0p85": gam = 0.85
                    elif key == "g_0p95": gam = 0.95
                    elif key == "adapt_r30b":
                        _, eb = torch.linalg.eigh(Cb); Qb = eb[:, -4:]
                        d_t = 1.0 - float((Qb.T @ Q_prev).square().sum().item() / 4.0)
                        evb = torch.linalg.eigvalsh(Cb)
                        nu_t = float(evb[:4].mean().item() / max(evb[4:].mean().item(), 1e-6))
                        gam = max(0.20, min(0.97, 0.80 + 0.25 * nu_t - 0.90 * d_t))
                        Q_prev = Qb
                    else:
                        # Smoothed fast vs slow covariance drift test (immune to single-batch noise!)
                        C_fast = 0.60 * C_fast + 0.40 * Cb
                        if t < 5:
                            gam = 0.50
                        else:
                            _, ef = torch.linalg.eigh(C_fast); _, es = torch.linalg.eigh(C)
                            ov_fs = float((ef[:, -4:].T @ es[:, -4:]).square().sum().item() / 4.0)
                            d_smooth = 1.0 - ov_fs
                            evs = torch.linalg.eigvalsh(C)
                            nu_s = float(evs[:4].mean().item() / max(evs[4:].mean().item(), 1e-6))
                            # Subtract expected noise floor jitter: real drift only fires when d_smooth > 0.15!
                            d_excess = max(0.0, d_smooth - 0.15)
                            gam = max(0.25, min(0.96, 0.90 + 0.10 * nu_s - 2.2 * d_excess))
                    C = gam * C + (1.0 - gam) * Cb
                _, ev = torch.linalg.eigh(C)
                ovs[key].append(float((ev[:, -4:].T @ Q_target).square().sum().item() / 4.0))
        out[rname] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_seed": v} for k, v in ovs.items()}
        m = {k: out[rname][k]["mean"] for k in ovs}
        print(f"  {rname:20s} | 0.50:{m['g_0p50']:.4f} 0.85:{m['g_0p85']:.4f} 0.95:{m['g_0p95']:.4f} | r30b:{m['adapt_r30b']:.4f} | SMOOTH:{m['adapt_smoothed']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5D: Huber-weighted autonomous PCA geometric memory (30 seeds)
# ---------------------------------------------------------------------------
def run_q5d() -> Dict[str, Any]:
    print("\n=== Q5D: Huber-Weighted Autonomous PCA Geometric Memory (30 Seeds) ===", flush=True)
    dk, dv, B, T, Tw, Tshift = 16, 8, 32, 2560, 512, 1536
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)
    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    keys = ["raw_adaptive", "hedge_per_out", "auto_geo_r30b", "auto_geo_huber_pca", "true_subspace_oracle"]
    chg = {k: [] for k in keys}; sta = {k: [] for k in keys}; ovs = []
    for seed in range(31800, 31830):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]
        P0 = Q0 @ Q0.T; P1 = Q1 @ Q1.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        sq = _feat(q); q_base = q @ W1 + 2.0 * (q @ W2).square()
        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda")
            lw_tr = torch.zeros(B, 2, 4, device="cuda")
            lw_a1 = torch.zeros(B, 2, 4, device="cuda")
            lw_a2 = torch.zeros(B, 2, 4, device="cuda")
            C1 = torch.zeros(dv, dv, device="cuda"); Q1a0 = torch.eye(dv, device="cuda")[:, :4]; Q1a1 = torch.eye(dv, device="cuda")[:, 4:]
            P1a0 = Q1a0 @ Q1a0.T; P1a1 = Q1a1 @ Q1a1.T
            C2 = torch.zeros(dv, dv, device="cuda"); Q2a0 = torch.eye(dv, device="cuda")[:, :4]; Q2a1 = torch.eye(dv, device="cuda")[:, 4:]
            P2a0 = Q2a0 @ Q2a0.T; P2a1 = Q2a1 @ Q2a1.T

            for t in range(1, T + 1):
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= Tshift else (base - 2.0 * (base @ P0))
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.10).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                ds = torch.stack([p - vt for p in preds], dim=2)
                lw_po = 0.96 * lw_po - 3.0 * _huber(ds); lw_po -= lw_po.max(-1, keepdim=True).values
                for si, Qs in ((0, Q0), (1, Q1)):
                    lw_tr[:, si] = 0.96 * lw_tr[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0)
                lw_tr -= lw_tr.max(-1, keepdim=True).values

                if t > Tw:
                    er = ds[:, :, 1]
                    # R30b raw residual PCA
                    C1 = 0.92 * C1 + 0.08 * ((er.T @ er) / B)
                    if t % 32 == 0:
                        _, ev1 = torch.linalg.eigh(C1); Q1a0 = ev1[:, -4:]; Q1a1 = ev1[:, :4]
                        P1a0 = Q1a0 @ Q1a0.T; P1a1 = Q1a1 @ Q1a1.T
                    # Huber-normalized residual PCA (resists 10% sign-flip outliers + faster refresh!)
                    en = er.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    er_h = er * torch.clamp(1.5 / en, max=1.0)
                    C2 = 0.88 * C2 + 0.12 * ((er_h.T @ er_h) / B)
                    if t % 16 == 0:
                        _, ev2 = torch.linalg.eigh(C2); Q2a0 = ev2[:, -4:]; Q2a1 = ev2[:, :4]
                        P2a0 = Q2a0 @ Q2a0.T; P2a1 = Q2a1 @ Q2a1.T

                for si, Qs in ((0, Q1a0), (1, Q1a1)):
                    lw_a1[:, si] = 0.96 * lw_a1[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0)
                lw_a1 -= lw_a1.max(-1, keepdim=True).values
                for si, Qs in ((0, Q2a0), (1, Q2a1)):
                    lw_a2[:, si] = 0.96 * lw_a2[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0)
                lw_a2 -= lw_a2.max(-1, keepdim=True).values

                e0 = vt - preds[0]; Ms["orig_decay"] += eta_d * torch.bmm(e0.unsqueeze(-1), sk.unsqueeze(1))
                e1 = vt - preds[1]; Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e1.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))
                e2 = vt - preds[2]; ae2 = e2.abs()
                if t <= Tw: Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); r_u = 0.95 * r_u + 0.05 * ae2
                else:
                    z2 = (ae2 - 1.4 * r_u) / r_u.clamp(min=0.05); c_u = torch.clamp(0.92 * c_u + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = c_u > 1.2
                    Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * c_u, 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * r_u, 2.2 * r_u)).unsqueeze(-1), sk.unsqueeze(1))
                    r_u = 0.99 * r_u + 0.01 * torch.where(on2, r_u, torch.minimum(ae2, 2.5 * r_u))
                yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
                if t <= Tw: Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); r_h = 0.95 * r_h + 0.05 * ae3
                else:
                    z3 = (ae3 - 1.4 * r_h) / r_h.clamp(min=0.05); c_h = torch.clamp(0.92 * c_h + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
                    pa_h = 0.93 * pa_h + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
                    on3 = (c_h > 1.2) & (pa_h > 0.35)
                    Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * c_h, 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * r_h, 2.2 * r_h)).unsqueeze(-1), sk.unsqueeze(1))
                    r_h = 0.99 * r_h + 0.01 * torch.where(on3, r_h, torch.minimum(ae3, 2.5 * r_h))

            ovs.append(float((Q2a0.T @ Q0).square().sum().item() / 4.0))
            q_tgt = q_base - 2.0 * (q_base @ P0)
            qp = torch.stack([torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1) for m in experts], dim=2)
            def _mix(lw, PA, PB):
                return (torch.softmax(lw[:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ PA).transpose(1, 2) + torch.softmax(lw[:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ PB).transpose(1, 2)).sum(-1)
            out_p = {
                "raw_adaptive": qp[:, :, 1],
                "hedge_per_out": (torch.softmax(lw_po, -1) * qp).sum(-1),
                "auto_geo_r30b": _mix(lw_a1, P1a0, P1a1),
                "auto_geo_huber_pca": _mix(lw_a2, P2a0, P2a1),
                "true_subspace_oracle": _mix(lw_tr, P0, P1),
            }
            for k, p in out_p.items():
                chg[k].append(float(((p - q_tgt) @ Q0).square().mean().item()))
                sta[k].append(float(((p - q_tgt) @ Q1).square().mean().item()))

    res = {k: {"changed_mean": float(np.mean(chg[k])), "static_mean": float(np.mean(sta[k])), "changed_per_seed": chg[k], "static_per_seed": sta[k]} for k in keys}
    for k in keys:
        print(f"  {k:22s} | changed={res[k]['changed_mean']:.4f} | static={res[k]['static_mean']:.4f}", flush=True)
    print(f"  mean Huber-PCA subspace overlap (30s): {np.mean(ovs):.4f}", flush=True)
    return {"n_seeds": 30, "huber_pca_overlap_mean": float(np.mean(ovs)), "results": res}


# ---------------------------------------------------------------------------
# Q1: Exact reverse-time ordered causal sensitivity M_t = M_{t-1} @ J_t^{-1}
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Exact Reverse-Time Ordered M_t = M_{t-1} @ J_t^{-1} vs Wrong Left-Mult Order ===", flush=True)
    d_h, d_l = 8, 4; D = d_h + d_l; H = 16384
    torch.manual_seed(3000)
    cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    for _ in range(50):
        x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
        h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
        opt.zero_grad()
        for _t in range(32): h, l, _ = cell(h, l)
        F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward(); opt.step()
    with torch.no_grad():
        om_h = (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy()
        om_l = (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy()
        c_mat = cell._get_coupling_matrix(torch.float64).cpu().numpy()
        P = cell.proj.weight.cpu().numpy()
        gamma, tau, dt = float(cell.gamma.item()), float(cell.tau), float(cell.dt.item())
    k0 = 1.0 / (1.0 + math.exp(gamma / tau))
    def _gate(z1, dt_np):
        ph = P.astype(dt_np) @ z1[:d_h]; hl = z1[d_h:]
        na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8)); nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
        return dt_np(1.0) / (dt_np(1.0) + np.exp(-np.clip((np.sum(ph * hl) / (na * nb) - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))))
    def _step(z1, kg, dt_np, inv):
        om = np.zeros((D, D), dtype=dt_np); om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
        c = kg * c_mat.astype(dt_np); om[:d_h, d_h:] = -c.T; om[d_h:, :d_h] = c
        I = np.eye(D, dtype=dt_np); h = dt_np(0.5) * dt_np(dt)
        return np.linalg.solve(I + h * om, (I - h * om) @ z1) if inv else np.linalg.solve(I - h * om, (I + h * om) @ z1)
    def _jac(z1, fixed_k=None):
        if fixed_k is not None:
            om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -fixed_k * c_mat.T; om[d_h:, :d_h] = fixed_k * c_mat
            return np.linalg.solve(np.eye(D) - 0.5 * dt * om, np.eye(D) + 0.5 * dt * om)
        ph = P @ z1[:d_h]; hl = z1[d_h:]
        na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
        na, nb = max(na_r, 1e-8), max(nb_r, 1e-8); prod = na * nb; cs = float(np.dot(ph, hl)) / prod
        kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
        om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
        I = np.eye(D); lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
        C = np.linalg.solve(lhs, rhs); zo = C @ z1
        op = np.zeros((D, D)); op[:d_h, d_h:] = -c_mat.T; op[d_h:, :d_h] = c_mat
        w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
        dsig = kg * (1.0 - kg) / tau
        ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
        gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
        return C @ (I + np.outer(w, dsig * np.concatenate([P.T @ ga, gb])))

    x0 = np.random.default_rng(3001).normal(size=(d_l,))
    z0 = np.concatenate([np.zeros(d_h), x0]); R = float(np.linalg.norm(z0))
    eps = float(np.finfo(np.float32).eps); sig2 = (1.0 / 12.0) * ((eps * R) ** 2) / D
    Q_iso = sig2 * np.eye(D)

    out = {}
    for order in ("right_mult_exact", "left_mult_wrong"):
        for thresh in (1e-3, 1e-2):
            zc = z0.copy(); M_ord = np.eye(D); P_l = Q_iso.copy(); ckpts: Dict[int, np.ndarray] = {}
            for t in range(H):
                Ji = np.linalg.inv(_jac(zc, fixed_k=k0 if t == 0 else None))
                zn = _step(zc, _gate(zc, np.float64) if t > 0 else k0, np.float64, False)
                if order == "right_mult_exact":
                    M_ord = M_ord @ Ji  # EXACT reverse-time order J_{tc+1}^{-1} ... J_t^{-1}!
                    V = float(sig2 * np.sum(M_ord * M_ord))
                else:
                    P_l = Ji @ P_l @ Ji.T + Q_iso  # WRONG left-mult order!
                    V = float(np.trace(P_l))
                if math.exp(_log_e_alpha(max(0.0, V), R, 1.0)) > thresh and (t + 1) < H:
                    ckpts[t + 1] = zn.astype(np.float32)
                    M_ord = np.eye(D); P_l = Q_iso.copy()
                zc = zn
            zh = zc.astype(np.float32); del zc
            for t in range(H, 0, -1):
                if t == 1: zh = _step(zh, np.float32(k0), np.float32, True)
                else:
                    zp = zh.copy()
                    for _ in range(16):
                        zn = _step(zh, _gate(zp, np.float32), np.float32, True)
                        if float(np.linalg.norm(zn - zp)) <= 4.0 * eps * R: zp = zn; break
                        zp = zn
                    zh = zp
                if (t - 1) in ckpts: zh = ckpts[t - 1].astype(np.float32)
            e0 = float(np.linalg.norm(zh.astype(np.float64) - z0))
            cos = float(np.dot(zh.astype(np.float64), z0) / max(np.linalg.norm(zh) * R, 1e-30))
            key = f"{order}_thr{thresh:.0e}"
            out[key] = {"n_ckpts": len(ckpts), "bytes": len(ckpts) * D * 4, "e0": e0, "cos": cos, "indices": sorted(ckpts.keys())}
            print(f"  {key:30s} | ckpts={len(ckpts):2d} ({len(ckpts)*D*4:3d}B) | e0={e0:.3e} | cos={cos:.6f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Full per-stage profile of 6-stage N=10,000,000 (d=384, batch=64) pipeline
# ---------------------------------------------------------------------------
@triton.jit
def _i4_b32_tiled_fp16tc_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_lo_t_ptr, q_hi_t_ptr, out_ptr,
    N, M, stride_dbn, stride_sn, stride_qd, stride_om,
    N_BLOCKS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_Q: tl.constexpr,
):
    pid_n = tl.program_id(0); pid_q = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_n = offs_n < N; mask_q = offs_q < M
    acc = tl.zeros((BLOCK_N, BLOCK_Q), dtype=tl.float32); offs_p = tl.arange(0, 16)
    for b in tl.static_range(N_BLOCKS):
        bc = b * 16 + offs_p
        pk = tl.load(db_ptr + offs_n[:, None] * stride_dbn + bc[None, :], mask=mask_n[:, None], other=7)
        lo = ((pk & 0x0F).to(tl.int32) - 7).to(tl.float16); hi = (((pk >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float16)
        ql = tl.load(q_lo_t_ptr + bc[:, None] * stride_qd + offs_q[None, :], mask=mask_q[None, :], other=0.0)
        qh = tl.load(q_hi_t_ptr + bc[:, None] * stride_qd + offs_q[None, :], mask=mask_q[None, :], other=0.0)
        acc += (tl.dot(lo, ql, out_dtype=tl.float32) + tl.dot(hi, qh, out_dtype=tl.float32)) * tl.load(scales_ptr + offs_n * stride_sn + b, mask=mask_n, other=0.0).to(tl.float32)[:, None]
    tl.store(out_ptr + offs_q[None, :] * stride_om + offs_n[:, None], acc * tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[:, None], mask=mask_n[:, None] & mask_q[None, :])


def run_q3() -> Dict[str, Any]:
    N, d, batch = 10_000_000, 384, 64; n_blocks = d // 32; k = 16
    print(f"\n=== Q3: Per-Stage Profile at N={N:,} (d={d}, batch={batch}, k={k}) ===", flush=True)
    gc.collect(); torch.cuda.empty_cache()
    db_i4 = torch.randint(0, 15, (N, d // 2), dtype=torch.uint8, device="cuda")
    db_s = torch.full((N, n_blocks), 0.05, dtype=torch.float16, device="cuda")
    db_in = torch.full((N,), 1.0, dtype=torch.float16, device="cuda")
    q_gpu = F.normalize(torch.randn(batch, d, device="cuda"), dim=-1)
    q_f16 = q_gpu.half(); q_lo_t = q_f16[:, 0::2].T.contiguous(); q_hi_t = q_f16[:, 1::2].T.contiguous()
    q_cpu = q_gpu.cpu().numpy()
    out_sc = torch.empty((batch, N), dtype=torch.float32, device="cuda")
    db_ram_sub = np.random.randn(2048, d).astype(np.float32)
    payloads = [f"doc_{i:04d}".encode().ljust(128, b"_") for i in range(1024)]
    hashes = [_sha256_bytes(p) for p in payloads]
    with tempfile.NamedTemporaryFile(suffix=".store", delete=False) as tf:
        sp = tf.name; tf.write(b"".join(payloads))
    fd = os.open(sp, os.O_RDONLY)

    # Warmup
    _i4_b32_tiled_fp16tc_kernel[(triton.cdiv(N, 64), 1)](db_i4, db_s, db_in, q_lo_t, q_hi_t, out_sc, N, batch, db_i4.stride(0), db_s.stride(0), batch, out_sc.stride(0), N_BLOCKS=n_blocks, BLOCK_N=64, BLOCK_Q=64)
    torch.cuda.synchronize()

    def _time(fn, n=8):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize(); t0 = time.perf_counter(); out = fn(); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
        return float(np.median(ts)), out

    ms_s1, _ = _time(lambda: _i4_b32_tiled_fp16tc_kernel[(triton.cdiv(N, 64), 1)](db_i4, db_s, db_in, q_lo_t, q_hi_t, out_sc, N, batch, db_i4.stride(0), db_s.stride(0), batch, out_sc.stride(0), N_BLOCKS=n_blocks, BLOCK_N=64, BLOCK_Q=64))
    ms_tk_exact, ci_ex = _time(lambda: torch.topk(out_sc, k=k, dim=-1).indices)
    ms_tk_2pass, ci_2p = _time(lambda: (lambda bv, bp: (lambda tb: tb * 10000 + bp.gather(1, tb))(torch.topk(bv, k=k, dim=-1).indices))(*out_sc.view(batch, 1000, 10000).max(dim=-1)))
    ms_h2d, ci_cpu = _time(lambda: ci_2p.cpu().numpy())
    ms_rerank, _ = _time(lambda: [int(np.argmax(db_ram_sub[ci_cpu[i] % 2048] @ q_cpu[i])) for i in range(batch)])
    ms_disk_sha, _ = _time(lambda: sum(1 for i in range(batch) if _sha256_bytes(os.pread(fd, 128, (int(ci_cpu[i, 0]) % 1024) * 128)) == hashes[int(ci_cpu[i, 0]) % 1024]))

    top1_agree = float((ci_ex[:, 0] == ci_2p[:, 0]).float().mean().item())
    os.close(fd); os.unlink(sp)
    del db_i4, db_s, db_in, out_sc; gc.collect(); torch.cuda.empty_cache()

    res = {
        "stage1_triton_tc_ms": ms_s1,
        "stage2_exact_topk_ms": ms_tk_exact,
        "stage2_twopass_topk_ms": ms_tk_2pass,
        "stage3_d2h_transfer_ms": ms_h2d,
        "stage4_ram_rerank_ms": ms_rerank,
        "stage5_6_disk_sha256_ms": ms_disk_sha,
        "total_exact_topk_ms": ms_s1 + ms_tk_exact + ms_h2d + ms_rerank + ms_disk_sha,
        "total_twopass_topk_ms": ms_s1 + ms_tk_2pass + ms_h2d + ms_rerank + ms_disk_sha,
        "twopass_top1_exact_agree": top1_agree,
    }
    print(f"  S1(TC scan)={ms_s1:.2f}ms | S2_exact={ms_tk_exact:.2f}ms vs S2_2pass={ms_tk_2pass:.2f}ms | S3(D2H)={ms_h2d:.2f}ms | S4(RAM)={ms_rerank:.2f}ms | S5+6(SHA)={ms_disk_sha:.2f}ms", flush=True)
    print(f"  Total exact={res['total_exact_topk_ms']:.2f}ms ({64/(res['total_exact_topk_ms']*1e-3):.0f} QPS) | Total 2pass={res['total_twopass_topk_ms']:.2f}ms ({64/(res['total_twopass_topk_ms']*1e-3):.0f} QPS) | top1_agree={top1_agree:.4f}", flush=True)
    return res


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round31_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q5B_smoothed_adaptive_retention": run_q5b(),
        "Q5D_huber_pca_geo_memory": run_q5d(),
        "Q1_exact_reverse_order_M": run_q1(),
        "Q3_per_stage_profile_10M": run_q3(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
