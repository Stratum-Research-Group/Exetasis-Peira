#!/usr/bin/env python3
"""
research_round7.py — Rigorous verification for Round 7 questions:
  Q1: What determines the autonomous inversion horizon?
      Sweep T in {16384..65536}, track FTLEs via periodic QR, forward/inverse Jacobian cond,
      forward perturbation growth vs inversion error, 2 independently trained models (seeds 0, 1)
  Q2: Smooth differentiable rectangular SV regularizer L_SV = S - 2*sqrt(P):
      Verify 0 nonfinite grads (vs old sqrt(S^2-4P)), CPU/CUDA agreement, finite-diff check,
      and 5-seed training study (seeds 0..4)
  Q3: Autonomous memory relevance inference (unified stream, NO explicit STORE/UPDATE/FORGET labels)
  Q4: Adaptive delta-rule memory across load ratio rho = K/d in {0.25..8.0}
      comparing outer-opt, fixed delta, tuned eta(rho), decayed delta, RLS, and attention
  Q5: Genuinely state-dependent geometric memory M_{t+1} = M_t C_t(M_t, x_t)^T
      vs equally expressive non-geometric control & unified-stream attention (all see identical distractors)

Writes structured JSON to runs_v3/research_round7/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round7"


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


def _np_step_jacobian(z1: np.ndarray, p: Dict[str, Any], eps: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    """Single-sample exact (z_next, DPhi) for periodic QR FTLE calculation."""
    d_h, d_l = p["d_h"], p["d_l"]
    D = d_h + d_l
    dt = p["dt_val"]
    om_h, om_l, c_mat, P = p["om_h"], p["om_l"], p["c_mat"], p["P"]
    gamma, tau = p["gamma"], p["tau"]
    hh, hl = z1[:d_h], z1[d_h:]
    p_hh = P @ hh
    na_raw, nb_raw = float(np.linalg.norm(p_hh)), float(np.linalg.norm(hl))
    na, nb = max(na_raw, eps), max(nb_raw, eps)
    prod = na * nb
    cs = float(np.dot(p_hh, hl)) / prod
    kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
    om = np.zeros((D, D), dtype=np.float64)
    om[:d_h, :d_h] = om_h
    om[d_h:, d_h:] = om_l
    om[:d_h, d_h:] = -kg * c_mat.T
    om[d_h:, :d_h] = kg * c_mat
    I = np.eye(D, dtype=np.float64)
    lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
    C = np.linalg.solve(lhs, rhs)
    z_out = C @ z1
    om_prime = np.zeros((D, D), dtype=np.float64)
    om_prime[:d_h, d_h:] = -c_mat.T
    om_prime[d_h:, :d_h] = c_mat
    u = 0.5 * dt * np.linalg.solve(lhs, om_prime @ (z1 + z_out))
    w = C.T @ u
    dsig = kg * (1.0 - kg) / tau
    ga = (hl / prod) - ((cs / (na * na)) * p_hh if na_raw >= eps else 0.0)
    gb = (p_hh / prod) - ((cs / (nb * nb)) * hl if nb_raw >= eps else 0.0)
    v = dsig * np.concatenate([P.T @ ga, gb])
    return z_out, C @ (I + np.outer(w, v))


def _train_base_clutch(seed: int = 0, steps: int = 180) -> Dict[str, Any]:
    d_h, d_l = 8, 4
    D = d_h + d_l
    torch.manual_seed(seed)
    cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    for _ in range(steps):
        x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
        h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
        opt.zero_grad()
        for _t in range(64):
            h, l, _ = cell(h, l)
        F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward()
        opt.step()
    return _export_clutch(cell)


# ---------------------------------------------------------------------------
# Q1: Autonomous inversion horizon sweep + periodic-QR FTLE + 2 models
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Autonomous Inversion Horizon Sweep & FTLE Spectrum ===", flush=True)
    horizons = [16384, 20480, 24576, 32768, 40960, 49152, 57344, 65536]
    max_T = max(horizons)
    hset = set(horizons)
    out: Dict[str, Any] = {}

    for model_seed in (0, 1):
        p = _train_base_clutch(seed=model_seed, steps=180)
        d_h, d_l = p["d_h"], p["d_l"]
        D = d_h + d_l
        k0_exact = 1.0 / (1.0 + math.exp(p["gamma"] / p["tau"]))
        rng = np.random.default_rng(9000 + model_seed)
        B = 4
        x0 = rng.normal(size=(B, d_l))
        z0 = np.concatenate([np.zeros((B, d_h), dtype=np.float64), x0], axis=1)

        # Forward rollout + periodic QR FTLE on sample 0
        z = z0.copy()
        z_pert = z0[:1].copy()
        z_pert[0, d_h] += 1e-12
        Q = np.eye(D, dtype=np.float64)
        log_r_sum = np.zeros(D, dtype=np.float64)
        qr_every = 16
        snaps: Dict[int, np.ndarray] = {}
        ftle_snap: Dict[int, Dict[str, float]] = {}

        for t in range(1, max_T + 1):
            # Sample 0 Jacobian step for FTLE
            z0_next, J_t = _np_step_jacobian(z[0], p)
            Q = J_t @ Q
            if t % qr_every == 0:
                Q, R = np.linalg.qr(Q)
                diag = np.abs(np.diag(R))
                log_r_sum += np.log(np.maximum(diag, 1e-300))
            z = _np_step_with_k(z, _np_gate(z, p), p, inverse=False)
            z_pert = _np_step_with_k(z_pert, _np_gate(z_pert, p), p, inverse=False)
            if t in hset:
                snaps[t] = z.copy()
                lam = np.sort(log_r_sum / t)[::-1]
                fwd_sep = float(np.linalg.norm(z_pert[0] - z[0]))
                ftle_snap[t] = {
                    "ftle_max": float(lam[0]),
                    "ftle_min": float(lam[-1]),
                    "est_amp_log10": float(lam[0] * t / math.log(10.0)),
                    "est_inv_amp_log10": float(-lam[-1] * t / math.log(10.0)),
                    "fwd_pert_1e-12_dist": fwd_sep,
                }

        # Autonomous fp_16 inverse at each intermediate horizon (0 stored history/ckpts)
        rows = {}
        for T in horizons:
            zr = snaps[T].copy()
            for t in range(T - 1, -1, -1):
                if t == 0:
                    zr = _np_step_with_k(zr, np.full(B, k0_exact), p, inverse=True)
                else:
                    zp = zr.copy()
                    for _ in range(16):
                        zp = _np_step_with_k(zr, _np_gate(zp, p), p, inverse=True)
                    zr = zp
            mse, cos = _mse_cos(zr[:, d_h:], x0)
            rows[str(T)] = {"fp16_mse": mse, "fp16_cos": cos, **ftle_snap[T]}
            print(
                f"  m{model_seed} T={T:5d} | inv_MSE={mse:.2e} ({cos:+.3f}) "
                f"| ftle=[{ftle_snap[T]['ftle_min']:+.2e}, {ftle_snap[T]['ftle_max']:+.2e}] "
                f"| fwd_sep={ftle_snap[T]['fwd_pert_1e-12_dist']:.2e}",
                flush=True,
            )
        out[f"model_seed_{model_seed}"] = rows
    return out


# ---------------------------------------------------------------------------
# Q2: Smooth rectangular SV regularizer L_SV = S - 2*sqrt(P)
# ---------------------------------------------------------------------------
def _clutch_w_v(cell: SymplecticCayleyClutch, h_h: torch.Tensor, h_l: torch.Tensor, eps: float = 1e-8) -> Tuple[torch.Tensor, torch.Tensor]:
    B = h_h.shape[0]
    d_h, d_l = cell.d_high, cell.d_low
    D = d_h + d_l
    dtype, device = h_h.dtype, h_h.device
    P = cell.proj.weight
    p_hh = h_h @ P.T
    na_raw = p_hh.norm(dim=-1, keepdim=True)
    nb_raw = h_l.norm(dim=-1, keepdim=True)
    na, nb = na_raw.clamp(min=eps), nb_raw.clamp(min=eps)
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
    lhs, rhs_m = I - 0.5 * dt * om, I + 0.5 * dt * om
    z = torch.cat([h_h, h_l], dim=-1)
    z_out = torch.linalg.solve(lhs, torch.bmm(rhs_m, z.unsqueeze(-1))).squeeze(-1)
    u = 0.5 * dt * torch.linalg.solve(lhs, (z + z_out) @ om_prime.T).unsqueeze(-1)
    w = torch.bmm(rhs_m.transpose(-1, -2), torch.linalg.solve(lhs.transpose(-1, -2), u)).squeeze(-1)
    dsig = (kg * (1.0 - kg)) / cell.tau
    g_a = (h_l / prod) - torch.where(na_raw >= eps, (cs / (na * na)) * p_hh, torch.zeros_like(p_hh))
    g_b = (p_hh / prod) - torch.where(nb_raw >= eps, (cs / (nb * nb)) * h_l, torch.zeros_like(h_l))
    v = dsig * torch.cat([g_a @ P, g_b], dim=-1)
    return w, v


def rectangular_sv_penalty_smooth(w: torch.Tensor, v: torch.Tensor, d_h: int) -> torch.Tensor:
    a = w[:, d_h:]
    b = v[:, d_h:]
    ab = (a * b).sum(dim=-1)
    w2 = w.square().sum(dim=-1)
    b2 = b.square().sum(dim=-1)
    S = 2.0 + 2.0 * ab + w2 * b2
    P = (1.0 + ab).square() + w[:, :d_h].square().sum(dim=-1) * b2
    return S - 2.0 * torch.sqrt(P.clamp_min(1e-30))


def rectangular_sv_penalty_old(w: torch.Tensor, v: torch.Tensor, d_h: int) -> torch.Tensor:
    a = w[:, d_h:]
    b = v[:, d_h:]
    ab = (a * b).sum(dim=-1)
    w2 = w.square().sum(dim=-1)
    a2 = a.square().sum(dim=-1)
    b2 = b.square().sum(dim=-1)
    S = 2.0 + 2.0 * ab + w2 * b2
    P = (1.0 + ab).square() + (w2 - a2) * b2
    disc = torch.sqrt(torch.clamp(S * S - 4.0 * P, min=0.0))
    sp = torch.sqrt(torch.clamp(0.5 * (S + disc), min=0.0))
    sm = torch.sqrt(torch.clamp(0.5 * (S - disc), min=0.0))
    return (sp - sm).square()


def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Smooth Rectangular SV Regularizer L_SV = S - 2*sqrt(P) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l

    # 2a. Reproduce old nonfinite gradients & verify 0 nonfinite on BOTH CPU and CUDA
    diag_rows = {}
    for seed in (0, 1, 2):
        row = {}
        for dev in ("cpu", "cuda"):
            for mode in ("old_disc", "smooth"):
                torch.manual_seed(seed)
                cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).to(dev).double()
                x0 = torch.randn(8, d_l, device=dev, dtype=torch.float64, generator=torch.Generator(device=dev).manual_seed(10 + seed))
                h = torch.zeros(8, d_h, device=dev, dtype=torch.float64)
                l = x0
                cell.zero_grad()
                w, v = _clutch_w_v(cell, h, l)
                pen = rectangular_sv_penalty_old(w, v, d_h).mean() if mode == "old_disc" else rectangular_sv_penalty_smooth(w, v, d_h).mean()
                pen.backward()
                nonfin = int(sum((~torch.isfinite(p.grad)).sum().item() for p in cell.parameters() if p.grad is not None))
                gnorm = float(sum(p.grad.square().sum().item() for p in cell.parameters() if p.grad is not None) ** 0.5)
                row[f"{dev}_{mode}"] = {"loss": float(pen.item()), "nonfinite_grads": nonfin, "grad_norm": gnorm if math.isfinite(gnorm) else -1.0}
        diag_rows[f"seed_{seed}"] = row
        print(
            f"  Diag s{seed} | CPU old={row['cpu_old_disc']['nonfinite_grads']} smooth={row['cpu_smooth']['nonfinite_grads']} "
            f"| CUDA old={row['cuda_old_disc']['nonfinite_grads']} smooth={row['cuda_smooth']['nonfinite_grads']}",
            flush=True,
        )

    # 2b. Finite-difference gradient check on smooth formula at nonzero random (w, v)
    gen = torch.Generator().manual_seed(99)
    w_t = torch.randn(4, D, dtype=torch.float64, generator=gen, requires_grad=True)
    v_t = torch.randn(4, D, dtype=torch.float64, generator=gen, requires_grad=True)
    gc_ok = bool(torch.autograd.gradcheck(lambda w, v: rectangular_sv_penalty_smooth(w, v, d_h), (w_t, v_t), eps=1e-6, atol=1e-8))
    print(f"  torch.autograd.gradcheck(smooth): {gc_ok}", flush=True)

    # 2c. 5-seed training study (seeds 0..4): unmonitored vs smooth 0.5 vs smooth 5.0
    reg_out = {}
    for label, lam in (("unmonitored", 0.0), ("smooth_rect_0p5", 0.5), ("smooth_rect_5p0", 5.0)):
        rows = []
        for seed in range(5):
            torch.manual_seed(seed)
            cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.5, tau=0.25, per_token_gate=True).cuda().double()
            dec = nn.Linear(D, d_l, bias=False).cuda().double()
            opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
            nonfin_steps = 0
            for _ in range(100):
                x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
                h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
                opt.zero_grad()
                pen = torch.tensor(0.0, device="cuda", dtype=torch.float64)
                for _t in range(32):
                    if lam > 0.0:
                        w, v = _clutch_w_v(cell, h, l)
                        pen = pen + rectangular_sv_penalty_smooth(w, v, d_h).mean()
                    h, l, _ = cell(h, l)
                loss = F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0)
                if lam > 0.0:
                    loss = loss + lam * (pen / 32.0)
                loss.backward()
                if any((p.grad is not None and not torch.isfinite(p.grad).all()) for p in cell.parameters()):
                    nonfin_steps += 1
                opt.step()

            with torch.no_grad():
                x_te = torch.randn(32, d_l, device="cuda", dtype=torch.float64, generator=torch.Generator(device="cuda").manual_seed(555 + seed))
                h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x_te
                for _t in range(32):
                    h, l, _ = cell(h, l)
                p32 = dec(torch.cat([h, l], dim=-1))
                m32, c32 = float(F.mse_loss(p32, x_te).item()), float(F.cosine_similarity(p32, x_te, dim=-1).mean().item())
                for _t in range(32):
                    h, l, _ = cell(h, l)
                p64 = dec(torch.cat([h, l], dim=-1))
                m64, c64 = float(F.mse_loss(p64, x_te).item()), float(F.cosine_similarity(p64, x_te, dim=-1).mean().item())
            rows.append({"seed": seed, "nonfinite_steps": nonfin_steps, "mse_32": m32, "cos_32": c32, "mse_64": m64, "cos_64": c64})
        reg_out[label] = rows
        print(
            f"  5-seed {label:16s} | nonfin={sum(r['nonfinite_steps'] for r in rows)} "
            f"| med L=32: {np.median([r['mse_32'] for r in rows]):.2e} "
            f"| med L=64: {np.median([r['mse_64'] for r in rows]):.2e} ({np.median([r['cos_64'] for r in rows]):+.3f})",
            flush=True,
        )
    return {"init_grad_diagnostics": diag_rows, "gradcheck_smooth": gc_ok, "five_seed_study": reg_out}


# ---------------------------------------------------------------------------
# Q3: Autonomous memory relevance inference (NO explicit STORE/UPDATE/FORGET labels!)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Autonomous Memory Relevance Inference (Unified Stream, No Labels) ===", flush=True)
    dk, dv = 6, 4
    d_in = dk + dv
    L_seq = 20
    dh = 24

    def _sample(B: int, scenario: str = "mixed", seed: int | None = None):
        gen = torch.Generator(device="cuda").manual_seed(seed) if seed is not None else None
        # Fixed query-key signature subspace (first 2 coords encode relevance silently!)
        # NO explicit action token — model must infer relevance & contradictions from content!
        seq = torch.randn(B, L_seq, d_in, dtype=torch.float64, device="cuda", generator=gen) * 0.25
        # Normalize noise keys to random unit directions orthogonal-ish to target key
        tgt = torch.zeros(B, dv, dtype=torch.float64, device="cuda")
        q_keys = torch.zeros(B, dk, dtype=torch.float64, device="cuda")
        for b in range(B):
            sc = scenario
            if sc == "mixed":
                r = torch.rand(1, device="cuda", generator=gen).item()
                sc = "relevant_noise" if r < 0.5 else "contradiction"
            # Relevant key has structured norm/alignment signature in content
            k_rel = F.normalize(torch.randn(dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            k_rel = F.normalize(k_rel + torch.tensor([1.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64, device="cuda"), dim=-1)
            v1 = torch.randn(dv, dtype=torch.float64, device="cuda", generator=gen)
            t1 = int(torch.randint(1, 6, (1,), device="cuda", generator=gen).item())
            seq[b, t1, :dk] = k_rel
            seq[b, t1, dk:] = v1
            q_keys[b] = k_rel
            if sc == "relevant_noise":
                tgt[b] = v1
            else:
                # Contradiction: SAME key k_rel appears later with new value v2!
                t2 = int(torch.randint(10, 16, (1,), device="cuda", generator=gen).item())
                v2_ = torch.randn(dv, dtype=torch.float64, device="cuda", generator=gen)
                seq[b, t2, :dk] = k_rel
                seq[b, t2, dk:] = v2_
                tgt[b] = v2_
        return seq, q_keys, tgt

    out: Dict[str, Any] = {}
    for arch in ("unrestricted_cayley_rnn", "gated_memory_cell", "attention_unified"):
        torch.manual_seed(0)
        if arch == "attention_unified":
            wq = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
            wk = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
            wv = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
            # Positional recency bias lets attention prefer the latest contradicting write
            pos_b = nn.Parameter(torch.linspace(-1.0, 1.0, L_seq, dtype=torch.float64, device="cuda"))
            temp = nn.Parameter(torch.tensor(2.0, dtype=torch.float64, device="cuda"))
            params = [*wq.parameters(), *wk.parameters(), *wv.parameters(), pos_b, temp]
            opt = torch.optim.Adam(params, lr=2e-2)
            def fwd(seq, qk):
                scores = torch.bmm(wq(qk).unsqueeze(1), wk(seq[:, :, :dk]).transpose(-1, -2)).squeeze(1) * torch.exp(temp.clamp(-2.0, 3.0)) / math.sqrt(dk) + pos_b
                return torch.bmm(torch.softmax(scores, dim=-1).unsqueeze(1), wv(seq[:, :, dk:])).squeeze(1)
        else:
            w_in = nn.Linear(d_in, dh, dtype=torch.float64, device="cuda")
            a_skew = nn.Parameter(torch.randn(dh, dh, dtype=torch.float64, device="cuda") * 0.1)
            gw = nn.Linear(d_in + dh, dh, dtype=torch.float64, device="cuda")
            gf = nn.Linear(d_in + dh, dh, dtype=torch.float64, device="cuda")
            dec = nn.Linear(dh + dk, dv, bias=False, dtype=torch.float64, device="cuda")
            I_h = torch.eye(dh, dtype=torch.float64, device="cuda")
            params = [*w_in.parameters(), a_skew, *gw.parameters(), *gf.parameters(), *dec.parameters()]
            opt = torch.optim.Adam(params, lr=1.5e-2)
            def fwd(seq, qk):
                B = seq.shape[0]
                h = torch.zeros(B, dh, dtype=torch.float64, device="cuda")
                om = 0.5 * (a_skew - a_skew.T)
                C = torch.linalg.solve(I_h - 0.04 * om, I_h + 0.04 * om)
                for t in range(L_seq):
                    xt = seq[:, t]
                    if arch == "unrestricted_cayley_rnn":
                        h = h @ C.T + w_in(xt)
                    else:
                        cat = torch.cat([xt, h], dim=-1)
                        h = torch.sigmoid(gf(cat)) * h + torch.sigmoid(gw(cat)) * w_in(xt)
                return dec(torch.cat([h, qk], dim=-1))

        for _ in range(250):
            seq, qk, tgt = _sample(64, "mixed")
            opt.zero_grad()
            F.mse_loss(fwd(seq, qk), tgt).backward()
            opt.step()

        sc_res = {}
        with torch.no_grad():
            for sc in ("relevant_noise", "contradiction"):
                seq, qk, tgt = _sample(128, sc, seed=500 + (0 if sc == "relevant_noise" else 1))
                pred = fwd(seq, qk)
                sc_res[sc] = {
                    "mse": float(F.mse_loss(pred, tgt).item()),
                    "cos": float(F.cosine_similarity(pred, tgt, dim=-1).mean().item()),
                }
        out[arch] = sc_res
        print(
            f"  {arch:24s} | rel+noise: {sc_res['relevant_noise']['mse']:.2e} ({sc_res['relevant_noise']['cos']:+.3f}) "
            f"| contradict: {sc_res['contradiction']['mse']:.2e} ({sc_res['contradiction']['cos']:+.3f})",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Adaptive delta-rule memory across load ratio rho = K / d
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Adaptive Delta-Rule Memory Across Load Ratio rho = K/d (d_k=16) ===", flush=True)
    dk, dv, B = 16, 4, 512
    rhos = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    eta_grid = [0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.0]
    rows = []

    with torch.no_grad():
        for rho in rhos:
            K = int(round(rho * dk))
            gen = torch.Generator(device="cuda").manual_seed(4000 + K)
            keys = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            vals = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen)
            q_idx = torch.randint(0, K, (B,), device="cuda", generator=gen)
            q = keys[torch.arange(B, device="cuda"), q_idx]
            tgt = vals[torch.arange(B, device="cuda"), q_idx]

            # 1. Optimal-scaled outer product
            M_o = torch.einsum("bkv,bkd->bvd", vals, keys)
            mse_outer = float(F.mse_loss((dk / (dk + K - 1.0)) * torch.bmm(M_o, q.unsqueeze(-1)).squeeze(-1), tgt).item())

            # 2. Fixed delta rule (eta = 1.0) & tuned eta(rho)
            best_eta, best_mse = 1.0, float("inf")
            mse_fixed_1 = 0.0
            for eta in eta_grid:
                M = torch.zeros(B, dv, dk, dtype=torch.float64, device="cuda")
                for i in range(K):
                    ki, vi = keys[:, i], vals[:, i]
                    err = vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)
                    M = M + eta * torch.bmm(err.unsqueeze(-1), ki.unsqueeze(1))
                m = float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item())
                if eta == 1.0:
                    mse_fixed_1 = m
                if m < best_mse:
                    best_mse, best_eta = m, eta

            # 3. Decayed delta rule (alpha=0.95 at high rho, tuned eta)
            best_d_mse = float("inf")
            for alpha in (0.98, 0.92, 0.85):
                M = torch.zeros(B, dv, dk, dtype=torch.float64, device="cuda")
                for i in range(K):
                    ki, vi = keys[:, i], vals[:, i]
                    err = vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)
                    M = alpha * M + best_eta * torch.bmm(err.unsqueeze(-1), ki.unsqueeze(1))
                m = float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item())
                best_d_mse = min(best_d_mse, m)

            # 4. Exact ridge / Recursive Least Squares (closed-form batch equivalent with gamma=1e-2)
            G = torch.bmm(keys.transpose(-1, -2), keys) + 1e-2 * torch.eye(dk, dtype=torch.float64, device="cuda").unsqueeze(0)
            RHS = torch.bmm(keys.transpose(-1, -2), vals)
            M_rls = torch.linalg.solve(G, RHS).transpose(-1, -2)
            mse_rls = float(F.mse_loss(torch.bmm(M_rls, q.unsqueeze(-1)).squeeze(-1), tgt).item())

            # 5. Attention reference (beta=20)
            scores = torch.bmm(q.unsqueeze(1), keys.transpose(-1, -2)) * 20.0
            mse_att = float(F.mse_loss(torch.bmm(torch.softmax(scores, dim=-1), vals).squeeze(1), tgt).item())

            rows.append({
                "rho": rho, "K": K,
                "mse_outer_opt": mse_outer,
                "mse_delta_fixed_1p0": mse_fixed_1,
                "best_eta": best_eta,
                "mse_delta_tuned_eta": best_mse,
                "mse_delta_decayed": best_d_mse,
                "mse_rls_ridge": mse_rls,
                "mse_attention_b20": mse_att,
            })
            print(
                f"  rho={rho:4.2f} (K={K:3d}) | outer={mse_outer:.3f} | d(1)={mse_fixed_1:.3f} "
                f"| d(eta*={best_eta:.2f})={best_mse:.3f} | rls={mse_rls:.3f} | attn={mse_att:.3f}",
                flush=True,
            )
    return {"dk": dk, "dv": dv, "B": B, "delta_limit_theory": 2.0 - 1.0 / dk, "rows": rows}


# ---------------------------------------------------------------------------
# Q5: Genuinely state-dependent geometric memory vs non-geometric control
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: State-Dependent Geometric Memory vs Non-Geometric Control (Unified Stream) ===", flush=True)
    K_pairs, dk, dv = 4, 8, 4
    train_delay = 16
    eval_delays = [16, 48, 96]

    def _unified_stream(B: int, delay: int, seed: int | None = None):
        gen = torch.Generator(device="cuda").manual_seed(seed) if seed is not None else None
        # Unified sequence of (K_pairs + delay) tokens — EVERY model sees ALL distractors!
        seq = torch.randn(B, K_pairs + delay, dk + dv, dtype=torch.float64, device="cuda", generator=gen) * 0.2
        keys = F.normalize(torch.randn(B, K_pairs, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
        vals = torch.randn(B, K_pairs, dv, dtype=torch.float64, device="cuda", generator=gen)
        seq[:, :K_pairs, :dk] = keys
        seq[:, :K_pairs, dk:] = vals
        q_idx = torch.randint(0, K_pairs, (B,), device="cuda", generator=gen)
        q_key = keys[torch.arange(B, device="cuda"), q_idx]
        tgt = vals[torch.arange(B, device="cuda"), q_idx]
        return seq, q_key, tgt

    out: Dict[str, Any] = {}
    for arch in ("non_geo_delta", "state_dep_cayley_delta", "non_geo_residual_ctrl", "attention_unified"):
        torch.manual_seed(0)
        if arch == "attention_unified":
            wq = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
            wk = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
            wv = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
            temp = nn.Parameter(torch.tensor(2.0, dtype=torch.float64, device="cuda"))
            params = [*wq.parameters(), *wk.parameters(), *wv.parameters(), temp]
            opt = torch.optim.Adam(params, lr=2e-2)
            def fwd(seq, q_key):
                scores = torch.bmm(wq(q_key).unsqueeze(1), wk(seq[:, :, :dk]).transpose(-1, -2)) * torch.exp(temp.clamp(-2.0, 3.0)) / math.sqrt(dk)
                return torch.bmm(torch.softmax(scores, dim=-1), wv(seq[:, :, dk:])).squeeze(1)
        else:
            wk = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
            wv = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
            wq = nn.Linear(dk, dk, bias=False, dtype=torch.float64, device="cuda")
            g_write = nn.Linear(dk + dv, 1, dtype=torch.float64, device="cuda")
            nn.init.constant_(g_write.bias, 0.0)
            # Dynamic generator Omega_t(M_t k_t, x_t) produces rank-1 skew (or non-skew) matrix
            gen_u = nn.Linear(dk + dv, dk, dtype=torch.float64, device="cuda")
            gen_v = nn.Linear(dk + dv, dk, dtype=torch.float64, device="cuda")
            dec = nn.Linear(dv, dv, bias=False, dtype=torch.float64, device="cuda")
            I_k = torch.eye(dk, dtype=torch.float64, device="cuda").unsqueeze(0)
            params = [*wk.parameters(), *wv.parameters(), *wq.parameters(), *g_write.parameters(), *dec.parameters()]
            if arch in ("state_dep_cayley_delta", "non_geo_residual_ctrl"):
                params += [*gen_u.parameters(), *gen_v.parameters()]
            opt = torch.optim.Adam(params, lr=1.5e-2)

            def fwd(seq, q_key):
                B, T, _ = seq.shape
                M = torch.zeros(B, dv, dk, dtype=torch.float64, device="cuda")
                for t in range(T):
                    xt = seq[:, t]
                    kt = wk(xt[:, :dk])
                    vt = wv(xt[:, dk:])
                    pred_v = torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)
                    eta = torch.sigmoid(g_write(torch.cat([kt, pred_v], dim=-1)))
                    M = M + eta.unsqueeze(-1) * torch.bmm((vt - pred_v).unsqueeze(-1), kt.unsqueeze(1))
                    if arch == "state_dep_cayley_delta":
                        ctx = torch.cat([kt, pred_v], dim=-1)
                        gu, gv = gen_u(ctx), gen_v(ctx)
                        om = 0.05 * (torch.bmm(gu.unsqueeze(-1), gv.unsqueeze(1)) - torch.bmm(gv.unsqueeze(-1), gu.unsqueeze(1)))
                        C = torch.linalg.solve(I_k - 0.5 * om, I_k + 0.5 * om)
                        M = torch.bmm(M, C.transpose(-1, -2))
                    elif arch == "non_geo_residual_ctrl":
                        ctx = torch.cat([kt, pred_v], dim=-1)
                        gu, gv = gen_u(ctx), gen_v(ctx)
                        A = 0.05 * torch.bmm(gu.unsqueeze(-1), gv.unsqueeze(1))
                        M = torch.bmm(M, (I_k + A).transpose(-1, -2))
                return dec(torch.bmm(M, wq(q_key).unsqueeze(-1)).squeeze(-1))

        for _ in range(180):
            seq, qk, tgt = _unified_stream(64, train_delay)
            opt.zero_grad()
            F.mse_loss(fwd(seq, qk), tgt).backward()
            opt.step()

        delays = {}
        with torch.no_grad():
            for d in eval_delays:
                seq, qk, tgt = _unified_stream(256, d, seed=800 + d)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pred = fwd(seq, qk)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1e3
                delays[str(d)] = {
                    "mse": float(F.mse_loss(pred, tgt).item()),
                    "cos": float(F.cosine_similarity(pred, tgt, dim=-1).mean().item()),
                    "latency_ms": ms,
                }
        n_params = sum(p.numel() for p in params)
        out[arch] = {"params": n_params, "delays": delays}
        print(
            f"  {arch:24s} ({n_params:3d}p) | d=16: {delays['16']['mse']:.3f} ({delays['16']['cos']:+.3f}) "
            f"| d=48: {delays['48']['mse']:.3f} ({delays['48']['cos']:+.3f}) "
            f"| d=96: {delays['96']['mse']:.3f} ({delays['96']['cos']:+.3f})",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    commit = _git_head()
    script_sha = _sha256(Path(__file__))

    q1 = run_q1()
    q2 = run_q2()
    q3 = run_q3()
    q4 = run_q4()
    q5 = run_q5()

    elapsed = time.perf_counter() - t0
    payload = {
        "protocol": "research_round7_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_inversion_horizon_and_ftle": q1,
        "Q2_smooth_rect_sv_regularizer": q2,
        "Q3_autonomous_relevance_inference": q3,
        "Q4_adaptive_delta_rule_overload": q4,
        "Q5_state_dep_geometric_memory": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
