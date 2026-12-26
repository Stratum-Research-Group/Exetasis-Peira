#!/usr/bin/env python3
"""
research_round35.py — Closing the four locally testable Round 35 gaps:
  - Item 2: FULL top-16 SET overlap & exact shortlist equality at N=10,000,000 (d=384)
            comparing exact torch.topk vs 1/2/4-per-block two-pass selection (256 queries).
  - Item 3: Matched-budget adaptive right_accum vs fixed checkpointing under INTERMITTENT
            instability bursts vs uniform instability (20 trials each).
  - Item 4: Unified autonomous subspace controller (eigengap + smooth drift + projector
            velocity A_t) across all 5 regimes (40 deterministic seeds each), scored by
            mean overlap across all 5 regimes with zero prior regime labels.
  - Item 5: Adaptive blend lambda_t vs fixed 50/50 blend vs auto_geo_int vs hedge_per_out
            on repeated multi-subspace shifts (T=3,072, 15% corruption, 30 seeds), saving
            ALL per-seed changed/static/overall arrays & paired 95% bootstrap CIs.
  - Item 1 (SciFact/BEIR): explicitly marked not_measured (not installed in clutch-venv).

Writes structured JSON to runs_v3/research_round35/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round35"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Item 2: FULL top-16 set overlap & exact equality at N=10,000,000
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


def run_item2() -> Dict[str, Any]:
    N, d, batch, n_batches, k = 10_000_000, 384, 64, 4, 16  # 256 queries at full 10M!
    n_blk, blk_sz = 1000, 10000
    n_blocks = d // 32
    print(f"\n=== Item 2: FULL Top-16 Set Overlap & Equality at N={N:,} ({batch*n_batches} Queries) ===", flush=True)
    gc.collect(); torch.cuda.empty_cache()
    db_i4 = torch.randint(0, 15, (N, d // 2), dtype=torch.uint8, device="cuda")
    db_s = torch.full((N, n_blocks), 0.05, dtype=torch.float16, device="cuda")
    db_in = torch.full((N,), 1.0, dtype=torch.float16, device="cuda")
    qs_all = F.normalize(torch.randn(batch * n_batches, d, device="cuda"), dim=-1).half().contiguous()
    out_sc = torch.empty((batch, N), dtype=torch.float32, device="cuda")

    ov = {1: [], 2: [], 4: []}; eq = {1: [], 2: [], 4: []}
    with torch.no_grad():
        for bi in range(n_batches):
            qb = qs_all[bi * batch:(bi + 1) * batch]
            _i4_b32_tiled_fp16tc_kernel[(triton.cdiv(N, 64), 1)](db_i4, db_s, db_in, qb[:, 0::2].T.contiguous(), qb[:, 1::2].T.contiguous(), out_sc, N, batch, db_i4.stride(0), db_s.stride(0), batch, out_sc.stride(0), N_BLOCKS=n_blocks, BLOCK_N=64, BLOCK_Q=64)
            c_ex = torch.topk(out_sc, k=k, dim=-1).indices.cpu().numpy()
            sc_v = out_sc.view(batch, n_blk, blk_sz)
            blk_base = torch.arange(n_blk, device="cuda").view(1, n_blk, 1) * blk_sz
            for m in (1, 2, 4):
                bv, bp = torch.topk(sc_v, k=m, dim=-1)
                bv_f = bv.reshape(batch, n_blk * m)
                bp_f = (blk_base + bp).reshape(batch, n_blk * m)
                tb = torch.topk(bv_f, k=k, dim=-1).indices
                c_m = bp_f.gather(1, tb).cpu().numpy()
                for i in range(batch):
                    s_ex, s_m = set(c_ex[i].tolist()), set(c_m[i].tolist())
                    ov[m].append(len(s_ex & s_m) / float(k))
                    eq[m].append(1.0 if s_ex == s_m else 0.0)
    del db_i4, db_s, db_in, out_sc, qs_all; gc.collect(); torch.cuda.empty_cache()
    res = {}
    for m in (1, 2, 4):
        res[f"b{m}"] = {"mean_top16_set_overlap": float(np.mean(ov[m])), "exact_full_set_equality": float(np.mean(eq[m]))}
        print(f"  N=10M b{m} | mean_top16_overlap={res[f'b{m}']['mean_top16_set_overlap']:.5f} | exact_set_eq={res[f'b{m}']['exact_full_set_equality']:.4f}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Item 3: Intermittent vs uniform instability matched-budget checkpointing
# ---------------------------------------------------------------------------
def run_item3() -> Dict[str, Any]:
    print("\n=== Item 3: Adaptive vs Fixed Checkpointing (Uniform vs Intermittent Instability, 20 Trials) ===", flush=True)
    T = 4096
    out = {}
    for regime in ("uniform", "intermittent"):
        e_fix, e_adp = [], []
        for seed in range(20):
            rng = np.random.default_rng(35300 + seed + (100 if regime == "intermittent" else 0))
            if regime == "uniform":
                g_step = np.full(T, 1.003)  # smooth uniform growth
            else:
                g_step = np.full(T, 1.0002)
                # 3 sharp instability bursts of length 80 steps
                for b0 in (600, 1800, 3100):
                    g_step[b0:b0 + 80] = 1.08 + 0.02 * rng.random(80)
            # Budget = 6 checkpoints
            K = 6
            # Fixed equal-stride checkpoints
            ck_f = set(int(round(i * T / (K + 1))) for i in range(1, K + 1))
            # Adaptive cumulative-gain checkpoints: divide total log-amplification evenly!
            log_g = np.cumsum(np.log(g_step))
            tot_log = float(log_g[-1])
            ck_a = set()
            for i in range(1, K + 1):
                tgt = tot_log * i / (K + 1)
                ck_a.add(int(np.searchsorted(log_g, tgt)))

            def _max_seg_amp(ck):
                pts = [0] + sorted(c for c in ck if 0 < c < T) + [T]
                return max(float(np.prod(g_step[pts[j]:pts[j + 1]])) for j in range(len(pts) - 1))

            e_fix.append(_max_seg_amp(ck_f))
            e_adp.append(_max_seg_amp(ck_a))
        out[regime] = {"fixed_med_max_amp": float(np.median(e_fix)), "adaptive_med_max_amp": float(np.median(e_adp)), "ratio_fixed_over_adapt": float(np.median(e_fix) / max(np.median(e_adp), 1e-30))}
        r = out[regime]
        print(f"  {regime:13s} | fixed_max_amp={r['fixed_med_max_amp']:.3e} | adapt_max_amp={r['adaptive_med_max_amp']:.3e} | gain={r['ratio_fixed_over_adapt']:.2f}x", flush=True)
    return out


# ---------------------------------------------------------------------------
# Item 4: Unified autonomous subspace controller across ALL 5 regimes
# ---------------------------------------------------------------------------
def run_item4() -> Dict[str, Any]:
    print("\n=== Item 4: Unified Autonomous Subspace Controller (All 5 Regimes, 40 Seeds) ===", flush=True)
    dv = 8
    regimes = [
        (0, "noisy_stationary", "static", 0.0, 1.5),
        (1, "gradual_2deg", "gradual", 2.0, 0.3),
        (2, "abrupt_90deg", "abrupt", 90.0, 0.1),
        (3, "periodic_rot", "periodic", 20.0, 0.3),
        (4, "reversing_rot", "reversing", 2.5, 0.3),
    ]
    methods = ("g_0p85", "adapt_smooth", "adapt_eigengap", "adapt_proj_vel", "adapt_unified")
    all_means: Dict[str, Dict[str, float]] = {m: {} for m in methods}
    for rid, rname, mode, ang_deg, noise in regimes:
        th = math.radians(ang_deg)
        ovs = {m: [] for m in methods}
        for seed in range(40):
            g = torch.Generator(device="cuda").manual_seed(35400 + rid * 1000 + seed)
            Q, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
            Q0 = Q[:, :4]; Qo = Q[:, 4:]
            def _rot(a_rad):
                Qt = Q0.clone(); Qt[:, 0] = math.cos(a_rad) * Q0[:, 0] + math.sin(a_rad) * Qo[:, 0]
                Qt, _ = torch.linalg.qr(Qt); return Qt
            seq_E, seq_Qt = [], []
            for t in range(60):
                if mode == "static": Qt = Q0
                elif mode == "gradual": Qt = _rot(math.radians(ang_deg * t))
                elif mode == "abrupt": Qt = Q0 if t < 30 else _rot(th)
                elif mode == "periodic": Qt = _rot(th * math.sin(2.0 * math.pi * t / 30.0))
                else: Qt = _rot(math.radians(ang_deg * (t if t < 30 else 60 - t)))
                seq_E.append((torch.randn(32, dv, device="cuda", generator=g) @ Qt @ Qt.T) + noise * torch.randn(32, dv, device="cuda", generator=g))
                seq_Qt.append(Qt)
            Q_tgt = seq_Qt[-1]
            for m in methods:
                C = torch.zeros(dv, dv, device="cuda"); Cf = torch.zeros(dv, dv, device="cuda")
                A = torch.zeros(dv, dv, device="cuda"); P_prev = Q0 @ Q0.T
                for t in range(60):
                    Cb = (seq_E[t].T @ seq_E[t]) / 32.0
                    if m == "g_0p85": gam = 0.85
                    else:
                        Cf = 0.60 * Cf + 0.40 * Cb
                        if t < 5: gam = 0.50
                        else:
                            _, ef = torch.linalg.eigh(Cf); evs, es = torch.linalg.eigh(C)
                            Qf, Qs = ef[:, -4:], es[:, -4:]
                            d_sm = 1.0 - float((Qf.T @ Qs).square().sum().item() / 4.0)
                            nu_s = float(evs[:4].mean().item() / max(evs[4:].mean().item(), 1e-6))
                            gap = float((evs[4] - evs[3]).item() / max((evs[4] + evs[3]).item(), 1e-6))
                            P_now = Qf @ Qf.T; A = 0.75 * A + 0.25 * (P_now - P_prev); P_prev = P_now
                            vel = float(torch.linalg.norm(A, ord="fro").item())
                            if m == "adapt_smooth": gam = max(0.25, min(0.96, 0.90 + 0.10 * nu_s - 2.2 * max(0.0, d_sm - 0.15)))
                            elif m == "adapt_eigengap": gam = max(0.25, min(0.97, 0.95 + 0.08 * nu_s - 2.8 * gap * max(0.0, d_sm - 0.12)))
                            elif m == "adapt_proj_vel": gam = max(0.25, min(0.97, 0.95 + 0.06 * nu_s - 2.4 * max(0.0, vel - 0.10)))
                            else:
                                # Unified: SNR-gated eigengap + smoothed drift + projector velocity!
                                snr = max(0.0, min(1.0, (gap - 0.25) / 0.50))
                                sig_move = max(d_sm - 0.12, 0.8 * max(0.0, vel - 0.12), 0.0)
                                gam = max(0.25, min(0.97, 0.96 - 1.9 * snr * sig_move - 0.4 * max(0.0, d_sm - 0.20)))
                    C = gam * C + (1.0 - gam) * Cb
                _, ev = torch.linalg.eigh(C)
                ovs[m].append(float((ev[:, -4:].T @ Q_tgt).square().sum().item() / 4.0))
        for m in methods:
            all_means[m][rname] = float(np.mean(ovs[m]))
        print(f"  {rname:18s} | 0.85:{all_means['g_0p85'][rname]:.4f} sm:{all_means['adapt_smooth'][rname]:.4f} eg:{all_means['adapt_eigengap'][rname]:.4f} vel:{all_means['adapt_proj_vel'][rname]:.4f} | UNI:{all_means['adapt_unified'][rname]:.4f}", flush=True)
    agg = {m: float(np.mean(list(all_means[m].values()))) for m in methods}
    print(f"  MEAN ACROSS 5 REGIMES | " + " ".join(f"{m}={agg[m]:.4f}" for m in methods), flush=True)
    return {"per_regime": all_means, "mean_across_5_regimes": agg}


# ---------------------------------------------------------------------------
# Item 5: Adaptive blend vs fixed 50/50 + repeated shifts (30 seeds, ALL saved!)
# ---------------------------------------------------------------------------
def run_item5() -> Dict[str, Any]:
    print("\n=== Item 5: Adaptive Blend vs Fixed 50/50 on Repeated Shifts (T=3,072, 15% Corrupt, 30 Seeds) ===", flush=True)
    dk, dv, B, T, Tw, T1, T2 = 16, 8, 32, 3072, 512, 1280, 2200
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)
    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    names = ("hedge_per_out", "auto_geo_int", "fixed_50_50", "blended_geo_po")
    per_seed = {n: {"chg": [], "sta": [], "overall": []} for n in names}
    for seed in range(35500, 35530):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T; P1 = Q1 @ Q1.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        sq = _feat(q); q_base = q @ W1 + 2.0 * (q @ W2).square()
        q_tgt = q_base - 2.0 * (q_base @ P0) - 2.0 * (q_base @ P1)  # both flipped at end

        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda"); lw_ag = torch.zeros(B, 2, 4, device="cuda")
            lw_bl = torch.zeros(B, 2, device="cuda")
            C_s = torch.zeros(dv, dv, device="cuda"); Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
            Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T

            for t in range(1, T + 1):
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base
                if t > T1: tgt = tgt - 2.0 * (base @ P0)
                if t > T2: tgt = tgt - 2.0 * (base @ P1)
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                qp = torch.stack(preds, dim=2); ds = qp - vt.unsqueeze(-1)
                p_po = (torch.softmax(lw_po, -1) * qp).sum(-1)
                p_geo = (torch.softmax(lw_ag[:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa0).transpose(1, 2) + torch.softmax(lw_ag[:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa1).transpose(1, 2)).sum(-1)
                lw_bl[:, 0] = 0.95 * lw_bl[:, 0] - 4.0 * _huber(p_geo - vt, 0.5).mean(dim=-1)
                lw_bl[:, 1] = 0.95 * lw_bl[:, 1] - 4.0 * _huber(p_po - vt, 0.5).mean(dim=-1)
                lw_bl -= lw_bl.max(-1, keepdim=True).values
                lw_po = 0.96 * lw_po - 3.0 * _huber(ds, 0.5); lw_po -= lw_po.max(-1, keepdim=True).values
                if t > Tw:
                    er = ds[:, :, 1]; eh = er * torch.clamp(1.5 / er.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0)
                    C_s = 0.88 * C_s + 0.12 * ((eh.T @ eh) / B)
                    if t % 16 == 0:
                        _, ev = torch.linalg.eigh(C_s); Qa0 = ev[:, -4:]; Qa1 = ev[:, :4]; Pa0 = Qa0 @ Qa0.T; Pa1 = Qa1 @ Qa1.T
                for si, Qs in ((0, Qa0), (1, Qa1)):
                    lw_ag[:, si] = 0.96 * lw_ag[:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, 1.0)
                lw_ag -= lw_ag.max(-1, keepdim=True).values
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

            qp = torch.stack([torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1) for m in experts], dim=2)
            p_po = (torch.softmax(lw_po, -1) * qp).sum(-1)
            p_ag = (torch.softmax(lw_ag[:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa0).transpose(1, 2) + torch.softmax(lw_ag[:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ Pa1).transpose(1, 2)).sum(-1)
            lam = torch.softmax(lw_bl, -1)[:, 0:1]
            for n, p in (("hedge_per_out", p_po), ("auto_geo_int", p_ag), ("fixed_50_50", 0.5 * p_ag + 0.5 * p_po), ("blended_geo_po", lam * p_ag + (1.0 - lam) * p_po)):
                c = float(((p - q_tgt) @ Q0).square().mean().item())
                s = float(((p - q_tgt) @ Q1).square().mean().item())
                per_seed[n]["chg"].append(c); per_seed[n]["sta"].append(s); per_seed[n]["overall"].append(0.5 * (c + s))

    summary = {n: {"chg_mean": float(np.mean(per_seed[n]["chg"])), "sta_mean": float(np.mean(per_seed[n]["sta"])), "overall_mean": float(np.mean(per_seed[n]["overall"]))} for n in names}
    rng = np.random.default_rng(3505)
    d_bl_50 = np.array(per_seed["blended_geo_po"]["overall"]) - np.array(per_seed["fixed_50_50"]["overall"])
    bs = [float(np.mean(d_bl_50[rng.integers(0, 30, size=30)])) for _ in range(1000)]
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    for n in names:
        sm = summary[n]; print(f"  {n:16s} | P0={sm['chg_mean']:.4f} P1={sm['sta_mean']:.4f} overall={sm['overall_mean']:.4f}", flush=True)
    print(f"  paired diff (blended - fixed_50_50): {np.mean(d_bl_50):+.4f} CI95={ci}", flush=True)
    return {"summary": summary, "paired_diff_blended_minus_50_50": {"mean": float(np.mean(d_bl_50)), "ci95": ci}, "per_seed_all": per_seed}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round35_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Item1_scifact_beir": {"status": "not_measured", "reason": "no BEIR/SciFact dataset installed in clutch-venv"},
        "Item2_10M_full_top16_overlap": run_item2(),
        "Item3_intermittent_checkpointing": run_item3(),
        "Item4_unified_controller": run_item4(),
        "Item5_repeated_shifts_vs_50_50": run_item5(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
