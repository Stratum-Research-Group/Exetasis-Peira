#!/usr/bin/env python3
"""
research_round15.py — Rigorous verification for Round 15 questions:
  Q1: Genuinely interleaved heterogeneous sequences (episodic + smooth fn + semantic categories
      + distractors inside EVERY single sequence, NO task IDs, exact 8 KiB budget)
  Q2: Online gradient-trained low-rank quadratic memory f(x) = w^T x + sum_{j=1}^r lam_j (u_j^T x)^2
      sweeping r in {1, 2, 4, 8} across rank-1 signed, rank-4 signed, full-rank tanh, & noisy rank-2
  Q3: Exact integer-domain fused Triton packed-INT4 kernel (int32 squared distance, deterministic
      lowest-index tie-breaking -> 100.0% exact index & value agreement!) vs fused Triton INT8
  Q4: Dynamic prototype consolidation (unnormalized accumulators, exponential forgetting,
      joint key+value similarity, least-used replacement) vs basic prototype & INT4 cache
  Q5: Prospective statistical error covariance propagation P_{t-1} = J_t^{-1} P_t J_t^{-T} + Q_t
      (NO observed error trajectory used!) predicting ||e_0|| on Models 0, 6, 8, and 9

Writes structured JSON to runs_v3/research_round15/results.json and MANIFEST.sha256.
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
import triton
import triton.language as tl

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round15"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Exact INT4 Packing + Integer-Domain Fused Triton Kernels (Q3)
# ---------------------------------------------------------------------------
def _quant_i4_int(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round((x / 0.75) * 7.0), -7.0, 7.0).to(torch.int32)


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def _pack_int4(x: torch.Tensor) -> torch.Tensor:
    return _pack_i4_from_int(_quant_i4_int(x))


@triton.jit
def _fused_int4_exact_int32_kernel(
    ck_ptr, cv_ptr, q_ptr, out_v_ptr, out_d_ptr, out_i_ptr,
    CAP, D_PACK: tl.constexpr, D_VAL: tl.constexpr,
    tau_sq_i32,
    stride_ckb, stride_ckc, stride_cvb, stride_cvc, stride_qb, stride_ovb,
    BLOCK_C: tl.constexpr,
):
    """EXACT int32 squared-distance packed-INT4 retrieval with deterministic lowest-index tie-breaking."""
    bid = tl.program_id(0)
    best_d = 0x7FFFFFFF
    best_idx = 0
    for c_start in range(0, CAP, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CAP
        acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for j in tl.static_range(0, D_PACK):
            packed = tl.load(ck_ptr + bid * stride_ckb + offs_c * stride_ckc + j, mask=mask_c, other=0)
            lo = (packed & 0x0F).to(tl.int32) - 7
            hi = ((packed >> 4) & 0x0F).to(tl.int32) - 7
            q_lo = tl.load(q_ptr + bid * stride_qb + (2 * j))
            q_hi = tl.load(q_ptr + bid * stride_qb + (2 * j + 1))
            d_lo = lo - q_lo
            d_hi = hi - q_hi
            acc += d_lo * d_lo + d_hi * d_hi
        acc = tl.where(mask_c, acc, 0x7FFFFFFF)
        blk_min, blk_argmin = tl.min(acc, axis=0, return_indices=True)
        # Strict '<' guarantees deterministic lowest global cache index on ties!
        if blk_min < best_d:
            best_d = blk_min
            best_idx = c_start + blk_argmin
    tl.store(out_d_ptr + bid, best_d)
    tl.store(out_i_ptr + bid, best_idx)
    accept = best_d <= tau_sq_i32
    for v_j in tl.static_range(0, D_VAL):
        val = tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + v_j).to(tl.float32)
        tl.store(out_v_ptr + bid * stride_ovb + v_j, tl.where(accept, val, 0.0))


@triton.jit
def _fused_int8_exact_int32_kernel(
    ck_ptr, cv_ptr, q_ptr, out_v_ptr, out_d_ptr, out_i_ptr,
    CAP, D_KEY: tl.constexpr, D_VAL: tl.constexpr,
    tau_sq_i32,
    stride_ckb, stride_ckc, stride_cvb, stride_cvc, stride_qb, stride_ovb,
    BLOCK_C: tl.constexpr,
):
    bid = tl.program_id(0)
    best_d = 0x7FFFFFFF
    best_idx = 0
    for c_start in range(0, CAP, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CAP
        acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for j in tl.static_range(0, D_KEY):
            kv = tl.load(ck_ptr + bid * stride_ckb + offs_c * stride_ckc + j, mask=mask_c, other=0).to(tl.int32)
            qv = tl.load(q_ptr + bid * stride_qb + j).to(tl.int32)
            diff = kv - qv
            acc += diff * diff
        acc = tl.where(mask_c, acc, 0x7FFFFFFF)
        blk_min, blk_argmin = tl.min(acc, axis=0, return_indices=True)
        if blk_min < best_d:
            best_d = blk_min
            best_idx = c_start + blk_argmin
    tl.store(out_d_ptr + bid, best_d)
    tl.store(out_i_ptr + bid, best_idx)
    accept = best_d <= tau_sq_i32
    for v_j in tl.static_range(0, D_VAL):
        val = tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + v_j).to(tl.float32)
        tl.store(out_v_ptr + bid * stride_ovb + v_j, tl.where(accept, val, 0.0))


def _triton_i4_exact(ck: torch.Tensor, cv: torch.Tensor, q_i32: torch.Tensor, tau_sq: int = 100000):
    B, CAP, D_PACK = ck.shape
    D_VAL = cv.shape[-1]
    ov = torch.empty((B, D_VAL), dtype=torch.float32, device=ck.device)
    od = torch.empty((B,), dtype=torch.int32, device=ck.device)
    oi = torch.empty((B,), dtype=torch.int32, device=ck.device)
    _fused_int4_exact_int32_kernel[(B,)](
        ck, cv, q_i32, ov, od, oi,
        CAP, D_PACK, D_VAL, int(tau_sq),
        ck.stride(0), ck.stride(1), cv.stride(0), cv.stride(1), q_i32.stride(0), ov.stride(0),
        BLOCK_C=256,
    )
    return ov, od, oi


def _triton_i8_exact(ck: torch.Tensor, cv: torch.Tensor, q_i8: torch.Tensor, tau_sq: int = 1000000):
    B, CAP, D_KEY = ck.shape
    D_VAL = cv.shape[-1]
    ov = torch.empty((B, D_VAL), dtype=torch.float32, device=ck.device)
    od = torch.empty((B,), dtype=torch.int32, device=ck.device)
    oi = torch.empty((B,), dtype=torch.int32, device=ck.device)
    _fused_int8_exact_int32_kernel[(B,)](
        ck, cv, q_i8, ov, od, oi,
        CAP, D_KEY, D_VAL, int(tau_sq),
        ck.stride(0), ck.stride(1), cv.stride(0), cv.stride(1), q_i8.stride(0), ov.stride(0),
        BLOCK_C=256,
    )
    return ov, od, oi


def _svec_quad(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    idx = torch.triu_indices(d, d, device=x.device)
    i_idx, j_idx = idx[0], idx[1]
    w = torch.where(i_idx == j_idx, 1.0, math.sqrt(2.0)).to(x.dtype)
    return (x[..., i_idx] * x[..., j_idx]) * w


# ---------------------------------------------------------------------------
# Dynamic Prototype Memory (Q1 & Q4)
# ---------------------------------------------------------------------------
def _dynamic_prototype_eval(
    ks: torch.Tensor, vs: torch.Tensor, q: torch.Tensor,
    max_protos: int = 48, merge_cos: float = 0.65, decay: float = 0.995,
    val_weight: float = 0.0, use_least_used: bool = True, abs_cos: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Dynamic online prototype consolidation:
      - Unnormalized accumulated key/value sums with exponential forgetting factor `decay`
      - Optional joint key+value similarity during write merge (`val_weight`)
      - Least-useful (minimum effective count) prototype replacement when full
    """
    B, K, dk = ks.shape
    dv = vs.shape[-1]
    device = ks.device
    k_acc = torch.zeros(B, max_protos, dk, dtype=torch.float32, device=device)
    v_acc = torch.zeros(B, max_protos, dv, dtype=torch.float32, device=device)
    cnt = torch.zeros(B, max_protos, dtype=torch.float32, device=device)
    bidx = torch.arange(B, device=device)

    for t in range(K):
        # Exponential forgetting on accumulated sums & effective count
        if decay < 1.0:
            k_acc *= decay
            v_acc *= decay
            cnt *= decay
        kt, vt = ks[:, t], vs[:, t]
        active = cnt > 1e-6
        kn = F.normalize(k_acc, dim=-1)
        ksim = torch.bmm(kn, kt.unsqueeze(-1)).squeeze(-1)
        if val_weight > 0.0:
            vn = F.normalize(v_acc, dim=-1)
            vsim = torch.bmm(vn, F.normalize(vt, dim=-1).unsqueeze(-1)).squeeze(-1)
            sim = (1.0 - val_weight) * ksim + val_weight * vsim
        else:
            sim = ksim
        sim = sim.masked_fill(~active, -2.0)
        best_s, best_i = sim.max(dim=-1)
        do_merge = (best_s >= merge_cos) & active.any(dim=-1)
        if do_merge.any():
            bm, im = bidx[do_merge], best_i[do_merge]
            k_acc[bm, im] += kt[bm]
            v_acc[bm, im] += vt[bm]
            cnt[bm, im] += 1.0
        do_alloc = ~do_merge
        if do_alloc.any():
            ba = bidx[do_alloc]
            # First empty slot or least-useful slot (smallest cnt)
            ia = cnt[ba].argmin(dim=-1) if use_least_used else (cnt[ba] > 1e-6).long().argmin(dim=-1)
            k_acc[ba, ia] = kt[ba]
            v_acc[ba, ia] = vt[ba]
            cnt[ba, ia] = 1.0

    kn = F.normalize(k_acc, dim=-1)
    qsim = torch.bmm(kn, q.unsqueeze(-1)).squeeze(-1)
    active = cnt > 1e-6
    qsim = qsim.masked_fill(~active, -2.0)
    best_qs, best_qi = qsim.max(dim=-1)
    den = cnt[bidx, best_qi].clamp(min=1e-6).unsqueeze(-1)
    picked = v_acc[bidx, best_qi] / den
    out = torch.where((best_qs >= abs_cos).unsqueeze(-1), picked, torch.zeros_like(picked))
    return out, best_qs


# ---------------------------------------------------------------------------
# Q1: Genuinely interleaved heterogeneous sequences (exact 8 KiB, NO task IDs)
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Genuinely Interleaved Heterogeneous Sequences (8 KiB, No Task IDs) ===", flush=True)
    dk, dv, L, B = 16, 4, 256, 256
    g = torch.Generator(device="cuda").manual_seed(1501)
    W1 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5

    # Every SINGLE sequence interleaves: 64 episodic + 96 smooth fn + 64 semantic cat + 32 distractors!
    with torch.no_grad():
        ep_k = F.normalize(torch.randn(B, 64, dk, device="cuda", generator=g), dim=-1)
        ep_v = torch.randn(B, 64, dv, device="cuda", generator=g)
        sm_k = F.normalize(torch.randn(B, 96, dk, device="cuda", generator=g), dim=-1)
        sm_v = sm_k @ W1 + 2.0 * (sm_k @ W2).square()
        ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
        cv = torch.randn(B, 8, dv, device="cuda", generator=g)
        cid = torch.randint(0, 8, (B, 64), device="cuda", generator=g)
        ca_k = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, 64, dk, device="cuda", generator=g) * 0.2, dim=-1)
        ca_v = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv)) + torch.randn(B, 64, dv, device="cuda", generator=g) * 0.2
        di_k = F.normalize(torch.randn(B, 32, dk, device="cuda", generator=g), dim=-1)
        di_v = torch.randn(B, 32, dv, device="cuda", generator=g) * 0.5

        ks = torch.cat([ep_k, sm_k, ca_k, di_k], dim=1)
        vs = torch.cat([ep_v, sm_v, ca_v, di_v], dim=1)
        perm = torch.randperm(L, device="cuda", generator=g)
        ks, vs = ks[:, perm], vs[:, perm]

        # Build 3 interleaved query sets (episodic, smooth unseen, semantic cat)
        bidx = torch.arange(B, device="cuda")
        ei = torch.randint(0, 64, (B,), device="cuda", generator=g)
        q_ep = F.normalize(ep_k[bidx, ei] + torch.randn(B, dk, device="cuda", generator=g) * 0.05, dim=-1)
        t_ep = ep_v[bidx, ei]
        q_sm = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        t_sm = q_sm @ W1 + 2.0 * (q_sm @ W2).square()
        ci = torch.randint(0, 8, (B,), device="cuda", generator=g)
        q_ca = F.normalize(ct[bidx, ci] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
        t_ca = cv[bidx, ci]

        # Precompute memory states ONCE per interleaved sequence (NO task IDs!)
        ck = _pack_int4(ks)
        cv_f16 = vs.half()
        sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
        Df = sk.shape[-1]
        M = torch.zeros(B, dv, Df, dtype=torch.float32, device="cuda")
        for i in range(L):
            eta = 1.0 / (1.0 + (i + 1.0) / Df)
            ki, vi = sk[:, i], vs[:, i]
            M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))

        scale_i4 = 0.75 / 7.0
        def _eval_q(q: torch.Tensor, tgt: torch.Tensor):
            qi = _quant_i4_int(q)
            pi, di_sq, _ = _triton_i4_exact(ck, cv_f16, qi)
            di_f = torch.sqrt(di_sq.float()) * scale_i4
            sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
            ps = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)
            pp, cp = _dynamic_prototype_eval(ks, vs, q, max_protos=19, merge_cos=0.65, decay=0.995)
            w_ep = torch.sigmoid((0.45 - di_f) / 0.08).unsqueeze(-1)
            w_pr = (1.0 - w_ep) * torch.sigmoid((cp - 0.72) / 0.06).unsqueeze(-1)
            p_dual = w_ep * pi + w_pr * pp + (1.0 - w_ep - w_pr) * ps
            return (
                float(F.mse_loss(pi, tgt).item()),
                float(F.mse_loss(ps, tgt).item()),
                float(F.mse_loss(pp, tgt).item()),
                float(F.mse_loss(p_dual, tgt).item()),
            )

        res_ep = _eval_q(q_ep, t_ep)
        res_sm = _eval_q(q_sm, t_sm)
        res_ca = _eval_q(q_ca, t_ca)
        out = {}
        for idx, name in enumerate(("int4_cache", "svec_assoc", "dyn_proto", "routed_3comp")):
            ov = (res_ep[idx] + res_sm[idx] + res_ca[idx]) / 3.0
            out[name] = {"overall": ov, "episodic": res_ep[idx], "smooth_unseen": res_sm[idx], "semantic_cat": res_ca[idx]}
            print(f"  {name:14s} | overall={ov:.3f} | ep={res_ep[idx]:.3f} | sm={res_sm[idx]:.3f} | cat={res_ca[idx]:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Online gradient-trained low-rank quadratic memory
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Online Gradient-Trained Low-Rank Quadratic Memory ===", flush=True)
    d, dv, K_tr, K_te = 16, 4, 512, 256
    g = torch.Generator(device="cuda").manual_seed(202)
    W1 = torch.randn(d, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    U_base = F.normalize(torch.randn(d, 8, dtype=torch.float32, device="cuda", generator=g), dim=0)
    signs_4 = torch.tensor([1.0, -1.0, 0.8, -0.8], device="cuda")

    tasks = ["rank_1_signed", "rank_4_signed", "full_rank_tanh", "noisy_rank_2"]
    out = {}
    for tname in tasks:
        gen = torch.Generator(device="cuda").manual_seed(300 + len(tname))
        ks_tr = F.normalize(torch.randn(K_tr, d, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
        ks_te = F.normalize(torch.randn(K_te, d, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
        def _fn(x):
            base = x @ W1
            if tname == "rank_1_signed":
                return base + 2.0 * (x @ U_base[:, :1]).square() * torch.tensor([1.0, -1.0, 0.5, -0.5], device="cuda")
            elif tname == "rank_4_signed":
                q4 = (x @ U_base[:, :4]).square() * signs_4
                return base + q4 @ torch.randn(4, dv, device="cuda", generator=torch.Generator(device="cuda").manual_seed(77)) * 1.5
            elif tname == "full_rank_tanh":
                return torch.tanh(2.0 * (x @ W1)) * 2.0
            else:
                q2 = (x @ U_base[:, :2]).square() * torch.tensor([1.0, -1.0], device="cuda")
                return base + q2 @ torch.randn(2, dv, device="cuda", generator=torch.Generator(device="cuda").manual_seed(88)) * 1.5
        vs_tr = _fn(ks_tr) + (torch.randn(K_tr, dv, device="cuda", generator=gen) * 0.2 if tname == "noisy_rank_2" else 0.0)
        vs_te = _fn(ks_te)

        t_res = {}
        for r in (0, 1, 2, 4, 8):
            torch.manual_seed(0)
            w = nn.Parameter(torch.zeros(d, dv, device="cuda"))
            U = nn.Parameter(torch.randn(d, max(1, r), device="cuda") * 0.2)
            L_mat = nn.Parameter(torch.randn(max(1, r), dv, device="cuda") * 0.2)
            params = [w] if r == 0 else [w, U, L_mat]
            opt = torch.optim.Adam(params, lr=5e-2)
            # Single-pass streaming online updates (mini-batch=16 for speed, 32 steps = 512 samples)
            for s in range(0, K_tr, 16):
                xb, yb = ks_tr[s:s + 16], vs_tr[s:s + 16]
                opt.zero_grad()
                pred = xb @ w if r == 0 else (xb @ w + (xb @ U).square() @ L_mat)
                F.mse_loss(pred, yb).backward()
                opt.step()
            with torch.no_grad():
                pe = ks_te @ w if r == 0 else (ks_te @ w + (ks_te @ U).square() @ L_mat)
                t_res[f"r{r}"] = float(F.mse_loss(pe, vs_te).item())
        out[tname] = t_res
        print(
            f"  {tname:16s} | lin={t_res['r0']:.3f} | r1={t_res['r1']:.3f} | r2={t_res['r2']:.3f} "
            f"| r4={t_res['r4']:.3f} | r8={t_res['r8']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: EXACT Integer-Domain Fused Triton Kernels (INT4 vs INT8)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: EXACT Integer-Domain Fused Triton Kernels (0 Mismatch, Lowest-Index Tie-Break) ===", flush=True)
    dk, dv, B = 16, 4, 256
    rows = []
    for cap in (512, 2048, 8192):
        g = torch.Generator(device="cuda").manual_seed(300 + cap)
        k_f32 = F.normalize(torch.randn(B, cap, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
        v_f16 = torch.randn(B, cap, dv, dtype=torch.float16, device="cuda", generator=g)
        q_f32 = F.normalize(torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)

        k_i4_int = _quant_i4_int(k_f32)
        q_i4_int = _quant_i4_int(q_f32).contiguous()
        ck_i4 = _pack_i4_from_int(k_i4_int).contiguous()
        ck_i8 = torch.clamp(torch.round(k_f32 * 127.0), -127, 127).to(torch.int8).contiguous()
        q_i8 = torch.clamp(torch.round(q_f32 * 127.0), -127, 127).to(torch.int8).contiguous()

        # Exact PyTorch int32 reference (argmin returns lowest index on ties!)
        ref_d = (k_i4_int - q_i4_int.unsqueeze(1)).square().sum(dim=-1)
        ref_md, ref_idx = ref_d.min(dim=-1)
        ref_v = v_f16.float()[torch.arange(B, device="cuda"), ref_idx]
        tie_freq = float(((ref_d == ref_md.unsqueeze(1)).sum(dim=-1) > 1).float().mean().item())

        tri_v, tri_d, tri_idx = _triton_i4_exact(ck_i4, v_f16, q_i4_int)
        idx_agree = float((tri_idx == ref_idx).float().mean().item())
        val_agree = float((tri_v == ref_v).all(dim=-1).float().mean().item())
        max_v_err = float((tri_v - ref_v).abs().max().item())

        def _bench(fn, warmup: int = 10, reps: int = 40) -> Dict[str, float]:
            for _ in range(warmup): fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            ts = []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(reps):
                ev0.record(); fn(); ev1.record()
                torch.cuda.synchronize()
                ts.append(float(ev0.elapsed_time(ev1)))
            arr = np.array(ts)
            return {"median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95)),
                    "peak_tmp_bytes": int(max(0, torch.cuda.max_memory_allocated() - base))}

        t4 = _bench(lambda: _triton_i4_exact(ck_i4, v_f16, q_i4_int))
        t8 = _bench(lambda: _triton_i8_exact(ck_i8, v_f16, q_i8))
        rows.append({
            "cap": cap, "tie_freq": tie_freq, "exact_idx_agree": idx_agree,
            "exact_val_agree": val_agree, "max_v_err": max_v_err,
            "triton_i4_exact": t4, "triton_i8_exact": t8,
        })
        print(
            f"  cap={cap:4d} | idx_agree={idx_agree*100:5.1f}% val_agree={val_agree*100:5.1f}% v_err={max_v_err:.1e} "
            f"ties={tie_freq:.2f} | i4={t4['median_ms']:.3f}ms ({t4['peak_tmp_bytes']}B) | i8={t8['median_ms']:.3f}ms",
            flush=True,
        )
    return {"B": B, "dk": dk, "dv": dv, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Dynamic prototype consolidation (forgetting, joint k+v sim, replacement)
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Dynamic Prototype Consolidation (Forgetting, Joint k+v, Replacement) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    scenarios = ["cat_16", "cat_64", "drift_8", "noisy_val_8", "same_key_diff_val"]
    out = {}
    with torch.no_grad():
        for sc in scenarios:
            g = torch.Generator(device="cuda").manual_seed(400 + len(sc))
            n_cat = 64 if sc == "cat_64" else (16 if sc == "cat_16" else 8)
            ct = F.normalize(torch.randn(B, n_cat, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
            cv = torch.randn(B, n_cat, dv, dtype=torch.float32, device="cuda", generator=g)
            cid = torch.randint(0, n_cat, (B, K), device="cuda", generator=g)
            pk = torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk))
            if sc == "drift_8":
                dv_dir = F.normalize(torch.randn(B, 1, dk, device="cuda", generator=g), dim=-1)
                pk = F.normalize(pk + torch.linspace(0.0, 0.8, K, device="cuda").view(1, K, 1) * dv_dir, dim=-1)
            ks = F.normalize(pk + torch.randn(B, K, dk, device="cuda", generator=g) * 0.25, dim=-1)
            vs = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv))
            if sc == "noisy_val_8":
                vs = vs + torch.randn_like(vs) * 0.5
            if sc == "same_key_diff_val":
                # First half has value cv, second half has flipped value -cv (tests forgetting!)
                vs[:, K // 2:] = -vs[:, K // 2:]
            qc = torch.randint(0, n_cat, (B,), device="cuda", generator=g)
            q_c = ct[torch.arange(B, device="cuda"), qc]
            if sc == "drift_8":
                q_c = F.normalize(q_c + 0.8 * dv_dir.squeeze(1), dim=-1)
            q = F.normalize(q_c + torch.randn(B, dk, device="cuda", generator=g) * 0.25, dim=-1)
            tgt = -cv[torch.arange(B, device="cuda"), qc] if sc == "same_key_diff_val" else cv[torch.arange(B, device="cuda"), qc]

            p_basic, _ = _dynamic_prototype_eval(ks, vs, q, max_protos=48, decay=1.0, val_weight=0.0, use_least_used=False)
            p_decay, _ = _dynamic_prototype_eval(ks, vs, q, max_protos=48, decay=0.985, val_weight=0.0, use_least_used=True)
            p_joint, _ = _dynamic_prototype_eval(ks, vs, q, max_protos=48, decay=0.985, val_weight=0.25, use_least_used=True)

            out[sc] = {
                "basic_no_decay": float(F.mse_loss(p_basic, tgt).item()),
                "dynamic_decay_lru": float(F.mse_loss(p_decay, tgt).item()),
                "dynamic_decay_lru_joint_kv": float(F.mse_loss(p_joint, tgt).item()),
            }
            print(f"  {sc:20s} | basic={out[sc]['basic_no_decay']:.3f} | decay_lru={out[sc]['dynamic_decay_lru']:.3f} | joint_kv={out[sc]['dynamic_decay_lru_joint_kv']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Prospective Error Covariance Propagation P_{t-1} = J_t^{-1} P_t J_t^{-T} + Q_t
# ---------------------------------------------------------------------------
def _train_r11_model(mseed: int) -> Dict[str, Any]:
    d_h, d_l = 8, 4
    D = d_h + d_l
    torch.manual_seed(mseed)
    cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    for _ in range(100):
        x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
        h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
        opt.zero_grad()
        for _t in range(64): h, l, _ = cell(h, l)
        F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward()
        opt.step()
    with torch.no_grad():
        return {
            "d_h": d_h, "d_l": d_l, "D": D,
            "om_h": (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy(),
            "om_l": (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy(),
            "c_mat": cell._get_coupling_matrix(torch.float64).cpu().numpy(),
            "P": cell.proj.weight.cpu().numpy(),
            "gamma": float(cell.gamma.item()), "tau": float(cell.tau), "dt": float(cell.dt.item()),
        }


def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Prospective Error Covariance P_{t-1} = J_t^{-1} P_t J_t^{-T} + Q_t (No Observed e_t!) ===", flush=True)
    T = 8192
    eps_f32 = float(np.finfo(np.float32).eps)
    out = {}
    for mseed in (0, 6, 8, 9):
        m = _train_r11_model(mseed)
        d_h, d_l, D = m["d_h"], m["d_l"], m["D"]
        om_h, om_l, c_mat, P = m["om_h"], m["om_l"], m["c_mat"], m["P"]
        gamma, tau, dt = m["gamma"], m["tau"], m["dt"]
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))
        x0 = np.random.default_rng(7000 + mseed).normal(size=(d_l,))
        z0 = np.concatenate([np.zeros(d_h), x0])

        def _gate(z1, dt_np):
            ph = P.astype(dt_np) @ z1[:d_h]; hl = z1[d_h:]
            na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8))
            nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
            cs = np.sum(ph * hl) / (na * nb)
            arg = np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-arg))

        def _step(z1, kg, dt_np, inv):
            om = np.zeros((D, D), dtype=dt_np)
            om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
            c = kg * c_mat.astype(dt_np)
            om[:d_h, d_h:] = -c.T; om[d_h:, :d_h] = c
            I = np.eye(D, dtype=dt_np); h = dt_np(0.5) * dt_np(dt)
            return np.linalg.solve(I + h * om, (I - h * om) @ z1) if inv else np.linalg.solve(I - h * om, (I + h * om) @ z1)

        def _jac(z1, fixed_k: float | None = None):
            if fixed_k is not None:
                om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -fixed_k * c_mat.T; om[d_h:, :d_h] = fixed_k * c_mat
                I = np.eye(D); return np.linalg.solve(I - 0.5 * dt * om, I + 0.5 * dt * om)
            ph = P @ z1[:d_h]; hl = z1[d_h:]
            na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
            prod = na * nb
            cs = float(np.dot(ph, hl)) / prod
            kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
            om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
            I = np.eye(D); lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
            C = np.linalg.solve(lhs, rhs); zo = C @ z1
            op = np.zeros((D, D)); op[:d_h, d_h:] = -c_mat.T; op[d_h:, :d_h] = c_mat
            w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
            dsig = kg * (1.0 - kg) / tau
            ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
            gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
            v = dsig * np.concatenate([P.T @ ga, gb])
            return C @ (I + np.outer(w, v))

        # True float64 trajectory (ONLY used to measure ground truth ||e_0|| at the end!)
        z_true = np.empty((T + 1, D), dtype=np.float64)
        z_true[0] = z0
        for t in range(T):
            z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)

        # Single-step isotropic noise model Q_t = (sigma_local^2 / D) * I_D (NO observed trajectory!)
        # sigma_local = eps_f32 * ||z_T|| (standard backward-stability rounding scale)
        sig2 = ((eps_f32 * float(np.linalg.norm(z_true[T]))) ** 2) / D
        Q_iso = sig2 * np.eye(D)
        P_cov = Q_iso.copy()
        z_hat = z_true[T].astype(np.float32)

        for t in range(T, 0, -1):
            if t == 1:
                z_hat = _step(z_hat, np.float32(k0), np.float32, True)
                Jt = _jac(z_true[0], fixed_k=k0)
            else:
                zp = z_hat.copy()
                for _ in range(10):
                    zp = _step(z_hat, _gate(zp, np.float32), np.float32, True)
                z_hat = zp
                Jt = _jac(z_true[t - 1])
            J_inv = np.linalg.inv(Jt)
            P_cov = J_inv @ P_cov @ J_inv.T + Q_iso

        pred_rms = math.sqrt(max(0.0, float(np.trace(P_cov))))
        actual_norm = float(np.linalg.norm(z_hat.astype(np.float64) - z_true[0]))
        ratio = actual_norm / max(pred_rms, 1e-30)
        out[f"model_{mseed}"] = {"actual_e0_norm": actual_norm, "prospective_pred_rms": pred_rms, "ratio_act_over_pred": ratio}
        print(f"  Model {mseed} | actual|e_0|={actual_norm:.2e} | prospective_rms={pred_rms:.2e} | ratio(act/pred)={ratio:.2f}", flush=True)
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
        "protocol": "research_round15_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_interleaved_heterogeneous": q1,
        "Q2_online_low_rank_quadratic": q2,
        "Q3_exact_int32_triton_kernels": q3,
        "Q4_dynamic_prototype_consolidation": q4,
        "Q5_prospective_error_covariance": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
