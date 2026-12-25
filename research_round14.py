#!/usr/bin/env python3
"""
research_round14.py — Rigorous verification for Round 14 questions:
  Q1: Online prototype consolidation memory vs INT4 cache & exact svec polynomial
      across 4..64 categories, noisy values, overlapping categories, drift, & absent queries
  Q2: Three-component unified memory (packed INT4 episodic + exact svec + online prototypes)
      on a mixed heterogeneous stream WITHOUT task IDs at exact 4 KiB & 8 KiB budgets
  Q3: Complete end-to-end fused Triton packed-INT4 retrieval kernel
      (dequant + sqdist + in-register argmin + threshold reject + FP16 value gather,
       ZERO distance-matrix materialization!) vs PyTorch INT4/INT8/FP16
  Q4: Low-rank factorized quadratic f_r(x) = w^T x + sum_{i=1}^r lam_i (u_i^T x)^2
      sweeping r in {1, 2, 4, 8, 16} vs full svec & linear (MSE vs state bytes/output)
  Q5: Trajectory-dependent error propagation (nonzero e_T, perturbed-trajectory eta_t & J_t^{-1},
      exact fixed-gate k_0 initial step) on Models 0, 6, 8, and 9

Writes structured JSON to runs_v3/research_round14/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round14"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Packed INT4 & Complete End-to-End Fused Triton Retrieval Kernel
# ---------------------------------------------------------------------------
def _pack_int4(x: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round((x / 0.75) * 7.0), -7.0, 7.0).to(torch.int16) + 7
    q = q.to(torch.uint8)
    return q[..., 0::2] | (q[..., 1::2] << 4)


def _unpack_int4(packed: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 7
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 7
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=dtype, device=packed.device)
    out[..., 0::2] = lo.to(dtype) * (0.75 / 7.0)
    out[..., 1::2] = hi.to(dtype) * (0.75 / 7.0)
    return out


@triton.jit
def _fused_int4_complete_retrieve_kernel(
    ck_ptr, cv_ptr, q_ptr, out_v_ptr, out_d_ptr,
    CAP, D_PACK: tl.constexpr, D_VAL: tl.constexpr,
    tau_sq,
    stride_ckb, stride_ckc, stride_cvb, stride_cvc, stride_qb, stride_ovb,
    BLOCK_C: tl.constexpr,
):
    """
    Complete single-kernel fused INT4 retrieval (NO materialized (B, CAP) distance matrix!):
      1. In-register INT4 nibble dequantization
      2. Squared-L2 distance accumulation
      3. Streaming argmin / min-distance reduction across all CAP slots
      4. Threshold rejection (outputs 0 if min_dist_sq > tau_sq)
      5. Direct FP16 value gather into output tensor
    """
    bid = tl.program_id(0)
    scale = 0.75 / 7.0
    best_d = 1e30
    best_idx = 0

    for c_start in range(0, CAP, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CAP
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for j in tl.static_range(0, D_PACK):
            packed = tl.load(ck_ptr + bid * stride_ckb + offs_c * stride_ckc + j, mask=mask_c, other=0)
            lo = ((packed & 0x0F).to(tl.int32) - 7).to(tl.float32) * scale
            hi = (((packed >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float32) * scale
            q_lo = tl.load(q_ptr + bid * stride_qb + (2 * j))
            q_hi = tl.load(q_ptr + bid * stride_qb + (2 * j + 1))
            d_lo = lo - q_lo
            d_hi = hi - q_hi
            acc += d_lo * d_lo + d_hi * d_hi
        acc = tl.where(mask_c, acc, 1e30)
        blk_min, blk_argmin = tl.min(acc, axis=0, return_indices=True)
        if blk_min < best_d:
            best_d = blk_min
            best_idx = c_start + blk_argmin

    tl.store(out_d_ptr + bid, best_d)
    accept = best_d <= tau_sq
    for v_j in tl.static_range(0, D_VAL):
        val = tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + v_j).to(tl.float32)
        tl.store(out_v_ptr + bid * stride_ovb + v_j, tl.where(accept, val, 0.0))


def _triton_complete_int4_retrieve(ck_i4: torch.Tensor, cv_f16: torch.Tensor, q_f32: torch.Tensor, tau: float = 10.0) -> Tuple[torch.Tensor, torch.Tensor]:
    B, CAP, D_PACK = ck_i4.shape
    D_VAL = cv_f16.shape[-1]
    out_v = torch.empty((B, D_VAL), dtype=torch.float32, device=ck_i4.device)
    out_d = torch.empty((B,), dtype=torch.float32, device=ck_i4.device)
    _fused_int4_complete_retrieve_kernel[(B,)](
        ck_i4, cv_f16, q_f32, out_v, out_d,
        CAP, D_PACK, D_VAL, float(tau * tau),
        ck_i4.stride(0), ck_i4.stride(1),
        cv_f16.stride(0), cv_f16.stride(1),
        q_f32.stride(0), out_v.stride(0),
        BLOCK_C=256,
    )
    return out_v, out_d


def _svec_quad(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    idx = torch.triu_indices(d, d, device=x.device)
    i_idx, j_idx = idx[0], idx[1]
    w = torch.where(i_idx == j_idx, 1.0, math.sqrt(2.0)).to(x.dtype)
    return (x[..., i_idx] * x[..., j_idx]) * w


# ---------------------------------------------------------------------------
# Online Prototype Consolidation Memory (Q1 & Q2)
# ---------------------------------------------------------------------------
def _online_prototype_eval(
    ks: torch.Tensor, vs: torch.Tensor, q: torch.Tensor, max_protos: int = 64, merge_cos: float = 0.65, abs_cos: float = 0.55
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batched online prototype consolidation:
      - Maintains up to max_protos (centroid, value, count) per sequence in fp32.
      - Merges incoming (k, v) into best matching prototype if cos(k, c) >= merge_cos; else allocates new slot.
      - At query time returns nearest prototype value & best cosine confidence (0 if < abs_cos).
    """
    B, K, dk = ks.shape
    dv = vs.shape[-1]
    device = ks.device
    cents = torch.zeros(B, max_protos, dk, dtype=torch.float32, device=device)
    pvals = torch.zeros(B, max_protos, dv, dtype=torch.float32, device=device)
    counts = torch.zeros(B, max_protos, dtype=torch.float32, device=device)
    n_used = torch.zeros(B, dtype=torch.long, device=device)
    bidx = torch.arange(B, device=device)

    for t in range(K):
        kt, vt = ks[:, t], vs[:, t]
        sims = torch.bmm(cents, kt.unsqueeze(-1)).squeeze(-1)  # (B, max_protos)
        active = torch.arange(max_protos, device=device).unsqueeze(0) < n_used.unsqueeze(1)
        sims = sims.masked_fill(~active, -2.0)
        best_s, best_i = sims.max(dim=-1)
        do_merge = (best_s >= merge_cos) & (n_used > 0)
        can_alloc = (~do_merge) & (n_used < max_protos)
        # Merge updates
        if do_merge.any():
            bm = bidx[do_merge]
            im = best_i[do_merge]
            c_old = counts[bm, im]
            c_new = c_old + 1.0
            cents[bm, im] = F.normalize((cents[bm, im] * c_old.unsqueeze(-1) + kt[bm]), dim=-1)
            pvals[bm, im] = (pvals[bm, im] * c_old.unsqueeze(-1) + vt[bm]) / c_new.unsqueeze(-1)
            counts[bm, im] = c_new
        # Allocate new prototype slots
        if can_alloc.any():
            ba = bidx[can_alloc]
            ia = n_used[ba]
            cents[ba, ia] = kt[ba]
            pvals[ba, ia] = vt[ba]
            counts[ba, ia] = 1.0
            n_used[ba] = ia + 1

    q_sims = torch.bmm(cents, q.unsqueeze(-1)).squeeze(-1)
    active = torch.arange(max_protos, device=device).unsqueeze(0) < n_used.unsqueeze(1)
    q_sims = q_sims.masked_fill(~active, -2.0)
    best_qs, best_qi = q_sims.max(dim=-1)
    picked = pvals[bidx, best_qi]
    out = torch.where((best_qs >= abs_cos).unsqueeze(-1), picked, torch.zeros_like(picked))
    return out, best_qs


# ---------------------------------------------------------------------------
# Q1: Online prototype memory vs INT4 cache & svec polynomial
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Online Prototype Consolidation vs INT4 Cache & Exact svec ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    scenarios = [
        ("cat_4", 4, 0.25, 0.0, False, False),
        ("cat_8", 8, 0.25, 0.0, False, False),
        ("cat_16", 16, 0.25, 0.0, False, False),
        ("cat_32", 32, 0.25, 0.0, False, False),
        ("cat_64", 64, 0.25, 0.0, False, False),
        ("noisy_val_8", 8, 0.25, 0.5, False, False),
        ("overlap_8", 8, 0.45, 0.0, False, False),
        ("drift_8", 8, 0.25, 0.0, True, False),
        ("absent_20pct_8", 8, 0.25, 0.0, False, True),
    ]
    out = {}
    with torch.no_grad():
        for name, n_cat, k_noise, v_noise, drift, absent_20 in scenarios:
            g = torch.Generator(device="cuda").manual_seed(100 + len(name) + n_cat)
            ct = F.normalize(torch.randn(B, n_cat, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
            cv = torch.randn(B, n_cat, dv, dtype=torch.float32, device="cuda", generator=g)
            cid = torch.randint(0, n_cat, (B, K), device="cuda", generator=g)
            picked_c = torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk))
            if drift:
                # Smooth linear drift of centroids across sequence
                d_vec = F.normalize(torch.randn(B, 1, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
                t_frac = torch.linspace(0.0, 0.6, K, device="cuda").view(1, K, 1)
                picked_c = F.normalize(picked_c + t_frac * d_vec, dim=-1)
            ks = F.normalize(picked_c + torch.randn(B, K, dk, dtype=torch.float32, device="cuda", generator=g) * k_noise, dim=-1)
            vs = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv))
            if v_noise > 0.0:
                vs = vs + torch.randn_like(vs) * v_noise

            qcid = torch.randint(0, n_cat, (B,), device="cuda", generator=g)
            qc = ct[torch.arange(B, device="cuda"), qcid]
            if drift:
                qc = F.normalize(qc + 0.6 * d_vec.squeeze(1), dim=-1)
            tgt = cv[torch.arange(B, device="cuda"), qcid]
            if absent_20:
                ab = torch.rand(B, device="cuda", generator=g) < 0.2
                rk = F.normalize(torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
                qc = torch.where(ab.unsqueeze(-1), rk, qc)
                tgt = torch.where(ab.unsqueeze(-1), torch.zeros_like(tgt), tgt)
            q = F.normalize(qc + torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=g) * k_noise, dim=-1)

            # 1. Online prototype memory (64 slots * 84 B = 5,376 B; use 48 slots = 4,032 B <= 4 KiB)
            p_proto, _ = _online_prototype_eval(ks, vs, q, max_protos=48, merge_cos=0.65, abs_cos=0.55)
            m_proto = float(F.mse_loss(p_proto, tgt).item())

            # 2. Packed INT4+f16 cache (256 slots = 4,096 B)
            ck = _pack_int4(ks)
            cv_f16 = vs.half()
            pv, _ = _triton_complete_int4_retrieve(ck, cv_f16, q, tau=10.0)
            m_int4 = float(F.mse_loss(pv, tgt).item())

            # 3. Exact svec mixed (2,432 B)
            sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
            sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
            Df = sk.shape[-1]
            M = torch.zeros(B, dv, Df, dtype=torch.float32, device="cuda")
            for i in range(K):
                eta = 1.0 / (1.0 + (i + 1.0) / Df)
                ki, vi = sk[:, i], vs[:, i]
                M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            m_svec = float(F.mse_loss(torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1), tgt).item())

            out[name] = {"proto_4KiB": m_proto, "int4_cache_4KiB": m_int4, "svec_2p4KiB": m_svec}
            print(f"  {name:16s} | proto={m_proto:.3f} | int4={m_int4:.3f} | svec={m_svec:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Three-component unified architecture on heterogeneous stream (no task IDs)
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Three-Component Unified Memory (Exact 8 KiB, Mixed Heterogeneous Stream) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 300  # 100 random recall, 100 smooth fn, 100 semantic cat
    g = torch.Generator(device="cuda").manual_seed(202)
    W1 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5

    # Build mixed batch (NO task IDs passed to memory!)
    ks = torch.empty(B, K, dk, dtype=torch.float32, device="cuda")
    vs = torch.empty(B, K, dv, dtype=torch.float32, device="cuda")
    qs = torch.empty(B, dk, dtype=torch.float32, device="cuda")
    tgts = torch.empty(B, dv, dtype=torch.float32, device="cuda")

    with torch.no_grad():
        # Slice 0:100 = random recall (sig=0.05)
        ks[:100] = F.normalize(torch.randn(100, K, dk, device="cuda", generator=g), dim=-1)
        vs[:100] = torch.randn(100, K, dv, device="cuda", generator=g)
        qi = torch.randint(0, K, (100,), device="cuda", generator=g)
        qs[:100] = F.normalize(ks[:100][torch.arange(100, device="cuda"), qi] + torch.randn(100, dk, device="cuda", generator=g) * 0.05, dim=-1)
        tgts[:100] = vs[:100][torch.arange(100, device="cuda"), qi]

        # Slice 100:200 = smooth fn unseen query
        ks[100:200] = F.normalize(torch.randn(100, K, dk, device="cuda", generator=g), dim=-1)
        vs[100:200] = ks[100:200] @ W1 + 2.0 * (ks[100:200] @ W2).square()
        qs[100:200] = F.normalize(torch.randn(100, dk, device="cuda", generator=g), dim=-1)
        tgts[100:200] = qs[100:200] @ W1 + 2.0 * (qs[100:200] @ W2).square()

        # Slice 200:300 = semantic categories (8 clusters, noisy values)
        ct = F.normalize(torch.randn(100, 8, dk, device="cuda", generator=g), dim=-1)
        cv = torch.randn(100, 8, dv, device="cuda", generator=g)
        cid = torch.randint(0, 8, (100, K), device="cuda", generator=g)
        ks[200:] = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(100, K, dk, device="cuda", generator=g) * 0.25, dim=-1)
        vs[200:] = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv)) + torch.randn(100, K, dv, device="cuda", generator=g) * 0.3
        qc = torch.randint(0, 8, (100,), device="cuda", generator=g)
        qs[200:] = F.normalize(ct[torch.arange(100, device="cuda"), qc] + torch.randn(100, dk, device="cuda", generator=g) * 0.25, dim=-1)
        tgts[200:] = cv[torch.arange(100, device="cuda"), qc]

        # Exact 8 KiB budget split for 3-component:
        #   INT4+f16 episodic: 256 slots * 16 B = 4,096 B
        #   Exact svec mixed (f32): 152 * 4 * 4 = 2,432 B
        #   Online prototypes (f32): 19 slots * 84 B = 1,596 B
        #   TOTAL = 8,124 B <= 8,192 B!
        ck = _pack_int4(ks)
        cv_f16 = vs.half()
        p_int4, d2_int4 = _triton_complete_int4_retrieve(ck, cv_f16, qs, tau=10.0)
        d_int4 = torch.sqrt(d2_int4.clamp(min=0.0))

        sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
        sq = torch.cat([math.sqrt(0.3) * qs, math.sqrt(0.7) * F.normalize(_svec_quad(qs), dim=-1)], dim=-1)
        Df = sk.shape[-1]
        M = torch.zeros(B, dv, Df, dtype=torch.float32, device="cuda")
        for i in range(K):
            eta = 1.0 / (1.0 + (i + 1.0) / Df)
            ki, vi = sk[:, i], vs[:, i]
            M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
        p_svec = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)

        p_proto, cos_proto = _online_prototype_eval(ks, vs, qs, max_protos=19, merge_cos=0.65, abs_cos=0.0)

        # Confidence-based routing (NO task IDs!):
        #   - If exact/near-exact episodic hit (d_int4 < 0.45): route to INT4 cache
        #   - Else if strong cluster prototype hit (cos_proto > 0.72): route to prototype
        #   - Else: route to exact svec smooth approximator
        w_ep = torch.sigmoid((0.45 - d_int4) / 0.08).unsqueeze(-1)
        w_pr = (1.0 - w_ep) * torch.sigmoid((cos_proto - 0.72) / 0.06).unsqueeze(-1)
        w_sv = 1.0 - w_ep - w_pr
        p_3comp = w_ep * p_int4 + w_pr * p_proto + w_sv * p_svec
        p_fixed = (p_int4 + p_proto + p_svec) / 3.0

        def _row(pred: torch.Tensor, name: str) -> Dict[str, float]:
            r = {
                "overall": float(F.mse_loss(pred, tgts).item()),
                "random_recall": float(F.mse_loss(pred[:100], tgts[:100]).item()),
                "smooth_fn": float(F.mse_loss(pred[100:200], tgts[100:200]).item()),
                "semantic_cat": float(F.mse_loss(pred[200:], tgts[200:]).item()),
            }
            print(f"  {name:20s} | overall={r['overall']:.3f} | rand={r['random_recall']:.3f} | smooth={r['smooth_fn']:.3f} | cat={r['semantic_cat']:.3f}", flush=True)
            return r

        return {
            "total_bytes_3comp": 4096 + 2432 + 1596,
            "standalone_int4": _row(p_int4, "standalone_int4"),
            "standalone_svec": _row(p_svec, "standalone_svec"),
            "standalone_proto": _row(p_proto, "standalone_proto"),
            "fixed_avg_3comp": _row(p_fixed, "fixed_avg_3comp"),
            "conf_routed_3comp": _row(p_3comp, "conf_routed_3comp"),
        }


# ---------------------------------------------------------------------------
# Q3: Complete End-to-End Fused Triton Retrieval Kernel Benchmark
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Complete End-to-End Fused Triton INT4 Retrieval Kernel ===", flush=True)
    dk, dv, B = 16, 4, 256
    rows = []
    for cap in (512, 2048, 8192):
        g = torch.Generator(device="cuda").manual_seed(300 + cap)
        k_f32 = F.normalize(torch.randn(B, cap, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
        v_f16 = torch.randn(B, cap, dv, dtype=torch.float16, device="cuda", generator=g)
        q_f32 = F.normalize(torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
        ck_i4 = _pack_int4(k_f32).contiguous()
        q_i4 = _unpack_int4(_pack_int4(q_f32), torch.float32).contiguous()
        ck_i8 = torch.clamp(torch.round(k_f32 * 127.0), -127, 127).to(torch.int8).contiguous()
        ck_f16 = k_f32.half().contiguous()

        # Verify correctness
        ref_d = (_unpack_int4(ck_i4, torch.float32) - q_i4.unsqueeze(1)).square().sum(dim=-1)
        ref_md, ref_idx = ref_d.min(dim=-1)
        ref_v = v_f16.float()[torch.arange(B, device="cuda"), ref_idx]
        tri_v, tri_d = _triton_complete_int4_retrieve(ck_i4, v_f16, q_i4, tau=10.0)
        max_v_err = float((ref_v - tri_v).abs().max().item())
        max_d_err = float((ref_md - tri_d).abs().max().item())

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
                    "peak_tmp_bytes": int(max(0, torch.cuda.max_memory_allocated() - base)),
                    "qps": float(B / (np.median(arr) * 1e-3))}

        def _pt_i4():
            d = (_unpack_int4(ck_i4, torch.float32) - q_i4.unsqueeze(1)).square().sum(dim=-1)
            _, idx = d.min(dim=-1)
            return v_f16.float()[torch.arange(B, device="cuda"), idx]

        def _pt_i8():
            d = ((ck_i8.float() / 127.0) - q_f32.unsqueeze(1)).square().sum(dim=-1)
            _, idx = d.min(dim=-1)
            return v_f16.float()[torch.arange(B, device="cuda"), idx]

        def _pt_f16():
            d = (ck_f16.float() - q_f32.unsqueeze(1)).square().sum(dim=-1)
            _, idx = d.min(dim=-1)
            return v_f16.float()[torch.arange(B, device="cuda"), idx]

        tp4 = _bench(_pt_i4)
        tt4 = _bench(lambda: _triton_complete_int4_retrieve(ck_i4, v_f16, q_i4, tau=10.0))
        tp8 = _bench(_pt_i8)
        tpf = _bench(_pt_f16)
        sp = tp4["median_ms"] / max(tt4["median_ms"], 1e-9)
        rows.append({"cap": cap, "max_v_err": max_v_err, "max_d_err": max_d_err, "pt_i4": tp4, "triton_complete_i4": tt4, "pt_i8": tp8, "pt_f16": tpf, "speedup_vs_pt_i4": sp})
        print(
            f"  cap={cap:4d} | pt_i4={tp4['median_ms']:.3f}ms ({tp4['peak_tmp_bytes']//1024}KiB) "
            f"| triton_complete={tt4['median_ms']:.3f}ms ({tt4['peak_tmp_bytes']//1024}KiB, {sp:.2f}x) "
            f"| i8={tp8['median_ms']:.3f}ms | f16={tpf['median_ms']:.3f}ms | v_err={max_v_err:.1e}",
            flush=True,
        )
    return {"B": B, "dk": dk, "dv": dv, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Low-rank factorized quadratic compression (r in {1, 2, 4, 8, 16})
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Low-Rank Factorized Quadratic Compression (d=16, r in {1,2,4,8,16}) ===", flush=True)
    d, dv, K = 16, 4, 256
    g = torch.Generator(device="cuda").manual_seed(404)
    W1 = torch.randn(d, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
    W2 = torch.randn(d, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
    ks = F.normalize(torch.randn(K, d, dtype=torch.float64, device="cuda", generator=g), dim=-1)
    vs = ks @ W1 + 2.0 * (ks @ W2).square()
    q = F.normalize(torch.randn(512, d, dtype=torch.float64, device="cuda", generator=g), dim=-1)
    tgt = q @ W1 + 2.0 * (q @ W2).square()

    # Fit exact linear + full symmetric quadratic matrix via ridge on K=256 samples
    sk = _svec_quad(ks)
    sq = _svec_quad(q)
    Phi = torch.cat([ks, sk], dim=-1)
    Phi_q = torch.cat([q, sq], dim=-1)
    Df = Phi.shape[-1]
    theta = torch.linalg.solve(Phi.T @ Phi + 1e-6 * torch.eye(Df, dtype=torch.float64, device="cuda"), Phi.T @ vs)
    w_lin = theta[:d]          # (d, dv)
    q_vec = theta[d:]          # (d*(d+1)/2, dv)
    full_mse = float(F.mse_loss(Phi_q @ theta, tgt).item())

    # Unpack each output's symmetric matrix A_j and test rank-r eigentruncation
    idx = torch.triu_indices(d, d, device="cuda")
    i_idx, j_idx = idx[0], idx[1]
    out = {"full_svec_mixed": {"mse": full_mse, "params_per_out": Df}}
    for r in (1, 2, 4, 8, 16):
        pred = q @ w_lin
        for j in range(dv):
            A = torch.zeros(d, d, dtype=torch.float64, device="cuda")
            vals_j = q_vec[:, j]
            w_s = torch.where(i_idx == j_idx, 1.0, 1.0 / math.sqrt(2.0))
            A[i_idx, j_idx] = vals_j * w_s
            A[j_idx, i_idx] = vals_j * w_s
            evals, evecs = torch.linalg.eigh(A)
            top = torch.argsort(evals.abs(), descending=True)[:r]
            lam_r, U_r = evals[top], evecs[:, top]
            proj_q = q @ U_r
            pred[:, j] += (proj_q.square() * lam_r).sum(dim=-1)
        m = float(F.mse_loss(pred, tgt).item())
        p_per_out = d + r * (d + 1)
        out[f"rank_{r}"] = {"mse": m, "params_per_out": p_per_out, "compression_vs_full": Df / p_per_out}
        print(f"  rank={r:2d} | params/out={p_per_out:3d} ({Df/p_per_out:.2f}x smaller) | test MSE={m:.3e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Trajectory-dependent error propagation (nonzero e_T, perturbed traj, exact k_0)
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
    print("\n=== Q5: Trajectory-Dependent Error Propagation (Nonzero e_T, Exact k_0 Step) ===", flush=True)
    T = 8192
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
                kg = fixed_k
                om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
                I = np.eye(D)
                return np.linalg.solve(I - 0.5 * dt * om, I + 0.5 * dt * om)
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

        z_true = np.empty((T + 1, D), dtype=np.float64)
        z_true[0] = z0
        for t in range(T):
            z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)

        # Include exact nonzero terminal rounding error e_T!
        z_hat = z_true[T].astype(np.float32)
        e_lin_pert = z_hat.astype(np.float64) - z_true[T]
        for t in range(T, 0, -1):
            z_hat_prev_in = z_hat.copy()
            if t == 1:
                z_hat_next = _step(z_hat_prev_in, np.float32(k0), np.float32, True)
                z_exact_f64 = _step(z_hat_prev_in.astype(np.float64), k0, np.float64, True)
                eta_p = z_hat_next.astype(np.float64) - z_exact_f64
                Jt = _jac(z_hat_next.astype(np.float64), fixed_k=k0)
            else:
                zp = z_hat_prev_in.copy()
                for _ in range(10):
                    zp = _step(z_hat_prev_in, _gate(zp, np.float32), np.float32, True)
                z_hat_next = zp
                # Measure exact local error along perturbed trajectory (f32 step vs exact f64 step from z_hat_prev_in)
                zp_64 = z_hat_prev_in.astype(np.float64)
                for _ in range(12):
                    zp_64 = _step(z_hat_prev_in.astype(np.float64), _gate(zp_64, np.float64), np.float64, True)
                eta_p = z_hat_next.astype(np.float64) - zp_64
                Jt = _jac(zp_64)
            z_hat = z_hat_next
            e_lin_pert = np.linalg.solve(Jt, e_lin_pert) + eta_p

        e_act = z_hat.astype(np.float64) - z_true[0]
        na, nl = float(np.linalg.norm(e_act)), float(np.linalg.norm(e_lin_pert))
        cos_d = float(np.dot(e_act, e_lin_pert) / max(na * nl, 1e-30))
        out[f"model_{mseed}"] = {"actual_e0": na, "lin_pert_e0": nl, "ratio": nl / max(na, 1e-30), "direction_cosine": cos_d}
        print(f"  Model {mseed} | |e_act|={na:.2e} | |e_lin_pert|={nl:.2e} | ratio={nl/max(na,1e-30):.3f} | dir_cos={cos_d:+.4f}", flush=True)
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
        "protocol": "research_round14_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_online_prototype_consolidation": q1,
        "Q2_three_component_unified_8KiB": q2,
        "Q3_complete_fused_triton_int4": q3,
        "Q4_low_rank_quadratic_compression": q4,
        "Q5_trajectory_dep_error_prop": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
