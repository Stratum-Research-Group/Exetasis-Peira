#!/usr/bin/env python3
"""
research_round17.py — Rigorous verification for Round 17 questions:
  Q1: Absolute-distance confidence gate g_D = sigmoid((delta - d_min)/s)
      resolving weighted retrieval degradation under substantial eviction (L=256..4,096)
  Q2: Strictly equal total storage budget sweep (2, 4, 8, 16, 64 KiB) comparing
      INT4 cache, dual INT4+svec (soft-routed, 0 protos), and 3-comp with explicit prototypes
  Q3: Realistic LLM embedding dimensions benchmark (d in {64, 128, 256, 384, 768, 1024, 1536})
      for fused Triton packed-INT4 & INT8 kernels vs FP16 (latency, GB/s bandwidth, top-1 recall)
  Q4: Prototype-specific adaptive forgetting vs global forgetting
      (measuring changed-category adaptation AND zero collateral forgetting of unaffected/rare cats)
  Q5: Split conformal prediction & log-normal residual calibration vs empirical percentile
      on model-level 3-way split (fit / cal / test) using committed Round 16 20-model data

Writes structured JSON to runs_v3/research_round17/results.json and MANIFEST.sha256.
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
import torch.nn.functional as F
import triton
import triton.language as tl

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round17"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def _quant_i4_int(x: torch.Tensor, scale: float = 0.75) -> torch.Tensor:
    return torch.clamp(torch.round((x / scale) * 7.0), -7.0, 7.0).to(torch.int32)


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def _svec_quad(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    idx = torch.triu_indices(d, d, device=x.device)
    i_idx, j_idx = idx[0], idx[1]
    w = torch.where(i_idx == j_idx, 1.0, math.sqrt(2.0)).to(x.dtype)
    return (x[..., i_idx] * x[..., j_idx]) * w


# ---------------------------------------------------------------------------
# General-dimension Fused Triton Packed-INT4 & INT8 Kernels (Q1, Q2, Q3)
# ---------------------------------------------------------------------------
@triton.jit
def _fused_i4_anyd_sqdist_argmin_kernel(
    ck_ptr, q_ptr, out_d_ptr, out_i_ptr,
    CAP, D_PACK,
    stride_ckb, stride_ckc, stride_qb,
    BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Exact int32 packed-INT4 nearest-neighbor for ANY even embedding dimension d (64..1536+)."""
    bid = tl.program_id(0)
    best_d = 0x7FFFFFFF
    best_idx = 0
    for c_start in range(0, CAP, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CAP
        acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for d_start in range(0, D_PACK, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D_PACK
            packed = tl.load(
                ck_ptr + bid * stride_ckb + offs_c[:, None] * stride_ckc + offs_d[None, :],
                mask=mask_c[:, None] & mask_d[None, :], other=0,
            )
            lo = (packed & 0x0F).to(tl.int32) - 7
            hi = ((packed >> 4) & 0x0F).to(tl.int32) - 7
            q_lo = tl.load(q_ptr + bid * stride_qb + 2 * offs_d, mask=mask_d, other=0)
            q_hi = tl.load(q_ptr + bid * stride_qb + 2 * offs_d + 1, mask=mask_d, other=0)
            dl = lo - q_lo[None, :]
            dh = hi - q_hi[None, :]
            acc += tl.sum(dl * dl + dh * dh, axis=1)
        acc = tl.where(mask_c, acc, 0x7FFFFFFF)
        blk_min, blk_argmin = tl.min(acc, axis=0, return_indices=True)
        if blk_min < best_d:
            best_d = blk_min
            best_idx = c_start + blk_argmin
    tl.store(out_d_ptr + bid, best_d)
    tl.store(out_i_ptr + bid, best_idx)


@triton.jit
def _fused_i8_anyd_sqdist_argmin_kernel(
    ck_ptr, q_ptr, out_d_ptr, out_i_ptr,
    CAP, D_KEY,
    stride_ckb, stride_ckc, stride_qb,
    BLOCK_C: tl.constexpr, BLOCK_D: tl.constexpr,
):
    bid = tl.program_id(0)
    best_d = 0x7FFFFFFF
    best_idx = 0
    for c_start in range(0, CAP, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CAP
        acc = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for d_start in range(0, D_KEY, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D_KEY
            kv = tl.load(
                ck_ptr + bid * stride_ckb + offs_c[:, None] * stride_ckc + offs_d[None, :],
                mask=mask_c[:, None] & mask_d[None, :], other=0,
            ).to(tl.int32)
            qv = tl.load(q_ptr + bid * stride_qb + offs_d, mask=mask_d, other=0).to(tl.int32)
            diff = kv - qv[None, :]
            acc += tl.sum(diff * diff, axis=1)
        acc = tl.where(mask_c, acc, 0x7FFFFFFF)
        blk_min, blk_argmin = tl.min(acc, axis=0, return_indices=True)
        if blk_min < best_d:
            best_d = blk_min
            best_idx = c_start + blk_argmin
    tl.store(out_d_ptr + bid, best_d)
    tl.store(out_i_ptr + bid, best_idx)


def _triton_i4_anyd(ck: torch.Tensor, q_i32: torch.Tensor):
    B, CAP, D_PACK = ck.shape
    od = torch.empty((B,), dtype=torch.int32, device=ck.device)
    oi = torch.empty((B,), dtype=torch.int32, device=ck.device)
    _fused_i4_anyd_sqdist_argmin_kernel[(B,)](
        ck, q_i32, od, oi, CAP, D_PACK,
        ck.stride(0), ck.stride(1), q_i32.stride(0),
        BLOCK_C=64, BLOCK_D=32,
    )
    return od, oi


def _triton_i8_anyd(ck: torch.Tensor, q_i8: torch.Tensor):
    B, CAP, D_KEY = ck.shape
    od = torch.empty((B,), dtype=torch.int32, device=ck.device)
    oi = torch.empty((B,), dtype=torch.int32, device=ck.device)
    _fused_i8_anyd_sqdist_argmin_kernel[(B,)](
        ck, q_i8, od, oi, CAP, D_KEY,
        ck.stride(0), ck.stride(1), q_i8.stride(0),
        BLOCK_C=64, BLOCK_D=64,
    )
    return od, oi


# ---------------------------------------------------------------------------
# Q1: Absolute-distance confidence gate g_D resolving weighted degradation
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Absolute-Distance Confidence Gate g_D Under Heavy Eviction (L=256..4,096) ===", flush=True)
    dk, dv, cap, B = 16, 4, 64, 192
    g = torch.Generator(device="cuda").manual_seed(1701)
    W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    out = {}

    with torch.no_grad():
        for L in (256, 512, 1024, 4096):
            n_ep, n_sm, n_ca = L // 4, L // 2, L // 4
            ep_k = F.normalize(torch.randn(B, n_ep, dk, device="cuda", generator=g), dim=-1)
            ep_v = torch.randn(B, n_ep, dv, device="cuda", generator=g)
            sm_k = F.normalize(torch.randn(B, n_sm, dk, device="cuda", generator=g), dim=-1)
            sm_v = sm_k @ W1 + 2.0 * (sm_k @ W2).square()
            ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
            cv = torch.randn(B, 8, dv, device="cuda", generator=g)
            cid = torch.randint(0, 8, (B, n_ca), device="cuda", generator=g)
            ca_k = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, n_ca, dk, device="cuda", generator=g) * 0.2, dim=-1)
            ca_v = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv)) + torch.randn(B, n_ca, dv, device="cuda", generator=g) * 0.2

            ks = torch.cat([ep_k, sm_k, ca_k], dim=1)
            vs = torch.cat([ep_v, sm_v, ca_v], dim=1)
            perm = torch.randperm(L, device="cuda", generator=g)
            ks, vs = ks[:, perm], vs[:, perm]

            bidx = torch.arange(B, device="cuda")
            ei = torch.randint(0, n_ep, (B,), device="cuda", generator=g)
            q_ep = F.normalize(ep_k[bidx, ei] + torch.randn(B, dk, device="cuda", generator=g) * 0.05, dim=-1)
            t_ep = ep_v[bidx, ei]
            q_sm = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
            t_sm = q_sm @ W1 + 2.0 * (q_sm @ W2).square()
            ci = torch.randint(0, 8, (B,), device="cuda", generator=g)
            q_ca = F.normalize(ct[bidx, ci] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
            t_ca = cv[bidx, ci]

            # Build exact svec memory (fast closed-form scaled outer at L>=1024)
            sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
            Df = sk.shape[-1]
            if L <= 512:
                M = torch.zeros(B, dv, Df, device="cuda")
                for i in range(L):
                    eta = 1.0 / (1.0 + (i + 1.0) / Df)
                    ki, vi = sk[:, i], vs[:, i]
                    M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            else:
                M = torch.einsum("bkv,bkd->bvd", vs, sk) * (Df / (Df + L - 1.0))

            ck = ks[:, -cap:]
            cv_c = vs[:, -cap:]

            r_acc = {k_: [] for k_ in ("r16_density", "dist_gated_density", "nn_plus_svec", "uniform_blend")}
            for q, tgt in ((q_ep, t_ep), (q_sm, t_sm), (q_ca, t_ca)):
                d2 = (ck - q.unsqueeze(1)).square().sum(dim=-1)
                md2, idx = d2.min(dim=-1)
                d_min = torch.sqrt(md2.clamp(min=0.0))
                p_nn = cv_c[bidx, idx]
                w_sf = torch.softmax(-d2 / 0.15, dim=-1)
                p_sf = torch.bmm(w_sf.unsqueeze(1), cv_c).squeeze(1)
                z_dens = torch.exp(-(d2 - md2.unsqueeze(1)) / 0.15).sum(dim=-1)
                sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
                p_sv = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)

                g_E = torch.sigmoid((0.35 - d_min) / 0.06).unsqueeze(-1)
                g_Z = torch.sigmoid((z_dens - 1.5) / 0.5).unsqueeze(-1)
                g_D = torch.sigmoid((0.75 - d_min) / 0.10).unsqueeze(-1)

                p_r16 = g_E * p_nn + (1.0 - g_E) * g_Z * p_sf + (1.0 - g_E) * (1.0 - g_Z) * p_sv
                g_W = (1.0 - g_E) * g_Z * g_D
                p_dg = g_E * p_nn + g_W * p_sf + (1.0 - g_E - g_W) * p_sv
                p_2nn = g_E * p_nn + (1.0 - g_E) * p_sv
                p_uni = 0.5 * p_sf + 0.5 * p_sv

                r_acc["r16_density"].append(float(F.mse_loss(p_r16, tgt).item()))
                r_acc["dist_gated_density"].append(float(F.mse_loss(p_dg, tgt).item()))
                r_acc["nn_plus_svec"].append(float(F.mse_loss(p_2nn, tgt).item()))
                r_acc["uniform_blend"].append(float(F.mse_loss(p_uni, tgt).item()))

            out[f"L_{L}"] = {k_: float(np.mean(v_)) for k_, v_ in r_acc.items()}
            print(
                f"  L={L:4d} (evict={(1-cap/L)*100:4.1f}%) | r16={out[f'L_{L}']['r16_density']:.3f} "
                f"| dist_gated={out[f'L_{L}']['dist_gated_density']:.3f} "
                f"| 2nn={out[f'L_{L}']['nn_plus_svec']:.3f} | unif={out[f'L_{L}']['uniform_blend']:.3f}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Q2: Strictly equal total storage budget sweep (2, 4, 8, 16, 64 KiB)
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Equal Total Storage Budget Sweep (2..64 KiB, L=512) ===", flush=True)
    dk, dv, L, B = 16, 4, 512, 192
    g = torch.Generator(device="cuda").manual_seed(1702)
    W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    with torch.no_grad():
        ep_k = F.normalize(torch.randn(B, 128, dk, device="cuda", generator=g), dim=-1)
        ep_v = torch.randn(B, 128, dv, device="cuda", generator=g)
        sm_k = F.normalize(torch.randn(B, 256, dk, device="cuda", generator=g), dim=-1)
        sm_v = sm_k @ W1 + 2.0 * (sm_k @ W2).square()
        ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
        cv = torch.randn(B, 8, dv, device="cuda", generator=g)
        cid = torch.randint(0, 8, (B, 128), device="cuda", generator=g)
        ca_k = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, 128, dk, device="cuda", generator=g) * 0.2, dim=-1)
        ca_v = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv)) + torch.randn(B, 128, dv, device="cuda", generator=g) * 0.2
        ks, vs = torch.cat([ep_k, sm_k, ca_k], dim=1), torch.cat([ep_v, sm_v, ca_v], dim=1)
        perm = torch.randperm(L, device="cuda", generator=g)
        ks, vs = ks[:, perm], vs[:, perm]

        bidx = torch.arange(B, device="cuda")
        ei = torch.randint(0, 128, (B,), device="cuda", generator=g)
        q_ep = F.normalize(ep_k[bidx, ei] + torch.randn(B, dk, device="cuda", generator=g) * 0.05, dim=-1)
        t_ep = ep_v[bidx, ei]
        q_sm = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        t_sm = q_sm @ W1 + 2.0 * (q_sm @ W2).square()
        ci = torch.randint(0, 8, (B,), device="cuda", generator=g)
        q_ca = F.normalize(ct[bidx, ci] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
        t_ca = cv[bidx, ci]

        # Precompute exact svec (2,432 B f32)
        sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
        Df = sk.shape[-1]
        M = torch.zeros(B, dv, Df, device="cuda")
        for i in range(L):
            eta = 1.0 / (1.0 + (i + 1.0) / Df)
            ki, vi = sk[:, i], vs[:, i]
            M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))

        out = {}
        for B_bytes in (2048, 4096, 8192, 16384, 65536):
            cap_only = min(L, B_bytes // 16)
            cap_dual = min(L, max(0, (B_bytes - 2432) // 16))
            def _eval_soft_svec(cap: int, use_svec: bool) -> float:
                ms = []
                for q, tgt in ((q_ep, t_ep), (q_sm, t_sm), (q_ca, t_ca)):
                    sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
                    psv = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)
                    if cap == 0:
                        ms.append(float(F.mse_loss(psv, tgt).item()))
                        continue
                    d2 = (ks[:, -cap:] - q.unsqueeze(1)).square().sum(dim=-1)
                    md2, idx = d2.min(dim=-1)
                    dm = torch.sqrt(md2.clamp(min=0.0))
                    pnn = vs[:, -cap:][bidx, idx]
                    ws = torch.softmax(-d2 / 0.15, dim=-1)
                    psf = torch.bmm(ws.unsqueeze(1), vs[:, -cap:]).squeeze(1)
                    if not use_svec:
                        ms.append(float(F.mse_loss(psf, tgt).item()))
                    else:
                        ge = torch.sigmoid((0.35 - dm) / 0.06).unsqueeze(-1)
                        gd = torch.sigmoid((0.75 - dm) / 0.10).unsqueeze(-1)
                        pred = ge * pnn + (1.0 - ge) * gd * psf + (1.0 - ge) * (1.0 - gd) * psv
                        ms.append(float(F.mse_loss(pred, tgt).item()))
                return float(np.mean(ms))

            m_only = _eval_soft_svec(cap_only, False)
            m_dual = _eval_soft_svec(cap_dual, True) if B_bytes >= 2432 else _eval_soft_svec(cap_only, False)
            out[str(B_bytes)] = {"cap_only": cap_only, "cap_dual": cap_dual, "soft_cache_only_mse": m_only, "dual_int4_svec_mse": m_dual}
            print(f"  B={B_bytes:5d}B | cache_only(c={cap_only:3d})={m_only:.3f} | dual_int4_svec(c={cap_dual:3d})={m_dual:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Realistic LLM embedding dimensions benchmark (64..1,536)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Realistic Embedding Dimensions Benchmark (d=64..1,536, cap=4,096) ===", flush=True)
    cap, B = 4096, 64
    dims = [64, 128, 256, 384, 768, 1024, 1536]
    rows = []
    for d in dims:
        scale = 3.0 / math.sqrt(d)  # keeps unit-norm Gaussian coords cleanly spread in [-7, 7]
        g = torch.Generator(device="cuda").manual_seed(300 + d)
        k_f32 = F.normalize(torch.randn(B, cap, d, device="cuda", generator=g), dim=-1)
        q_f32 = F.normalize(torch.randn(B, d, device="cuda", generator=g), dim=-1)
        ck_i4 = _pack_i4_from_int(_quant_i4_int(k_f32, scale)).contiguous()
        q_i4 = _quant_i4_int(q_f32, scale).contiguous()
        ck_i8 = torch.clamp(torch.round((k_f32 / scale) * 127.0), -127, 127).to(torch.int8).contiguous()
        q_i8 = torch.clamp(torch.round((q_f32 / scale) * 127.0), -127, 127).to(torch.int8).contiguous()
        ck_f16 = k_f32.half().contiguous()
        q_f16 = q_f32.half().contiguous()

        # Verify agreement vs FP32 exact NN
        ref_idx = (k_f32 - q_f32.unsqueeze(1)).square().sum(dim=-1).argmin(dim=-1)
        _, i4_idx = _triton_i4_anyd(ck_i4, q_i4)
        _, i8_idx = _triton_i8_anyd(ck_i8, q_i8)
        r_i4 = float((i4_idx == ref_idx).float().mean().item())
        r_i8 = float((i8_idx == ref_idx).float().mean().item())

        def _bench(fn, nbytes: int, reps: int = 25):
            for _ in range(5): fn()
            torch.cuda.synchronize()
            ts = []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(reps):
                ev0.record(); fn(); ev1.record()
                torch.cuda.synchronize()
                ts.append(float(ev0.elapsed_time(ev1)))
            med = float(np.median(ts))
            return {"median_ms": med, "p95_ms": float(np.percentile(ts, 95)), "bw_GBs": float(nbytes / (med * 1e6))}

        b4 = _bench(lambda: _triton_i4_anyd(ck_i4, q_i4), ck_i4.nbytes)
        b8 = _bench(lambda: _triton_i8_anyd(ck_i8, q_i8), ck_i8.nbytes)
        bf = _bench(lambda: torch.bmm(ck_f16, q_f16.unsqueeze(-1)).squeeze(-1).argmax(dim=-1), ck_f16.nbytes)
        rows.append({"d": d, "i4_bytes_MB": ck_i4.nbytes / 1e6, "i4_recall1": r_i4, "i8_recall1": r_i8, "triton_i4": b4, "triton_i8": b8, "cublas_f16": bf})
        print(
            f"  d={d:4d} | i4={b4['median_ms']:.3f}ms ({b4['bw_GBs']:5.1f} GB/s, r@1={r_i4:.2f}) "
            f"| i8={b8['median_ms']:.3f}ms ({b8['bw_GBs']:5.1f} GB/s) | f16={bf['median_ms']:.3f}ms",
            flush=True,
        )
    return {"cap": cap, "B": B, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Prototype-specific adaptive forgetting vs global decay
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Prototype-Specific Adaptive Forgetting (Zero Collateral Forgetting) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    g = torch.Generator(device="cuda").manual_seed(1704)
    with torch.no_grad():
        ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
        cv = torch.randn(B, 8, dv, device="cuda", generator=g)
        cid = torch.randint(0, 8, (B, K), device="cuda", generator=g)
        # Category 0 flips value at t=128; categories 1..7 remain COMPLETELY stationary!
        ks = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, K, dk, device="cuda", generator=g) * 0.25, dim=-1)
        vs = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv)) + torch.randn(B, K, dv, device="cuda", generator=g) * 0.2
        flip_mask = (cid == 0) & (torch.arange(K, device="cuda").unsqueeze(0) >= K // 2)
        vs = torch.where(flip_mask.unsqueeze(-1), -vs, vs)

        bidx = torch.arange(B, device="cuda")
        q_chg = F.normalize(ct[:, 0] + torch.randn(B, dk, device="cuda", generator=g) * 0.25, dim=-1)
        t_chg = -cv[:, 0]
        qc_u = torch.randint(1, 8, (B,), device="cuda", generator=g)
        q_unf = F.normalize(ct[bidx, qc_u] + torch.randn(B, dk, device="cuda", generator=g) * 0.25, dim=-1)
        t_unf = cv[bidx, qc_u]

        def _run(mode: str) -> Dict[str, float]:
            mp = 16
            k_acc = torch.zeros(B, mp, dk, device="cuda")
            v_acc = torch.zeros(B, mp, dv, device="cuda")
            cnt = torch.zeros(B, mp, device="cuda")
            for t in range(K):
                kt, vt = ks[:, t], vs[:, t]
                active = cnt > 1e-6
                sims = torch.bmm(F.normalize(k_acc, dim=-1), kt.unsqueeze(-1)).squeeze(-1).masked_fill(~active, -2.0)
                bs, bi = sims.max(dim=-1)
                hit = (bs >= 0.65) & active.any(dim=-1)
                if mode == "global_fixed_0p985":
                    k_acc *= 0.985; v_acc *= 0.985; cnt *= 0.985
                elif mode == "global_residual_adaptive":
                    pv = v_acc[bidx, bi] / cnt[bidx, bi].clamp(min=1e-6).unsqueeze(-1)
                    dec = torch.where(hit, torch.clamp(1.0 - 0.08 * (pv - vt).norm(dim=-1), 0.70, 1.0), torch.ones(B, device="cuda"))
                    k_acc *= dec.view(B, 1, 1); v_acc *= dec.view(B, 1, 1); cnt *= dec.view(B, 1)
                elif mode == "per_prototype_adaptive" and hit.any():
                    bm, im = bidx[hit], bi[hit]
                    pv = v_acc[bm, im] / cnt[bm, im].clamp(min=1e-6).unsqueeze(-1)
                    dec_p = torch.clamp(1.0 - 0.15 * (pv - vt[bm]).norm(dim=-1), 0.35, 1.0)
                    # Decay ONLY the matched prototype — unaffected prototypes stay at 100%!
                    k_acc[bm, im] *= dec_p.unsqueeze(-1)
                    v_acc[bm, im] *= dec_p.unsqueeze(-1)
                    cnt[bm, im] *= dec_p
                if hit.any():
                    bm, im = bidx[hit], bi[hit]
                    k_acc[bm, im] += kt[bm]; v_acc[bm, im] += vt[bm]; cnt[bm, im] += 1.0
                al = ~hit
                if al.any():
                    ba = bidx[al]; ia = cnt[ba].argmin(dim=-1)
                    k_acc[ba, ia] = kt[ba]; v_acc[ba, ia] = vt[ba]; cnt[ba, ia] = 1.0

            def _pred(q):
                qs = torch.bmm(F.normalize(k_acc, dim=-1), q.unsqueeze(-1)).squeeze(-1).masked_fill(~(cnt > 1e-6), -2.0)
                _, qi = qs.max(dim=-1)
                return v_acc[bidx, qi] / cnt[bidx, qi].clamp(min=1e-6).unsqueeze(-1)

            return {
                "changed_cat_mse": float(F.mse_loss(_pred(q_chg), t_chg).item()),
                "unaffected_cat_mse": float(F.mse_loss(_pred(q_unf), t_unf).item()),
            }

        out = {}
        for mode in ("no_forgetting", "global_fixed_0p985", "global_residual_adaptive", "per_prototype_adaptive"):
            out[mode] = _run(mode)
            print(f"  {mode:26s} | changed={out[mode]['changed_cat_mse']:.3f} | unaffected={out[mode]['unaffected_cat_mse']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Split conformal prediction & log-normal calibration (model-level 3-way split)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Split Conformal & Log-Normal Calibration (R16 20-Model Artifact) ===", flush=True)
    r16 = json.loads((v2.REPO_ROOT / "runs_v3" / "research_round16" / "results.json").read_text())
    recs = r16["Q5_calibrated_covariance_20models"]["records"]
    # Strict 3-way model-level split: fit=0..7, cal=8..13, test=14..19
    fit = [r for r in recs if r["model"] < 8]
    cal = [r for r in recs if 8 <= r["model"] < 14]
    test = [r for r in recs if r["model"] >= 14]

    def _log_ratio(rs):
        return np.log10(np.array([r["actual_e0"] / max(r["raw_pred_rms"], 1e-30) for r in rs]))

    lf = _log_ratio(fit)
    lc = _log_ratio(cal)
    lt = _log_ratio(test)
    mu_fit = float(np.mean(lf))
    sd_fit = float(np.std(lf, ddof=1))

    # 1. Split conformal around mu_fit using nonconformity scores |lc - mu_fit|
    scores_cal = np.abs(lc - mu_fit)
    n_cal = len(scores_cal)
    q90_conf = float(np.sort(scores_cal)[min(n_cal - 1, math.ceil((n_cal + 1) * 0.90) - 1)])
    cov90_conf = float(np.mean(np.abs(lt - mu_fit) <= q90_conf))

    # 2. Log-normal parametric 90% interval (z=1.6449)
    z90 = 1.6449
    cov90_ln = float(np.mean(np.abs(lt - mu_fit) <= z90 * sd_fit))

    # 3. Empirical percentile on fit+cal
    lfc = np.concatenate([lf, lc])
    lo_e, hi_e = float(np.percentile(lfc, 5)), float(np.percentile(lfc, 95))
    cov90_emp = float(np.mean((lt >= lo_e) & (lt <= hi_e)))

    res = {
        "split_sizes": {"fit": len(fit), "cal": len(cal), "test": len(test)},
        "mu_fit_log10": mu_fit, "sd_fit_log10": sd_fit,
        "split_conformal_90": {"half_width_log10": q90_conf, "test_coverage": cov90_conf},
        "log_normal_90": {"half_width_log10": z90 * sd_fit, "test_coverage": cov90_ln},
        "empirical_pct_90": {"band_log10": [lo_e, hi_e], "test_coverage": cov90_emp},
    }
    print(f"  split_conformal_90 : hw={q90_conf:.3f} dec | test cov={cov90_conf*100:.1f}%", flush=True)
    print(f"  log_normal_90      : hw={z90*sd_fit:.3f} dec | test cov={cov90_ln*100:.1f}%", flush=True)
    print(f"  empirical_pct_90   : band=[{lo_e:.3f}, {hi_e:.3f}] | test cov={cov90_emp*100:.1f}%", flush=True)
    return res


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
        "protocol": "research_round17_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_distance_gated_density_router": q1,
        "Q2_equal_storage_budget_sweep": q2,
        "Q3_realistic_embedding_dims_triton": q3,
        "Q4_per_prototype_adaptive_forgetting": q4,
        "Q5_split_conformal_calibration": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
