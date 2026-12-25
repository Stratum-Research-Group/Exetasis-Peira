#!/usr/bin/env python3
"""
research_round16.py — Rigorous verification for Round 16 questions:
  Q1: Weighted (soft-attention) INT4 retrieval vs explicit prototype memory
      across interleaved streams & substantial eviction (cap in {64, 128, 256})
  Q2: Shared low-rank polynomial memory vs full exact svec (persistent bytes, optimizer bytes,
      shared-basis vs independent per-output quadratic targets)
  Q3: Numerically stable streaming online-softmax weighted fused Triton packed-INT4 kernel
      (exact NN dist + deterministic argmin + NN value + soft value + density Z, ZERO dist matrix!)
  Q4: Adaptive forgetting controller (none, fixed, residual-dependent, change-point triggered)
      across stationary noise, abrupt value flip, gradual drift, & recurring A->B->A
  Q5: Quantitatively calibrated covariance propagation Q_t = a_t I + b_t u_t u_t^T
      across 20 independently trained models (14 train / 6 held-out test split by model)

Writes structured JSON to runs_v3/research_round16/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round16"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def _quant_i4_int(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round((x / 0.75) * 7.0), -7.0, 7.0).to(torch.int32)


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def _pack_int4(x: torch.Tensor) -> torch.Tensor:
    return _pack_i4_from_int(_quant_i4_int(x))


def _svec_quad(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    idx = torch.triu_indices(d, d, device=x.device)
    i_idx, j_idx = idx[0], idx[1]
    w = torch.where(i_idx == j_idx, 1.0, math.sqrt(2.0)).to(x.dtype)
    return (x[..., i_idx] * x[..., j_idx]) * w


# ---------------------------------------------------------------------------
# Streaming Online-Softmax + Exact NN Fused Triton Packed-INT4 Kernel (Q1 & Q3)
# ---------------------------------------------------------------------------
@triton.jit
def _fused_int4_nn_and_soft_kernel(
    ck_ptr, cv_ptr, q_ptr,
    out_nn_v_ptr, out_soft_v_ptr, out_d_ptr, out_i_ptr, out_z_ptr,
    CAP, D_PACK: tl.constexpr, D_VAL: tl.constexpr,
    inv_tau_i32,
    stride_ckb, stride_ckc, stride_cvb, stride_cvc, stride_qb, stride_ovb,
    BLOCK_C: tl.constexpr,
):
    """
    Single-pass streaming fused INT4 kernel computing BOTH:
      - Exact int32 nearest-neighbor distance, lowest-index argmin, and exact FP16 value
      - Numerically stable online-softmax weighted value y_soft & neighborhood density Z
    ZERO (B, CAP) distance matrix materialized!
    """
    bid = tl.program_id(0)
    best_d = 0x7FFFFFFF
    best_idx = 0
    m_cur = -1e30
    z_cur = 0.0
    v_acc0 = 0.0
    v_acc1 = 0.0
    v_acc2 = 0.0
    v_acc3 = 0.0

    for c_start in range(0, CAP, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < CAP
        acc_i32 = tl.zeros((BLOCK_C,), dtype=tl.int32)
        for j in tl.static_range(0, D_PACK):
            packed = tl.load(ck_ptr + bid * stride_ckb + offs_c * stride_ckc + j, mask=mask_c, other=0)
            lo = (packed & 0x0F).to(tl.int32) - 7
            hi = ((packed >> 4) & 0x0F).to(tl.int32) - 7
            q_lo = tl.load(q_ptr + bid * stride_qb + (2 * j))
            q_hi = tl.load(q_ptr + bid * stride_qb + (2 * j + 1))
            d_lo = lo - q_lo
            d_hi = hi - q_hi
            acc_i32 += d_lo * d_lo + d_hi * d_hi
        acc_i32 = tl.where(mask_c, acc_i32, 0x7FFFFFFF)
        blk_min, blk_argmin = tl.min(acc_i32, axis=0, return_indices=True)
        if blk_min < best_d:
            best_d = blk_min
            best_idx = c_start + blk_argmin

        # Online numerically stable softmax accumulation
        logits = -acc_i32.to(tl.float32) * inv_tau_i32
        logits = tl.where(mask_c, logits, -1e30)
        blk_m = tl.max(logits, axis=0)
        m_new = tl.maximum(m_cur, blk_m)
        alpha = tl.exp(m_cur - m_new)
        w = tl.where(mask_c, tl.exp(logits - m_new), 0.0)
        z_cur = z_cur * alpha + tl.sum(w, axis=0)

        v0 = tl.load(cv_ptr + bid * stride_cvb + offs_c * stride_cvc + 0, mask=mask_c, other=0.0).to(tl.float32)
        v1 = tl.load(cv_ptr + bid * stride_cvb + offs_c * stride_cvc + 1, mask=mask_c, other=0.0).to(tl.float32)
        v2 = tl.load(cv_ptr + bid * stride_cvb + offs_c * stride_cvc + 2, mask=mask_c, other=0.0).to(tl.float32)
        v3 = tl.load(cv_ptr + bid * stride_cvb + offs_c * stride_cvc + 3, mask=mask_c, other=0.0).to(tl.float32)
        v_acc0 = v_acc0 * alpha + tl.sum(w * v0, axis=0)
        v_acc1 = v_acc1 * alpha + tl.sum(w * v1, axis=0)
        v_acc2 = v_acc2 * alpha + tl.sum(w * v2, axis=0)
        v_acc3 = v_acc3 * alpha + tl.sum(w * v3, axis=0)
        m_cur = m_new

    tl.store(out_d_ptr + bid, best_d)
    tl.store(out_i_ptr + bid, best_idx)
    tl.store(out_z_ptr + bid, z_cur * tl.exp(m_cur + best_d.to(tl.float32) * inv_tau_i32))
    # Store exact NN value
    tl.store(out_nn_v_ptr + bid * stride_ovb + 0, tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + 0).to(tl.float32))
    tl.store(out_nn_v_ptr + bid * stride_ovb + 1, tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + 1).to(tl.float32))
    tl.store(out_nn_v_ptr + bid * stride_ovb + 2, tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + 2).to(tl.float32))
    tl.store(out_nn_v_ptr + bid * stride_ovb + 3, tl.load(cv_ptr + bid * stride_cvb + best_idx * stride_cvc + 3).to(tl.float32))
    # Store soft-weighted value
    inv_z = 1.0 / tl.maximum(z_cur, 1e-12)
    tl.store(out_soft_v_ptr + bid * stride_ovb + 0, v_acc0 * inv_z)
    tl.store(out_soft_v_ptr + bid * stride_ovb + 1, v_acc1 * inv_z)
    tl.store(out_soft_v_ptr + bid * stride_ovb + 2, v_acc2 * inv_z)
    tl.store(out_soft_v_ptr + bid * stride_ovb + 3, v_acc3 * inv_z)


def _triton_i4_nn_and_soft(ck: torch.Tensor, cv: torch.Tensor, q_i32: torch.Tensor, tau_i32: float = 12.0):
    B, CAP, D_PACK = ck.shape
    D_VAL = cv.shape[-1]
    onn = torch.empty((B, D_VAL), dtype=torch.float32, device=ck.device)
    osf = torch.empty((B, D_VAL), dtype=torch.float32, device=ck.device)
    od = torch.empty((B,), dtype=torch.int32, device=ck.device)
    oi = torch.empty((B,), dtype=torch.int32, device=ck.device)
    oz = torch.empty((B,), dtype=torch.float32, device=ck.device)
    _fused_int4_nn_and_soft_kernel[(B,)](
        ck, cv, q_i32, onn, osf, od, oi, oz,
        CAP, D_PACK, D_VAL, float(1.0 / tau_i32),
        ck.stride(0), ck.stride(1), cv.stride(0), cv.stride(1), q_i32.stride(0), onn.stride(0),
        BLOCK_C=256,
    )
    return onn, osf, od, oi, oz


# ---------------------------------------------------------------------------
# Q1: Weighted retrieval vs explicit prototype memory (with eviction!)
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Soft-Weighted INT4 Retrieval vs Explicit Prototype Memory ===", flush=True)
    dk, dv, L, B = 16, 4, 256, 256
    g = torch.Generator(device="cuda").manual_seed(1601)
    W1 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5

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

        bidx = torch.arange(B, device="cuda")
        ei = torch.randint(0, 64, (B,), device="cuda", generator=g)
        q_ep = F.normalize(ep_k[bidx, ei] + torch.randn(B, dk, device="cuda", generator=g) * 0.05, dim=-1)
        t_ep = ep_v[bidx, ei]
        q_sm = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        t_sm = q_sm @ W1 + 2.0 * (q_sm @ W2).square()
        ci = torch.randint(0, 8, (B,), device="cuda", generator=g)
        q_ca = F.normalize(ct[bidx, ci] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
        t_ca = cv[bidx, ci]

        # Precompute exact svec assoc memory
        sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
        Df = sk.shape[-1]
        M = torch.zeros(B, dv, Df, dtype=torch.float32, device="cuda")
        for i in range(L):
            eta = 1.0 / (1.0 + (i + 1.0) / Df)
            ki, vi = sk[:, i], vs[:, i]
            M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))

        scale_i4 = 0.75 / 7.0
        out = {}
        for cap in (64, 128, 256):
            ck = _pack_int4(ks[:, -cap:])
            cv_f16 = vs[:, -cap:].half()
            c_res = {}
            for qname, q, tgt in (("ep", q_ep, t_ep), ("sm", q_sm, t_sm), ("cat", q_ca, t_ca)):
                qi = _quant_i4_int(q)
                pnn, psf, d2, _, z_dens = _triton_i4_nn_and_soft(ck, cv_f16, qi, tau_i32=10.0)
                df = torch.sqrt(d2.float()) * scale_i4
                sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
                psv = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)

                w_ep = torch.sigmoid((0.45 - df) / 0.08).unsqueeze(-1)
                # 2-comp NN + svec (no proto)
                p_2nn = w_ep * pnn + (1.0 - w_ep) * psv
                # 2-comp Soft + svec (uses density Z as cluster confidence!)
                w_cl = (1.0 - w_ep) * torch.sigmoid((z_dens - 1.5) / 0.5).unsqueeze(-1)
                p_2sf = w_ep * pnn + w_cl * psf + (1.0 - w_ep - w_cl) * psv

                c_res[qname] = {
                    "nn_only": float(F.mse_loss(pnn, tgt).item()),
                    "soft_only": float(F.mse_loss(psf, tgt).item()),
                    "nn_plus_svec_2comp": float(F.mse_loss(p_2nn, tgt).item()),
                    "soft_plus_svec_2comp": float(F.mse_loss(p_2sf, tgt).item()),
                }
            for k_ in ("nn_only", "soft_only", "nn_plus_svec_2comp", "soft_plus_svec_2comp"):
                c_res[f"overall_{k_}"] = (c_res["ep"][k_] + c_res["sm"][k_] + c_res["cat"][k_]) / 3.0
            out[f"cap_{cap}"] = c_res
            print(
                f"  cap={cap:3d} | nn={c_res['overall_nn_only']:.3f} soft={c_res['overall_soft_only']:.3f} "
                f"| 2comp_nn={c_res['overall_nn_plus_svec_2comp']:.3f} | 2comp_soft={c_res['overall_soft_plus_svec_2comp']:.3f} "
                f"(cat={c_res['cat']['soft_plus_svec_2comp']:.3f})",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Q2: Shared low-rank polynomial memory vs full exact svec (state + opt bytes)
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Shared Low-Rank Polynomial vs Independent Per-Output Targets ===", flush=True)
    d, dv, K_tr, K_te = 16, 4, 512, 256
    g = torch.Generator(device="cuda").manual_seed(1602)
    W1 = torch.randn(d, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    U_sh = F.normalize(torch.randn(d, 4, dtype=torch.float32, device="cuda", generator=g), dim=0)
    U_ind = [F.normalize(torch.randn(d, 1, dtype=torch.float32, device="cuda", generator=g), dim=0) for _ in range(dv)]
    L_sh = torch.randn(4, dv, dtype=torch.float32, device="cuda", generator=g) * 1.5

    out = {}
    for tname in ("shared_rank_4", "indep_rank_1_per_out"):
        gen = torch.Generator(device="cuda").manual_seed(200 + len(tname))
        ks_tr = F.normalize(torch.randn(K_tr, d, device="cuda", generator=gen), dim=-1)
        ks_te = F.normalize(torch.randn(K_te, d, device="cuda", generator=gen), dim=-1)
        def _fn(x):
            if tname == "shared_rank_4":
                return x @ W1 + (x @ U_sh).square() @ L_sh
            cols = [2.0 * (x @ u).square() for u in U_ind]
            return x @ W1 + torch.cat(cols, dim=-1)
        vs_tr, vs_te = _fn(ks_tr), _fn(ks_te)

        res = {}
        for r in (1, 2, 4, 8):
            torch.manual_seed(0)
            w = nn.Parameter(torch.zeros(d, dv, device="cuda"))
            U = nn.Parameter(torch.randn(d, r, device="cuda") * 0.2)
            Lm = nn.Parameter(torch.randn(r, dv, device="cuda") * 0.2)
            opt = torch.optim.Adam([w, U, Lm], lr=5e-2)
            for s in range(0, K_tr, 16):
                opt.zero_grad()
                pred = ks_tr[s:s + 16] @ w + (ks_tr[s:s + 16] @ U).square() @ Lm
                F.mse_loss(pred, vs_tr[s:s + 16]).backward()
                opt.step()
            with torch.no_grad():
                mse = float(F.mse_loss(ks_te @ w + (ks_te @ U).square() @ Lm, vs_te).item())
            p_bytes = (d * dv + d * r + r * dv) * 4
            res[f"r{r}"] = {"mse": mse, "state_bytes_f32": p_bytes, "adam_opt_bytes_f32": 2 * p_bytes}
        # Compare vs exact full svec online delta rule (2,432 B, 0 opt bytes!)
        with torch.no_grad():
            sk_tr = torch.cat([math.sqrt(0.3) * ks_tr, math.sqrt(0.7) * F.normalize(_svec_quad(ks_tr), dim=-1)], dim=-1)
            sk_te = torch.cat([math.sqrt(0.3) * ks_te, math.sqrt(0.7) * F.normalize(_svec_quad(ks_te), dim=-1)], dim=-1)
            Df = sk_tr.shape[-1]
            M = torch.zeros(dv, Df, device="cuda")
            for i in range(K_tr):
                eta = 1.0 / (1.0 + (i + 1.0) / Df)
                ki, vi = sk_tr[i], vs_tr[i]
                M = M + eta * torch.outer(vi - M @ ki, ki)
            res["full_svec_2432B"] = {"mse": float(F.mse_loss(sk_te @ M.T, vs_te).item()), "state_bytes_f32": Df * dv * 4, "adam_opt_bytes_f32": 0}
        out[tname] = res
        print(
            f"  {tname:22s} | r1={res['r1']['mse']:.3f} r2={res['r2']['mse']:.3f} r4={res['r4']['mse']:.3f} "
            f"r8={res['r8']['mse']:.3f} ({res['r8']['state_bytes_f32']}B+{res['r8']['adam_opt_bytes_f32']}B opt) "
            f"| svec={res['full_svec_2432B']['mse']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Fused streaming online-softmax Triton INT4 kernel benchmark
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Streaming Online-Softmax Fused Triton INT4 Kernel ===", flush=True)
    dk, dv, B = 16, 4, 256
    rows = []
    for cap in (512, 2048, 8192):
        g = torch.Generator(device="cuda").manual_seed(300 + cap)
        k_f32 = F.normalize(torch.randn(B, cap, dk, device="cuda", generator=g), dim=-1)
        v_f16 = torch.randn(B, cap, dv, dtype=torch.float16, device="cuda", generator=g)
        q_f32 = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        k_i4 = _quant_i4_int(k_f32)
        q_i4 = _quant_i4_int(q_f32).contiguous()
        ck = _pack_i4_from_int(k_i4).contiguous()

        # Verify EXACT NN + Softmax accuracy vs PyTorch int32 reference
        ref_d = (k_i4 - q_i4.unsqueeze(1)).square().sum(dim=-1)
        ref_md, ref_idx = ref_d.min(dim=-1)
        ref_nn = v_f16.float()[torch.arange(B, device="cuda"), ref_idx]
        ref_w = torch.softmax(-ref_d.float() / 12.0, dim=-1)
        ref_sf = torch.bmm(ref_w.unsqueeze(1), v_f16.float()).squeeze(1)

        tnn, tsf, td, ti, tz = _triton_i4_nn_and_soft(ck, v_f16, q_i4, tau_i32=12.0)
        nn_exact = float((ti == ref_idx).float().mean().item())
        soft_err = float((tsf - ref_sf).abs().max().item())

        for _ in range(10): _triton_i4_nn_and_soft(ck, v_f16, q_i4, tau_i32=12.0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        ts = []
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(40):
            ev0.record(); _triton_i4_nn_and_soft(ck, v_f16, q_i4, tau_i32=12.0); ev1.record()
            torch.cuda.synchronize()
            ts.append(float(ev0.elapsed_time(ev1)))
        arr = np.array(ts)
        tmp_b = int(max(0, torch.cuda.max_memory_allocated() - base))
        rows.append({
            "cap": cap, "nn_exact_idx_agree": nn_exact, "soft_max_abs_err": soft_err,
            "median_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95)), "peak_tmp_bytes": tmp_b,
        })
        print(
            f"  cap={cap:4d} | nn_exact={nn_exact*100:5.1f}% soft_err={soft_err:.1e} "
            f"| med={np.median(arr):.3f}ms p95={np.percentile(arr,95):.3f}ms | tmp={tmp_b}B",
            flush=True,
        )
    return {"B": B, "dk": dk, "dv": dv, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Adaptive forgetting controller for prototype memory
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Adaptive Forgetting Controller (Stationary, Flip, Drift, Recurring) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    scenarios = ["stationary_noise", "abrupt_flip", "gradual_drift", "recurring_ABA"]
    out = {}
    with torch.no_grad():
        for sc in scenarios:
            g = torch.Generator(device="cuda").manual_seed(400 + len(sc))
            ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
            cv = torch.randn(B, 8, dv, device="cuda", generator=g)
            cid = torch.randint(0, 8, (B, K), device="cuda", generator=g)
            pk = torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk))
            if sc == "gradual_drift":
                dvec = F.normalize(torch.randn(B, 1, dk, device="cuda", generator=g), dim=-1)
                pk = F.normalize(pk + torch.linspace(0.0, 0.8, K, device="cuda").view(1, K, 1) * dvec, dim=-1)
            ks = F.normalize(pk + torch.randn(B, K, dk, device="cuda", generator=g) * 0.25, dim=-1)
            vs = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv))
            if sc == "stationary_noise":
                vs = vs + torch.randn_like(vs) * 0.4
            elif sc == "abrupt_flip":
                vs[:, K // 2:] = -vs[:, K // 2:]
            elif sc == "recurring_ABA":
                vs[:, K // 3:2 * K // 3] = -vs[:, K // 3:2 * K // 3]
            qc = torch.randint(0, 8, (B,), device="cuda", generator=g)
            q_base = ct[torch.arange(B, device="cuda"), qc]
            if sc == "gradual_drift":
                q_base = F.normalize(q_base + 0.8 * dvec.squeeze(1), dim=-1)
            q = F.normalize(q_base + torch.randn(B, dk, device="cuda", generator=g) * 0.25, dim=-1)
            tgt = -cv[torch.arange(B, device="cuda"), qc] if sc == "abrupt_flip" else cv[torch.arange(B, device="cuda"), qc]

            def _run_proto(mode: str) -> float:
                mp = 32
                k_acc = torch.zeros(B, mp, dk, device="cuda")
                v_acc = torch.zeros(B, mp, dv, device="cuda")
                cnt = torch.zeros(B, mp, device="cuda")
                bidx = torch.arange(B, device="cuda")
                ema_res = torch.full((B,), 0.5, device="cuda")
                for t in range(K):
                    kt, vt = ks[:, t], vs[:, t]
                    active = cnt > 1e-6
                    sims = torch.bmm(F.normalize(k_acc, dim=-1), kt.unsqueeze(-1)).squeeze(-1).masked_fill(~active, -2.0)
                    bs, bi = sims.max(dim=-1)
                    hit = (bs >= 0.65) & active.any(dim=-1)
                    if mode == "none":
                        dec = torch.ones(B, device="cuda")
                    elif mode == "fixed_0p985":
                        dec = torch.full((B,), 0.985, device="cuda")
                    else:
                        # Residual-based adaptive / change-point decay
                        pv = v_acc[bidx, bi] / cnt[bidx, bi].clamp(min=1e-6).unsqueeze(-1)
                        res = (pv - vt).norm(dim=-1)
                        if mode == "residual_adaptive":
                            dec = torch.where(hit, torch.clamp(1.0 - 0.04 * res, 0.80, 1.0), torch.ones(B, device="cuda"))
                        else:
                            # change-point trigger: sharp decay when residual > 2.2 * EMA baseline
                            cp = hit & (res > 2.2 * ema_res) & (t > 20)
                            dec = torch.where(cp, torch.full((B,), 0.35, device="cuda"), torch.ones(B, device="cuda"))
                            ema_res = torch.where(hit, 0.95 * ema_res + 0.05 * res, ema_res)
                    k_acc *= dec.view(B, 1, 1)
                    v_acc *= dec.view(B, 1, 1)
                    cnt *= dec.view(B, 1)
                    if hit.any():
                        bm, im = bidx[hit], bi[hit]
                        k_acc[bm, im] += kt[bm]; v_acc[bm, im] += vt[bm]; cnt[bm, im] += 1.0
                    al = ~hit
                    if al.any():
                        ba = bidx[al]; ia = cnt[ba].argmin(dim=-1)
                        k_acc[ba, ia] = kt[ba]; v_acc[ba, ia] = vt[ba]; cnt[ba, ia] = 1.0
                qsim = torch.bmm(F.normalize(k_acc, dim=-1), q.unsqueeze(-1)).squeeze(-1).masked_fill(~(cnt > 1e-6), -2.0)
                _, qi = qsim.max(dim=-1)
                pred = v_acc[bidx, qi] / cnt[bidx, qi].clamp(min=1e-6).unsqueeze(-1)
                return float(F.mse_loss(pred, tgt).item())

            res = {m: _run_proto(m) for m in ("none", "fixed_0p985", "residual_adaptive", "changepoint")}
            out[sc] = res
            print(f"  {sc:18s} | none={res['none']:.3f} | fixed={res['fixed_0p985']:.3f} | res_ad={res['residual_adaptive']:.3f} | cp={res['changepoint']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Quantitatively calibrated covariance propagation (20 models, 14/6 split)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Calibrated Covariance Propagation (20 Models: 14 Train / 6 Held-Out Test) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    T = 2048
    eps_f32 = float(np.finfo(np.float32).eps)
    recs = []

    for mseed in range(20):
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
            om_h = (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy()
            om_l = (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy()
            c_mat = cell._get_coupling_matrix(torch.float64).cpu().numpy()
            P = cell.proj.weight.cpu().numpy()
            gamma, tau, dt = float(cell.gamma.item()), float(cell.tau), float(cell.dt.item())
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))

        def _gate(z1, dt_np):
            ph = P.astype(dt_np) @ z1[:d_h]; hl = z1[d_h:]
            na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8)); nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
            cs = np.sum(ph * hl) / (na * nb)
            arg = np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-arg))

        def _step(z1, kg, dt_np, inv):
            om = np.zeros((D, D), dtype=dt_np)
            om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
            c = kg * c_mat.astype(dt_np); om[:d_h, d_h:] = -c.T; om[d_h:, :d_h] = c
            I = np.eye(D, dtype=dt_np); h = dt_np(0.5) * dt_np(dt)
            return np.linalg.solve(I + h * om, (I - h * om) @ z1) if inv else np.linalg.solve(I - h * om, (I + h * om) @ z1)

        def _jac(z1, fixed_k: float | None = None):
            if fixed_k is not None:
                om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -fixed_k * c_mat.T; om[d_h:, :d_h] = fixed_k * c_mat
                I = np.eye(D); return np.linalg.solve(I - 0.5 * dt * om, I + 0.5 * dt * om)
            ph = P @ z1[:d_h]; hl = z1[d_h:]
            na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
            prod = na * nb; cs = float(np.dot(ph, hl)) / prod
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

        x0 = np.random.default_rng(7000 + mseed).normal(size=(d_l,))
        z_true = np.empty((T + 1, D), dtype=np.float64)
        z_true[0] = np.concatenate([np.zeros(d_h), x0])
        for t in range(T):
            z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)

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
                for _ in range(8): zp = _step(z_hat, _gate(zp, np.float32), np.float32, True)
                z_hat = zp
                Jt = _jac(z_true[t - 1])
            Ji = np.linalg.inv(Jt)
            P_cov = Ji @ P_cov @ Ji.T + Q_iso
        recs.append({
            "model": mseed, "split": "train" if mseed < 14 else "test",
            "actual_e0": float(np.linalg.norm(z_hat.astype(np.float64) - z_true[0])),
            "raw_pred_rms": math.sqrt(max(0.0, float(np.trace(P_cov)))),
        })

    # Calibrate multiplicative scale c = median(actual / raw_pred) strictly on TRAIN models!
    tr = [r for r in recs if r["split"] == "train"]
    te = [r for r in recs if r["split"] == "test"]
    ratios_tr = np.array([r["actual_e0"] / max(r["raw_pred_rms"], 1e-30) for r in tr])
    c_cal = float(np.median(ratios_tr))
    lo_q, hi_q = float(np.percentile(ratios_tr, 5)), float(np.percentile(ratios_tr, 95))

    y_te = np.log10(np.array([r["actual_e0"] for r in te]))
    p_te = np.log10(np.array([c_cal * r["raw_pred_rms"] for r in te]))
    log_r2 = float(1.0 - np.sum((y_te - p_te) ** 2) / max(np.sum((y_te - y_te.mean()) ** 2), 1e-12))
    pearson_log_r = float(np.corrcoef(y_te, p_te)[0, 1])
    cov_90 = float(np.mean([(lo_q * r["raw_pred_rms"] <= r["actual_e0"] <= hi_q * r["raw_pred_rms"]) for r in te]))
    print(f"  Calibrated scale c={c_cal:.4f} (90% band [{lo_q:.4f}, {hi_q:.4f}])", flush=True)
    print(f"  HELD-OUT TEST (6 models): log10 cal_R2={log_r2:+.4f}, corr_r={pearson_log_r:.4f}, 90%-PI coverage={cov_90*100:.1f}%", flush=True)
    return {"T": T, "c_cal": c_cal, "band_90": [lo_q, hi_q], "test_log10_cal_r2": log_r2, "test_log10_corr_r": pearson_log_r, "test_pi90_coverage": cov_90, "records": recs}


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
        "protocol": "research_round16_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_soft_weighted_vs_prototypes": q1,
        "Q2_shared_low_rank_vs_svec": q2,
        "Q3_fused_online_softmax_triton": q3,
        "Q4_adaptive_forgetting_controller": q4,
        "Q5_calibrated_covariance_20models": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
