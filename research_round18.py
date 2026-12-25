#!/usr/bin/env python3
"""
research_round18.py — Rigorous verification for Round 18 questions:
  Q1: Sequential delta rule vs scaled outer-product through L = 256..65,536
      (exact same mathematical update at every horizon; fixes Round 17 outer-product spike!)
  Q2: Physically bit-packed INT4+FP16 equal-budget sweep (2, 4, 8, 16, 64 KiB, real nbytes,
      marks dual unavailable at 2 KiB where svec doesn't fit)
  Q3: TWO-STAGE INT4 candidate retrieval + exact FP32 reranking
      k in {1, 4, 8, 16, 32, 64, 128} across N in {4,096, 16,384, 65,536, 262,144} (d=384, RTX 5060 Ti)
      measuring recall@1, Stage-1 Triton INT4 latency, Stage-2 FP32 rerank latency, & 8x VRAM savings
  Q4: Identical decay equation applied globally vs locally per-prototype across
      multi-flip, rare-category survival, noisy correction, and recurring A->B->A
  Q5: Finite-sample exact split conformal prediction (80%, 90%, 95%, ZERO silent rank clamping!)
      across 50 independently trained models (15 fit / 20 cal / 15 held-out test, T=512)

Writes structured JSON to runs_v3/research_round18/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round18"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def _quant_i4_int(x: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.clamp(torch.round((x / scale) * 7.0), -7.0, 7.0).to(torch.int32)


def _pack_i4_from_int(q_i32: torch.Tensor) -> torch.Tensor:
    u = (q_i32 + 7).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def _unpack_i4_f32(packed: torch.Tensor, scale: float) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 7
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 7
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.float32, device=packed.device)
    out[..., 0::2] = lo.to(torch.float32) * (scale / 7.0)
    out[..., 1::2] = hi.to(torch.float32) * (scale / 7.0)
    return out


def _svec_quad(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    idx = torch.triu_indices(d, d, device=x.device)
    i_idx, j_idx = idx[0], idx[1]
    w = torch.where(i_idx == j_idx, 1.0, math.sqrt(2.0)).to(x.dtype)
    return (x[..., i_idx] * x[..., j_idx]) * w


# ---------------------------------------------------------------------------
# Triton packed-INT4 squared-distance kernel for Stage-1 candidate scoring (Q3)
# ---------------------------------------------------------------------------
@triton.jit
def _i4_sqdist_1q_kernel(
    db_ptr, q_ptr, out_ptr,
    N, D_PACK,
    stride_dbn,
    BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """Score N packed-INT4 database vectors against 1 int32 query vector in exact int32."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.int32)
    for d_start in range(0, D_PACK, BLOCK_D):
        offs_d = d_start + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_PACK
        packed = tl.load(db_ptr + offs_n[:, None] * stride_dbn + offs_d[None, :], mask=mask_n[:, None] & mask_d[None, :], other=0)
        lo = (packed & 0x0F).to(tl.int32) - 7
        hi = ((packed >> 4) & 0x0F).to(tl.int32) - 7
        q_lo = tl.load(q_ptr + 2 * offs_d, mask=mask_d, other=0)
        q_hi = tl.load(q_ptr + 2 * offs_d + 1, mask=mask_d, other=0)
        dl = lo - q_lo[None, :]
        dh = hi - q_hi[None, :]
        acc += tl.sum(dl * dl + dh * dh, axis=1)
    tl.store(out_ptr + offs_n, acc, mask=mask_n)


def _triton_i4_score_1q(db_i4: torch.Tensor, q_i32: torch.Tensor) -> torch.Tensor:
    N, D_PACK = db_i4.shape
    out = torch.empty((N,), dtype=torch.int32, device=db_i4.device)
    BLOCK_N = 128
    _i4_sqdist_1q_kernel[(triton.cdiv(N, BLOCK_N),)](
        db_i4, q_i32, out, N, D_PACK, db_i4.stride(0), BLOCK_N=BLOCK_N, BLOCK_D=32
    )
    return out


# ---------------------------------------------------------------------------
# Q1: Sequential delta rule vs scaled outer-product through L = 65,536
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Sequential Delta Rule vs Scaled Outer-Product (L=256..65,536) ===", flush=True)
    dk, dv, cap, B = 16, 4, 64, 64
    g = torch.Generator(device="cuda").manual_seed(1801)
    W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2

    def _feat(x):
        sv = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv, dim=-1)], dim=-1)

    horizons = [256, 512, 1024, 4096, 16384, 65536]
    max_L = max(horizons)
    hset = set(horizons)
    out = {}

    with torch.no_grad():
        # Streaming single pass across all 65,536 steps (constant memory!)
        M_del = torch.zeros(B, dv, Df, device="cuda")
        M_out = torch.zeros(B, dv, Df, device="cuda")
        ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
        cv = torch.randn(B, 8, dv, device="cuda", generator=g)
        bidx = torch.arange(B, device="cuda")
        ck_ring = torch.zeros(B, cap, dk, device="cuda")
        cv_ring = torch.zeros(B, cap, dv, device="cuda")

        # Fixed unseen smooth queries & semantic queries
        q_sm = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        t_sm = q_sm @ W1 + 2.0 * (q_sm @ W2).square()
        sq_sm = _feat(q_sm)
        ci_q = torch.randint(0, 8, (B,), device="cuda", generator=g)
        q_ca = F.normalize(ct[bidx, ci_q] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
        t_ca = cv[bidx, ci_q]
        sq_ca = _feat(q_ca)

        for t in range(1, max_L + 1):
            r = t % 4
            if r == 0:
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                vt = torch.randn(B, dv, device="cuda", generator=g)
            elif r == 1 or r == 2:
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                vt = kt @ W1 + 2.0 * (kt @ W2).square()
            else:
                ci = torch.randint(0, 8, (B,), device="cuda", generator=g)
                kt = F.normalize(ct[bidx, ci] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
                vt = cv[bidx, ci] + torch.randn(B, dv, device="cuda", generator=g) * 0.2
            slot = (t - 1) % cap
            ck_ring[:, slot] = kt
            cv_ring[:, slot] = vt

            sk = _feat(kt)
            eta = 1.0 / (1.0 + t / Df)
            err = vt - torch.bmm(M_del, sk.unsqueeze(-1)).squeeze(-1)
            M_del = M_del + eta * torch.bmm(err.unsqueeze(-1), sk.unsqueeze(1))
            M_out = M_out + torch.bmm(vt.unsqueeze(-1), sk.unsqueeze(1))

            if t in hset:
                sc_out = Df / (Df + t - 1.0)
                def _eval_m(M_cur, scale=1.0):
                    ms = []
                    for q, sq, tgt in ((q_sm, sq_sm, t_sm), (q_ca, sq_ca, t_ca)):
                        d2 = (ck_ring - q.unsqueeze(1)).square().sum(dim=-1)
                        md2, idx_ = d2.min(dim=-1)
                        dm = torch.sqrt(md2.clamp(min=0.0))
                        pnn = cv_ring[bidx, idx_]
                        psf = torch.bmm(torch.softmax(-d2 / 0.15, dim=-1).unsqueeze(1), cv_ring).squeeze(1)
                        zd = torch.exp(-(d2 - md2.unsqueeze(1)) / 0.15).sum(dim=-1)
                        psv = scale * torch.bmm(M_cur, sq.unsqueeze(-1)).squeeze(-1)
                        ge = torch.sigmoid((0.35 - dm) / 0.06).unsqueeze(-1)
                        gd = torch.sigmoid((0.75 - dm) / 0.10).unsqueeze(-1)
                        gz = torch.sigmoid((zd - 1.5) / 0.5).unsqueeze(-1)
                        gw = (1.0 - ge) * gz * gd
                        pred = ge * pnn + gw * psf + (1.0 - ge - gw) * psv
                        ms.append(float(F.mse_loss(pred, tgt).item()))
                    return ms[0], ms[1], 0.5 * (ms[0] + ms[1])

                d_sm, d_ca, d_ov = _eval_m(M_del, 1.0)
                o_sm, o_ca, o_ov = _eval_m(M_out, sc_out)
                out[str(t)] = {
                    "seq_delta": {"smooth": d_sm, "cat": d_ca, "mean": d_ov},
                    "scaled_outer": {"smooth": o_sm, "cat": o_ca, "mean": o_ov},
                }
                print(f"  L={t:5d} | seq_delta={d_ov:.3f} (sm={d_sm:.3f} ca={d_ca:.3f}) | scaled_outer={o_ov:.3f} (sm={o_sm:.3f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Physically bit-packed INT4+FP16 equal-budget sweep (2..64 KiB)
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Physically Packed INT4+FP16 Equal-Budget Sweep (2..64 KiB, L=512) ===", flush=True)
    dk, dv, L, B = 16, 4, 512, 128
    scale = 0.75
    g = torch.Generator(device="cuda").manual_seed(1802)
    W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
    svec_bytes = (dk + dk * (dk + 1) // 2) * dv * 4  # 2,432 B

    with torch.no_grad():
        ks = F.normalize(torch.randn(B, L, dk, device="cuda", generator=g), dim=-1)
        vs = ks @ W1 + 2.0 * (ks @ W2).square()
        q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        tgt = q @ W1 + 2.0 * (q @ W2).square()

        sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
        sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
        Df = sk.shape[-1]
        M = torch.zeros(B, dv, Df, device="cuda")
        for i in range(L):
            eta = 1.0 / (1.0 + (i + 1.0) / Df)
            ki, vi = sk[:, i], vs[:, i]
            M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
        psv = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)

        out = {}
        for B_b in (2048, 4096, 8192, 16384, 65536):
            cap_c = min(L, B_b // 16)
            ck = _pack_i4_from_int(_quant_i4_int(ks[:, -cap_c:], scale))
            cv = vs[:, -cap_c:].half()
            actual_c_bytes = (ck.nbytes + cv.nbytes) // B
            ck_deq = _unpack_i4_f32(ck, scale)
            d2 = (ck_deq - q.unsqueeze(1)).square().sum(dim=-1)
            psf = torch.bmm(torch.softmax(-d2 / 0.25, dim=-1).unsqueeze(1), cv.float()).squeeze(1)
            m_cache = float(F.mse_loss(psf, tgt).item())

            if B_b < svec_bytes:
                dual_rec = {"available": False, "reason": f"svec {svec_bytes}B > budget {B_b}B"}
            else:
                cap_d = min(L, (B_b - svec_bytes) // 16)
                actual_d_bytes = svec_bytes + (cap_d * 16)
                if cap_d > 0:
                    ckd = _pack_i4_from_int(_quant_i4_int(ks[:, -cap_d:], scale))
                    cvd = vs[:, -cap_d:].half()
                    d2d = (_unpack_i4_f32(ckd, scale) - q.unsqueeze(1)).square().sum(dim=-1)
                    md = torch.sqrt(d2d.min(dim=-1).values.clamp(min=0.0))
                    pnn = cvd.float()[torch.arange(B, device="cuda"), d2d.argmin(dim=-1)]
                    ge = torch.sigmoid((0.35 - md) / 0.06).unsqueeze(-1)
                    pred = ge * pnn + (1.0 - ge) * psv
                else:
                    pred = psv
                dual_rec = {"available": True, "cap_dual": cap_d, "actual_bytes": actual_d_bytes, "mse": float(F.mse_loss(pred, tgt).item())}
            out[str(B_b)] = {"cache_only": {"cap": cap_c, "actual_bytes": actual_c_bytes, "mse": m_cache}, "dual": dual_rec}
            ds = f"{dual_rec['mse']:.3f} (c={dual_rec['cap_dual']})" if dual_rec["available"] else "UNAVAILABLE"
            print(f"  B={B_b:5d}B | cache_only({actual_c_bytes:4d}B, c={cap_c:3d})={m_cache:.3f} | dual={ds}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Two-stage INT4 candidate retrieval + exact FP32 reranking (up to 262,144!)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Two-Stage INT4 Candidate Retrieval + Exact FP32 Reranking (d=384) ===", flush=True)
    d = 384
    scale = 3.0 / math.sqrt(d)
    ks_list = [1, 4, 8, 16, 32, 64, 128]
    Ns = [4096, 16384, 65536, 262144]
    n_queries = 32
    out = {}

    with torch.no_grad():
        for N in Ns:
            g = torch.Generator(device="cuda").manual_seed(300 + N)
            db_f32 = F.normalize(torch.randn(N, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
            db_i4 = _pack_i4_from_int(_quant_i4_int(db_f32, scale)).contiguous()
            qs_f32 = F.normalize(torch.randn(n_queries, d, dtype=torch.float32, device="cuda", generator=g), dim=-1)
            qs_i4 = _quant_i4_int(qs_f32, scale).contiguous()

            # Brute-force exact FP32 top-1 reference
            t0 = time.perf_counter()
            torch.cuda.synchronize()
            ref_sims = qs_f32 @ db_f32.T
            ref_top1 = ref_sims.argmax(dim=-1)
            torch.cuda.synchronize()
            bf_ms = ((time.perf_counter() - t0) * 1e3) / n_queries

            # Timed Stage-1 Triton INT4 scan (1 query)
            for _ in range(5): _triton_i4_score_1q(db_i4, qs_i4[0])
            torch.cuda.synchronize()
            s1_ts = []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for qi in range(n_queries):
                ev0.record()
                d_s1 = _triton_i4_score_1q(db_i4, qs_i4[qi])
                ev1.record()
                torch.cuda.synchronize()
                s1_ts.append(float(ev0.elapsed_time(ev1)))
            s1_ms = float(np.median(s1_ts))

            # Evaluate recall@1 and Stage-2 rerank latency across k in {1..128}
            k_res = {}
            for k in ks_list:
                hits = 0
                s2_ts = []
                for qi in range(n_queries):
                    d_s1 = _triton_i4_score_1q(db_i4, qs_i4[qi])
                    ev0.record()
                    cand_idx = torch.topk(-d_s1, k=k).indices
                    cands = db_f32[cand_idx]
                    best_local = (cands @ qs_f32[qi]).argmax()
                    pred = cand_idx[best_local]
                    ev1.record()
                    torch.cuda.synchronize()
                    s2_ts.append(float(ev0.elapsed_time(ev1)))
                    hits += int(pred.item() == ref_top1[qi].item())
                k_res[str(k)] = {"recall_at_1": hits / n_queries, "s2_rerank_ms": float(np.median(s2_ts)), "total_ms": s1_ms + float(np.median(s2_ts))}

            out[f"N_{N}"] = {
                "fp32_bytes_MB": db_f32.nbytes / 1e6,
                "int4_bytes_MB": db_i4.nbytes / 1e6,
                "compression_x": db_f32.nbytes / db_i4.nbytes,
                "bf_fp32_ms_per_q": bf_ms,
                "stage1_triton_i4_ms": s1_ms,
                "by_k": k_res,
            }
            print(
                f"  N={N:6d} ({db_i4.nbytes/1e6:5.1f}MB vs {db_f32.nbytes/1e6:5.1f}MB, 8x) | "
                f"s1={s1_ms:.3f}ms bf={bf_ms:.3f}ms | r@1: k=1:{k_res['1']['recall_at_1']:.2f} "
                f"k=16:{k_res['16']['recall_at_1']:.2f} k=64:{k_res['64']['recall_at_1']:.2f} k=128:{k_res['128']['recall_at_1']:.2f}",
                flush=True,
            )
    return {"d": d, "n_queries": n_queries, "rows": out}


# ---------------------------------------------------------------------------
# Q4: Identical decay equation applied globally vs locally per-prototype
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Identical Decay Equation — Global vs Local Per-Prototype ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    scenarios = ["multi_flip_3of8", "rare_category", "noisy_correction", "recurring_ABA"]
    out = {}
    with torch.no_grad():
        for sc in scenarios:
            g = torch.Generator(device="cuda").manual_seed(400 + len(sc))
            ct = F.normalize(torch.randn(B, 8, dk, device="cuda", generator=g), dim=-1)
            cv = torch.randn(B, 8, dv, device="cuda", generator=g)
            cid = torch.randint(1 if sc == "rare_category" else 0, 8, (B, K), device="cuda", generator=g)
            if sc == "rare_category":
                cid[:, :4] = 0  # category 0 appears ONLY 4 times at the start!
            ks = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, K, dk, device="cuda", generator=g) * 0.2, dim=-1)
            vs = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv)) + torch.randn(B, K, dv, device="cuda", generator=g) * (0.5 if sc == "noisy_correction" else 0.15)
            t_idx = torch.arange(K, device="cuda").unsqueeze(0)
            if sc == "multi_flip_3of8":
                flip = (cid < 3) & (t_idx >= K // 2)
                vs = torch.where(flip.unsqueeze(-1), -vs, vs)
                q_c, t_c = 0, -cv[:, 0]
                q_u, t_u = 5, cv[:, 5]
            elif sc == "rare_category":
                q_c, t_c = 0, cv[:, 0]
                q_u, t_u = 5, cv[:, 5]
            elif sc == "noisy_correction":
                flip = (cid == 0) & (t_idx >= K // 2)
                vs = torch.where(flip.unsqueeze(-1), -vs, vs)
                q_c, t_c = 0, -cv[:, 0]
                q_u, t_u = 5, cv[:, 5]
            else:
                flip = (cid == 0) & (t_idx >= K // 3) & (t_idx < 2 * K // 3)
                vs = torch.where(flip.unsqueeze(-1), -vs, vs)
                q_c, t_c = 0, cv[:, 0]
                q_u, t_u = 5, cv[:, 5]

            q_chg = F.normalize(ct[:, q_c] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
            q_unf = F.normalize(ct[:, q_u] + torch.randn(B, dk, device="cuda", generator=g) * 0.2, dim=-1)
            bidx = torch.arange(B, device="cuda")

            def _run(local: bool) -> Dict[str, float]:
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
                    if hit.any():
                        bm, im = bidx[hit], bi[hit]
                        pv = v_acc[bm, im] / cnt[bm, im].clamp(min=1e-6).unsqueeze(-1)
                        dec = torch.clamp(1.0 - 0.15 * (pv - vt[bm]).norm(dim=-1), 0.35, 1.0)
                        if local:
                            k_acc[bm, im] *= dec.unsqueeze(-1); v_acc[bm, im] *= dec.unsqueeze(-1); cnt[bm, im] *= dec
                        else:
                            k_acc[bm] *= dec.view(-1, 1, 1); v_acc[bm] *= dec.view(-1, 1, 1); cnt[bm] *= dec.view(-1, 1)
                        k_acc[bm, im] += kt[bm]; v_acc[bm, im] += vt[bm]; cnt[bm, im] += 1.0
                    al = ~hit
                    if al.any():
                        ba = bidx[al]; ia = cnt[ba].argmin(dim=-1)
                        k_acc[ba, ia] = kt[ba]; v_acc[ba, ia] = vt[ba]; cnt[ba, ia] = 1.0
                def _pr(q):
                    qs = torch.bmm(F.normalize(k_acc, dim=-1), q.unsqueeze(-1)).squeeze(-1).masked_fill(~(cnt > 1e-6), -2.0)
                    _, qi = qs.max(dim=-1)
                    return v_acc[bidx, qi] / cnt[bidx, qi].clamp(min=1e-6).unsqueeze(-1)
                return {"target_mse": float(F.mse_loss(_pr(q_chg), t_c).item()), "unaffected_mse": float(F.mse_loss(_pr(q_unf), t_u).item())}

            rg, rl = _run(False), _run(True)
            out[sc] = {"global_same_eq": rg, "local_per_proto": rl}
            print(f"  {sc:18s} | global: tgt={rg['target_mse']:.3f} unf={rg['unaffected_mse']:.3f} | LOCAL: tgt={rl['target_mse']:.3f} unf={rl['unaffected_mse']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Finite-sample exact split conformal prediction (50 models: 15 fit / 20 cal / 15 test)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Exact Split Conformal Prediction (50 Models: 15 Fit / 20 Cal / 15 Test, T=512) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    T = 512
    eps_f32 = float(np.finfo(np.float32).eps)
    n_models = 50
    recs = []

    for mseed in range(n_models):
        torch.manual_seed(mseed)
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
        dec = nn.Linear(D, d_l, bias=False).cuda().double()
        opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
        for _ in range(50):
            x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
            h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
            opt.zero_grad()
            for _t in range(32): h, l, _ = cell(h, l)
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
                for _ in range(6): zp = _step(z_hat, _gate(zp, np.float32), np.float32, True)
                z_hat = zp
                Jt = _jac(z_true[t - 1])
            Ji = np.linalg.inv(Jt)
            P_cov = Ji @ P_cov @ Ji.T + Q_iso
        split = "fit" if mseed < 15 else ("cal" if mseed < 35 else "test")
        recs.append({
            "model": mseed, "split": split,
            "log_ratio": float(np.log10(max(np.linalg.norm(z_hat.astype(np.float64) - z_true[0]), 1e-30) / max(math.sqrt(max(0.0, float(np.trace(P_cov)))), 1e-30))),
        })

    lf = np.array([r["log_ratio"] for r in recs if r["split"] == "fit"])
    lc = np.array([r["log_ratio"] for r in recs if r["split"] == "cal"])
    lt = np.array([r["log_ratio"] for r in recs if r["split"] == "test"])
    mu_fit = float(np.mean(lf))
    scores = np.sort(np.abs(lc - mu_fit))
    n_cal = len(scores)
    levels = {}
    for lvl in (0.80, 0.90, 0.95):
        rank = math.ceil((n_cal + 1) * lvl)
        if rank > n_cal:
            levels[f"{int(lvl*100)}pct"] = {"available": False, "rank": rank, "n_cal": n_cal}
        else:
            q = float(scores[rank - 1])
            cov = float(np.mean(np.abs(lt - mu_fit) <= q))
            levels[f"{int(lvl*100)}pct"] = {"available": True, "rank": rank, "n_cal": n_cal, "half_width_log10": q, "test_coverage": cov}
            print(f"  {int(lvl*100):2d}% conformal (rank {rank}/{n_cal}) | hw=±{q:.3f} dec | TEST coverage={cov*100:.1f}%", flush=True)
    return {"n_models": n_models, "T": T, "mu_fit_log10": mu_fit, "levels": levels}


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
        "protocol": "research_round18_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_seq_delta_to_65536": q1,
        "Q2_physically_packed_budget": q2,
        "Q3_two_stage_int4_fp32_rerank": q3,
        "Q4_local_vs_global_forgetting": q4,
        "Q5_exact_split_conformal_50models": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
