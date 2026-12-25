#!/usr/bin/env python3
"""
research_round13.py — Rigorous verification for Round 13 questions:
  Q1: Exact symmetric quadratic features psi(x) = [sqrt(a)*x, sqrt(1-a)*svec(xx^T)] (ZERO projection P!)
      vs random quadratic (centered, uncentered, biased), linear, and ridge across d in {8, 16, 32}
  Q2: Full repeated numerical error propagation recurrence e_{t-1} = J_t^{-1} e_t + eta_t
      instrumented on Models 0, 6, 8, 9 (float32 reverse against exact float64 reference)
  Q3: Fused packed INT4 GPU retrieval kernel in Triton (in-register nibble unpack, zero materialized
      float32 cache!) vs PyTorch unpack, INT8, and FP16 (median/p95 latency, peak bytes, max err)
  Q4: Sequential delta-rule optimal alpha* sensitivity to target mean, lr schedule, target degree, & load
  Q5: Unified dual-memory architecture y_hat = g(q)*y_int4_cache + (1-g(q))*y_svec_assoc
      at exact 8 KiB budget across random recall, smooth function, semantic categories, & absent queries

Writes structured JSON to runs_v3/research_round13/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round13"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Packed INT4 helpers & Fused Triton Kernel (Q3 & Q5)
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
def _fused_int4_sqdist_kernel(
    ck_ptr, q_ptr, out_ptr,
    B, CAP, D_PACK: tl.constexpr,
    stride_cb, stride_cc, stride_qb, stride_ob, stride_oc,
    BLOCK_C: tl.constexpr,
):
    """Fused in-register INT4 nibble unpack + squared L2 distance accumulation (zero float32 cache!)."""
    bid = tl.program_id(0)
    cid_blk = tl.program_id(1)
    offs_c = cid_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < CAP
    scale = 0.75 / 7.0
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for j in tl.static_range(0, D_PACK):
        packed = tl.load(ck_ptr + bid * stride_cb + offs_c * stride_cc + j, mask=mask_c, other=0)
        lo = ((packed & 0x0F).to(tl.int32) - 7).to(tl.float32) * scale
        hi = (((packed >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float32) * scale
        q_lo = tl.load(q_ptr + bid * stride_qb + (2 * j))
        q_hi = tl.load(q_ptr + bid * stride_qb + (2 * j + 1))
        d_lo = lo - q_lo
        d_hi = hi - q_hi
        acc += d_lo * d_lo + d_hi * d_hi
    tl.store(out_ptr + bid * stride_ob + offs_c * stride_oc, acc, mask=mask_c)


def _triton_int4_sqdist(ck_packed: torch.Tensor, q_f32: torch.Tensor) -> torch.Tensor:
    B, CAP, D_PACK = ck_packed.shape
    out = torch.empty((B, CAP), dtype=torch.float32, device=ck_packed.device)
    BLOCK_C = 128
    grid = (B, triton.cdiv(CAP, BLOCK_C))
    _fused_int4_sqdist_kernel[grid](
        ck_packed, q_f32, out,
        B, CAP, D_PACK,
        ck_packed.stride(0), ck_packed.stride(1),
        q_f32.stride(0),
        out.stride(0), out.stride(1),
        BLOCK_C=BLOCK_C,
    )
    return out


# ---------------------------------------------------------------------------
# Exact svec(xx^T) helper (Q1, Q4, Q5)
# ---------------------------------------------------------------------------
def _svec_quad(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal svec(x x^T): diag = x_i^2, off-diag = sqrt(2) * x_i * x_j (i < j)."""
    d = x.shape[-1]
    idx = torch.triu_indices(d, d, device=x.device)
    i_idx, j_idx = idx[0], idx[1]
    prod = x[..., i_idx] * x[..., j_idx]
    w = torch.where(i_idx == j_idx, 1.0, math.sqrt(2.0)).to(x.dtype)
    return prod * w


# ---------------------------------------------------------------------------
# Q1: Exact symmetric quadratic architecture vs random quadratic variants
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Exact Symmetric Quadratic svec(xx^T) vs Random Quadratic Variants ===", flush=True)
    dv, K, B = 4, 256, 256
    out = {}
    with torch.no_grad():
        for d in (8, 16, 32):
            d_svec = d * (d + 1) // 2
            g = torch.Generator(device="cuda").manual_seed(100 + d)
            W1 = torch.randn(d, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
            W2 = torch.randn(d, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
            ks = F.normalize(torch.randn(B, K, d, dtype=torch.float64, device="cuda", generator=g), dim=-1)
            vs = ks @ W1 + 2.0 * (ks @ W2).square()
            q = F.normalize(torch.randn(B, d, dtype=torch.float64, device="cuda", generator=g), dim=-1)
            tgt = q @ W1 + 2.0 * (q @ W2).square()

            P = F.normalize(torch.randn(d, d_svec, dtype=torch.float64, device="cuda", generator=g), dim=0)
            ones_k = torch.ones(B, K, 1, dtype=torch.float64, device="cuda")
            ones_q = torch.ones(B, 1, dtype=torch.float64, device="cuda")

            def _eval_feat(fk: torch.Tensor, fq: torch.Tensor) -> Tuple[float, float]:
                Df = fk.shape[-1]
                M = torch.zeros(B, dv, Df, dtype=torch.float64, device="cuda")
                for i in range(K):
                    eta = 1.0 / (1.0 + (i + 1.0) / Df)
                    ki, vi = fk[:, i], vs[:, i]
                    M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                p_del = torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1)
                G = torch.bmm(fk.transpose(-1, -2), fk) + 1e-2 * torch.eye(Df, dtype=torch.float64, device="cuda").unsqueeze(0)
                M_r = torch.linalg.solve(G, torch.bmm(fk.transpose(-1, -2), vs)).transpose(-1, -2)
                p_rdg = torch.bmm(M_r, fq.unsqueeze(-1)).squeeze(-1)
                return float(F.mse_loss(p_del, tgt).item()), float(F.mse_loss(p_rdg, tgt).item())

            res_d = {}
            for name, fk, fq, proj_b in [
                ("linear_only", ks, q, 0),
                ("rand_quad_centered", F.normalize((ks @ P).square() - 1.0 / d, dim=-1), F.normalize((q @ P).square() - 1.0 / d, dim=-1), d * d_svec * 8),
                ("rand_quad_uncentered", F.normalize((ks @ P).square(), dim=-1), F.normalize((q @ P).square(), dim=-1), d * d_svec * 8),
                ("rand_quad_plus_bias", F.normalize(torch.cat([ones_k, (ks @ P).square() - 1.0 / d], dim=-1), dim=-1), F.normalize(torch.cat([ones_q, (q @ P).square() - 1.0 / d], dim=-1), dim=-1), d * d_svec * 8),
                ("exact_svec_quad", F.normalize(_svec_quad(ks), dim=-1), F.normalize(_svec_quad(q), dim=-1), 0),
                ("exact_svec_mixed_0p3", torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1), torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1), 0),
            ]:
                md, mr = _eval_feat(fk, fq)
                res_d[name] = {"delta_mse": md, "ridge_mse": mr, "width": int(fk.shape[-1]), "static_proj_bytes": proj_b}
            print(
                f"  d={d:2d} (svec={d_svec:3d}) | lin={res_d['linear_only']['delta_mse']:.3f} "
                f"| rq_ctr={res_d['rand_quad_centered']['delta_mse']:.3f} "
                f"| rq_bias={res_d['rand_quad_plus_bias']['delta_mse']:.3f} "
                f"| svec={res_d['exact_svec_quad']['delta_mse']:.3f} (r={res_d['exact_svec_quad']['ridge_mse']:.3f}) "
                f"| svec_mix={res_d['exact_svec_mixed_0p3']['delta_mse']:.3f} (r={res_d['exact_svec_mixed_0p3']['ridge_mse']:.3f})",
                flush=True,
            )
            out[f"d_{d}"] = res_d
    return out


# ---------------------------------------------------------------------------
# Q2: Full repeated numerical error propagation e_{t-1} = J_t^{-1} e_t + eta_t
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
        for _t in range(64):
            h, l, _ = cell(h, l)
        F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward()
        opt.step()
    with torch.no_grad():
        return {
            "d_h": d_h, "d_l": d_l, "D": D,
            "om_h": (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy(),
            "om_l": (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy(),
            "c_mat": cell._get_coupling_matrix(torch.float64).cpu().numpy(),
            "P": cell.proj.weight.cpu().numpy(),
            "gamma": float(cell.gamma.item()),
            "tau": float(cell.tau),
            "dt": float(cell.dt.item()),
        }


def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Repeated Error Propagation e_{t-1} = J_t^{-1} e_t + eta_t (Models 0, 6, 8, 9) ===", flush=True)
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

        def _jac(z1):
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

        # True float64 trajectory stored for exact local error eta_t measurement
        z_true = np.empty((T + 1, D), dtype=np.float64)
        z_true[0] = z0
        for t in range(T):
            z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)

        # Reverse in float32 tracking e_actual and e_linearized = J_t^{-1} e_lin + eta_t
        z_hat = z_true[T].astype(np.float32)
        e_lin = np.zeros(D, dtype=np.float64)
        eta_norms = []
        for t in range(T, 0, -1):
            # One-step float32 reverse FROM TRUE z_true[t] measures pure local error eta_t!
            if t == 1:
                z_local = _step(z_true[t].astype(np.float32), np.float32(k0), np.float32, True)
                z_hat = _step(z_hat, np.float32(k0), np.float32, True)
            else:
                zp_l = z_true[t].astype(np.float32)
                zp_h = z_hat.copy()
                for _ in range(10):
                    zp_l = _step(z_true[t].astype(np.float32), _gate(zp_l, np.float32), np.float32, True)
                    zp_h = _step(z_hat, _gate(zp_h, np.float32), np.float32, True)
                z_local = zp_l
                z_hat = zp_h
            eta_t = z_local.astype(np.float64) - z_true[t - 1]
            eta_norms.append(float(np.linalg.norm(eta_t)))
            Jt = _jac(z_true[t - 1])
            e_lin = np.linalg.solve(Jt, e_lin) + eta_t

        e_act = z_hat.astype(np.float64) - z_true[0]
        norm_act = float(np.linalg.norm(e_act))
        norm_lin = float(np.linalg.norm(e_lin))
        cos_dir = float(np.dot(e_act, e_lin) / max(norm_act * norm_lin, 1e-30))
        out[f"model_{mseed}"] = {
            "T": T,
            "mean_local_eta_norm": float(np.mean(eta_norms)),
            "max_local_eta_norm": float(np.max(eta_norms)),
            "actual_e0_norm": norm_act,
            "linearized_duhamel_e0_norm": norm_lin,
            "ratio_lin_over_act": norm_lin / max(norm_act, 1e-30),
            "direction_cosine": cos_dir,
        }
        print(
            f"  Model {mseed} | mean|eta|={np.mean(eta_norms):.2e} | |e_act|={norm_act:.2e} "
            f"| |e_lin|={norm_lin:.2e} (ratio={norm_lin/max(norm_act,1e-30):.2f}) | dir_cos={cos_dir:+.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Fused Triton packed-INT4 GPU retrieval kernel vs PyTorch unpack / INT8 / FP16
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Fused Triton Packed-INT4 GPU Retrieval Kernel Benchmark ===", flush=True)
    dk, B = 16, 256
    rows = []
    for cap in (512, 2048, 8192):
        g = torch.Generator(device="cuda").manual_seed(300 + cap)
        k_f32 = F.normalize(torch.randn(B, cap, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
        q_f32 = F.normalize(torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=g), dim=-1)
        ck_i4 = _pack_int4(k_f32).contiguous()
        q_i4_deq = _unpack_int4(_pack_int4(q_f32), torch.float32).contiguous()
        ck_i8 = torch.clamp(torch.round(k_f32 * 127.0), -127, 127).to(torch.int8).contiguous()
        ck_f16 = k_f32.half().contiguous()
        q_f16 = q_f32.half().contiguous()

        # Verify numerical correctness of fused Triton kernel
        d_ref = ((_unpack_int4(ck_i4, torch.float32) - q_i4_deq.unsqueeze(1)).square()).sum(dim=-1)
        d_tri = _triton_int4_sqdist(ck_i4, q_i4_deq)
        max_err = float((d_ref - d_tri).abs().max().item())

        def _bench(fn, warmup: int = 10, reps: int = 40) -> Dict[str, float]:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            ts = []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(reps):
                ev0.record()
                fn()
                ev1.record()
                torch.cuda.synchronize()
                ts.append(float(ev0.elapsed_time(ev1)))
            peak_tmp = max(0, torch.cuda.max_memory_allocated() - base_mem)
            arr = np.array(ts)
            return {
                "median_ms": float(np.median(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
                "peak_tmp_bytes": int(peak_tmp),
                "qps": float(B / (np.median(arr) * 1e-3)),
            }

        t_pt_i4 = _bench(lambda: (_unpack_int4(ck_i4, torch.float32) - q_i4_deq.unsqueeze(1)).square().sum(dim=-1))
        t_tri_i4 = _bench(lambda: _triton_int4_sqdist(ck_i4, q_i4_deq))
        t_pt_i8 = _bench(lambda: ((ck_i8.to(torch.float32) / 127.0) - q_f32.unsqueeze(1)).square().sum(dim=-1))
        t_pt_f16 = _bench(lambda: (ck_f16.float() - q_f32.unsqueeze(1)).square().sum(dim=-1))

        speedup = t_pt_i4["median_ms"] / max(t_tri_i4["median_ms"], 1e-9)
        rows.append({
            "cap": cap, "max_abs_err_triton_vs_pt": max_err,
            "cache_bytes_i4": int(ck_i4.nbytes), "cache_bytes_i8": int(ck_i8.nbytes), "cache_bytes_f16": int(ck_f16.nbytes),
            "pt_unpack_i4": t_pt_i4, "triton_fused_i4": t_tri_i4,
            "pt_i8": t_pt_i8, "pt_f16": t_pt_f16, "triton_speedup_vs_pt_i4": speedup,
        })
        print(
            f"  cap={cap:4d} | pt_i4={t_pt_i4['median_ms']:.3f}ms ({t_pt_i4['peak_tmp_bytes']//1024}KiB tmp) "
            f"| triton_i4={t_tri_i4['median_ms']:.3f}ms ({t_tri_i4['peak_tmp_bytes']//1024}KiB tmp, {speedup:.2f}x) "
            f"| i8={t_pt_i8['median_ms']:.3f}ms | f16={t_pt_f16['median_ms']:.3f}ms | err={max_err:.1e}",
            flush=True,
        )
    return {"B": B, "dk": dk, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Optimal alpha* under actual sequential delta-rule factors
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Optimal alpha* Sensitivity Under Actual Sequential Delta Rule ===", flush=True)
    dk, dv, B = 16, 4, 256
    alphas = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
    g = torch.Generator(device="cuda").manual_seed(404)
    W1 = torch.randn(dk, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5

    cases = [
        ("linear_tgt_K256", 256, 0.0, "lin", "sched"),
        ("quad_tgt_K256", 256, 0.0, "quad", "sched"),
        ("mixed_tgt_zero_mean", 256, 0.0, "mix", "sched"),
        ("mixed_tgt_mean2", 256, 2.0, "mix", "sched"),
        ("mixed_tgt_fixed_eta0p5", 256, 0.0, "mix", "fixed"),
        ("mixed_tgt_K64", 64, 0.0, "mix", "sched"),
    ]
    out = {}
    with torch.no_grad():
        for name, K, y_mean, tkind, lr_mode in cases:
            gen = torch.Generator(device="cuda").manual_seed(500 + len(name))
            ks = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            q = F.normalize(torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            def _tgt(x):
                if tkind == "lin": return x @ W1 + y_mean
                if tkind == "quad": return 2.0 * (x @ W2).square() + y_mean
                return x @ W1 + 2.0 * (x @ W2).square() + y_mean
            vs, tgt = _tgt(ks), _tgt(q)
            sk, sq = F.normalize(_svec_quad(ks), dim=-1), F.normalize(_svec_quad(q), dim=-1)
            best_a, best_m = 0.0, float("inf")
            sw = {}
            for a in alphas:
                fk = torch.cat([math.sqrt(a) * ks, math.sqrt(1.0 - a) * sk], dim=-1)
                fq = torch.cat([math.sqrt(a) * q, math.sqrt(1.0 - a) * sq], dim=-1)
                Df = fk.shape[-1]
                M = torch.zeros(B, dv, Df, dtype=torch.float64, device="cuda")
                for i in range(K):
                    eta = 0.5 if lr_mode == "fixed" else (1.0 / (1.0 + (i + 1.0) / Df))
                    ki, vi = fk[:, i], vs[:, i]
                    M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                m = float(F.mse_loss(torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1), tgt).item())
                sw[f"{a:.1f}"] = m
                if m < best_m:
                    best_m, best_a = m, a
            out[name] = {"alpha_star": best_a, "best_mse": best_m, "sweep": sw}
            print(f"  {name:24s} | alpha*={best_a:.1f} (MSE={best_m:.3f}) | a=0.0:{sw['0.0']:.3f} a=1.0:{sw['1.0']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Unified Dual-Memory System (packed INT4 cache + exact svec assoc + soft router)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Unified Dual-Memory System (INT4 Cache + Exact svec Assoc + Soft Router, ~8 KiB) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    # Budget ~8 KiB:
    # - Standalone INT4+f16 cache: 512 slots * 16 B = 8,192 B (holds all 256 here) -> test at K=512 or cap=128 vs dual!
    # - Use strict 4 KiB (4,096 B) so cache holds 256? Better: strict 4 KiB with K=256!
    #   Wait: exact svec(16) + linear(16) = 152 features * 4 * 8 = 4,864 B (float64) or 2,432 B (float32)!
    #   So use float32 svec weights (152 * 4 * 4 = 2,432 B) + INT4+f16 cache (104 slots * 16 B = 1,664 B) = 4,096 B EXACT!
    #   Compare against standalone INT4+f16 cache (256 slots * 16 B = 4,096 B) and standalone svec (float32, 2,432 B)!
    B_bytes = 4096
    cap_standalone = B_bytes // 16       # 256 slots (4,096 B)
    cap_dual = (B_bytes - 2432) // 16    # 104 slots (1,664 B) + 2,432 B svec = 4,096 B EXACT!

    g = torch.Generator(device="cuda").manual_seed(999)
    W1 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, dtype=torch.float32, device="cuda", generator=g) * 0.5
    K_task = 256

    tasks = ["random_recall_sig0p05", "smooth_fn_unseen_q", "semantic_categories_8", "absent_20pct"]
    out = {}
    with torch.no_grad():
        for task in tasks:
            gen = torch.Generator(device="cuda").manual_seed(1200 + len(task))
            if task == "smooth_fn_unseen_q":
                ks = F.normalize(torch.randn(B, K_task, dk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
                vs = ks @ W1 + 2.0 * (ks @ W2).square()
                q = F.normalize(torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
                tgt = q @ W1 + 2.0 * (q @ W2).square()
            elif task == "semantic_categories_8":
                ct = F.normalize(torch.randn(B, 8, dk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
                cv = torch.randn(B, 8, dv, dtype=torch.float32, device="cuda", generator=gen)
                cid = torch.randint(0, 8, (B, K_task), device="cuda", generator=gen)
                ks = F.normalize(torch.gather(ct, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, K_task, dk, device="cuda", generator=gen) * 0.25, dim=-1)
                vs = torch.gather(cv, 1, cid.unsqueeze(-1).expand(-1, -1, dv))
                qcid = torch.randint(0, 8, (B,), device="cuda", generator=gen)
                q = F.normalize(ct[torch.arange(B, device="cuda"), qcid] + torch.randn(B, dk, device="cuda", generator=gen) * 0.25, dim=-1)
                tgt = cv[torch.arange(B, device="cuda"), qcid]
            else:
                ks = F.normalize(torch.randn(B, K_task, dk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
                vs = torch.randn(B, K_task, dv, dtype=torch.float32, device="cuda", generator=gen)
                qi = torch.randint(0, K_task, (B,), device="cuda", generator=gen)
                qc = ks[torch.arange(B, device="cuda"), qi]
                tgt = vs[torch.arange(B, device="cuda"), qi]
                if task == "absent_20pct":
                    ab = torch.rand(B, device="cuda", generator=gen) < 0.2
                    rk = F.normalize(torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=gen), dim=-1)
                    qc = torch.where(ab.unsqueeze(-1), rk, qc)
                    tgt = torch.where(ab.unsqueeze(-1), torch.zeros_like(tgt), tgt)
                q = F.normalize(qc + torch.randn(B, dk, dtype=torch.float32, device="cuda", generator=gen) * 0.05, dim=-1)

            # Build physically packed INT4 keys + fp16 vals
            ck_all = _pack_int4(ks)
            cv_all = vs.half()
            q_i4 = _unpack_int4(_pack_int4(q), torch.float32)

            # Standalone INT4 cache (256 slots = 4,096 B)
            d_s = torch.sqrt(_triton_int4_sqdist(ck_all[:, -cap_standalone:], q_i4).clamp(min=0.0))
            md_s, idx_s = d_s.min(dim=-1)
            pc_s = cv_all[:, -cap_standalone:].float()[torch.arange(B, device="cuda"), idx_s]
            p_cache_only = torch.where((md_s <= 0.65).unsqueeze(-1), pc_s, torch.zeros_like(tgt))
            m_cache = float(F.mse_loss(p_cache_only, tgt).item())

            # Standalone exact svec associative memory (2,432 B float32, alpha=0.3, ZERO P!)
            sk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * F.normalize(_svec_quad(ks), dim=-1)], dim=-1)
            sq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * F.normalize(_svec_quad(q), dim=-1)], dim=-1)
            Df = sk.shape[-1]
            M = torch.zeros(B, dv, Df, dtype=torch.float32, device="cuda")
            for i in range(K_task):
                eta = 1.0 / (1.0 + (i + 1.0) / Df)
                ki, vi = sk[:, i], vs[:, i]
                M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            p_assoc_only = torch.bmm(M, sq.unsqueeze(-1)).squeeze(-1)
            m_assoc = float(F.mse_loss(p_assoc_only, tgt).item())

            # Unified Dual Memory (104 INT4 slots + 2,432 B svec = 4,096 B EXACT) with confidence gate g(q)
            d_d = torch.sqrt(_triton_int4_sqdist(ck_all[:, -cap_dual:], q_i4).clamp(min=0.0))
            md_d, idx_d = d_d.min(dim=-1)
            pc_d = cv_all[:, -cap_dual:].float()[torch.arange(B, device="cuda"), idx_d]
            g_q = torch.sigmoid((0.65 - md_d) / 0.08).unsqueeze(-1)
            p_dual = g_q * pc_d + (1.0 - g_q) * p_assoc_only
            m_dual = float(F.mse_loss(p_dual, tgt).item())

            out[task] = {
                "int4_cache_only_4KiB": m_cache,
                "svec_assoc_only_2p4KiB": m_assoc,
                "dual_routed_4KiB": m_dual,
                "mean_gate_g": float(g_q.mean().item()),
            }
            print(
                f"  {task:24s} | int4={m_cache:.3f} | svec={m_assoc:.3f} | DUAL={m_dual:.3f} (mean g={g_q.mean().item():.2f})",
                flush=True,
            )
    return {"budget_bytes": B_bytes, "cap_standalone": cap_standalone, "cap_dual": cap_dual, "svec_bytes": 2432, "tasks": out}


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
        "protocol": "research_round13_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_exact_svec_quadratic": q1,
        "Q2_repeated_error_propagation": q2,
        "Q3_triton_fused_int4_kernel": q3,
        "Q4_sequential_delta_alpha_star": q4,
        "Q5_unified_dual_memory_4KiB": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
