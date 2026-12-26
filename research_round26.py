#!/usr/bin/env python3
"""
research_round26.py — Rigorous verification for Round 26 questions:
  Q1: Isolate & fix the FP64 inversion failure across n_fp in {2,4,6,8,12,16,32},
      residual-based stopping, and known vs adaptive initial gate (t=1).
  Q2: Residual-aware covariance estimator:
      P_{t-1} = J_t^{-1} P_t J_t^{-T} + alpha * Q_iso + Q_residual,t
      across FP32/FP64 and state dimensions D in {12, 16, 24, 32}.
  Q3: Equal-data end-to-end N=10,000,000 (d=384) benchmark:
      single shared FP32 DB in system RAM (15.36 GB), physically packed block-32 INT4
      (218 B/v = 2.18 GB VRAM, BOTH 4-bit nibbles populated from the exact FP32 DB),
      top-16/32 selection, host-memory FP32 reranking, peak GPU VRAM, & accuracy vs FP32!
  Q4: Structured conditions & qualifiers verifier separating logical conditions,
      domain contexts (precision, temp, population, range, time, unit), and negations;
      reports supported, contradicted, and insufficiently-supported claims separately.
  Q5: Causal predictive expert-weighting ensemble (Hedge over responsive, conservative,
      and corruption-resistant experts) vs baselines and oracle across 30 independent
      seeds, including unseen gradual+15%-corruption, with paired 95% CIs.

Writes structured JSON to runs_v3/research_round26/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round26"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _log_e_alpha_p(V: float, R: float, alpha: float, p: float = 1.0) -> float:
    av = max(alpha * V, 1e-300)
    r2 = max(2.0 * R * R, 1e-300)
    log_av, log_r2 = math.log(av), math.log(r2)
    x = p * (log_av - log_r2)
    lae = (x + math.log1p(math.exp(-x))) if x > 0.0 else math.log1p(math.exp(x))
    return 0.5 * (log_av - lae / p)


def _train_clutch(mseed: int, d_h: int, d_l: int):
    D = d_h + d_l
    torch.manual_seed(mseed)
    cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
    dec = nn.Linear(D, d_l, bias=False).cuda().double()
    opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
    for _ in range(60):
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
    return om_h, om_l, c_mat, P, gamma, tau, dt


def _make_ops(d_h, d_l, om_h, om_l, c_mat, P, gamma, tau, dt):
    D = d_h + d_l
    def _gate(z1, dt_np):
        ph = P.astype(dt_np) @ z1[:d_h]; hl = z1[d_h:]
        na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8)); nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
        cs = np.sum(ph * hl) / (na * nb)
        return dt_np(1.0) / (dt_np(1.0) + np.exp(-np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))))
    def _step(z1, kg, dt_np, inv):
        om = np.zeros((D, D), dtype=dt_np)
        om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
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
    return _gate, _step, _jac


# ---------------------------------------------------------------------------
# Q1: Isolate & fix the FP64 inversion failure
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Isolating & Fixing the FP64 Inversion Failure (n_fp Sweep & Residual Stop) ===", flush=True)
    d_h, d_l = 8, 4; D = d_h + d_l; H = 2048
    n_fps = [2, 4, 6, 8, 12, 16, 32]
    mseed = 400
    om_h, om_l, c_mat, P, gamma, tau, dt = _train_clutch(mseed, d_h, d_l)
    k0 = 1.0 / (1.0 + math.exp(gamma / tau))
    _gate, _step, _jac = _make_ops(d_h, d_l, om_h, om_l, c_mat, P, gamma, tau, dt)

    x0 = np.random.default_rng(2601).normal(size=(d_l,))
    z_true = np.empty((H + 1, D), dtype=np.float64)
    z_true[0] = np.concatenate([np.zeros(d_h), x0])
    for t in range(H): z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)
    R = float(np.linalg.norm(z_true[0]))

    def _run_cfg(dt_name: str, n_fp: int, use_tol: bool, known_init: bool) -> Dict[str, float]:
        inv_np = np.float32 if dt_name == "float32" else np.float64
        eps = float(np.finfo(inv_np).eps)
        z_hat = z_true[H].astype(inv_np)
        resids = []
        for t in range(H, 0, -1):
            z_in = z_hat.copy()
            if t == 1 and known_init:
                z_hat = _step(z_in, inv_np(k0), inv_np, True)
            else:
                zp = z_in.copy()
                for _ in range(n_fp):
                    zn = _step(z_in, _gate(zp, inv_np), inv_np, True)
                    if use_tol and float(np.linalg.norm(zn - zp)) <= 4.0 * eps * R:
                        zp = zn; break
                    zp = zn
                z_hat = zp
            # Forward reconstruction consistency residual (no ground truth needed!)
            z_fwd = _step(z_hat, _gate(z_hat, inv_np), inv_np, False)
            resids.append(float(np.linalg.norm(z_fwd.astype(np.float64) - z_in.astype(np.float64))))
        e0 = float(np.linalg.norm(z_hat.astype(np.float64) - z_true[0]))
        return {
            "final_e0": e0,
            "med_fwd_resid": float(np.median(resids)),
            "p99_fwd_resid": float(np.percentile(resids, 99)),
            "max_fwd_resid": float(np.max(resids)),
        }

    f64_rows = {}
    for n_fp in n_fps:
        r = _run_cfg("float64", n_fp, False, True)
        f64_rows[f"fp_{n_fp}"] = r
        print(f"  f64 n_fp={n_fp:2d} (known_t1=True)  | e0={r['final_e0']:.3e} | med_res={r['med_fwd_resid']:.3e} max_res={r['max_fwd_resid']:.3e}", flush=True)
    r_tol = _run_cfg("float64", 32, True, True)
    r_adap_t1 = _run_cfg("float64", 16, False, False)
    r_f32_6 = _run_cfg("float32", 6, False, True)
    r_f32_16 = _run_cfg("float32", 16, False, True)
    print(f"  f64 tol_stop(<=32)         | e0={r_tol['final_e0']:.3e} | med_res={r_tol['med_fwd_resid']:.3e} max_res={r_tol['max_fwd_resid']:.3e}", flush=True)
    print(f"  f64 n_fp=16 (known_t1=F)   | e0={r_adap_t1['final_e0']:.3e} | med_res={r_adap_t1['med_fwd_resid']:.3e} max_res={r_adap_t1['max_fwd_resid']:.3e}", flush=True)
    print(f"  f32 n_fp=6  vs n_fp=16     | e0={r_f32_6['final_e0']:.3e} vs {r_f32_16['final_e0']:.3e}", flush=True)

    return {"mseed": mseed, "H": H, "f64_n_fp_sweep": f64_rows, "f64_tol_stop": r_tol, "f64_adaptive_t1_16": r_adap_t1, "f32_n_fp_6": r_f32_6, "f32_n_fp_16": r_f32_16}


# ---------------------------------------------------------------------------
# Q2: Residual-aware covariance across D in {12, 16, 24, 32} and f32/f64
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Residual-Aware Covariance Across D in {12, 16, 24, 32} (f32 & f64) ===", flush=True)
    LN10 = math.log(10.0)
    dims = [(8, 4, 260), (10, 6, 261), (16, 8, 262), (20, 12, 263)]
    horizons = [512, 1024, 2048, 4096]
    h_set = set(horizons)
    out = {}
    for d_h, d_l, mseed in dims:
        D = d_h + d_l
        om_h, om_l, c_mat, P, gamma, tau, dt = _train_clutch(mseed, d_h, d_l)
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))
        _gate, _step, _jac = _make_ops(d_h, d_l, om_h, om_l, c_mat, P, gamma, tau, dt)
        H_max = max(horizons)
        x0 = np.random.default_rng(2602 + D).normal(size=(d_l,))
        z_true = np.empty((H_max + 1, D), dtype=np.float64)
        z_true[0] = np.concatenate([np.zeros(d_h), x0])
        for t in range(H_max): z_true[t + 1] = _step(z_true[t], _gate(z_true[t], np.float64), np.float64, False)
        R = float(np.linalg.norm(z_true[0]))

        for dt_name, n_fp in (("float32", 16), ("float64", 16)):
            inv_np = np.float32 if dt_name == "float32" else np.float64
            eps = float(np.finfo(inv_np).eps)
            sig2 = ((eps * R) ** 2) / D
            Q_iso = sig2 * np.eye(D)
            P_iso = Q_iso.copy()
            P_res = Q_iso.copy()
            z_hat = z_true[H_max].astype(inv_np)
            errs = {k: [] for k in ("a_1p0", "a_1_12", "a_0p1047", "res_aware")}
            for t in range(H_max, 0, -1):
                z_in = z_hat.copy()
                if t == 1:
                    z_hat = _step(z_in, inv_np(k0), inv_np, True)
                    Jt = _jac(z_true[0], fixed_k=k0)
                else:
                    zp = z_in.copy()
                    for _ in range(n_fp): zp = _step(z_in, _gate(zp, inv_np), inv_np, True)
                    z_hat = zp
                    Jt = _jac(z_true[t - 1])
                z_fwd = _step(z_hat, _gate(z_hat, inv_np), inv_np, False)
                r_vec = z_fwd.astype(np.float64) - z_in.astype(np.float64)
                Ji = np.linalg.inv(Jt)
                P_iso = Ji @ P_iso @ Ji.T + Q_iso
                P_res = Ji @ P_res @ Ji.T + (1.0 / 12.0) * Q_iso + np.outer(r_vec, r_vec)
                s = H_max - (t - 1)
                if s in h_set:
                    act = float(np.linalg.norm(z_hat.astype(np.float64) - z_true[t - 1]))
                    la = math.log(max(act, 1e-300))
                    Vi, Vr = max(0.0, float(np.trace(P_iso))), max(0.0, float(np.trace(P_res)))
                    errs["a_1p0"].append(((_log_e_alpha_p(Vi, R, 1.0, 1.0) - la) / LN10) ** 2)
                    errs["a_1_12"].append(((_log_e_alpha_p(Vi, R, 1.0 / 12.0, 1.0) - la) / LN10) ** 2)
                    errs["a_0p1047"].append(((_log_e_alpha_p(Vi, R, 0.10471, 1.0) - la) / LN10) ** 2)
                    errs["res_aware"].append(((_log_e_alpha_p(Vr, R, 1.0, 1.0) - la) / LN10) ** 2)
            row = {k: float(math.sqrt(np.mean(v))) for k, v in errs.items()}
            out[f"D{D}_{dt_name}"] = row
            print(f"  D={D:2d} {dt_name:7s} | a=1.0:{row['a_1p0']:.4f} a=1/12:{row['a_1_12']:.4f} a=0.105:{row['a_0p1047']:.4f} res_aware:{row['res_aware']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Equal-data end-to-end N=10,000,000 (d=384) benchmark (BOTH nibbles packed!)
# ---------------------------------------------------------------------------
@triton.jit
def _i4_b32_asym_1q_kernel(
    db_ptr, scales_ptr, inv_norm_ptr, q_ptr, out_ptr,
    N, stride_dbn, stride_sn, N_BLOCKS: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    offs_p = tl.arange(0, 16)
    for b in tl.static_range(N_BLOCKS):
        byte_cols = b * 16 + offs_p
        packed = tl.load(db_ptr + offs_n[:, None] * stride_dbn + byte_cols[None, :], mask=mask_n[:, None], other=7)
        lo = ((packed & 0x0F).to(tl.int32) - 7).to(tl.float32)
        hi = (((packed >> 4) & 0x0F).to(tl.int32) - 7).to(tl.float32)
        q_lo = tl.load(q_ptr + b * 32 + 2 * offs_p).to(tl.float32)
        q_hi = tl.load(q_ptr + b * 32 + 2 * offs_p + 1).to(tl.float32)
        acc += tl.load(scales_ptr + offs_n * stride_sn + b, mask=mask_n, other=0.0).to(tl.float32) * tl.sum(lo * q_lo[None, :] + hi * q_hi[None, :], axis=1)
    tl.store(out_ptr + offs_n, acc * tl.load(inv_norm_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32), mask=mask_n)


def run_q3() -> Dict[str, Any]:
    N, d, n_q = 10_000_000, 384, 64
    n_blocks = d // 32
    print(f"\n=== Q3: Equal-Data End-to-End N={N:,} (d={d}, BOTH nibbles packed, RAM rerank) ===", flush=True)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    g = torch.Generator(device="cuda").manual_seed(2603)
    qs_gpu = F.normalize(torch.randn(n_q, d, device="cuda", generator=g), dim=-1)
    qs_f16 = qs_gpu.half().contiguous()
    qs_cpu = qs_gpu.cpu().numpy()

    # Single shared FP32 DB in system RAM (15.36 GB) + physically packed BOTH-nibble b32 INT4 on GPU (2.18 GB)
    db_ram = np.empty((N, d), dtype=np.float32)
    db_i4 = torch.empty((N, d // 2), dtype=torch.uint8, device="cuda")
    db_s = torch.empty((N, n_blocks), dtype=torch.float16, device="cuda")
    db_in = torch.empty((N,), dtype=torch.float16, device="cuda")
    best_sim = torch.full((n_q,), -1e9, dtype=torch.float32, device="cuda")
    best_idx = torch.zeros((n_q,), dtype=torch.long, device="cuda")

    chunk = 500_000
    with torch.no_grad():
        for s in range(0, N, chunk):
            e = min(s + chunk, N); m = e - s
            x = F.normalize(torch.randn(m, d, device="cuda", generator=g), dim=-1)
            mv, mi = (qs_gpu @ x.T).max(dim=-1)
            better = mv > best_sim
            best_sim = torch.where(better, mv, best_sim)
            best_idx = torch.where(better, mi + s, best_idx)
            db_ram[s:e] = x.cpu().numpy()
            xb = x.view(m, n_blocks, 32)
            sb = xb.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-6)
            qb = torch.clamp(torch.round((xb / sb) * 7.0), -7.0, 7.0)
            u = (qb.view(m, d).to(torch.int32) + 7).to(torch.uint8)
            db_i4[s:e] = u[:, 0::2] | (u[:, 1::2] << 4)  # BOTH 4-bit nibbles populated from exact FP32 DB!
            db_s[s:e] = (sb / 7.0).squeeze(-1).half()
            db_in[s:e] = (1.0 / (qb * (sb / 7.0)).view(m, d).norm(dim=-1).clamp(min=1e-6)).half()
            del x, xb, sb, qb, u
    ref_top1 = best_idx.cpu().numpy()
    del best_sim, best_idx, qs_gpu
    gc.collect(); torch.cuda.empty_cache()

    out_sc = torch.empty((N,), dtype=torch.float32, device="cuda")
    # Warmup
    for _ in range(3):
        _i4_b32_asym_1q_kernel[(triton.cdiv(N, 128),)](db_i4, db_s, db_in, qs_f16[0], out_sc, N, db_i4.stride(0), db_s.stride(0), N_BLOCKS=n_blocks, BLOCK_N=128)
    torch.cuda.synchronize()

    res_k = {}
    for k in (16, 32):
        lats, s1_lats, hits = [], [], 0
        for i in range(n_q):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _i4_b32_asym_1q_kernel[(triton.cdiv(N, 128),)](db_i4, db_s, db_in, qs_f16[i], out_sc, N, db_i4.stride(0), db_s.stride(0), N_BLOCKS=n_blocks, BLOCK_N=128)
            ci = torch.topk(out_sc, k=k).indices.cpu().numpy()
            t1 = time.perf_counter()
            pred = int(ci[int(np.argmax(db_ram[ci] @ qs_cpu[i]))])
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            s1_lats.append((t1 - t0) * 1e3); lats.append((t2 - t0) * 1e3)
            hits += int(pred == int(ref_top1[i]))
        res_k[f"k_{k}"] = {
            "stage1_plus_topk_med_ms": float(np.median(s1_lats)),
            "e2e_med_ms": float(np.median(lats)),
            "e2e_p95_ms": float(np.percentile(lats, 95)),
            "top1_acc_vs_fp32": hits / n_q,
        }
        r = res_k[f"k_{k}"]
        print(f"  N=10M k={k:2d} | stage1+topk={r['stage1_plus_topk_med_ms']:.3f}ms | e2e_med={r['e2e_med_ms']:.3f}ms p95={r['e2e_p95_ms']:.3f}ms | r@1={r['top1_acc_vs_fp32']:.4f}", flush=True)

    peak_mb = int(torch.cuda.max_memory_allocated()) / 1e6
    live_mb = (db_i4.nbytes + db_s.nbytes + db_in.nbytes) / 1e6
    del db_i4, db_s, db_in, out_sc, db_ram
    gc.collect(); torch.cuda.empty_cache()
    return {"N": N, "d": d, "gpu_index_MB": live_mb, "peak_vram_MB": peak_mb, "fp32_host_ram_GB": N * d * 4 / 1e9, "results": res_k}


# ---------------------------------------------------------------------------
# Q4: Structured conditions & qualifiers verifier (supported/contradicted/insufficient)
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Structured Conditions & Qualifiers Verifier (3-Way: Supported/Contradicted/Insufficient) ===", flush=True)
    ctx_re = re.compile(r"\b(in float32|in float64|at \d+\s*K|for D=\d+|under stiff gaps)\b", re.I)
    log_re = re.compile(r"\b(if\s+[^,]+|when\s+[^,]+|unless\s+[^,]+),\s*", re.I)
    syn_map = {"enhances": "improves", "elevates": "increases", "suppresses": "inhibits", "reduces": "decreases"}
    pass_re = re.compile(r"^(.+?)\s+is\s+(improved|increased|decreased|inhibited|enhanced|reduced)\s+by\s+(.+?)\.?$", re.I)
    act_re = re.compile(r"^(.+?)\s+(does not inhibit|improves|enhances|increases|elevates|decreases|reduces|inhibits|suppresses)\s+(.+?)\.?$", re.I)
    stem = {"improved": "improves", "enhanced": "improves", "increased": "increases", "decreased": "decreases", "inhibited": "inhibits", "reduced": "decreases"}

    def _parse(s: str) -> Optional[Dict[str, Any]]:
        s = s.strip().rstrip(".")
        dom_ctx = {m.group(1).lower() for m in ctx_re.finditer(s)}
        s_nc = ctx_re.sub("", s).strip(" ,")
        lm = log_re.match(s_nc)
        log_cond = lm.group(1).lower().strip() if lm else ""
        core = log_re.sub("", s_nc).strip(" ,")
        mp = pass_re.match(core)
        if mp:
            return {"s": mp.group(3).strip().lower(), "r": stem.get(mp.group(2).lower(), mp.group(2).lower()), "o": mp.group(1).strip().lower(), "log_cond": log_cond, "dom_ctx": dom_ctx}
        ma = act_re.match(core)
        if ma:
            return {"s": ma.group(1).strip().lower(), "r": syn_map.get(ma.group(2).lower(), ma.group(2).lower()), "o": ma.group(3).strip().lower(), "log_cond": log_cond, "dom_ctx": dom_ctx}
        return None

    ant = {"increases": "decreases", "decreases": "increases", "inhibits": "does not inhibit", "does not inhibit": "inhibits"}
    def _verify_3way(evidence: str, claim: str) -> str:
        pe, pc = _parse(evidence), _parse(claim)
        if pe is None or pc is None: return "insufficient"
        if pe["s"] != pc["s"] or pe["o"] != pc["o"]: return "insufficient"
        if pe["r"] == ant.get(pc["r"]): return "contradicted"
        if pe["r"] != pc["r"]: return "insufficient"
        # Logical condition MUST match; extra domain context allowed ONLY if non-conflicting
        if pe["log_cond"] != pc["log_cond"]: return "insufficient"
        if pe["dom_ctx"] and pc["dom_ctx"] and pe["dom_ctx"] != pc["dom_ctx"]: return "contradicted"
        return "supported"

    rng = np.random.default_rng(2604)
    ents = ["cayley clutch", "verlet solver", "triton kernel", "cusum detector", "int4 index", "fp32 rerank"]
    cases = []
    for _ in range(40):
        a, b = rng.choice(ents, size=2, replace=False)
        cases.append(("supported", f"{a} improves {b}.", f"In float64, {a} enhances {b}."))
        cases.append(("supported", f"{a} improves {b} in float64.", f"In float64, {b} is improved by {a}."))
        cases.append(("contradicted", f"{a} increases {b} in float64.", f"{a} increases {b} in float32."))
        cases.append(("contradicted", f"{a} increases {b} at 300 K.", f"{a} increases {b} at 4 K."))
        cases.append(("contradicted", f"{a} increases {b}.", f"{a} decreases {b}."))
        cases.append(("insufficient", f"If stiff, {a} improves {b}.", f"{a} improves {b}."))
        cases.append(("insufficient", f"When active, {a} inhibits {b}.", f"Unless damped, {a} inhibits {b}."))

    conf = {k: {"supported": 0, "contradicted": 0, "insufficient": 0} for k in ("supported", "contradicted", "insufficient")}
    ok = 0
    for gold, ev, cl in cases:
        pred = _verify_3way(ev, cl)
        conf[gold][pred] += 1
        ok += int(pred == gold)
    acc = ok / len(cases)
    print(f"  3-way accuracy: {ok}/{len(cases)} ({acc:.4f}) | confusion={conf}", flush=True)
    return {"n_cases": len(cases), "accuracy": acc, "confusion": conf}


# ---------------------------------------------------------------------------
# Q5: Causal predictive expert-weighting ensemble (Hedge, 30 seeds)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Causal Predictive Expert-Weighting Ensemble (30 Independent Seeds) ===", flush=True)
    dk, dv, B, T, Tw, Tshift = 16, 4, 32, 2560, 512, 1536
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    seeds = list(range(2650, 2680))
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    scenarios = [
        ("abrupt_clean", "abrupt", 0.0, "unsigned_cusum"),
        ("abrupt_corrupt_15pct", "abrupt", 0.15, "raw_adaptive"),
        ("corrupt_only_30pct", "none", 0.30, "hybrid_cusum_pal"),
        ("gradual_clean", "gradual", 0.0, "raw_adaptive"),
        ("unseen_gradual_corrupt15", "gradual", 0.15, "raw_adaptive"),
    ]

    def _feat(x):
        sv = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv, dim=-1)], dim=-1)

    out = {}
    for sname, drift_mode, p_corr, oracle_key in scenarios:
        per_seed = {m: [] for m in experts + ["hedge_ensemble"]}
        for seed in seeds:
            g = torch.Generator(device="cuda").manual_seed(seed)
            W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
            W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
            q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
            sq = _feat(q); q_base = q @ W1 + 2.0 * (q @ W2).square()
            with torch.no_grad():
                Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
                r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
                r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
                # Strictly causal exponentially discounted Hedge log-weights over the 4 experts (per batch item!)
                log_w = torch.zeros(B, len(experts), device="cuda")

                for t in range(1, T + 1):
                    kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                    base = kt @ W1 + 2.0 * (kt @ W2).square()
                    tgt = base.clone()
                    if drift_mode == "abrupt" and t > Tshift: tgt[:, :2] = -tgt[:, :2]
                    elif drift_mode == "gradual" and t > Tw:
                        tgt[:, :2] = max(-1.0, 1.0 - 2.0 * ((t - Tw) / (T - Tw))) * tgt[:, :2]
                    vt = tgt if p_corr == 0.0 else tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < p_corr).float())
                    sk = _feat(kt); eta_d = Df / (Df + t)

                    # Pre-update predictions for causal Hedge scoring
                    preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                    losses = torch.stack([(p - vt).square().mean(dim=-1) for p in preds], dim=-1)  # (B, 4)
                    log_w = 0.96 * log_w - 2.0 * losses
                    log_w = log_w - log_w.max(dim=-1, keepdim=True).values

                    # Expert updates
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

                q_tgt = q_base.clone()
                if drift_mode in ("abrupt", "gradual"): q_tgt[:, :2] = -q_tgt[:, :2]
                q_preds = torch.stack([torch.bmm(Ms[m], sq.unsqueeze(-1)).squeeze(-1) for m in experts], dim=1)  # (B, 4, dv)
                w = torch.softmax(log_w, dim=-1).unsqueeze(-1)  # (B, 4, 1)
                q_ens = (w * q_preds).sum(dim=1)
                for i, m in enumerate(experts):
                    per_seed[m].append(float(F.mse_loss(q_preds[:, i, :2], q_tgt[:, :2]).item()))
                per_seed["hedge_ensemble"].append(float(F.mse_loss(q_ens[:, :2], q_tgt[:, :2]).item()))
        means = {m: float(np.mean(per_seed[m])) for m in per_seed}
        # Paired bootstrap 95% CI: hedge_ensemble - raw_adaptive
        d = np.array(per_seed["hedge_ensemble"]) - np.array(per_seed["raw_adaptive"])
        rng = np.random.default_rng(2605)
        bs = [float(np.mean(d[rng.integers(0, len(d), size=len(d))])) for _ in range(1000)]
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        out[sname] = {"oracle_detector": oracle_key, "oracle_mse": means[oracle_key], "means": means, "hedge_minus_raw_ci95": ci, "per_seed": per_seed}
        print(f"  {sname:25s} | orig={means['orig_decay']:.3f} raw={means['raw_adaptive']:.3f} uns={means['unsigned_cusum']:.3f} hyb={means['hybrid_cusum_pal']:.3f} HEDGE={means['hedge_ensemble']:.3f} | oracle={means[oracle_key]:.3f} | d_raw={np.mean(d):+.3f}", flush=True)
    return {"n_seeds": len(seeds), "scenarios": out}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round26_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_fp64_isolation": run_q1(),
        "Q2_residual_aware_cov": run_q2(),
        "Q3_equal_data_10M_e2e": run_q3(),
        "Q4_structured_conditions_3way": run_q4(),
        "Q5_hedge_ensemble_30seeds": run_q5(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
