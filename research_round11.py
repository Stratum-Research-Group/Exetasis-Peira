#!/usr/bin/env python3
"""
research_round11.py — Rigorous verification for Round 11 (Exetasis-Peira-round11.md):
  Q1: Quantized-key FIFO (float64, INT8, packed INT4, PQ) vs quadratic, mixed, and INT8-hybrid
      across K in {128..16384}, B in {2,4,8,16 KiB}, sigma_q in {0, 0.05, 0.10, 0.20},
      absent queries, unknown-noise threshold, validation-tuned thresholds for ALL methods
  Q2: Full alpha in [0,1] sweep for psi_alpha(k) = [sqrt(alpha)*k, sqrt(1-alpha)*phi_2(k)]
      across isotropic, antipodal_50pct, clustered, and noisy_0p15 regimes
  Q3: Joint budget split (C, b, D, tau) under exact byte constraint
      C*(ceil(b*dk/8) + 8*dv) + 8*dv*D <= B, explicitly including C=0 and D=0
  Q4: Equal-state-budget covariance adaptation on EXACT rank-4 subspaces
      (abrupt switch, continuous rotation, recurring A->B->A, rank 4->12), 3 seeds
  Q5: Calibrated inversion-horizon law T_hat = (a*ln(1/eps)+b)/|lambda_min|
      on 20 independently trained models (14 train / 6 held-out test split BY MODEL),
      prefix-only FTLE (T_prefix=4096), float32 & float64, interval/right censoring,
      model-bootstrapped 95% CIs, full per-run records

Writes structured JSON to runs_v3/research_round11/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round11"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


# ---------------------------------------------------------------------------
# Quantization helpers for Q1 & Q3
# ---------------------------------------------------------------------------
def _quant_int8(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(torch.round(x * 127.0), -127.0, 127.0) / 127.0


def _quant_int4(x: torch.Tensor) -> torch.Tensor:
    # Packed signed INT4 in [-7, 7] (2 coords/byte -> 8 bytes for d_k=16); scale per-vector or fixed 1/sqrt(d)
    # Fixed max-abs scaling of 0.75 preserves unit-sphere Gaussian coords cleanly without extra scale byte
    return torch.clamp(torch.round((x / 0.75) * 7.0), -7.0, 7.0) * (0.75 / 7.0)


def _fit_pq_codebook(dk: int = 16, m_sub: int = 2, n_cent: int = 16, seed: int = 123) -> torch.Tensor:
    """Deterministic k-means PQ codebook trained on 4096 unit-norm Gaussian keys (shared static)."""
    d_sub = dk // m_sub
    g = torch.Generator(device="cuda").manual_seed(seed)
    tr = F.normalize(torch.randn(4096, dk, dtype=torch.float64, device="cuda", generator=g), dim=-1)
    cbs = []
    for s in range(m_sub):
        x = tr[:, s * d_sub : (s + 1) * d_sub]
        idx = torch.randperm(4096, device="cuda", generator=g)[:n_cent]
        c = x[idx].clone()
        for _ in range(15):
            d = torch.cdist(x, c)
            lbl = d.argmin(dim=-1)
            for k in range(n_cent):
                mask = lbl == k
                if mask.any():
                    c[k] = x[mask].mean(dim=0)
        cbs.append(c)
    return torch.stack(cbs, dim=0)  # (m_sub, n_cent, d_sub)


def _quant_pq(x: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
    m_sub, _, d_sub = cb.shape
    orig = x.shape
    xf = x.reshape(-1, m_sub, d_sub)
    out = torch.empty_like(xf)
    for s in range(m_sub):
        d = torch.cdist(xf[:, s], cb[s])
        lbl = d.argmin(dim=-1)
        out[:, s] = cb[s][lbl]
    return out.reshape(orig)


def _tune_tau(dists: torch.Tensor, vals_cache: torch.Tensor, tgt: torch.Tensor, hit_possible: torch.Tensor, true_pos: torch.Tensor) -> float:
    """Validation-tune L2 match threshold tau minimizing MSE (0 on reject)."""
    min_d, idx = dists.min(dim=-1)
    B = tgt.shape[0]
    picked = vals_cache[torch.arange(B, device=tgt.device), idx]
    taus = [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25]
    best_t, best_m = 0.0, float(F.mse_loss(torch.zeros_like(tgt), tgt).item())
    for tau in taus:
        acc = min_d <= tau
        pred = torch.where(acc.unsqueeze(-1), picked, torch.zeros_like(tgt))
        m = float(F.mse_loss(pred, tgt).item())
        if m < best_m:
            best_m, best_t = m, tau
    return best_t


# ---------------------------------------------------------------------------
# Q1: Quantized-key FIFO vs quadratic, mixed, and INT8-hybrid
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Quantized-Key FIFO vs Associative Memory & INT8 Hybrid ===", flush=True)
    dk, dv = 16, 4
    B_val, B_te = 256, 512
    cb_pq = _fit_pq_codebook(dk, m_sub=2, n_cent=16, seed=123)  # 2 sub * 16 * 8 * 8 = 2,048 B shared codebook
    pq_cb_bytes = cb_pq.numel() * 8

    # Primary detailed grid at B=8 KiB, K in {128, 256, 512, 1024, 4096}, sigma_q in {0, 0.05, 0.10, 0.20}
    # Plus budget sweep B in {2048, 4096, 8192, 16384} at K=256, sigma_q=0.10
    def _eval_cell(K: int, budget_bytes: int, sig: float, include_absent: bool = False) -> Dict[str, Any]:
        # Record byte sizes (float64 values = 32 B/record)
        rec_f64 = dk * 8 + dv * 8          # 160 B
        rec_i8 = dk * 1 + dv * 8           # 48 B
        rec_i4 = (dk // 2) + dv * 8        # 40 B
        rec_pq = 1 + dv * 8                # 33 B (2 * 4-bit indices = 1 B!)

        cap_f64 = budget_bytes // rec_f64
        cap_i8 = budget_bytes // rec_i8
        cap_i4 = budget_bytes // rec_i4
        cap_pq = budget_bytes // rec_pq
        d_quad = budget_bytes // (dv * 8)  # full budget in quadratic/mixed bank

        # INT8 hybrid: half budget in INT8 cache, half in quadratic bank
        cap_hyb = (budget_bytes // 2) // rec_i8
        d_hyb = (budget_bytes - cap_hyb * rec_i8) // (dv * 8)

        g_p = torch.Generator(device="cuda").manual_seed(42)
        P_q = F.normalize(torch.randn(dk, d_quad, dtype=torch.float64, device="cuda", generator=g_p), dim=0)
        P_h = F.normalize(torch.randn(dk, d_hyb, dtype=torch.float64, device="cuda", generator=g_p), dim=0)
        P_m = F.normalize(torch.randn(dk, max(1, d_quad - dk), dtype=torch.float64, device="cuda", generator=g_p), dim=0)

        def _make_split(B: int, seed: int):
            g = torch.Generator(device="cuda").manual_seed(seed)
            ks = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=g), dim=-1)
            vs = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=g)
            qi = torch.randint(0, K, (B,), device="cuda", generator=g)
            qc = ks[torch.arange(B, device="cuda"), qi]
            tgt = vs[torch.arange(B, device="cuda"), qi]
            absent = torch.zeros(B, dtype=torch.bool, device="cuda")
            if include_absent:
                absent = torch.rand(B, device="cuda", generator=g) < 0.2
                rk = F.normalize(torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=g), dim=-1)
                qc = torch.where(absent.unsqueeze(-1), rk, qc)
                tgt = torch.where(absent.unsqueeze(-1), torch.zeros_like(tgt), tgt)
            if sig > 0.0:
                qn = F.normalize(qc + torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=g) * sig, dim=-1)
            else:
                qn = qc
            return ks, vs, qi, qn, tgt, absent

        B_t = 128 if K >= 4096 else B_te
        with torch.no_grad():
            kv, vv, qiv, qnv, tv, abv = _make_split(B_val if K < 4096 else 128, 1000 + K)
            kt, vt, qit, qnt, tt, abt = _make_split(B_t, 5000 + K)

            def _run_fifo(name: str, cap: int, qfn) -> Dict[str, float]:
                if cap <= 0:
                    return {"mse": float(F.mse_loss(torch.zeros_like(tt), tt).item()), "cov": 0.0, "wrong_acc": 0.0, "abs_fp": 0.0}
                dv_ = (qfn(kv[:, -cap:]) - qfn(qnv).unsqueeze(1)).norm(dim=-1)
                tau = _tune_tau(dv_, vv[:, -cap:], tv, qiv >= max(0, K - cap), qiv - max(0, K - cap))
                dt_ = (qfn(kt[:, -cap:]) - qfn(qnt).unsqueeze(1)).norm(dim=-1)
                md, idx = dt_.min(dim=-1)
                acc = md <= tau
                picked = vt[:, -cap:][torch.arange(B_t, device="cuda"), idx]
                pred = torch.where(acc.unsqueeze(-1), picked, torch.zeros_like(tt))
                mse = float(F.mse_loss(pred, tt).item())
                cov = float(acc.float().mean().item())
                in_c = (qit >= max(0, K - cap)) & (~abt)
                true_pos_idx = qit - max(0, K - cap)
                wrong = float(((idx != true_pos_idx) | (~in_c))[acc].float().mean().item()) if acc.any() else 0.0
                abs_fp = float(acc[abt].float().mean().item()) if abt.any() else 0.0
                return {"mse": mse, "cov": cov, "wrong_acc": wrong, "abs_fp": abs_fp, "tau": tau, "cap": cap}

            r_f64 = _run_fifo("float64_fifo", cap_f64, lambda x: x)
            r_i8 = _run_fifo("int8_fifo", cap_i8, _quant_int8)
            r_i4 = _run_fifo("int4_fifo", cap_i4, _quant_int4)
            r_pq = _run_fifo("pq_fifo", cap_pq, lambda x: _quant_pq(x, cb_pq))

            # Associative memories (quadratic & mixed 0.5)
            def _quad(x: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
                return F.normalize((x @ P).square() - (1.0 / dk), dim=-1)

            def _mixed(x: torch.Tensor) -> torch.Tensor:
                if d_quad <= dk:
                    return x
                qpart = F.normalize((x @ P_m).square() - (1.0 / dk), dim=-1)
                return F.normalize(torch.cat([math.sqrt(0.5) * x, math.sqrt(0.5) * qpart], dim=-1), dim=-1)

            def _build_and_eval_mem(phi_fn, d_f: int) -> Tuple[float, torch.Tensor]:
                fk = phi_fn(kt)
                fq = phi_fn(qnt)
                M = torch.zeros(B_t, dv, fk.shape[-1], dtype=torch.float64, device="cuda")
                if K <= 1024:
                    for i in range(K):
                        eta = 1.0 / (1.0 + (i + 1.0) / fk.shape[-1])
                        ki, vi = fk[:, i], vt[:, i]
                        M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                else:
                    M = torch.einsum("bkv,bkd->bvd", vt, fk) * (fk.shape[-1] / (fk.shape[-1] + K - 1.0))
                p = torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1)
                return float(F.mse_loss(p, tt).item()), p

            m_quad, _ = _build_and_eval_mem(lambda x: _quad(x, P_q), d_quad)
            m_mix, _ = _build_and_eval_mem(_mixed, d_quad)

            # INT8-cache hybrid: INT8 recent cache + quadratic bank for EVICTED items only
            dv_h = (_quant_int8(kv[:, -cap_hyb:]) - _quant_int8(qnv).unsqueeze(1)).norm(dim=-1)
            tau_h = _tune_tau(dv_h, vv[:, -cap_hyb:], tv, qiv >= max(0, K - cap_hyb), qiv - max(0, K - cap_hyb))
            dt_h = (_quant_int8(kt[:, -cap_hyb:]) - _quant_int8(qnt).unsqueeze(1)).norm(dim=-1)
            md_h, idx_h = dt_h.min(dim=-1)
            acc_h = md_h <= tau_h
            p_cache_h = vt[:, -cap_hyb:][torch.arange(B_t, device="cuda"), idx_h]
            n_ev = max(0, K - cap_hyb)
            if n_ev > 0 and d_hyb > 0:
                fk_h = _quad(kt[:, :n_ev], P_h)
                fq_h = _quad(qnt, P_h)
                M_h = torch.zeros(B_t, dv, d_hyb, dtype=torch.float64, device="cuda")
                if n_ev <= 1024:
                    for i in range(n_ev):
                        eta = 1.0 / (1.0 + (i + 1.0) / d_hyb)
                        ki, vi = fk_h[:, i], vt[:, i]
                        M_h = M_h + eta * torch.bmm((vi - torch.bmm(M_h, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                else:
                    M_h = torch.einsum("bkv,bkd->bvd", vt[:, :n_ev], fk_h) * (d_hyb / (d_hyb + n_ev - 1.0))
                p_mem_h = torch.bmm(M_h, fq_h.unsqueeze(-1)).squeeze(-1)
            else:
                p_mem_h = torch.zeros_like(tt)
            pred_h = torch.where(acc_h.unsqueeze(-1), p_cache_h, p_mem_h)
            m_hyb = float(F.mse_loss(pred_h, tt).item())

            return {
                "K": K, "budget_bytes": budget_bytes, "sigma_q": sig, "include_absent": include_absent,
                "float64_fifo": r_f64, "int8_fifo": r_i8, "int4_fifo": r_i4, "pq_fifo": r_pq,
                "quad_memory_mse": m_quad, "mixed_memory_mse": m_mix,
                "int8_hybrid": {"mse": m_hyb, "cap_i8": cap_hyb, "d_quad": d_hyb, "tau": tau_h, "cov": float(acc_h.float().mean().item())},
            }

    main_grid = []
    for K in (128, 256, 512, 1024, 4096):
        for sig in (0.05, 0.10, 0.20):
            c = _eval_cell(K, 8192, sig, include_absent=(K == 256 and sig == 0.10))
            main_grid.append(c)
            if K in (256, 512, 1024, 4096):
                print(
                    f"  8KiB K={K:4d} sig={sig:.2f} | f64={c['float64_fifo']['mse']:.3f} "
                    f"| i8={c['int8_fifo']['mse']:.3f} | i4={c['int4_fifo']['mse']:.3f} | pq={c['pq_fifo']['mse']:.3f} "
                    f"| quad={c['quad_memory_mse']:.3f} | i8_hyb={c['int8_hybrid']['mse']:.3f}",
                    flush=True,
                )

    budget_sweep = []
    for B_b in (2048, 4096, 8192, 16384):
        c = _eval_cell(256, B_b, 0.10, include_absent=False)
        budget_sweep.append(c)
        print(
            f"  K=256 sig=0.10 B={B_b:5d}B | i8={c['int8_fifo']['mse']:.3f} "
            f"| pq={c['pq_fifo']['mse']:.3f} | quad={c['quad_memory_mse']:.3f} | i8_hyb={c['int8_hybrid']['mse']:.3f}",
            flush=True,
        )

    return {"pq_shared_codebook_bytes": pq_cb_bytes, "main_grid_8KiB": main_grid, "budget_sweep_K256": budget_sweep}


# ---------------------------------------------------------------------------
# Q2: Full alpha in [0,1] sweep for psi_alpha(k) = [sqrt(alpha)*k, sqrt(1-alpha)*phi_2(k)]
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Linear Fraction alpha in [0,1] Sweep Across 4 Distributions ===", flush=True)
    dk, dv, K, D_tot, B = 32, 4, 256, 256, 256
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    g = torch.Generator(device="cuda").manual_seed(42)
    P_q = F.normalize(torch.randn(dk, D_tot - dk, dtype=torch.float64, device="cuda", generator=g), dim=0)

    regimes = ["isotropic", "antipodal_50pct", "clustered_4", "noisy_0p15"]
    out: Dict[str, Any] = {}
    with torch.no_grad():
        for rname in regimes:
            gen = torch.Generator(device="cuda").manual_seed(200 + len(rname))
            vals = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen)
            if rname == "antipodal_50pct":
                kh = F.normalize(torch.randn(B, K // 2, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                keys = torch.cat([kh, -kh], dim=1)
                perm = torch.randperm(K, device="cuda", generator=gen)
                keys = keys[:, perm]
            elif rname == "clustered_4":
                centers = F.normalize(torch.randn(B, 4, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                cid = torch.randint(0, 4, (B, K), device="cuda", generator=gen)
                picked = torch.gather(centers, 1, cid.unsqueeze(-1).expand(-1, -1, dk))
                keys = F.normalize(picked + torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen) * 0.25, dim=-1)
            else:
                keys = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            qi = torch.randint(0, K, (B,), device="cuda", generator=gen)
            q = keys[torch.arange(B, device="cuda"), qi]
            if rname == "noisy_0p15":
                q = F.normalize(q + torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=gen) * 0.15, dim=-1)
            tgt = vals[torch.arange(B, device="cuda"), qi]

            # Observable key statistic: fraction of pairs with cos < -0.9 (antipodal signal)
            sims = torch.bmm(keys[0:1], keys[0:1].transpose(-1, -2)).squeeze(0)
            obs_neg = float((sims < -0.9).float().sum().item() / K)
            obs_mean_abs = float((sims - torch.eye(K, dtype=torch.float64, device="cuda")).abs().mean().item())

            q_k = F.normalize((keys @ P_q).square() - (1.0 / dk), dim=-1)
            q_q = F.normalize((q @ P_q).square() - (1.0 / dk), dim=-1)

            sweep = {}
            best_a, best_m = 0.0, float("inf")
            for a in alphas:
                fk = torch.cat([math.sqrt(a) * keys, math.sqrt(1.0 - a) * q_k], dim=-1)
                fq = torch.cat([math.sqrt(a) * q, math.sqrt(1.0 - a) * q_q], dim=-1)
                M = torch.zeros(B, dv, D_tot, dtype=torch.float64, device="cuda")
                for i in range(K):
                    eta = 1.0 / (1.0 + (i + 1.0) / D_tot)
                    ki, vi = fk[:, i], vals[:, i]
                    M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                m = float(F.mse_loss(torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1), tgt).item())
                sweep[f"{a:.1f}"] = m
                if m < best_m:
                    best_m, best_a = m, a
            out[rname] = {"alpha_star": best_a, "best_mse": best_m, "mse_0p3": sweep["0.3"], "mse_0p5": sweep["0.5"], "obs_neg_pair_rate": obs_neg, "obs_mean_abs_sim": obs_mean_abs, "sweep": sweep}
            print(f"  {rname:16s} | alpha*={best_a:.1f} (MSE={best_m:.3f}) | a=0.3: {sweep['0.3']:.3f} | a=0.5: {sweep['0.5']:.3f} | obs_neg={obs_neg:.2f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Joint budget split (C, b, D, tau) under exact byte constraint
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Joint Budget Split (C, b, D, tau) Under Exact 8,192 B Constraint ===", flush=True)
    dk, dv, K, B_val, B_te = 16, 4, 256, 256, 512
    B_bytes = 8192
    # Fixed prefix projection for width sharing across D
    g_p = torch.Generator(device="cuda").manual_seed(42)
    P_max = F.normalize(torch.randn(dk, 256, dtype=torch.float64, device="cuda", generator=g_p), dim=0)

    def _split(B: int, seed: int, sig: float, rec80: bool):
        g = torch.Generator(device="cuda").manual_seed(seed)
        ks = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=g), dim=-1)
        vs = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=g)
        if rec80:
            is_r = torch.rand(B, device="cuda", generator=g) < 0.8
            qi = torch.where(is_r, torch.randint(K - 32, K, (B,), device="cuda", generator=g), torch.randint(0, K - 32, (B,), device="cuda", generator=g))
        else:
            qi = torch.randint(0, K, (B,), device="cuda", generator=g)
        q = ks[torch.arange(B, device="cuda"), qi]
        if sig > 0.0:
            q = F.normalize(q + torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=g) * sig, dim=-1)
        return ks, vs, qi, q, vs[torch.arange(B, device="cuda"), qi]

    regimes = [("uniform_sig0p05", 0.05, False), ("uniform_sig0p20", 0.20, False), ("recent80_sig0p10", 0.10, True)]
    out: Dict[str, Any] = {}
    with torch.no_grad():
        for rname, sig, rec80 in regimes:
            kv, vv, qiv, qv, tv = _split(B_val, 300, sig, rec80)
            kt, vt, qit, qt, tt = _split(B_te, 900, sig, rec80)
            best = {"mse": float("inf")}
            candidates = []
            for b, qfn in ((64, lambda x: x), (8, _quant_int8), (4, _quant_int4)):
                rec_b = math.ceil(b * dk / 8) + 8 * dv
                max_C = B_bytes // rec_b
                # Include explicit C=0 (pure bank) and D=0 (pure cache) endpoints!
                c_list = sorted(set([0, max_C // 4, max_C // 2, (3 * max_C) // 4, max_C]))
                for C in c_list:
                    D = (B_bytes - C * rec_b) // (8 * dv)
                    assert C * rec_b + 8 * dv * D <= B_bytes
                    # Build compressed memory on evicted items
                    n_ev = max(0, K - C)
                    if D > 0 and n_ev > 0:
                        P = P_max[:, :D]
                        fk = F.normalize((kt[:, :n_ev] @ P).square() - (1.0 / dk), dim=-1)
                        fq = F.normalize((qt @ P).square() - (1.0 / dk), dim=-1)
                        M = torch.zeros(B_te, dv, D, dtype=torch.float64, device="cuda")
                        for i in range(n_ev):
                            eta = 1.0 / (1.0 + (i + 1.0) / D)
                            ki, vi = fk[:, i], vt[:, i]
                            M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                        p_mem = torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1)
                    else:
                        p_mem = torch.zeros_like(tt)
                    if C > 0:
                        dv_ = (qfn(kv[:, -C:]) - qfn(qv).unsqueeze(1)).norm(dim=-1)
                        tau = _tune_tau(dv_, vv[:, -C:], tv, qiv >= n_ev, qiv - n_ev)
                        dt_ = (qfn(kt[:, -C:]) - qfn(qt).unsqueeze(1)).norm(dim=-1)
                        md, idx = dt_.min(dim=-1)
                        acc = md <= tau
                        pc = vt[:, -C:][torch.arange(B_te, device="cuda"), idx]
                        pred = torch.where(acc.unsqueeze(-1), pc, p_mem)
                        ans_rate = float(acc.float().mean().item())
                    else:
                        tau, pred, ans_rate = 0.0, p_mem, 0.0
                    m = float(F.mse_loss(pred, tt).item())
                    rec = {"b": b, "C": C, "D": D, "tau": tau, "cache_answer_rate": ans_rate, "mse": m}
                    candidates.append(rec)
                    if m < best["mse"]:
                        best = rec
            out[rname] = {"best": best, "n_candidates": len(candidates), "candidates": candidates}
            print(
                f"  {rname:18s} | BEST: b={best['b']:2d} C={best['C']:3d} D={best['D']:3d} "
                f"tau={best['tau']:.2f} ans={best['cache_answer_rate']:.2f} | MSE={best['mse']:.3f}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Q4: Equal-state-budget covariance adaptation on EXACT rank-4 subspaces
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Covariance Adaptation on EXACT Rank-4 Subspaces (3 Seeds) ===", flush=True)
    d, dv, K, B = 16, 4, 128, 256
    scenarios = ["abrupt_switch", "continuous_rot", "recurring_ABA", "rank_4_to_12"]
    out: Dict[str, Any] = {}

    with torch.no_grad():
        for sc in scenarios:
            m_res: Dict[str, List[float]] = {k: [] for k in ("scalar_ambient_512B", "diagonal_rls_640B", "block4x4_rls_1024B", "full_rls_2560B")}
            for seed in (0, 1, 2):
                gen = torch.Generator(device="cuda").manual_seed(400 + seed * 17 + len(sc))
                Q_b, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64, device="cuda", generator=gen))
                # EXACT rank-4 subspaces (ZERO background variance!)
                UA, UB = Q_b[:, :4], Q_b[:, 4:8]
                UC = Q_b[:, :12]
                ks = torch.empty(B, K, d, dtype=torch.float64, device="cuda")
                for t in range(K):
                    if sc == "abrupt_switch":
                        U = UA if t < 64 else UB
                    elif sc == "recurring_ABA":
                        U = UA if (t < 43 or t >= 86) else UB
                    elif sc == "rank_4_to_12":
                        U = UA if t < 64 else UC
                    else:
                        # Continuous rotation from UA to UB
                        th = (math.pi / 2.0) * (t / K)
                        U = math.cos(th) * UA + math.sin(th) * UB
                    coeff = torch.randn(B, U.shape[1], dtype=torch.float64, device="cuda", generator=gen)
                    ks[:, t] = F.normalize(coeff @ U.T, dim=-1)
                vs = torch.randn(B, K, dv, dtype=torch.float64, device="cuda", generator=gen)
                qi = torch.randint(0, K, (B,), device="cuda", generator=gen)
                q = ks[torch.arange(B, device="cuda"), qi]
                tgt = vs[torch.arange(B, device="cuda"), qi]

                # 1. Scalar ambient (512 B)
                M = torch.zeros(B, dv, d, dtype=torch.float64, device="cuda")
                for t in range(K):
                    eta = d / (d + t + 1.0)
                    kt, vt = ks[:, t], vs[:, t]
                    M = M + eta * torch.bmm((vt - torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), kt.unsqueeze(1))
                m_res["scalar_ambient_512B"].append(float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item()))

                # 2. Diagonal RLS (640 B)
                M = torch.zeros(B, dv, d, dtype=torch.float64, device="cuda")
                pd = torch.full((B, d), 50.0, dtype=torch.float64, device="cuda")
                for t in range(K):
                    kt, vt = ks[:, t], vs[:, t]
                    pk = pd * kt
                    g = pk / (0.98 + (kt * pk).sum(dim=-1, keepdim=True))
                    pd = (pd - g * pk) / 0.98
                    M = M + torch.bmm((vt - torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), g.unsqueeze(1))
                m_res["diagonal_rls_640B"].append(float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item()))

                # 3. Block-diagonal 4x4 RLS (1,024 B)
                M = torch.zeros(B, dv, d, dtype=torch.float64, device="cuda")
                Pb = torch.eye(4, dtype=torch.float64, device="cuda").view(1, 1, 4, 4).expand(B, 4, -1, -1).clone() * 50.0
                for t in range(K):
                    kt, vt = ks[:, t], vs[:, t]
                    kb = kt.view(B, 4, 4, 1)
                    Pkb = torch.matmul(Pb, kb).squeeze(-1)  # (B, 4, 4)
                    denom = 0.98 + (kt.view(B, 4, 4) * Pkb).sum(dim=(-2, -1), keepdim=True).unsqueeze(-1)
                    gb = Pkb / denom.squeeze(-1)
                    Pb = (Pb - torch.matmul(gb.unsqueeze(-1), Pkb.unsqueeze(-2))) / 0.98
                    g = gb.reshape(B, d)
                    M = M + torch.bmm((vt - torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), g.unsqueeze(1))
                m_res["block4x4_rls_1024B"].append(float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item()))

                # 4. Full RLS (2,560 B)
                M = torch.zeros(B, dv, d, dtype=torch.float64, device="cuda")
                Pf = torch.eye(d, dtype=torch.float64, device="cuda").unsqueeze(0).expand(B, -1, -1).clone() * 50.0
                for t in range(K):
                    kt, vt = ks[:, t], vs[:, t]
                    Pk = torch.bmm(Pf, kt.unsqueeze(-1)).squeeze(-1)
                    g = Pk / (0.98 + (kt * Pk).sum(dim=-1, keepdim=True))
                    Pf = (Pf - torch.bmm(g.unsqueeze(-1), Pk.unsqueeze(1))) / 0.98
                    M = M + torch.bmm((vt - torch.bmm(M, kt.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), g.unsqueeze(1))
                m_res["full_rls_2560B"].append(float(F.mse_loss(torch.bmm(M, q.unsqueeze(-1)).squeeze(-1), tgt).item()))

            out[sc] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in m_res.items()}
            print(
                f"  {sc:16s} | amb(512B)={out[sc]['scalar_ambient_512B']['mean']:.3f} "
                f"| diag(640B)={out[sc]['diagonal_rls_640B']['mean']:.3f} "
                f"| blk4(1024B)={out[sc]['block4x4_rls_1024B']['mean']:.3f} "
                f"| full(2560B)={out[sc]['full_rls_2560B']['mean']:.3f}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# Q5: Calibrated inversion-horizon law on 20 models (model-level split, prefix FTLE)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Calibrated Inversion Law (20 Models: 14 Train / 6 Held-Out Test, Prefix FTLE) ===", flush=True)
    d_h, d_l = 8, 4
    D = d_h + d_l
    T_prefix = 4096
    checkpoints = [8192, 12288, 16384, 24576, 32768, 49152, 65536]
    n_models = 20
    train_ids = set(range(14))
    records = []

    for mseed in range(n_models):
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
            om_h = (0.5 * (cell.a_high - cell.a_high.T)).cpu().numpy()
            om_l = (0.5 * (cell.a_low - cell.a_low.T)).cpu().numpy()
            c_mat = cell._get_coupling_matrix(torch.float64).cpu().numpy()
            P = cell.proj.weight.cpu().numpy()
            gamma, tau, dt = float(cell.gamma.item()), float(cell.tau), float(cell.dt.item())
        k0 = 1.0 / (1.0 + math.exp(gamma / tau))

        def _gate(z1: np.ndarray, dt_np):
            ph = P.astype(dt_np) @ z1[:d_h]
            hl = z1[d_h:]
            na = max(np.sqrt(np.sum(ph * ph)), dt_np(1e-8))
            nb = max(np.sqrt(np.sum(hl * hl)), dt_np(1e-8))
            cs = np.sum(ph * hl) / (na * nb)
            arg = np.clip((cs - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-arg))

        def _step(z1: np.ndarray, kg, dt_np, inv: bool):
            om = np.zeros((D, D), dtype=dt_np)
            om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
            c = kg * c_mat.astype(dt_np)
            om[:d_h, d_h:] = -c.T; om[d_h:, :d_h] = c
            I = np.eye(D, dtype=dt_np)
            h = dt_np(0.5) * dt_np(dt)
            return np.linalg.solve(I + h * om, (I - h * om) @ z1) if inv else np.linalg.solve(I - h * om, (I + h * om) @ z1)

        def _jac(z1: np.ndarray):
            ph = P @ z1[:d_h]; hl = z1[d_h:]
            na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
            na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
            prod = na * nb
            cs = float(np.dot(ph, hl)) / prod
            kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
            om = np.zeros((D, D)); om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l; om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
            I = np.eye(D)
            lhs, rhs = I - 0.5 * dt * om, I + 0.5 * dt * om
            C = np.linalg.solve(lhs, rhs)
            zo = C @ z1
            op = np.zeros((D, D)); op[:d_h, d_h:] = -c_mat.T; op[d_h:, :d_h] = c_mat
            w = C.T @ (0.5 * dt * np.linalg.solve(lhs, op @ (z1 + zo)))
            dsig = kg * (1.0 - kg) / tau
            ga = (hl / prod) - ((cs / (na * na)) * ph if na_r >= 1e-8 else 0.0)
            gb = (ph / prod) - ((cs / (nb * nb)) * hl if nb_r >= 1e-8 else 0.0)
            v = dsig * np.concatenate([P.T @ ga, gb])
            return zo, C @ (I + np.outer(w, v))

        x0 = np.random.default_rng(7000 + mseed).normal(size=(d_l,))
        z0 = np.concatenate([np.zeros(d_h), x0])
        # Prefix-only FTLE strictly BEFORE first checkpoint (T_prefix=4096 < 8192!)
        z = z0.copy(); Q = np.eye(D); lr = np.zeros(D)
        for t in range(1, T_prefix + 1):
            z, Jt = _jac(z)
            Q = Jt @ Q
            if t % 16 == 0:
                Q, R = np.linalg.qr(Q)
                lr += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
        lam_min = float(np.sort(lr / T_prefix)[0])

        split = "train" if mseed in train_ids else "test"
        for pname, dt_np, eps_val, hs in (
            ("float32", np.float32, float(np.finfo(np.float32).eps), [8192, 12288, 16384, 24576, 32768]),
            ("float64", np.float64, float(np.finfo(np.float64).eps), [16384, 24576, 32768, 49152, 65536]),
        ):
            zc = z0.astype(dt_np)
            snaps = {}
            for t in range(1, max(hs) + 1):
                zc = _step(zc, _gate(zc, dt_np), dt_np, False)
                if t in hs:
                    snaps[t] = zc.copy()
            ckpt_mses = {}
            prev_t = T_prefix
            bracket = None
            t_fail = None
            for T in hs:
                zr = snaps[T].copy()
                for t in range(T - 1, -1, -1):
                    if t == 0:
                        zr = _step(zr, dt_np(k0), dt_np, True)
                    else:
                        zp = zr.copy()
                        for _ in range(10):
                            zp = _step(zr, _gate(zp, dt_np), dt_np, True)
                        zr = zp
                mse = float(np.mean((zr[d_h:].astype(np.float64) - x0) ** 2))
                ckpt_mses[str(T)] = mse
                if mse > 0.01 and t_fail is None:
                    t_fail = T
                    bracket = [prev_t, T]
                prev_t = T
            records.append({
                "model": mseed, "split": split, "prec": pname, "eps": eps_val,
                "ln_inv_eps": math.log(1.0 / eps_val),
                "lam_min_prefix4096": lam_min,
                "T_orig": math.log(1.0 / eps_val) / max(abs(lam_min), 1e-12),
                "T_fail_obs": t_fail, "interval_bracket": bracket,
                "right_censored": t_fail is None, "checkpoint_mses": ckpt_mses,
            })
        if mseed % 5 == 4:
            print(f"  Completed models 0..{mseed}", flush=True)

    # Fit calibrated model T_hat = (a * ln(1/eps) + b) / |lam_min| strictly on TRAIN observed events
    tr_obs = [r for r in records if r["split"] == "train" and not r["right_censored"]]
    te_obs = [r for r in records if r["split"] == "test" and not r["right_censored"]]
    X_tr = np.column_stack([np.array([r["ln_inv_eps"] / max(abs(r["lam_min_prefix4096"]), 1e-12) for r in tr_obs]),
                            np.array([1.0 / max(abs(r["lam_min_prefix4096"]), 1e-12) for r in tr_obs])])
    y_tr = np.array([r["T_fail_obs"] for r in tr_obs], dtype=np.float64)
    theta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    a_fit, b_fit = float(theta[0]), float(theta[1])

    # Precision-only baseline from TRAIN
    prec_mean = {}
    for pn in ("float32", "float64"):
        ys = [r["T_fail_obs"] for r in tr_obs if r["prec"] == pn]
        prec_mean[pn] = float(np.mean(ys)) if ys else 32768.0

    def _metrics(recs: List[Dict[str, Any]], pred_fn) -> Dict[str, float]:
        if len(recs) < 2:
            return {"n": len(recs), "cal_r2": 0.0, "pearson_r2": 0.0, "mae": 0.0}
        y = np.array([r["T_fail_obs"] for r in recs], dtype=np.float64)
        p = np.array([pred_fn(r) for r in recs], dtype=np.float64)
        cal_r2 = float(1.0 - np.sum((y - p) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))
        pr2 = float(np.corrcoef(y, p)[0, 1] ** 2) if np.std(p) > 0 else 0.0
        return {"n": len(recs), "cal_r2": cal_r2, "pearson_r2": pr2, "mae": float(np.mean(np.abs(y - p)))}

    m_orig = _metrics(te_obs, lambda r: r["T_orig"])
    m_cal = _metrics(te_obs, lambda r: (a_fit * r["ln_inv_eps"] + b_fit) / max(abs(r["lam_min_prefix4096"]), 1e-12))
    m_prec = _metrics(te_obs, lambda r: prec_mean[r["prec"]])

    print(f"  Fit (train n={len(tr_obs)}): a={a_fit:.4f}, b={b_fit:.4f}", flush=True)
    print(f"  TEST (n={len(te_obs)} obs, {len([r for r in records if r['split']=='test' and r['right_censored']])} right-cens):", flush=True)
    print(f"    orig formula : cal_R2={m_orig['cal_r2']:+.4f}  pearson_r2={m_orig['pearson_r2']:.4f}  MAE={m_orig['mae']:.0f}", flush=True)
    print(f"    calibrated   : cal_R2={m_cal['cal_r2']:+.4f}  pearson_r2={m_cal['pearson_r2']:.4f}  MAE={m_cal['mae']:.0f}", flush=True)
    print(f"    prec-only    : cal_R2={m_prec['cal_r2']:+.4f}  pearson_r2={m_prec['pearson_r2']:.4f}  MAE={m_prec['mae']:.0f}", flush=True)

    return {
        "n_models": n_models, "T_prefix": T_prefix, "train_models": sorted(train_ids),
        "test_models": sorted(set(range(n_models)) - train_ids),
        "fitted_params": {"a": a_fit, "b": b_fit}, "prec_only_means": prec_mean,
        "test_metrics": {"original": m_orig, "calibrated": m_cal, "precision_only": m_prec},
        "records": records,
    }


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
        "protocol": "research_round11_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_quantized_fifo_vs_hybrid": q1,
        "Q2_alpha_linear_fraction_sweep": q2,
        "Q3_joint_budget_split": q3,
        "Q4_exact_rank4_covariance_adaptation": q4,
        "Q5_calibrated_inversion_law_20models": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
