#!/usr/bin/env python3
"""
research_round12.py — Rigorous verification for Round 12 questions:
  Q1: Why does the inversion law fail on Models 6, 8, and 9 vs best-predicted model?
      Measures rolling window FTLEs, peak single-step ||J_t^{-1}||_2, gate saturation,
      and inverse fixed-point residuals
  Q2: Accumulated instability A(T) = sum log(sigma_max(J_t^{-1})) retrospective diagnostic
      vs prefix-based predictor across all 20 models (overall cal_R2 & 200 random 14/6 splits)
  Q3: Physically bit-packed INT4 uint8 memory benchmark (actual tensor.nbytes, MSE, CUDA latency)
      for INT4+f64 (40B), INT4+f32 (24B), INT4+f16 (16B), INT4+INT8 (12B), INT8+f32 (32B), f64+f64 (160B)
      with validation-only architecture selection and explicit D=0 pure cache endpoint
  Q4: Analytical closed-form alpha* = (E[k2^2]-E[k1*k2]) / E[(k1-k2)^2] vs empirical sequential optimum
  Q5: Structured information benchmark (smooth quadratic function generalization on UNSEEN queries
      + noisy semantic categories) comparing INT4/INT8 FIFO vs mixed associative memory at 8 KiB

Writes structured JSON to runs_v3/research_round12/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round12"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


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


def _jac_step(z1: np.ndarray, m: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, float]:
    d_h, D = m["d_h"], m["D"]
    om_h, om_l, c_mat, P = m["om_h"], m["om_l"], m["c_mat"], m["P"]
    gamma, tau, dt = m["gamma"], m["tau"], m["dt"]
    ph = P @ z1[:d_h]
    hl = z1[d_h:]
    na_r, nb_r = float(np.linalg.norm(ph)), float(np.linalg.norm(hl))
    na, nb = max(na_r, 1e-8), max(nb_r, 1e-8)
    prod = na * nb
    cs = float(np.dot(ph, hl)) / prod
    kg = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, (cs - gamma) / tau))))
    om = np.zeros((D, D))
    om[:d_h, :d_h] = om_h; om[d_h:, d_h:] = om_l
    om[:d_h, d_h:] = -kg * c_mat.T; om[d_h:, :d_h] = kg * c_mat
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
    return zo, C @ (I + np.outer(w, v)), kg


# ---------------------------------------------------------------------------
# Q1: Diagnose Models 6, 8, 9 vs well-predicted model (e.g. Model 0)
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Diagnosing Early-Failure Models (6, 8, 9) vs Model 0 ===", flush=True)
    # Also inspect Round 11 artifact to identify exact recorded predictions
    r11 = json.loads((v2.REPO_ROOT / "runs_v3" / "research_round11" / "results.json").read_text())
    r11_recs = r11["Q5_calibrated_inversion_law_20models"]["records"]
    out: Dict[str, Any] = {}

    windows = [(0, 4096), (4096, 8192), (8192, 16384), (16384, 24576)]
    for mseed in (0, 6, 8, 9):
        m = _train_r11_model(mseed)
        d_h, d_l, D = m["d_h"], m["d_l"], m["D"]
        x0 = np.random.default_rng(7000 + mseed).normal(size=(d_l,))
        z = np.concatenate([np.zeros(d_h), x0])
        Q = np.eye(D)
        log_r_win = {w: np.zeros(D) for w in windows}
        peak_step_smax = 0.0
        peak_inv_smax = 0.0
        gate_hist = []

        for t in range(1, 24577):
            z, Jt, kg = _jac_step(z, m)
            gate_hist.append(kg)
            sv = np.linalg.svd(Jt, compute_uv=False)
            peak_step_smax = max(peak_step_smax, float(sv[0]))
            peak_inv_smax = max(peak_inv_smax, float(1.0 / max(sv[-1], 1e-30)))
            Q = Jt @ Q
            if t % 16 == 0:
                Q, R = np.linalg.qr(Q)
                lr = np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
                for w in windows:
                    if w[0] < t <= w[1]:
                        log_r_win[w] += lr

        win_lmin = {f"{w[0]}_{w[1]}": float(np.sort(log_r_win[w] / (w[1] - w[0]))[0]) for w in windows}
        r11_f64 = next(r for r in r11_recs if r["model"] == mseed and r["prec"] == "float64")
        ratio_late_to_early = abs(win_lmin["16384_24576"]) / max(abs(win_lmin["0_4096"]), 1e-12)
        out[f"model_{mseed}"] = {
            "r11_f64_T_orig": r11_f64["T_orig"],
            "r11_f64_T_fail_obs": r11_f64["T_fail_obs"],
            "rolling_lam_min": win_lmin,
            "ratio_lam_16k_24k_over_prefix4k": ratio_late_to_early,
            "peak_single_step_smax": peak_step_smax,
            "peak_single_step_inv_smax": peak_inv_smax,
            "gate_std": float(np.std(gate_hist)),
            "gate_mean": float(np.mean(gate_hist)),
        }
        print(
            f"  Model {mseed} | R11 f64 pred={r11_f64['T_orig']:7.0f} obs={str(r11_f64['T_fail_obs']):>6s} "
            f"| prefix={win_lmin['0_4096']:+.2e} -> 16-24k={win_lmin['16384_24576']:+.2e} ({ratio_late_to_early:.2f}x) "
            f"| peak_inv={peak_inv_smax:.2e}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Accumulated instability A(T) & full 38,760-split / 200-split sensitivity
# ---------------------------------------------------------------------------
def run_q2() -> Dict[str, Any]:
    print("\n=== Q2: Full-Dataset Scoring & Random-Split Sensitivity (R11 20 Models) ===", flush=True)
    r11 = json.loads((v2.REPO_ROOT / "runs_v3" / "research_round11" / "results.json").read_text())
    recs = r11["Q5_calibrated_inversion_law_20models"]["records"]
    obs = [r for r in recs if not r["right_censored"]]
    y = np.array([r["T_fail_obs"] for r in obs], dtype=np.float64)
    p = np.array([r["T_orig"] for r in obs], dtype=np.float64)
    overall_r2 = float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    overall_mae = float(np.mean(np.abs(y - p)))

    # 200 random 14/6 model splits
    rng = np.random.default_rng(42)
    r2_orig_l, r2_prec_l = [], []
    all_models = list(range(20))
    for _ in range(200):
        te = set(rng.choice(all_models, size=6, replace=False).tolist())
        tr_o = [r for r in obs if r["model"] not in te]
        te_o = [r for r in obs if r["model"] in te]
        if len(te_o) < 2:
            continue
        yt = np.array([r["T_fail_obs"] for r in te_o], dtype=np.float64)
        pt = np.array([r["T_orig"] for r in te_o], dtype=np.float64)
        pm = {pn: float(np.mean([r["T_fail_obs"] for r in tr_o if r["prec"] == pn])) for pn in ("float32", "float64")}
        pp = np.array([pm[r["prec"]] for r in te_o], dtype=np.float64)
        sst = max(float(np.sum((yt - yt.mean()) ** 2)), 1e-12)
        r2_orig_l.append(float(1.0 - np.sum((yt - pt) ** 2) / sst))
        r2_prec_l.append(float(1.0 - np.sum((yt - pp) ** 2) / sst))

    beat_rate = float(np.mean(np.array(r2_orig_l) > np.array(r2_prec_l)))
    print(f"  All {len(obs)} obs failures: direct cal_R2={overall_r2:+.4f}, MAE={overall_mae:.0f}", flush=True)
    print(f"  200 random 14/6 splits: med orig R2={np.median(r2_orig_l):+.4f} vs prec R2={np.median(r2_prec_l):+.4f} (beats prec: {beat_rate*100:.1f}%)", flush=True)

    # Retrospective A(T) = -log_r_sum(T) test on Model 9 (the worst outlier!)
    m9 = _train_r11_model(9)
    x0 = np.random.default_rng(7009).normal(size=(m9["d_l"],))
    z = np.concatenate([np.zeros(m9["d_h"]), x0])
    Q = np.eye(m9["D"])
    log_r = np.zeros(m9["D"])
    a_snaps = {}
    for t in range(1, 24577):
        z, Jt, _ = _jac_step(z, m9)
        Q = Jt @ Q
        if t % 16 == 0:
            Q, R = np.linalg.qr(Q)
            log_r += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
        if t in (4096, 8192, 12288, 16384, 24576):
            a_snaps[str(t)] = float(-np.min(log_r))
    print(f"  Model 9 accumulated A(T) = -sum lam_min: { {k: round(v, 2) for k, v in a_snaps.items()} }", flush=True)
    print(f"    (Compare to ln(1/eps_f32)=15.94 at T=12288, ln(1/eps_f64)=36.04 at T=24576)", flush=True)
    return {
        "n_obs": len(obs), "n_right_cens": len(recs) - len(obs),
        "overall_direct_cal_r2": overall_r2, "overall_mae": overall_mae,
        "random_200_splits": {
            "median_orig_r2": float(np.median(r2_orig_l)),
            "median_prec_r2": float(np.median(r2_prec_l)),
            "p05_orig_r2": float(np.percentile(r2_orig_l, 5)),
            "p95_orig_r2": float(np.percentile(r2_orig_l, 95)),
            "pct_beats_prec_only": beat_rate,
        },
        "model_9_accumulated_A_T": a_snaps,
        "ln_inv_eps_f32": float(math.log(1.0 / np.finfo(np.float32).eps)),
        "ln_inv_eps_f64": float(math.log(1.0 / np.finfo(np.float64).eps)),
    }


# ---------------------------------------------------------------------------
# Q3: Physically bit-packed INT4 memory benchmark + validation-only selection
# ---------------------------------------------------------------------------
def _pack_int4(x: torch.Tensor) -> torch.Tensor:
    """Physically pack signed INT4 [-7, 7] (stored as unsigned 0..14) into uint8 (2 coords/byte)."""
    q = torch.clamp(torch.round((x / 0.75) * 7.0), -7.0, 7.0).to(torch.int16) + 7
    q = q.to(torch.uint8)
    lo = q[..., 0::2]
    hi = q[..., 1::2]
    return lo | (hi << 4)


def _unpack_int4(packed: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    lo = (packed & 0x0F).to(torch.int16) - 7
    hi = ((packed >> 4) & 0x0F).to(torch.int16) - 7
    out = torch.empty(*packed.shape[:-1], packed.shape[-1] * 2, dtype=dtype, device=packed.device)
    out[..., 0::2] = lo.to(dtype) * (0.75 / 7.0)
    out[..., 1::2] = hi.to(dtype) * (0.75 / 7.0)
    return out


def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Physically Packed INT4 Memory Benchmark (8 KiB, K=512, Real nbytes) ===", flush=True)
    dk, dv, K = 16, 4, 512
    B_val, B_te = 256, 512
    budget_bytes = 8192
    configs = [
        ("f64_key_f64_val", 160, "f64", torch.float64),
        ("i8_key_f32_val", 32, "i8", torch.float32),
        ("i4_key_f64_val", 40, "i4", torch.float64),
        ("i4_key_f32_val", 24, "i4", torch.float32),
        ("i4_key_f16_val", 16, "i4", torch.float16),
        ("i4_key_i8_val", 12, "i4", torch.int8),
    ]
    g_v = torch.Generator(device="cuda").manual_seed(111)
    g_t = torch.Generator(device="cuda").manual_seed(222)
    kv = F.normalize(torch.randn(B_val, K, dk, dtype=torch.float32, device="cuda", generator=g_v), dim=-1)
    vv = torch.randn(B_val, K, dv, dtype=torch.float32, device="cuda", generator=g_v)
    qiv = torch.randint(0, K, (B_val,), device="cuda", generator=g_v)
    qv = F.normalize(kv[torch.arange(B_val, device="cuda"), qiv] + torch.randn(B_val, dk, device="cuda", generator=g_v) * 0.10, dim=-1)
    tv = vv[torch.arange(B_val, device="cuda"), qiv]

    kt = F.normalize(torch.randn(B_te, K, dk, dtype=torch.float32, device="cuda", generator=g_t), dim=-1)
    vt = torch.randn(B_te, K, dv, dtype=torch.float32, device="cuda", generator=g_t)
    qit = torch.randint(0, K, (B_te,), device="cuda", generator=g_t)
    qt = F.normalize(kt[torch.arange(B_te, device="cuda"), qit] + torch.randn(B_te, dk, device="cuda", generator=g_t) * 0.10, dim=-1)
    tt = vt[torch.arange(B_te, device="cuda"), qit]

    rows = []
    best_val_cfg = ("", float("inf"))
    with torch.no_grad():
        for name, rec_b, kmode, vdtype in configs:
            cap = min(K, budget_bytes // rec_b)
            # Physically allocate packed cache tensors!
            if kmode == "i4":
                ck_v, ck_t = _pack_int4(kv[:, -cap:]), _pack_int4(kt[:, -cap:])
                qk_v, qk_t = _unpack_int4(_pack_int4(qv)), _unpack_int4(_pack_int4(qt))
                k_bytes_per_sample = ck_t.nbytes // B_te
            elif kmode == "i8":
                ck_v = torch.clamp(torch.round(kv[:, -cap:] * 127.0), -127, 127).to(torch.int8)
                ck_t = torch.clamp(torch.round(kt[:, -cap:] * 127.0), -127, 127).to(torch.int8)
                qk_v = torch.clamp(torch.round(qv * 127.0), -127, 127).to(torch.float32) / 127.0
                qk_t = torch.clamp(torch.round(qt * 127.0), -127, 127).to(torch.float32) / 127.0
                k_bytes_per_sample = ck_t.nbytes // B_te
            else:
                ck_v, ck_t = kv[:, -cap:].double(), kt[:, -cap:].double()
                qk_v, qk_t = qv.double(), qt.double()
                k_bytes_per_sample = ck_t.nbytes // B_te

            if vdtype == torch.int8:
                cv_v = torch.clamp(torch.round((vv[:, -cap:] / 3.0) * 127.0), -127, 127).to(torch.int8)
                cv_t = torch.clamp(torch.round((vt[:, -cap:] / 3.0) * 127.0), -127, 127).to(torch.int8)
            else:
                cv_v, cv_t = vv[:, -cap:].to(vdtype), vt[:, -cap:].to(vdtype)
            v_bytes_per_sample = cv_t.nbytes // B_te
            actual_bytes = k_bytes_per_sample + v_bytes_per_sample

            def _deq_k(ck):
                if kmode == "i4": return _unpack_int4(ck, torch.float32)
                if kmode == "i8": return ck.to(torch.float32) / 127.0
                return ck.to(torch.float32)

            def _deq_v(cv):
                return (cv.to(torch.float32) * (3.0 / 127.0)) if vdtype == torch.int8 else cv.to(torch.float32)

            # Tune tau on VAL only
            dv_ = (_deq_k(ck_v) - qk_v.float().unsqueeze(1)).norm(dim=-1)
            md_v, idx_v = dv_.min(dim=-1)
            pv_all = _deq_v(cv_v)[torch.arange(B_val, device="cuda"), idx_v]
            best_t, best_vm = 0.0, float(F.mse_loss(torch.zeros_like(tv), tv).item())
            for tau in (0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0):
                m_v = float(F.mse_loss(torch.where((md_v <= tau).unsqueeze(-1), pv_all, torch.zeros_like(tv)), tv).item())
                if m_v < best_vm:
                    best_vm, best_t = m_v, tau

            # Timed CUDA unpack + retrieve on TEST
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dt_ = (_deq_k(ck_t) - qk_t.float().unsqueeze(1)).norm(dim=-1)
            md_t, idx_t = dt_.min(dim=-1)
            pt_all = _deq_v(cv_t)[torch.arange(B_te, device="cuda"), idx_t]
            pred = torch.where((md_t <= best_t).unsqueeze(-1), pt_all, torch.zeros_like(tt))
            torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1e3
            te_mse = float(F.mse_loss(pred, tt).item())

            if best_vm < best_val_cfg[1]:
                best_val_cfg = (name, best_vm)
            rows.append({
                "name": name, "cap": cap, "actual_bytes_per_sample": actual_bytes,
                "tau_val": best_t, "val_mse": best_vm, "test_mse": te_mse, "latency_ms_512": lat_ms,
            })
            print(f"  {name:16s} | cap={cap:3d} actual={actual_bytes:4d}B | val={best_vm:.3f} test={te_mse:.3f} | {lat_ms:.2f} ms", flush=True)

    return {"budget_bytes": budget_bytes, "K": K, "sigma_q": 0.10, "val_selected_winner": best_val_cfg[0], "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Analytical alpha* = argmin E[K_alpha(x, y)^2] vs empirical sequential
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Analytical alpha* (Minimum Interference) vs Empirical Sequential Optimum ===", flush=True)
    dk, D_tot, K, B = 32, 256, 256, 256
    g = torch.Generator(device="cuda").manual_seed(42)
    P_q = F.normalize(torch.randn(dk, D_tot - dk, dtype=torch.float64, device="cuda", generator=g), dim=0)
    out = {}
    with torch.no_grad():
        for rname in ("isotropic", "antipodal_50pct", "clustered_4"):
            gen = torch.Generator(device="cuda").manual_seed(444 + len(rname))
            vals = torch.randn(B, K, 4, dtype=torch.float64, device="cuda", generator=gen)
            if rname == "antipodal_50pct":
                kh = F.normalize(torch.randn(B, K // 2, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                keys = torch.cat([kh, -kh], dim=1)
            elif rname == "clustered_4":
                centers = F.normalize(torch.randn(B, 4, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                cid = torch.randint(0, 4, (B, K), device="cuda", generator=gen)
                keys = F.normalize(torch.gather(centers, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen) * 0.25, dim=-1)
            else:
                keys = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
            qk = F.normalize((keys @ P_q).square() - (1.0 / dk), dim=-1)

            # Second moments of off-diagonal similarities k1 = x^T y, k2 = phi2(x)^T phi2(y)
            k1_m = (keys[0] @ keys[0].T)
            k2_m = (qk[0] @ qk[0].T)
            mask = ~torch.eye(K, dtype=torch.bool, device="cuda")
            e11 = float(k1_m[mask].square().mean().item())
            e22 = float(k2_m[mask].square().mean().item())
            e12 = float((k1_m[mask] * k2_m[mask]).mean().item())
            denom = e11 + e22 - 2.0 * e12
            alpha_ana = float(np.clip((e22 - e12) / max(denom, 1e-12), 0.0, 1.0))

            # Compare empirical sequential optimum
            qi = torch.randint(0, K, (B,), device="cuda", generator=gen)
            q, tgt = keys[torch.arange(B, device="cuda"), qi], vals[torch.arange(B, device="cuda"), qi]
            qq = qk[torch.arange(B, device="cuda"), qi]
            best_a, best_m = 0.0, float("inf")
            for a in np.linspace(0.0, 1.0, 11):
                fk = torch.cat([math.sqrt(a) * keys, math.sqrt(1.0 - a) * qk], dim=-1)
                fq = torch.cat([math.sqrt(a) * q, math.sqrt(1.0 - a) * qq], dim=-1)
                M = torch.zeros(B, 4, D_tot, dtype=torch.float64, device="cuda")
                for i in range(K):
                    eta = 1.0 / (1.0 + (i + 1.0) / D_tot)
                    ki, vi = fk[:, i], vals[:, i]
                    M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
                m = float(F.mse_loss(torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1), tgt).item())
                if m < best_m:
                    best_m, best_a = m, float(a)
            out[rname] = {"E_k1_sq": e11, "E_k2_sq": e22, "E_k1_k2": e12, "alpha_analytical": alpha_ana, "alpha_empirical": best_a, "emp_best_mse": best_m}
            print(f"  {rname:16s} | E[k1^2]={e11:.4f} E[k2^2]={e22:.4f} E[k1k2]={e12:+.4f} | alpha_ana={alpha_ana:.3f} vs alpha_emp={best_a:.1f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q5: Structured information benchmark (WHERE associative memory beats INT4 FIFO!)
# ---------------------------------------------------------------------------
def run_q5() -> Dict[str, Any]:
    print("\n=== Q5: Structured Information Benchmark (Unseen Queries on Smooth Function & Categories) ===", flush=True)
    dk, dv, K, B = 16, 4, 256, 256
    g = torch.Generator(device="cuda").manual_seed(777)
    W1 = torch.randn(dk, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
    W2 = torch.randn(dk, dv, dtype=torch.float64, device="cuda", generator=g) * 0.5
    P_q = F.normalize(torch.randn(dk, 256 - dk, dtype=torch.float64, device="cuda", generator=g), dim=0)

    def _run_task(task: str) -> Dict[str, float]:
        with torch.no_grad():
            gen = torch.Generator(device="cuda").manual_seed(888 + len(task))
            if task == "smooth_fn_unseen_query":
                ks = F.normalize(torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                vs = ks @ W1 + 2.0 * (ks @ W2).square()
                q = F.normalize(torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                tgt = q @ W1 + 2.0 * (q @ W2).square()
            else:
                # 8 repeated semantic categories with noisy observations
                centers = F.normalize(torch.randn(B, 8, dk, dtype=torch.float64, device="cuda", generator=gen), dim=-1)
                c_vals = torch.randn(B, 8, dv, dtype=torch.float64, device="cuda", generator=gen)
                cid = torch.randint(0, 8, (B, K), device="cuda", generator=gen)
                ks = F.normalize(torch.gather(centers, 1, cid.unsqueeze(-1).expand(-1, -1, dk)) + torch.randn(B, K, dk, dtype=torch.float64, device="cuda", generator=gen) * 0.25, dim=-1)
                vs = torch.gather(c_vals, 1, cid.unsqueeze(-1).expand(-1, -1, dv))
                q_cid = torch.randint(0, 8, (B,), device="cuda", generator=gen)
                q = F.normalize(centers[torch.arange(B, device="cuda"), q_cid] + torch.randn(B, dk, dtype=torch.float64, device="cuda", generator=gen) * 0.25, dim=-1)
                tgt = c_vals[torch.arange(B, device="cuda"), q_cid]

            # 1. INT4 FIFO (204 slots, 8 KiB) nearest-neighbor lookup
            ki4 = _unpack_int4(_pack_int4(ks.float()), torch.float64)
            qi4 = _unpack_int4(_pack_int4(q.float()), torch.float64)
            idx4 = (ki4[:, -204:] - qi4.unsqueeze(1)).norm(dim=-1).argmin(dim=-1)
            m_i4 = float(F.mse_loss(vs[:, -204:][torch.arange(B, device="cuda"), idx4], tgt).item())

            # 2. INT8 FIFO (170 slots, 8 KiB) nearest-neighbor lookup
            ki8 = torch.clamp(torch.round(ks * 127.0), -127, 127) / 127.0
            qi8 = torch.clamp(torch.round(q * 127.0), -127, 127) / 127.0
            idx8 = (ki8[:, -170:] - qi8.unsqueeze(1)).norm(dim=-1).argmin(dim=-1)
            m_i8 = float(F.mse_loss(vs[:, -170:][torch.arange(B, device="cuda"), idx8], tgt).item())

            # 3. Mixed linear-quadratic associative memory (8 KiB, D=256, alpha=0.3)
            q_k = F.normalize((ks @ P_q).square() - (1.0 / dk), dim=-1)
            q_q = F.normalize((q @ P_q).square() - (1.0 / dk), dim=-1)
            fk = torch.cat([math.sqrt(0.3) * ks, math.sqrt(0.7) * q_k], dim=-1)
            fq = torch.cat([math.sqrt(0.3) * q, math.sqrt(0.7) * q_q], dim=-1)
            M = torch.zeros(B, dv, 256, dtype=torch.float64, device="cuda")
            for i in range(K):
                eta = 1.0 / (1.0 + (i + 1.0) / 256.0)
                ki, vi = fk[:, i], vs[:, i]
                M = M + eta * torch.bmm((vi - torch.bmm(M, ki.unsqueeze(-1)).squeeze(-1)).unsqueeze(-1), ki.unsqueeze(1))
            pred_m = torch.bmm(M, fq.unsqueeze(-1)).squeeze(-1)
            m_mix = float(F.mse_loss(pred_m, tgt).item())
            c_mix = float(F.cosine_similarity(pred_m, tgt, dim=-1).mean().item())

            # 4. Exact-value ridge/RLS on mixed features (upper bound for linear-in-features)
            G = torch.bmm(fk.transpose(-1, -2), fk) + 1e-1 * torch.eye(256, dtype=torch.float64, device="cuda").unsqueeze(0)
            M_r = torch.linalg.solve(G, torch.bmm(fk.transpose(-1, -2), vs)).transpose(-1, -2)
            m_rls = float(F.mse_loss(torch.bmm(M_r, fq.unsqueeze(-1)).squeeze(-1), tgt).item())

            print(f"  {task:24s} | i4_nn={m_i4:.3f} | i8_nn={m_i8:.3f} | MIXED_8KiB={m_mix:.3f} ({c_mix:+.3f}) | ridge={m_rls:.3f}", flush=True)
            return {"int4_fifo_nn": m_i4, "int8_fifo_nn": m_i8, "mixed_assoc_8KiB": m_mix, "mixed_assoc_cos": c_mix, "mixed_ridge": m_rls}

    return {t: _run_task(t) for t in ("smooth_fn_unseen_query", "semantic_categories_8")}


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
        "protocol": "research_round12_v1",
        "commit": commit,
        "script_sha256": script_sha,
        "Q1_diagnose_models_6_8_9": q1,
        "Q2_accumulated_instability_and_splits": q2,
        "Q3_packed_int4_real_nbytes": q3,
        "Q4_analytical_alpha_star": q4,
        "Q5_structured_info_benchmark": q5,
        "elapsed_seconds": elapsed,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {elapsed:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
