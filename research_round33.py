#!/usr/bin/env python3
"""
research_round33.py — ONLY the genuinely new items from the Round 32 recommendations
(skipping already-completed b1/b2/b4 recall & unavailable external IR datasets):
  - Q1: Complete accumulated inverse-Jacobian covariance recurrence:
        C_{t+1} = C_t + M_t Q_t M_t^T,  M_{t+1} = M_t J_t^{-1},
        P_{t+1} = C_{t+1} + M_{t+1} P_term M_{t+1}^T
        comparing fixed_matched, left_mult_wrong, right_mult_term_only, and
        right_mult_accumulated (5 models, H=8,192, D=12, f32), recording final_e0 AND
        max_error_across_entire_trajectory.
  - Q3: Deterministic seed IDs (ZERO hash(rname)!) + cumulative directional drift
        statistic vs fixed, smooth, and eigengap adaptive retention (40 seeds, 4 regimes).
  - Q4: Compact factorial ablation of auto_geo_int (residual clip, refresh freq, radial
        Huber delta) vs hedge_per_out (20 seeds), reporting changed, static, & overall MSE.

Writes structured JSON to runs_v3/research_round33/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import harness as v2
from clutch.symplectic_clutch import SymplecticCayleyClutch

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round33"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _log_e_alpha(V: float, R: float, alpha: float = 1.0) -> float:
    av = max(alpha * V, 1e-300)
    r2 = max(2.0 * R * R, 1e-300)
    x = math.log(av) - math.log(r2)
    lae = (x + math.log1p(math.exp(-x))) if x > 0.0 else math.log1p(math.exp(x))
    return 0.5 * (math.log(av) - lae)


# ---------------------------------------------------------------------------
# Q1: Complete accumulated inverse-Jacobian covariance recurrence (5 models)
# ---------------------------------------------------------------------------
def run_q1() -> Dict[str, Any]:
    print("\n=== Q1: Complete Accumulated Recurrence C_{t+1} = C_t + M_t Q M_t^T (5 Models, H=8,192) ===", flush=True)
    d_h, d_l = 8, 4; D = d_h + d_l; H = 8192
    eps = float(np.finfo(np.float32).eps)
    summary = {k: {"e0": [], "max_seg_err": [], "n_ckpts": []} for k in ("right_accum", "right_term", "left_wrong", "fixed_matched")}

    for mseed in range(3300, 3305):
        torch.manual_seed(mseed)
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=1.0, per_token_gate=True).cuda().double()
        dec = nn.Linear(D, d_l, bias=False).cuda().double()
        opt = torch.optim.Adam([*cell.parameters(), *dec.parameters()], lr=2e-2)
        for _ in range(50):
            x0 = torch.randn(32, d_l, device="cuda", dtype=torch.float64)
            h, l = torch.zeros(32, d_h, device="cuda", dtype=torch.float64), x0
            opt.zero_grad()
            for _t in range(32): h, l, _ = cell(h, l)
            F.mse_loss(dec(torch.cat([h, l], dim=-1)), x0).backward(); opt.step()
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
            return dt_np(1.0) / (dt_np(1.0) + np.exp(-np.clip((np.sum(ph * hl) / (na * nb) - dt_np(gamma)) / dt_np(tau), dt_np(-40.0), dt_np(40.0))))
        def _step(z1, kg, dt_np, inv):
            om = np.zeros((D, D), dtype=dt_np); om[:d_h, :d_h] = om_h.astype(dt_np); om[d_h:, d_h:] = om_l.astype(dt_np)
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

        x0 = np.random.default_rng(3310 + mseed).normal(size=(d_l,))
        z_ref = np.empty((H + 1, D), dtype=np.float64)
        z_ref[0] = np.concatenate([np.zeros(d_h), x0])
        for t in range(H): z_ref[t + 1] = _step(z_ref[t], _gate(z_ref[t], np.float64) if t > 0 else k0, np.float64, False)
        R = float(np.linalg.norm(z_ref[0]))
        sig2 = (1.0 / 12.0) * ((eps * R) ** 2) / D
        Q = sig2 * np.eye(D)

        ck_sets: Dict[str, Dict[int, np.ndarray]] = {}
        for mode in ("right_accum", "right_term", "left_wrong"):
            M = np.eye(D); C_acc = np.zeros((D, D)); P_l = Q.copy(); ck = {}
            for t in range(H):
                Ji = np.linalg.inv(_jac(z_ref[t], fixed_k=k0 if t == 0 else None))
                if mode == "right_accum":
                    C_acc = C_acc + M @ Q @ M.T
                    M = M @ Ji
                    V = float(np.trace(C_acc + M @ Q @ M.T))
                elif mode == "right_term":
                    M = M @ Ji
                    V = float(np.trace(M @ Q @ M.T))
                else:
                    P_l = Ji @ P_l @ Ji.T + Q
                    V = float(np.trace(P_l))
                if math.exp(_log_e_alpha(max(0.0, V), R)) > 1e-2 and (t + 1) < H:
                    ck[t + 1] = z_ref[t + 1].astype(np.float32)
                    M = np.eye(D); C_acc = np.zeros((D, D)); P_l = Q.copy()
            ck_sets[mode] = ck

        n_c = len(ck_sets["right_accum"])
        ck_f = {}
        if n_c > 0:
            st = max(1, H // (n_c + 1))
            for t in range(1, H):
                if t % st == 0 and len(ck_f) < n_c: ck_f[t] = z_ref[t].astype(np.float32)
        ck_sets["fixed_matched"] = ck_f

        for mode, ck in ck_sets.items():
            zh = z_ref[H].astype(np.float32); mx = 0.0
            for t in range(H, 0, -1):
                if t == 1: zh = _step(zh, np.float32(k0), np.float32, True)
                else:
                    zp = zh.copy()
                    for _ in range(16):
                        zn = _step(zh, _gate(zp, np.float32), np.float32, True)
                        if float(np.linalg.norm(zn - zp)) <= 4.0 * eps * R: zp = zn; break
                        zp = zn
                    zh = zp
                err_t = float(np.linalg.norm(zh.astype(np.float64) - z_ref[t - 1]))
                if err_t > mx: mx = err_t
                if (t - 1) in ck: zh = ck[t - 1].astype(np.float32)
            summary[mode]["e0"].append(float(np.linalg.norm(zh.astype(np.float64) - z_ref[0])))
            summary[mode]["max_seg_err"].append(mx)
            summary[mode]["n_ckpts"].append(len(ck))

    out = {}
    for k, d in summary.items():
        out[k] = {"med_e0": float(np.median(d["e0"])), "med_max_seg": float(np.median(d["max_seg_err"])), "mean_ckpts": float(np.mean(d["n_ckpts"])), "per_model_e0": d["e0"], "per_model_max_seg": d["max_seg_err"]}
        print(f"  {k:14s} | mean_ckpts={out[k]['mean_ckpts']:4.1f} | med_e0={out[k]['med_e0']:.3e} | med_max_seg={out[k]['med_max_seg']:.3e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Deterministic seed IDs + cumulative directional drift retention (40 seeds)
# ---------------------------------------------------------------------------
def run_q3() -> Dict[str, Any]:
    print("\n=== Q3: Deterministic Seeds + Cumulative Drift Adaptive gamma_t (40 Seeds) ===", flush=True)
    dv = 8
    regimes = [
        (0, "noisy_stationary", "static", 0.0, 1.5),
        (1, "abrupt_90deg", "abrupt", 90.0, 0.1),
        (2, "noisy_abrupt_45deg", "abrupt", 45.0, 0.5),
        (3, "gradual_2deg_step", "gradual", 2.0, 0.3),
    ]
    out = {}
    for rid, rname, mode, ang_deg, noise in regimes:
        th = math.radians(ang_deg)
        ovs = {k: [] for k in ("g_0p85", "g_0p95", "adapt_smooth", "adapt_eigengap", "adapt_cum_drift")}
        for seed in range(40):
            g = torch.Generator(device="cuda").manual_seed(33300 + rid * 1000 + seed)  # DETERMINISTIC — zero hash()!
            Q, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
            Q0 = Q[:, :4]; Qo = Q[:, 4:]
            Q1 = Q0.clone(); Q1[:, 0] = math.cos(th) * Q0[:, 0] + math.sin(th) * Qo[:, 0]; Q1, _ = torch.linalg.qr(Q1)
            seq_E, seq_Qt = [], []
            for t in range(60):
                if mode == "static": Qt = Q0
                elif mode == "abrupt": Qt = Q0 if t < 30 else Q1
                else:
                    ang_t = math.radians(ang_deg * t)
                    Qt = Q0.clone(); Qt[:, 0] = math.cos(ang_t) * Q0[:, 0] + math.sin(ang_t) * Qo[:, 0]; Qt, _ = torch.linalg.qr(Qt)
                seq_E.append((torch.randn(32, dv, device="cuda", generator=g) @ Qt @ Qt.T) + noise * torch.randn(32, dv, device="cuda", generator=g))
                seq_Qt.append(Qt)
            Q_tgt = seq_Qt[-1]
            for key in ovs:
                C = torch.zeros(dv, dv, device="cuda"); Cf = torch.zeros(dv, dv, device="cuda"); cum_d = 0.0
                for t in range(60):
                    Cb = (seq_E[t].T @ seq_E[t]) / 32.0
                    if key == "g_0p85": gam = 0.85
                    elif key == "g_0p95": gam = 0.95
                    else:
                        Cf = 0.60 * Cf + 0.40 * Cb
                        if t < 5: gam = 0.50
                        else:
                            _, ef = torch.linalg.eigh(Cf); evs, es = torch.linalg.eigh(C)
                            d_sm = 1.0 - float((ef[:, -4:].T @ es[:, -4:]).square().sum().item() / 4.0)
                            nu_s = float(evs[:4].mean().item() / max(evs[4:].mean().item(), 1e-6))
                            gap = float((evs[4] - evs[3]).item() / max((evs[4] + evs[3]).item(), 1e-6))
                            if key == "adapt_smooth":
                                gam = max(0.25, min(0.96, 0.90 + 0.10 * nu_s - 2.2 * max(0.0, d_sm - 0.15)))
                            elif key == "adapt_eigengap":
                                gam = max(0.25, min(0.97, 0.95 + 0.08 * nu_s - 2.8 * gap * max(0.0, d_sm - 0.12)))
                            else:
                                # Cumulative directional drift: integrates sustained excess d_sm > 0.10!
                                # Stationary noise jitter cancels below threshold; gradual rotation accumulates!
                                cum_d = max(0.0, min(2.0, 0.80 * cum_d + max(0.0, d_sm - 0.10)))
                                gam = max(0.25, min(0.97, 0.96 + 0.06 * nu_s - 0.85 * cum_d * max(0.3, gap)))
                    C = gam * C + (1.0 - gam) * Cb
                _, ev = torch.linalg.eigh(C)
                ovs[key].append(float((ev[:, -4:].T @ Q_tgt).square().sum().item() / 4.0))
        out[rname] = {k: {"mean": float(np.mean(v)), "per_seed": v} for k, v in ovs.items()}
        m = {k: out[rname][k]["mean"] for k in ovs}
        print(f"  {rname:20s} | 0.85:{m['g_0p85']:.4f} 0.95:{m['g_0p95']:.4f} | sm:{m['adapt_smooth']:.4f} eg:{m['adapt_eigengap']:.4f} | CUM:{m['adapt_cum_drift']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Compact factorial ablation of auto_geo_int (20 seeds)
# ---------------------------------------------------------------------------
def run_q4() -> Dict[str, Any]:
    print("\n=== Q4: Factorial Ablation of auto_geo_int (clip, refresh, radial_delta; 20 Seeds) ===", flush=True)
    dk, dv, B, T, Tw, Tshift = 16, 8, 32, 2048, 512, 1280
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)
    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    configs = [
        ("c1.5_r16_d0.5", 1.5, 16, 0.5),
        ("c1.0_r16_d0.5", 1.0, 16, 0.5),
        ("c3.0_r16_d0.5", 3.0, 16, 0.5),
        ("c1.5_r08_d0.5", 1.5, 8, 0.5),
        ("c1.5_r16_d0.25", 1.5, 16, 0.25),
        ("c1.5_r16_d1.0", 1.5, 16, 1.0),
    ]
    res = {n: {"chg": [], "sta": []} for n, *_ in configs}
    po_res = {"chg": [], "sta": []}

    for seed in range(33400, 33420):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
        sq = _feat(q); q_tgt = (q @ W1 + 2.0 * (q @ W2).square())
        q_tgt = q_tgt - 2.0 * (q_tgt @ P0)

        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}
            r_u = torch.full((B, dv), 0.15, device="cuda"); c_u = torch.zeros(B, dv, device="cuda")
            r_h = torch.full((B, dv), 0.15, device="cuda"); c_h = torch.zeros(B, dv, device="cuda"); pa_h = torch.zeros(B, dv, device="cuda")
            lw_po = torch.zeros(B, dv, 4, device="cuda")
            st_cfg = {n: {"lw": torch.zeros(B, 2, 4, device="cuda"), "C": torch.zeros(dv, dv, device="cuda"), "Q0": torch.eye(dv, device="cuda")[:, :4], "Q1": torch.eye(dv, device="cuda")[:, 4:], "P0": torch.eye(dv, device="cuda") * 0.5, "P1": torch.eye(dv, device="cuda") * 0.5} for n, *_ in configs}

            for t in range(1, T + 1):
                kt = F.normalize(torch.randn(B, dk, device="cuda", generator=g), dim=-1)
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= Tshift else (base - 2.0 * (base @ P0))
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.10).float())
                sk = _feat(kt); eta_d = Df / (Df + t)
                preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
                ds = torch.stack([p - vt for p in preds], dim=2)
                lw_po = 0.96 * lw_po - 3.0 * _huber(ds, 0.5); lw_po -= lw_po.max(-1, keepdim=True).values
                er = ds[:, :, 1]; en = er.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                for n, clip_c, ref_f, r_del in configs:
                    sc = st_cfg[n]
                    if t > Tw:
                        eh = er * torch.clamp(clip_c / en, max=1.0)
                        sc["C"] = 0.88 * sc["C"] + 0.12 * ((eh.T @ eh) / B)
                        if t % ref_f == 0:
                            _, ev = torch.linalg.eigh(sc["C"]); sc["Q0"] = ev[:, -4:]; sc["Q1"] = ev[:, :4]
                            sc["P0"] = sc["Q0"] @ sc["Q0"].T; sc["P1"] = sc["Q1"] @ sc["Q1"].T
                    for si, Qs in ((0, sc["Q0"]), (1, sc["Q1"])):
                        sc["lw"][:, si] = 0.96 * sc["lw"][:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, r_del)
                    sc["lw"] -= sc["lw"].max(-1, keepdim=True).values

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
            po_res["chg"].append(float(((p_po - q_tgt) @ Q0).square().mean().item()))
            po_res["sta"].append(float(((p_po - q_tgt) @ Q1).square().mean().item()))
            for n, *_ in configs:
                sc = st_cfg[n]
                p_ag = (torch.softmax(sc["lw"][:, 0], -1).unsqueeze(1) * (qp.transpose(1, 2) @ sc["P0"]).transpose(1, 2) + torch.softmax(sc["lw"][:, 1], -1).unsqueeze(1) * (qp.transpose(1, 2) @ sc["P1"]).transpose(1, 2)).sum(-1)
                res[n]["chg"].append(float(((p_ag - q_tgt) @ Q0).square().mean().item()))
                res[n]["sta"].append(float(((p_ag - q_tgt) @ Q1).square().mean().item()))

    out = {"hedge_per_out": {"chg": float(np.mean(po_res["chg"])), "sta": float(np.mean(po_res["sta"])), "overall": 0.5 * (float(np.mean(po_res["chg"])) + float(np.mean(po_res["sta"])))}}
    print(f"  {'hedge_per_out':16s} | chg={out['hedge_per_out']['chg']:.4f} sta={out['hedge_per_out']['sta']:.4f} overall={out['hedge_per_out']['overall']:.4f}", flush=True)
    for n, *_ in configs:
        c, s = float(np.mean(res[n]["chg"])), float(np.mean(res[n]["sta"]))
        out[n] = {"chg": c, "sta": s, "overall": 0.5 * (c + s), "sta_per_seed": res[n]["sta"]}
        print(f"  {n:16s} | chg={c:.4f} sta={s:.4f} overall={out[n]['overall']:.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round33_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_accumulated_inv_cov": run_q1(),
        "Q3_deterministic_cum_drift": run_q3(),
        "Q4_factorial_ablation": run_q4(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
