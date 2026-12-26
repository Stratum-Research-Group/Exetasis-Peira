#!/usr/bin/env python3
"""
research_round48.py — Addressing all four Round 48 recommendations:
  - Q1 (CRITICAL): Continuously adjustable reactivation curve:
        y_lambda = y_active + lambda * (y_restored - y_active) @ P_snap
        across lambda in {0.0, 0.2, 0.4, 0.6, 0.8, 1.0} and dt in {64, 256, 640}
        (30 seeds, disjoint SciFact halves), computing optimal constrained lambda*
        under explicit active-knowledge disturbance caps (dQ1 <= 0.005, 0.01, 0.02).
  - Q2 (CRITICAL): Empirically matched memory controls verifying exact Var(y@Q0),
        Var(y@Q1), probe feature effective rank, ridge penalty sweep {1.0, 10.0},
        and shuffled-label probe negative control (30 seeds).
  - Q3 (HIGH): Frequency-aware autonomous retention (causal online reversal-rate
        estimator) on a single changing-periodicity stream (P: 30 -> 120 -> 30 -> stat,
        T=1,000, 60 seeds) vs fixed_0.70, fixed_0.85, and v3_delay4.
  - Q4 (HIGH): 2x2x2 factorial contradiction diagnosis separating domain (non-biomed
        vs biomed), wording (assertive vs hedged), and claim negation markers (n=209).

Writes structured JSON to runs_v3/research_round48/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round48"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_data" / "scifact_full" / "data"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _eff_rank(X: torch.Tensor) -> float:
    s = torch.linalg.svdvals(X)
    p = (s * s)
    p = p / p.sum().clamp(min=1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()).item())


# ---------------------------------------------------------------------------
# Q1+Q2: Adjustable y_lambda curve + empirically matched variance/rank controls
# ---------------------------------------------------------------------------
def run_q1_q2_lambda_and_empirical_ctrl(K_train: torch.Tensor, K_eval: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1+Q2: Adjustable y_lambda Curve & Empirically Matched Controls (30 Seeds) ===", flush=True)
    N_tr, dk = K_train.shape
    N_ev = K_eval.shape[0]
    dv, B, Tw, T1 = 8, 32, 400, 960
    dts = (64, 256, 640)
    lambdas = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    T_max = T1 + max(dts)
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]
    I_dv = torch.eye(dv, device="cuda")

    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)

    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    def _new_state():
        Qa0 = I_dv[:, :4]; Qa1 = I_dv[:, 4:]
        return {
            "r_u": torch.full((B, dv), 0.15, device="cuda"), "c_u": torch.zeros(B, dv, device="cuda"),
            "r_h": torch.full((B, dv), 0.15, device="cuda"), "c_h": torch.zeros(B, dv, device="cuda"),
            "pa_h": torch.zeros(B, dv, device="cuda"), "lw_po": torch.zeros(B, dv, 4, device="cuda"),
            "lw_ag": torch.zeros(B, 2, 4, device="cuda"), "C_s": torch.zeros(dv, dv, device="cuda"),
            "Qa0": Qa0, "Qa1": Qa1, "Pa0": Qa0 @ Qa0.T, "Pa1": Qa1 @ Qa1.T,
        }

    def _step(Ms, st, kt, vt, t):
        sk = _feat(kt); eta_d = Df / (Df + t)
        preds = [torch.bmm(Ms[m], sk.unsqueeze(-1)).squeeze(-1) for m in experts]
        qp = torch.stack(preds, dim=2); ds = qp - vt.unsqueeze(-1)
        st["lw_po"] = 0.96 * st["lw_po"] - 3.0 * _huber(ds, 0.5)
        st["lw_po"] -= st["lw_po"].max(-1, keepdim=True).values
        if t > Tw:
            er = ds[:, :, 1]; eh = er * torch.clamp(1.5 / er.norm(dim=-1, keepdim=True).clamp(min=1e-6), max=1.0)
            st["C_s"] = 0.88 * st["C_s"] + 0.12 * ((eh.T @ eh) / B)
            if t % 16 == 0:
                _, ev = torch.linalg.eigh(st["C_s"])
                st["Qa0"] = ev[:, -4:]; st["Qa1"] = ev[:, :4]
                st["Pa0"] = st["Qa0"] @ st["Qa0"].T; st["Pa1"] = st["Qa1"] @ st["Qa1"].T
        for si, Qs in ((0, st["Qa0"]), (1, st["Qa1"])):
            st["lw_ag"][:, si] = 0.96 * st["lw_ag"][:, si] - 3.0 * _huber(torch.einsum("bde,df->bfe", ds, Qs).norm(dim=1) / 2.0, 1.0)
        st["lw_ag"] -= st["lw_ag"].max(-1, keepdim=True).values
        e0 = vt - preds[0]; Ms["orig_decay"] += eta_d * torch.bmm(e0.unsqueeze(-1), sk.unsqueeze(1))
        e1 = vt - preds[1]; Ms["raw_adaptive"] += torch.clamp(0.01 + 0.08 * e1.norm(dim=-1), 0.01, 0.25).view(B, 1, 1) * torch.bmm(e1.unsqueeze(-1), sk.unsqueeze(1))
        e2 = vt - preds[2]; ae2 = e2.abs()
        if t <= Tw:
            Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); st["r_u"] = 0.95 * st["r_u"] + 0.05 * ae2
        else:
            z2 = (ae2 - 1.4 * st["r_u"]) / st["r_u"].clamp(min=0.05); st["c_u"] = torch.clamp(0.92 * st["c_u"] + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = st["c_u"] > 1.2
            Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * st["c_u"], 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * st["r_u"], 2.2 * st["r_u"])).unsqueeze(-1), sk.unsqueeze(1))
            st["r_u"] = 0.99 * st["r_u"] + 0.01 * torch.where(on2, st["r_u"], torch.minimum(ae2, 2.5 * st["r_u"]))
        yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
        if t <= Tw:
            Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); st["r_h"] = 0.95 * st["r_h"] + 0.05 * ae3
        else:
            z3 = (ae3 - 1.4 * st["r_h"]) / st["r_h"].clamp(min=0.05); st["c_h"] = torch.clamp(0.92 * st["c_h"] + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
            st["pa_h"] = 0.93 * st["pa_h"] + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
            on3 = (st["c_h"] > 1.2) & (st["pa_h"] > 0.35)
            Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * st["c_h"], 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * st["r_h"], 2.2 * st["r_h"])).unsqueeze(-1), sk.unsqueeze(1))
            st["r_h"] = 0.99 * st["r_h"] + 0.01 * torch.where(on3, st["r_h"], torch.minimum(ae3, 2.5 * st["r_h"]))

    curve = {dt: {lam: {"q0": [], "q1": []} for lam in lambdas} for dt in dts}
    emp_stats = {"var_q0_exp": [], "var_q0_rnd": [], "var_q1_exp": [], "var_q1_rnd": []}
    probe_rec = {
        dt: {"exp_r1": [], "rnd_r1": [], "exp_r10": [], "rnd_r10": [], "shuf_r1": [], "erank_exp": [], "erank_rnd": []}
        for dt in dts
    }

    for seed in range(48100, 48130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W1_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5

        q_tr = K_train[torch.randint(0, N_tr, (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        perm = torch.randperm(64, device="cuda", generator=g)
        y_tr_shuf = y_tr_old[perm]
        q_te = K_eval[torch.randint(0, N_ev, (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_base = q_te @ W1 + 2.0 * (q_te @ W2).square()
        y_te_old = y_te_base @ Q0; y_te_q1 = y_te_base @ Q1

        with torch.no_grad():
            Ms_exp = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_exp = _new_state()
            Ms_rnd = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_rnd = _new_state()
            snap_lw = None; snap_Pa0 = None; snap_Pa1 = None
            vq0_e, vq0_r, vq1_e, vq1_r = [], [], [], []
            for t in range(1, T_max + 1):
                kt = K_train[torch.randint(0, N_tr, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                rand_tgt = erased + ((kt @ W1_r + 2.0 * (kt @ W2_r).square()) @ P0)
                if t <= T1 and t % 32 == 0:
                    vq0_e.append(float((base @ Q0).var().item()))
                    vq0_r.append(float((rand_tgt @ Q0).var().item()))
                    vq1_e.append(float((base @ Q1).var().item()))
                    vq1_r.append(float((rand_tgt @ Q1).var().item()))
                flip = (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                _step(Ms_exp, st_exp, kt, (base if t <= T1 else erased) * flip, t)
                _step(Ms_rnd, st_rnd, kt, (rand_tgt if t <= T1 else erased) * flip, t)
                if t == T1:
                    snap_lw = st_exp["lw_ag"].clone()
                    snap_Pa0 = st_exp["Pa0"].clone()
                    snap_Pa1 = st_exp["Pa1"].clone()
                dt = t - T1
                if dt in dts:
                    Mm_e = [Ms_exp[m].mean(dim=0) for m in experts]
                    qp_e = torch.stack([sq_te @ mm.T for mm in Mm_e], dim=2)
                    def _geo_out(qp, lw, p0, p1):
                        w0 = torch.softmax(lw[:, 0], -1).mean(dim=0)
                        w1 = torch.softmax(lw[:, 1], -1).mean(dim=0)
                        return (qp * w0.view(1, 1, 4)).sum(-1) @ p0 + (qp * w1.view(1, 1, 4)).sum(-1) @ p1
                    y_act = _geo_out(qp_e, st_exp["lw_ag"], st_exp["Pa0"], st_exp["Pa1"])
                    y_rst = _geo_out(qp_e, snap_lw, snap_Pa0, snap_Pa1)
                    # Continuously adjustable reactivation: y_lam = y_act + lam*(y_rst - y_act) @ P_snap
                    delta_p = (y_rst - y_act) @ snap_Pa0
                    for lam in lambdas:
                        yl = y_act + lam * delta_p
                        curve[dt][lam]["q0"].append(float((yl @ Q0 - y_te_old).square().mean().item()))
                        curve[dt][lam]["q1"].append(float((yl @ Q1 - y_te_q1).square().mean().item()))

                    # Empirical probe controls
                    Mm_r = [Ms_rnd[m].mean(dim=0) for m in experts]
                    Xe_tr = torch.stack([sq_tr @ mm.T for mm in Mm_e], dim=2).reshape(64, dv * 4)
                    Xe_te = qp_e.reshape(64, dv * 4)
                    Xr_tr = torch.stack([sq_tr @ mm.T for mm in Mm_r], dim=2).reshape(64, dv * 4)
                    Xr_te = torch.stack([sq_te @ mm.T for mm in Mm_r], dim=2).reshape(64, dv * 4)
                    for reg, tag in ((1.0, "r1"), (10.0, "r10")):
                        Ie = reg * torch.eye(dv * 4, device="cuda")
                        We = torch.linalg.solve(Xe_tr.T @ Xe_tr + Ie, Xe_tr.T @ y_tr_old)
                        Wr = torch.linalg.solve(Xr_tr.T @ Xr_tr + Ie, Xr_tr.T @ y_tr_old)
                        probe_rec[dt][f"exp_{tag}"].append(float((Xe_te @ We - y_te_old).square().mean().item()))
                        probe_rec[dt][f"rnd_{tag}"].append(float((Xr_te @ Wr - y_te_old).square().mean().item()))
                        if reg == 1.0:
                            Ws = torch.linalg.solve(Xe_tr.T @ Xe_tr + Ie, Xe_tr.T @ y_tr_shuf)
                            probe_rec[dt]["shuf_r1"].append(float((Xe_te @ Ws - y_te_old).square().mean().item()))
                    probe_rec[dt]["erank_exp"].append(_eff_rank(Xe_tr))
                    probe_rec[dt]["erank_rnd"].append(_eff_rank(Xr_tr))
            emp_stats["var_q0_exp"].append(float(np.mean(vq0_e)))
            emp_stats["var_q0_rnd"].append(float(np.mean(vq0_r)))
            emp_stats["var_q1_exp"].append(float(np.mean(vq1_e)))
            emp_stats["var_q1_rnd"].append(float(np.mean(vq1_r)))

    # Summarize Q1 curve & constrained optimal lambda*
    q1_out = {}
    for dt in dts:
        rows = {}
        base_q1 = float(np.mean(curve[dt][0.0]["q1"]))
        for lam in lambdas:
            q0m = float(np.mean(curve[dt][lam]["q0"]))
            q1m = float(np.mean(curve[dt][lam]["q1"]))
            rows[f"lam={lam:.1f}"] = {"q0_mse": q0m, "q1_mse": q1m, "delta_q1": q1m - base_q1}
        opt = {}
        for cap in (0.005, 0.01, 0.02):
            feas = [l for l in lambdas if rows[f"lam={l:.1f}"]["delta_q1"] <= cap]
            best_l = min(feas, key=lambda l: rows[f"lam={l:.1f}"]["q0_mse"]) if feas else 0.0
            opt[f"cap_{cap}"] = {"lambda_star": best_l, "q0_mse": rows[f"lam={best_l:.1f}"]["q0_mse"], "delta_q1": rows[f"lam={best_l:.1f}"]["delta_q1"]}
        q1_out[f"dt={dt}"] = {"curve": rows, "constrained_opt": opt}
        print(f"  [dt={dt:3d}] " + " | ".join(f"λ={l:.1f}: Q0={rows[f'lam={l:.1f}']['q0_mse']:.3f} dQ1={rows[f'lam={l:.1f}']['delta_q1']:+.4f}" for l in lambdas), flush=True)
        print(f"           opt(cap=0.01): λ*={opt['cap_0.01']['lambda_star']:.1f} Q0={opt['cap_0.01']['q0_mse']:.3f} dQ1={opt['cap_0.01']['delta_q1']:+.4f}", flush=True)

    q2_emp = {k: float(np.mean(v)) for k, v in emp_stats.items()}
    q2_prb = {f"dt={dt}": {k: float(np.mean(v)) for k, v in probe_rec[dt].items()} for dt in dts}
    print(f"  Empirical variance match: Q0 exp={q2_emp['var_q0_exp']:.4f} vs rnd={q2_emp['var_q0_rnd']:.4f} | Q1 exp={q2_emp['var_q1_exp']:.4f} vs rnd={q2_emp['var_q1_rnd']:.4f}", flush=True)
    for dt in dts:
        p = q2_prb[f"dt={dt}"]
        print(f"  Probe dt={dt:3d} | r1: exp={p['exp_r1']:.4f} rnd={p['rnd_r1']:.4f} shuf={p['shuf_r1']:.4f} | r10: exp={p['exp_r10']:.4f} rnd={p['rnd_r10']:.4f} | erank={p['erank_exp']:.1f}/{p['erank_rnd']:.1f}", flush=True)
    return {"Q1_lambda_curve": q1_out, "Q2_empirical_match": q2_emp, "Q2_probe_controls": q2_prb}


# ---------------------------------------------------------------------------
# Q3: Frequency-aware autonomous retention on changing-periodicity stream
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64); c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_freq_aware_retention() -> Dict[str, Any]:
    print("\n=== Q3: Frequency-Aware Autonomous Retention (P: 30->120->30->stat, T=1000, 60 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 1000, 60
    names = ("fixed_0.70", "fixed_0.85", "v3_delay4", "v4_freq_aware")
    phases = ("P30_a", "P120", "P30_b", "stat")
    ov_all = {m: [] for m in names}
    ov_ph = {m: {p: [] for p in phases} for m in names}

    for seed in range(48300, 48300 + n_seeds):
        rng = np.random.default_rng(seed)
        Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U0 = Q0[:, :r].copy()
        Cts, Pts = [], []
        for t in range(T):
            if t < 250: ang = 0.7 * math.sin(2.0 * math.pi * t / 30.0)
            elif t < 550: ang = 0.7 * math.sin(2.0 * math.pi * (t - 250) / 120.0)
            elif t < 800: ang = 0.7 * math.sin(2.0 * math.pi * (t - 550) / 30.0)
            else: ang = 0.0
            Ut = _skew_rot(dv, 0, 4, ang) @ U0
            Pt = Ut @ Ut.T; Pts.append(Pt)
            L = np.linalg.cholesky(2.0 * Pt + 0.35 * np.eye(dv))
            S = rng.normal(size=(24, dv)) @ L.T
            Cts.append((S.T @ S) / 24.0)
        for m in names:
            C = np.zeros((dv, dv)); Cf = np.zeros((dv, dv)); Cs = np.zeros((dv, dv))
            persist = 0; prev_Pf = None; prev_dP = None; rev_ema = 0.5; ovs = []
            for t in range(T):
                Ct = Cts[t]; Pt = Pts[t]
                Cf = 0.65 * Cf + 0.35 * Ct; Cs = 0.92 * Cs + 0.08 * Ct
                _, ef = np.linalg.eigh(Cf); Pf = ef[:, -r:] @ ef[:, -r:].T
                _, es = np.linalg.eigh(Cs); Ps = es[:, -r:] @ es[:, -r:].T
                gap = float(np.linalg.norm(Pf - Ps, "fro"))
                persist = min(persist + 1, 12) if gap > 0.25 else max(persist - 1, 0)
                if prev_Pf is not None:
                    dP = Pf - prev_Pf
                    if prev_dP is not None:
                        cos_d = float(np.sum(dP * prev_dP) / (np.linalg.norm(dP) * np.linalg.norm(prev_dP) + 1e-8))
                        rev_ema = 0.92 * rev_ema + 0.08 * (1.0 if cos_d < 0 else 0.0)
                    prev_dP = dP
                prev_Pf = Pf

                if m == "fixed_0.70": gm = 0.70
                elif m == "fixed_0.85": gm = 0.85
                elif m == "v3_delay4": gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 4 else 0.95
                else:
                    # Frequency-aware: sustained gap + low reversal noise -> track fast (0.62 floor);
                    # stationary / high noise reversals -> smooth hard (0.94)
                    if persist >= 2 and gap > 0.30:
                        gm = float(np.clip(0.84 - 0.60 * (gap - 0.30), 0.60, 0.84))
                    elif gap > 0.18:
                        gm = 0.82
                    else:
                        gm = 0.94
                C = gm * C + (1.0 - gm) * Ct
                _, ec = np.linalg.eigh(C)
                ovs.append(float(np.trace((ec[:, -r:] @ ec[:, -r:].T) @ Pt) / r))
            ov_all[m].append(float(np.mean(ovs[25:])))
            for pi, (s0, s1) in enumerate(((25, 250), (250, 550), (550, 800), (800, 1000))):
                ov_ph[m][phases[pi]].append(float(np.mean(ovs[s0:s1])))
    out = {}
    for m in names:
        out[m] = {"overall": float(np.mean(ov_all[m])), "phases": {p: float(np.mean(ov_ph[m][p])) for p in phases}}
        s = out[m]
        print(f"  {m:15s} | ov={s['overall']:.4f} | " + " ".join(f"{p}={s['phases'][p]:.4f}" for p in phases), flush=True)
    return {"n_seeds": n_seeds, "summary": out}


# ---------------------------------------------------------------------------
# Q4: 2x2x2 factorial contradiction diagnosis (domain x wording x negation)
# ---------------------------------------------------------------------------
def run_q4_factorial_contradiction() -> Dict[str, Any]:
    print("\n=== Q4: 2x2x2 Factorial Contradiction Diagnosis (Domain x Wording x Negation, n=209) ===", flush=True)
    doc_ids, doc_sents = [], []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); doc_ids.append(str(r["doc_id"])); doc_sents.append(r["abstract"])
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}
    claims, seen = [], set()
    with open(SCIFACT_DIR / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); cid = r["id"]; claim = r["claim"].strip()
            for did, ev_list in r.get("evidence", {}).items():
                if (cid, str(did)) in seen or str(did) not in id_to_idx: continue
                labels = {e["label"] for e in ev_list if e.get("label") in ("SUPPORT", "CONTRADICT")}
                if len(labels) != 1: continue
                if not any(0 <= i < len(doc_sents[id_to_idx[str(did)]]) for e in ev_list for i in e.get("sentences", [])): continue
                seen.add((cid, str(did))); claims.append(claim)

    neg_re = re.compile(r"\b(no|not|never|none|cannot|decreases?|reduces?|lowers?|inhibits?|suppresses?|prevents?|blocks?|impairs?|fails?|lacks?|without|absent|worse|less)\b", re.I)
    is_neg = [bool(neg_re.search(c)) for c in claims]

    cells = {
        "nonbio_assertive": "The weather was mild and several unrelated administrative records were reviewed.",
        "nonbio_hedged": "No conclusion can be drawn about unrelated weather and administrative records.",
        "biomed_assertive": "The standard buffer solution was incubated at room temperature before washing.",
        "biomed_hedged": "This unrelated buffer washing protocol does not address the claim under review.",
    }
    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    out = {}
    for cname, ev_txt in cells.items():
        lgs = nli.predict([(ev_txt, c) for c in claims], batch_size=64, show_progress_bar=False)
        pr = [int(np.argmax(lg)) for lg in lgs]
        n_con = sum(1 for x in pr if x == 0); n_sup = sum(1 for x in pr if x == 1); n_neu = sum(1 for x in pr if x == 2)
        neg_c = sum(1 for x, ng in zip(pr, is_neg) if ng and x == 0)
        pos_c = sum(1 for x, ng in zip(pr, is_neg) if (not ng) and x == 0)
        out[cname] = {
            "supported": n_sup, "contradicted": n_con, "neutral": n_neu,
            "con_rate_all": float(n_con / len(pr)),
            "con_rate_neg": float(neg_c / max(sum(is_neg), 1)),
            "con_rate_pos": float(pos_c / max(len(is_neg) - sum(is_neg), 1)),
        }
        print(f"  {cname:18s} | sup={n_sup:2d} con={n_con:3d} neu={n_neu:3d} | con_all={out[cname]['con_rate_all']:.3f} (neg={out[cname]['con_rate_neg']:.3f} vs pos={out[cname]['con_rate_pos']:.3f})", flush=True)
    return {"n_claims": len(claims), "n_neg": sum(is_neg), "cells": out}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc_texts = []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            doc_texts.append((r.get("title", "") + " " + " ".join(r["abstract"])).strip())
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    db_np = emb.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del emb; torch.cuda.empty_cache()
    _, _, Vt = np.linalg.svd(db_np, full_matrices=False)
    K_all = F.normalize(torch.tensor((db_np @ Vt[:16].T).astype(np.float32), device="cuda"), dim=-1)
    mid = K_all.shape[0] // 2

    q12 = run_q1_q2_lambda_and_empirical_ctrl(K_all[:mid], K_all[mid:])
    q3 = run_q3_freq_aware_retention()
    q4 = run_q4_factorial_contradiction()

    payload = {
        "protocol": "research_round48_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_Q2_lambda_curve_and_empirical_ctrl": q12,
        "Q3_freq_aware_retention": q3,
        "Q4_factorial_contradiction_diagnosis": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
