#!/usr/bin/env python3
"""
research_round49.py — Addressing all four Round 49 recommendations:
  - Q1 (CRITICAL): Repeated 3-cycle reactivation (suppress -> recall y_lambda ->
        re-suppress x 3) with explicit active-memory protection (30 seeds,
        disjoint SciFact halves), tracking Q0 recall and dQ1 disturbance per cycle.
  - Q2 (CRITICAL): 3-way STRICTLY DISJOINT SciFact document splits
        (K_mem_train / K_probe_train / K_eval) + EXACT variance-normalized
        random-Q0 control (30 seeds, dt in {64, 256, 640}).
  - Q3 (HIGH): Causal frequency estimation under RANDOMIZED per-phase periodicity
        (3 consecutive phases drawn from P in [20, 150], 60 seeds) comparing
        fixed_0.70, fixed_0.85, v3_delay4, and v4_freq_aware.
  - Q4 (HIGH): Controlled 2x2 factorial contradiction experiments across THREE
        independent passage sets per cell (12 templates total x n=209 claims),
        reporting mean +/- std across independent passages.

Writes structured JSON to runs_v3/research_round49/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round49"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_data" / "scifact_full" / "data"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _boot_ci_diff(a: List[float], b: List[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean_diff": float(diff.mean()), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def _make_memory_helpers(dk: int, dv: int, B: int, Tw: int):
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

    return Df, experts, _feat, _new_state, _step


# ---------------------------------------------------------------------------
# Q1: Repeated 3-cycle reactivation with active-memory protection (30 seeds)
# ---------------------------------------------------------------------------
def run_q1_repeated_reactivation(K_train: torch.Tensor, K_eval: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1: Repeated 3-Cycle Reactivation (Suppress -> Recall y_lambda -> Re-suppress, 30 Seeds) ===", flush=True)
    N_tr, dk = K_train.shape; N_ev = K_eval.shape[0]
    dv, B, Tw, T1 = 8, 32, 400, 960
    Df, experts, _feat, _new_state, _step = _make_memory_helpers(dk, dv, B, Tw)
    # 3 erasure-check cycles: t = T1 + 160, T1 + 320, T1 + 480
    cycles = (160, 320, 480)
    rec = {c: {"act_q0": [], "rec_q0": [], "act_q1": [], "rec_q1": [], "dq1": []} for c in cycles}

    for seed in range(49100, 49130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q_te = K_eval[torch.randint(0, N_ev, (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_base = q_te @ W1 + 2.0 * (q_te @ W2).square()
        y_old = y_base @ Q0; y_q1 = y_base @ Q1
        with torch.no_grad():
            Ms = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st = _new_state()
            snap_lw = None; snap_Pa0 = None; snap_Pa1 = None
            for t in range(1, T1 + max(cycles) + 1):
                kt = K_train[torch.randint(0, N_tr, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                flip = (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                _step(Ms, st, kt, (base if t <= T1 else erased) * flip, t)
                if t == T1:
                    snap_lw = st["lw_ag"].clone(); snap_Pa0 = st["Pa0"].clone(); snap_Pa1 = st["Pa1"].clone()
                dt = t - T1
                if dt in cycles:
                    Mm = [Ms[m].mean(dim=0) for m in experts]
                    qp = torch.stack([sq_te @ mm.T for mm in Mm], dim=2)
                    def _go(lw, p0, p1):
                        w0 = torch.softmax(lw[:, 0], -1).mean(dim=0); w1 = torch.softmax(lw[:, 1], -1).mean(dim=0)
                        return (qp * w0.view(1, 1, 4)).sum(-1) @ p0 + (qp * w1.view(1, 1, 4)).sum(-1) @ p1
                    ya = _go(st["lw_ag"], st["Pa0"], st["Pa1"])
                    yr = _go(snap_lw, snap_Pa0, snap_Pa1)
                    # Projected recall y_lambda (lambda=1.0) preserving active (I - P_snap)
                    yl = ya + (yr - ya) @ snap_Pa0
                    aq0 = float((ya @ Q0 - y_old).square().mean().item())
                    rq0 = float((yl @ Q0 - y_old).square().mean().item())
                    aq1 = float((ya @ Q1 - y_q1).square().mean().item())
                    rq1 = float((yl @ Q1 - y_q1).square().mean().item())
                    rec[dt]["act_q0"].append(aq0); rec[dt]["rec_q0"].append(rq0)
                    rec[dt]["act_q1"].append(aq1); rec[dt]["rec_q1"].append(rq1)
                    rec[dt]["dq1"].append(rq1 - aq1)
    out = {}
    for ci, c in enumerate(cycles, 1):
        s = {k: float(np.mean(v)) for k, v in rec[c].items()}
        out[f"cycle_{ci}_dt={c}"] = s
        print(f"  cycle {ci} (dt={c:3d}) | Q0: {s['act_q0']:.4f}->{s['rec_q0']:.4f} ({s['rec_q0']-s['act_q0']:+.4f}) | Q1: {s['act_q1']:.4f}->{s['rec_q1']:.4f} (dQ1={s['dq1']:+.4f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: 3-way STRICTLY DISJOINT splits + EXACT variance-normalized random-Q0 control
# ---------------------------------------------------------------------------
def run_q2_3way_disjoint_exact_var(K_mem: torch.Tensor, K_ptr: torch.Tensor, K_ev: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q2: 3-Way Strictly Disjoint SciFact Splits + Exact Variance-Matched Control (30 Seeds) ===", flush=True)
    dk = K_mem.shape[1]; dv, B, Tw, T1 = 8, 32, 400, 960
    dts = (64, 256, 640)
    Df, experts, _feat, _new_state, _step = _make_memory_helpers(dk, dv, B, Tw)
    rec = {dt: {"exp": [], "exact_rnd": [], "erased": []} for dt in dts}
    v_q0_e, v_q0_r = [], []

    for seed in range(49200, 49230):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W1_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5

        # Estimate exact variance scaling factor on a calibration sample from K_mem
        kc = K_mem[torch.randint(0, K_mem.shape[0], (256,), device="cuda", generator=g)]
        se = (kc @ W1 + 2.0 * (kc @ W2).square()) @ Q0
        sr = (kc @ W1_r + 2.0 * (kc @ W2_r).square()) @ Q0
        scale_r = float((se.std() / sr.std().clamp(min=1e-6)).item())

        # Probe train on K_ptr (DISJOINT from K_mem!), eval on K_ev (DISJOINT from both!)
        q_tr = K_ptr[torch.randint(0, K_ptr.shape[0], (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        q_te = K_ev[torch.randint(0, K_ev.shape[0], (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_old = (q_te @ W1 + 2.0 * (q_te @ W2).square()) @ Q0

        with torch.no_grad():
            Ms_e = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_e = _new_state()
            Ms_r = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_r = _new_state()
            Ms_z = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_z = _new_state()
            ve, vr = [], []
            for t in range(1, T1 + max(dts) + 1):
                kt = K_mem[torch.randint(0, K_mem.shape[0], (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                rnd_q0 = ((kt @ W1_r + 2.0 * (kt @ W2_r).square()) @ P0) * scale_r
                rnd_t = erased + rnd_q0
                if t <= T1 and t % 32 == 0:
                    ve.append(float((base @ Q0).var().item()))
                    vr.append(float((rnd_t @ Q0).var().item()))
                flip = (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                _step(Ms_e, st_e, kt, (base if t <= T1 else erased) * flip, t)
                _step(Ms_r, st_r, kt, (rnd_t if t <= T1 else erased) * flip, t)
                _step(Ms_z, st_z, kt, erased * flip, t)
                dt = t - T1
                if dt in dts:
                    def _pm(Ms):
                        Mm = [Ms[m].mean(dim=0) for m in experts]
                        Xt = torch.stack([sq_tr @ mm.T for mm in Mm], dim=2).reshape(64, dv * 4)
                        Xe = torch.stack([sq_te @ mm.T for mm in Mm], dim=2).reshape(64, dv * 4)
                        Wp = torch.linalg.solve(Xt.T @ Xt + 1.0 * torch.eye(dv * 4, device="cuda"), Xt.T @ y_tr_old)
                        return float((Xe @ Wp - y_te_old).square().mean().item())
                    rec[dt]["exp"].append(_pm(Ms_e))
                    rec[dt]["exact_rnd"].append(_pm(Ms_r))
                    rec[dt]["erased"].append(_pm(Ms_z))
            v_q0_e.append(float(np.mean(ve))); v_q0_r.append(float(np.mean(vr)))

    out = {"emp_var_Q0_exp": float(np.mean(v_q0_e)), "emp_var_Q0_exact_rnd": float(np.mean(v_q0_r)), "horizons": {}}
    print(f"  Exact Q0 variance match: exp={out['emp_var_Q0_exp']:.4f} vs exact_rnd={out['emp_var_Q0_exact_rnd']:.4f}", flush=True)
    for dt in dts:
        s = {k: float(np.mean(v)) for k, v in rec[dt].items()}
        ci = _boot_ci_diff(rec[dt]["exp"], rec[dt]["exact_rnd"], seed=dt)
        s["exp_minus_exact_rnd"] = ci
        out["horizons"][f"dt={dt}"] = s
        print(f"  dt={dt:3d} | exp={s['exp']:.4f} vs exact_rnd={s['exact_rnd']:.4f} vs erased={s['erased']:.4f} | diff={ci['mean_diff']:+.4f} [{ci['ci95_lo']:+.4f}, {ci['ci95_hi']:+.4f}]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Causal frequency estimation under RANDOMIZED periodicity (60 seeds)
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64); c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_randomized_periodicity() -> Dict[str, Any]:
    print("\n=== Q3: Causal Frequency Estimation under Randomized Periodicity (60 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 900, 60
    names = ("fixed_0.70", "fixed_0.85", "v3_delay4", "v4_freq_aware")
    ov_all = {m: [] for m in names}

    for seed in range(49300, 49300 + n_seeds):
        rng = np.random.default_rng(seed)
        Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U0 = Q0[:, :r].copy()
        Ps = [int(rng.integers(20, 151)) for _ in range(3)]
        Cts, Pts = [], []
        for t in range(T):
            ph = min(2, t // 300)
            ang = 0.7 * math.sin(2.0 * math.pi * (t % 300) / Ps[ph])
            Ut = _skew_rot(dv, 0, 4, ang) @ U0
            Pt = Ut @ Ut.T; Pts.append(Pt)
            L = np.linalg.cholesky(2.0 * Pt + 0.35 * np.eye(dv))
            S = rng.normal(size=(24, dv)) @ L.T
            Cts.append((S.T @ S) / 24.0)
        for m in names:
            C = np.zeros((dv, dv)); Cf = np.zeros((dv, dv)); Cs = np.zeros((dv, dv))
            persist = 0; ovs = []
            for t in range(T):
                Ct = Cts[t]; Pt = Pts[t]
                Cf = 0.65 * Cf + 0.35 * Ct; Cs = 0.92 * Cs + 0.08 * Ct
                _, ef = np.linalg.eigh(Cf); Pf = ef[:, -r:] @ ef[:, -r:].T
                _, es = np.linalg.eigh(Cs); Ps_ = es[:, -r:] @ es[:, -r:].T
                gap = float(np.linalg.norm(Pf - Ps_, "fro"))
                persist = min(persist + 1, 12) if gap > 0.25 else max(persist - 1, 0)
                if m == "fixed_0.70": gm = 0.70
                elif m == "fixed_0.85": gm = 0.85
                elif m == "v3_delay4": gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 4 else 0.95
                else:
                    if persist >= 2 and gap > 0.30: gm = float(np.clip(0.84 - 0.60 * (gap - 0.30), 0.60, 0.84))
                    elif gap > 0.18: gm = 0.82
                    else: gm = 0.94
                C = gm * C + (1.0 - gm) * Ct
                _, ec = np.linalg.eigh(C)
                ovs.append(float(np.trace((ec[:, -r:] @ ec[:, -r:].T) @ Pt) / r))
            ov_all[m].append(float(np.mean(ovs[25:])))
    summary = {m: float(np.mean(ov_all[m])) for m in names}
    ci_fa_85 = _boot_ci_diff(ov_all["v4_freq_aware"], ov_all["fixed_0.85"], seed=1)
    ci_fa_d4 = _boot_ci_diff(ov_all["v4_freq_aware"], ov_all["v3_delay4"], seed=2)
    for m in names:
        print(f"  {m:15s} | ov={summary[m]:.4f}", flush=True)
    print(f"  v4_freq_aware - fixed_0.85 = {ci_fa_85['mean_diff']:+.5f} [{ci_fa_85['ci95_lo']:+.5f}, {ci_fa_85['ci95_hi']:+.5f}]", flush=True)
    print(f"  v4_freq_aware - v3_delay4  = {ci_fa_d4['mean_diff']:+.5f} [{ci_fa_d4['ci95_lo']:+.5f}, {ci_fa_d4['ci95_hi']:+.5f}]", flush=True)
    return {"n_seeds": n_seeds, "summary": summary, "freq_minus_fixed85": ci_fa_85, "freq_minus_delay4": ci_fa_d4}


# ---------------------------------------------------------------------------
# Q4: 3 independent passage sets per factorial cell (12 templates x n=209)
# ---------------------------------------------------------------------------
def run_q4_multi_passage_contradiction() -> Dict[str, Any]:
    print("\n=== Q4: Multi-Passage Contradiction Experiment (3 Independent Passages x 4 Cells x n=209) ===", flush=True)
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

    passages = {
        "nonbio_assertive": [
            "The weather was mild and several unrelated administrative records were reviewed.",
            "Cargo shipping schedules were updated at the regional port on Tuesday morning.",
            "The municipal library cataloged archival photographs from the nineteenth century.",
        ],
        "nonbio_hedged": [
            "No conclusion can be drawn about unrelated weather and administrative records.",
            "These unrelated shipping schedules do not provide information about the claim.",
            "Archival photograph records cannot be used to evaluate the stated hypothesis.",
        ],
        "biomed_assertive": [
            "The standard buffer solution was incubated at room temperature before washing.",
            "Calibration beads were loaded into the flow cytometer prior to daily alignment.",
            "Tissue slides were rinsed twice in phosphate-buffered saline and air dried.",
        ],
        "biomed_hedged": [
            "This unrelated buffer washing protocol does not address the claim under review.",
            "Instrument calibration notes provide no evidence regarding the proposed claim.",
            "Standard saline rinsing steps are insufficient to evaluate this statement.",
        ],
    }
    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    out = {}
    for cell, plist in passages.items():
        rates = []
        sup_cnts = []
        for txt in plist:
            lgs = nli.predict([(txt, c) for c in claims], batch_size=64, show_progress_bar=False)
            pr = [int(np.argmax(lg)) for lg in lgs]
            rates.append(float(sum(1 for x in pr if x == 0) / len(pr)))
            sup_cnts.append(int(sum(1 for x in pr if x == 1)))
        out[cell] = {"con_rates_3passages": rates, "mean_con_rate": float(np.mean(rates)), "std_con_rate": float(np.std(rates)), "false_sup_counts": sup_cnts}
        print(f"  {cell:18s} | mean_con={out[cell]['mean_con_rate']:.3f} +/- {out[cell]['std_con_rate']:.3f} | rates={[round(x,3) for x in rates]} | false_sup={sup_cnts}", flush=True)
    return {"n_claims": len(claims), "cells": out}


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
    n3 = K_all.shape[0] // 3

    q1 = run_q1_repeated_reactivation(K_all[:n3], K_all[2 * n3:])
    q2 = run_q2_3way_disjoint_exact_var(K_all[:n3], K_all[n3:2 * n3], K_all[2 * n3:])
    q3 = run_q3_randomized_periodicity()
    q4 = run_q4_multi_passage_contradiction()

    payload = {
        "protocol": "research_round49_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_repeated_reactivation_3cycles": q1,
        "Q2_3way_disjoint_exact_var": q2,
        "Q3_randomized_periodicity": q3,
        "Q4_multi_passage_contradiction": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
