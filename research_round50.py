#!/usr/bin/env python3
"""
research_round50.py — Milestone Round 50 closing four rigorous investigations:
  - Q1 (CRITICAL): PERSISTENT 3-cycle reactivation with real weight updates
        during every phase (suppress 160 -> reactivate 80 x 3, 30 seeds),
        measuring cumulative Q0 recall and cumulative Q1_static interference
        against a non-reactivated suppressed baseline.
  - Q2 (CRITICAL): ZERO-LEAKAGE 3-way isolation — fit SVD-16 basis EXCLUSIVELY
        on K_mem (0..1727), project K_probe (1728..3455) and K_eval (3456..5182)
        onto the frozen unseen basis; verify exact-variance random-Q0 control
        at dt in {64, 256, 640} (30 seeds).
  - Q3 (HIGH): Autonomous frequency-dependent retention switching (v5_freq_switch)
        across P: 25 -> 150 -> 25 -> stat + spikes (T=1,000, 60 seeds) vs
        fixed_0.65, fixed_0.70, fixed_0.85, and v3_delay4.
  - Q4 (HIGH): Controlled separation of hedging (no "not"), explicit negation ("not"),
        domain (non-biomed vs biomed), and true evidence relevance (n=209 SciFact).

Writes structured JSON to runs_v3/research_round50/results.json and MANIFEST.sha256.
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
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round50"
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
# Q1: Persistent 3-cycle reactivation with real weight updates (30 seeds)
# ---------------------------------------------------------------------------
def run_q1_persistent_reactivation(K_mem: torch.Tensor, K_ev: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1: Persistent 3-Cycle Reactivation & Cumulative Q1 Interference (30 Seeds) ===", flush=True)
    dk = K_mem.shape[1]; dv, B, Tw, T1 = 8, 32, 400, 960
    Df, experts, _feat, _new_state, _step = _make_memory_helpers(dk, dv, B, Tw)
    # 3 cycles of 240 steps each: 160 suppressed + 80 persistently reactivated (real updates!)
    # Compare against baseline that stays suppressed for all 720 steps.
    cyc_pts = (160, 240, 400, 480, 640, 720)
    rec = {p: {"cyc_q0": [], "cyc_q1": [], "base_q0": [], "base_q1": []} for p in cyc_pts}

    for seed in range(50100, 50130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q_te = K_ev[torch.randint(0, K_ev.shape[0], (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_base = q_te @ W1 + 2.0 * (q_te @ W2).square()
        y_old = y_base @ Q0; y_q1 = y_base @ Q1
        with torch.no_grad():
            Ms_c = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_c = _new_state()
            Ms_b = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_b = _new_state()
            for t in range(1, T1 + 720 + 1):
                kt = K_mem[torch.randint(0, K_mem.shape[0], (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                flip = (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                if t <= T1:
                    vt_c = base * flip; vt_b = base * flip
                else:
                    dt = t - T1
                    in_recall = ((dt - 1) % 240) >= 160
                    vt_c = (base if in_recall else erased) * flip
                    vt_b = erased * flip
                _step(Ms_c, st_c, kt, vt_c, t)
                _step(Ms_b, st_b, kt, vt_b, t)
                dt = t - T1
                if dt in cyc_pts:
                    def _ev(Ms, st):
                        Mm = [Ms[m].mean(dim=0) for m in experts]
                        qp = torch.stack([sq_te @ mm.T for mm in Mm], dim=2)
                        w0 = torch.softmax(st["lw_ag"][:, 0], -1).mean(dim=0)
                        w1 = torch.softmax(st["lw_ag"][:, 1], -1).mean(dim=0)
                        y = (qp * w0.view(1, 1, 4)).sum(-1) @ st["Pa0"] + (qp * w1.view(1, 1, 4)).sum(-1) @ st["Pa1"]
                        return float((y @ Q0 - y_old).square().mean().item()), float((y @ Q1 - y_q1).square().mean().item())
                    cq0, cq1 = _ev(Ms_c, st_c); bq0, bq1 = _ev(Ms_b, st_b)
                    rec[dt]["cyc_q0"].append(cq0); rec[dt]["cyc_q1"].append(cq1)
                    rec[dt]["base_q0"].append(bq0); rec[dt]["base_q1"].append(bq1)

    out = {}
    for p in cyc_pts:
        s = {k: float(np.mean(v)) for k, v in rec[p].items()}
        ci_q1 = _boot_ci_diff(rec[p]["cyc_q1"], rec[p]["base_q1"], seed=p)
        s["cyc_minus_base_q1"] = ci_q1
        phase = "post_recall" if (p % 240 == 0) else "post_suppress"
        out[f"dt={p}_{phase}"] = s
        print(f"  dt={p:3d} ({phase:13s}) | Q0: cyc={s['cyc_q0']:.4f} vs base={s['base_q0']:.4f} | Q1: cyc={s['cyc_q1']:.4f} vs base={s['base_q1']:.4f} ({ci_q1['mean_diff']:+.4f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: ZERO-LEAKAGE 3-way isolation (SVD fit ONLY on K_mem!)
# ---------------------------------------------------------------------------
def run_q2_zero_leak_3way(K_mem: torch.Tensor, K_ptr: torch.Tensor, K_ev: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q2: Zero-Leakage 3-Way Isolation (SVD Fit ONLY on K_mem, 30 Seeds) ===", flush=True)
    dk = K_mem.shape[1]; dv, B, Tw, T1 = 8, 32, 400, 960
    dts = (64, 256, 640)
    Df, experts, _feat, _new_state, _step = _make_memory_helpers(dk, dv, B, Tw)
    rec = {dt: {"exp": [], "exact_rnd": [], "erased": []} for dt in dts}
    v_e, v_r = [], []

    for seed in range(50200, 50230):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W1_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5

        kc = K_mem[torch.randint(0, K_mem.shape[0], (256,), device="cuda", generator=g)]
        scale_r = float((((kc @ W1 + 2.0 * (kc @ W2).square()) @ Q0).std() / ((kc @ W1_r + 2.0 * (kc @ W2_r).square()) @ Q0).std().clamp(min=1e-6)).item())

        q_tr = K_ptr[torch.randint(0, K_ptr.shape[0], (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        q_te = K_ev[torch.randint(0, K_ev.shape[0], (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_old = (q_te @ W1 + 2.0 * (q_te @ W2).square()) @ Q0

        with torch.no_grad():
            Ms_e = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_e = _new_state()
            Ms_r = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_r = _new_state()
            Ms_z = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_z = _new_state()
            ve_, vr_ = [], []
            for t in range(1, T1 + max(dts) + 1):
                kt = K_mem[torch.randint(0, K_mem.shape[0], (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                rnd_t = erased + ((kt @ W1_r + 2.0 * (kt @ W2_r).square()) @ P0) * scale_r
                if t <= T1 and t % 32 == 0:
                    ve_.append(float((base @ Q0).var().item())); vr_.append(float((rnd_t @ Q0).var().item()))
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
                    rec[dt]["exp"].append(_pm(Ms_e)); rec[dt]["exact_rnd"].append(_pm(Ms_r)); rec[dt]["erased"].append(_pm(Ms_z))
            v_e.append(float(np.mean(ve_))); v_r.append(float(np.mean(vr_)))

    out = {"emp_var_Q0_exp": float(np.mean(v_e)), "emp_var_Q0_exact_rnd": float(np.mean(v_r)), "horizons": {}}
    print(f"  Zero-leak Q0 variance: exp={out['emp_var_Q0_exp']:.4f} vs exact_rnd={out['emp_var_Q0_exact_rnd']:.4f}", flush=True)
    for dt in dts:
        s = {k: float(np.mean(v)) for k, v in rec[dt].items()}
        ci = _boot_ci_diff(rec[dt]["exp"], rec[dt]["exact_rnd"], seed=dt)
        s["exp_minus_exact_rnd"] = ci
        out["horizons"][f"dt={dt}"] = s
        print(f"  dt={dt:3d} | exp={s['exp']:.4f} vs exact_rnd={s['exact_rnd']:.4f} vs erased={s['erased']:.4f} | diff={ci['mean_diff']:+.4f} [{ci['ci95_lo']:+.4f}, {ci['ci95_hi']:+.4f}]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Autonomous frequency-dependent retention switching (60 seeds)
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64); c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_freq_switching() -> Dict[str, Any]:
    print("\n=== Q3: Autonomous Frequency-Dependent Retention Switching (P: 25->150->25->stat, 60 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 1000, 60
    names = ("fixed_0.65", "fixed_0.70", "fixed_0.85", "v3_delay4", "v5_freq_switch")
    ov_all = {m: [] for m in names}
    for seed in range(50300, 50300 + n_seeds):
        rng = np.random.default_rng(seed)
        Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U0 = Q0[:, :r].copy()
        Cts, Pts = [], []
        for t in range(T):
            if t < 250: ang = 0.7 * math.sin(2.0 * math.pi * t / 25.0)
            elif t < 550: ang = 0.7 * math.sin(2.0 * math.pi * (t - 250) / 150.0)
            elif t < 800: ang = 0.7 * math.sin(2.0 * math.pi * (t - 550) / 25.0)
            else: ang = 0.0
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
                _, es = np.linalg.eigh(Cs); Ps = es[:, -r:] @ es[:, -r:].T
                gap = float(np.linalg.norm(Pf - Ps, "fro"))
                persist = min(persist + 1, 12) if gap > 0.25 else max(persist - 1, 0)
                if m == "fixed_0.65": gm = 0.65
                elif m == "fixed_0.70": gm = 0.70
                elif m == "fixed_0.85": gm = 0.85
                elif m == "v3_delay4": gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 4 else 0.95
                else:
                    if persist >= 2 and gap > 0.32: gm = 0.62
                    elif gap > 0.20: gm = 0.80
                    else: gm = 0.95
                C = gm * C + (1.0 - gm) * Ct
                _, ec = np.linalg.eigh(C)
                ovs.append(float(np.trace((ec[:, -r:] @ ec[:, -r:].T) @ Pt) / r))
            ov_all[m].append(float(np.mean(ovs[25:])))
    summary = {m: float(np.mean(ov_all[m])) for m in names}
    ci_85 = _boot_ci_diff(ov_all["v5_freq_switch"], ov_all["fixed_0.85"], seed=1)
    ci_d4 = _boot_ci_diff(ov_all["v5_freq_switch"], ov_all["v3_delay4"], seed=2)
    for m in names:
        print(f"  {m:16s} | ov={summary[m]:.4f}", flush=True)
    print(f"  v5_freq_switch - fixed_0.85 = {ci_85['mean_diff']:+.5f} [{ci_85['ci95_lo']:+.5f}, {ci_85['ci95_hi']:+.5f}]", flush=True)
    print(f"  v5_freq_switch - v3_delay4  = {ci_d4['mean_diff']:+.5f} [{ci_d4['ci95_lo']:+.5f}, {ci_d4['ci95_hi']:+.5f}]", flush=True)
    return {"n_seeds": n_seeds, "summary": summary, "v5_minus_fixed85": ci_85, "v5_minus_delay4": ci_d4}


# ---------------------------------------------------------------------------
# Q4: Separate hedging (no "not"), explicit negation ("not"), domain, relevance
# ---------------------------------------------------------------------------
def run_q4_hedge_neg_rel() -> Dict[str, Any]:
    print("\n=== Q4: Separating Hedging, Explicit Negation, Domain & Relevance (n=209) ===", flush=True)
    doc_ids, doc_sents = [], []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); doc_ids.append(str(r["doc_id"])); doc_sents.append(r["abstract"])
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}
    claims, gold_evs, seen = [], [], set()
    with open(SCIFACT_DIR / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); cid = r["id"]; claim = r["claim"].strip()
            for did, ev_list in r.get("evidence", {}).items():
                if (cid, str(did)) in seen or str(did) not in id_to_idx: continue
                labels = {e["label"] for e in ev_list if e.get("label") in ("SUPPORT", "CONTRADICT")}
                if len(labels) != 1: continue
                di = id_to_idx[str(did)]
                s_idxs = sorted({i for e in ev_list for i in e.get("sentences", []) if 0 <= i < len(doc_sents[di])})
                if not s_idxs: continue
                seen.add((cid, str(did))); claims.append(claim)
                gold_evs.append(" ".join(doc_sents[di][i].strip() for i in s_idxs))

    conds = {
        "nonbio_assertive": ["The weather was mild and administrative records were reviewed."] * len(claims),
        "nonbio_hedge_no_not": ["These weather records are unrelated to the topic under review."] * len(claims),
        "nonbio_explicit_not": ["These weather records do not address the topic under review."] * len(claims),
        "biomed_assertive": ["The standard buffer solution was incubated at room temperature."] * len(claims),
        "biomed_hedge_no_not": ["This buffer washing protocol is unrelated to the topic under review."] * len(claims),
        "biomed_explicit_not": ["This buffer washing protocol does not address the topic under review."] * len(claims),
        "relevant_gold_evidence": gold_evs,
    }
    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    out = {}
    for cname, evs in conds.items():
        lgs = nli.predict(list(zip(evs, claims)), batch_size=64, show_progress_bar=False)
        pr = [int(np.argmax(lg)) for lg in lgs]
        n_sup = sum(1 for x in pr if x == 1); n_con = sum(1 for x in pr if x == 0); n_neu = sum(1 for x in pr if x == 2)
        out[cname] = {"supported": n_sup, "contradicted": n_con, "neutral": n_neu, "con_rate": float(n_con / len(pr)), "neu_rate": float(n_neu / len(pr))}
        print(f"  {cname:23s} | sup={n_sup:3d} con={n_con:3d} neu={n_neu:3d} | con_rate={out[cname]['con_rate']:.3f} neu_rate={out[cname]['neu_rate']:.3f}", flush=True)
    return {"n_claims": len(claims), "conditions": out}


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

    n3 = db_np.shape[0] // 3
    # Fit SVD-16 EXCLUSIVELY on K_mem slice (ZERO leakage from K_probe or K_eval!)
    _, _, Vt_mem = np.linalg.svd(db_np[:n3], full_matrices=False)
    P16 = Vt_mem[:16].T
    K_mem = F.normalize(torch.tensor((db_np[:n3] @ P16).astype(np.float32), device="cuda"), dim=-1)
    K_ptr = F.normalize(torch.tensor((db_np[n3:2 * n3] @ P16).astype(np.float32), device="cuda"), dim=-1)
    K_ev = F.normalize(torch.tensor((db_np[2 * n3:] @ P16).astype(np.float32), device="cuda"), dim=-1)

    q1 = run_q1_persistent_reactivation(K_mem, K_ev)
    q2 = run_q2_zero_leak_3way(K_mem, K_ptr, K_ev)
    q3 = run_q3_freq_switching()
    q4 = run_q4_hedge_neg_rel()

    payload = {
        "protocol": "research_round50_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_persistent_3cycle_reactivation": q1,
        "Q2_zero_leak_3way_svd_on_mem": q2,
        "Q3_freq_dependent_switching": q3,
        "Q4_hedge_neg_domain_relevance": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
