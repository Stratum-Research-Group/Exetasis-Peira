#!/usr/bin/env python3
"""
research_round47.py — Addressing all four Round 47 expanded priorities:
  - Q1 (CRITICAL): Interference-free selective memory reactivation (enforcing
        exact orthogonal complement Pa1 = I - Pa0_snap) vs naive_restore vs
        active across dt in {8, 64, 256, 640} (30 seeds, disjoint SciFact halves).
  - Q2 (CRITICAL): Matched-VARIANCE random-Q0 control (Ms_randQ0 sees the EXACT
        same Q0 target variance and Q1 target for t <= T1, just an independent
        random mapping inside Q0) alongside Ms_exp and Ms_erased_ctrl (30 seeds).
  - Q3 (HIGH): Diagnose periodic-motion adaptation lag (periods P in {30, 60, 120},
        60 seeds), measuring overlap and phase lag for fixed_0.70, fixed_0.85,
        v3_delay4, and fast-tracking v3_fast_periodic.
  - Q4 (HIGH): Isolate the causes of false scientific contradictions across 4
        counterfactual evidence conditions (empty, generic_neutral, unrelated_scifact,
        lex_matched_unrelated) stratified by claim negation/decrease markers (n=209).

Writes structured JSON to runs_v3/research_round47/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round47"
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


# ---------------------------------------------------------------------------
# Q1+Q2: Interference-free orthogonal reactivation + matched-variance control
# ---------------------------------------------------------------------------
def run_q1_q2_orth_and_var_ctrl(K_train: torch.Tensor, K_eval: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1+Q2: Orthogonal Selective Reactivation & Matched-Variance Control (30 Seeds) ===", flush=True)
    N_tr, dk = K_train.shape
    N_ev = K_eval.shape[0]
    dv, B, Tw, T1 = 8, 32, 400, 960
    dts = (8, 64, 256, 640)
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

    def _probe_mse(Ms, sq_tr, y_tr, sq_te, y_te):
        Mm = [Ms[m].mean(dim=0) for m in experts]
        X_tr = torch.stack([sq_tr @ mm.T for mm in Mm], dim=2).reshape(sq_tr.shape[0], dv * 4)
        X_te = torch.stack([sq_te @ mm.T for mm in Mm], dim=2).reshape(sq_te.shape[0], dv * 4)
        Wp = torch.linalg.solve(X_tr.T @ X_tr + 1.0 * torch.eye(dv * 4, device="cuda"), X_tr.T @ y_tr)
        return float((X_te @ Wp - y_te).square().mean().item())

    keys = ("act_q0", "naive_q0", "orth_q0", "act_q1", "naive_q1", "orth_q1", "exp_probe", "erased_ctrl_probe", "randq0_var_probe")
    rec = {dt: {k: [] for k in keys} for dt in dts}

    for seed in range(47100, 47130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        # Independent random mapping for matched-variance Q0 control (exact same variance & Q1!)
        W1_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2_r = torch.randn(dk, dv, device="cuda", generator=g) * 0.5

        q_tr = K_train[torch.randint(0, N_tr, (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        q_te = K_eval[torch.randint(0, N_ev, (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_base = q_te @ W1 + 2.0 * (q_te @ W2).square()
        y_te_old = y_te_base @ Q0; y_te_q1 = y_te_base @ Q1

        with torch.no_grad():
            Ms_exp = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_exp = _new_state()
            Ms_ers = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_ers = _new_state()
            Ms_rnd = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_rnd = _new_state()
            snap_lw0 = None; snap_Pa0 = None
            for t in range(1, T_max + 1):
                kt = K_train[torch.randint(0, N_tr, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                rand_base = kt @ W1_r + 2.0 * (kt @ W2_r).square()
                # Exact same Q1 target + matched-variance independent random Q0 target!
                rand_tgt = erased + (rand_base @ P0)
                flip = (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                _step(Ms_exp, st_exp, kt, (base if t <= T1 else erased) * flip, t)
                _step(Ms_ers, st_ers, kt, erased * flip, t)
                _step(Ms_rnd, st_rnd, kt, (rand_tgt if t <= T1 else erased) * flip, t)
                if t == T1:
                    snap_lw0 = st_exp["lw_ag"][:, 0].clone()
                    snap_Pa0 = st_exp["Pa0"].clone()
                dt = t - T1
                if dt in dts:
                    def _ev(lw0, lw1, p0, p1):
                        Mm = [Ms_exp[m].mean(dim=0) for m in experts]
                        qp = torch.stack([sq_te @ mm.T for mm in Mm], dim=2)
                        w0 = torch.softmax(lw0, -1).mean(dim=0)
                        w1 = torch.softmax(lw1, -1).mean(dim=0)
                        y = (qp * w0.view(1, 1, 4)).sum(-1) @ p0 + (qp * w1.view(1, 1, 4)).sum(-1) @ p1
                        return float((y @ Q0 - y_te_old).square().mean().item()), float((y @ Q1 - y_te_q1).square().mean().item())
                    aq0, aq1 = _ev(st_exp["lw_ag"][:, 0], st_exp["lw_ag"][:, 1], st_exp["Pa0"], st_exp["Pa1"])
                    nq0, nq1 = _ev(snap_lw0, st_exp["lw_ag"][:, 1], snap_Pa0, st_exp["Pa1"])
                    oq0, oq1 = _ev(snap_lw0, st_exp["lw_ag"][:, 1], snap_Pa0, I_dv - snap_Pa0)
                    rec[dt]["act_q0"].append(aq0); rec[dt]["naive_q0"].append(nq0); rec[dt]["orth_q0"].append(oq0)
                    rec[dt]["act_q1"].append(aq1); rec[dt]["naive_q1"].append(nq1); rec[dt]["orth_q1"].append(oq1)
                    rec[dt]["exp_probe"].append(_probe_mse(Ms_exp, sq_tr, y_tr_old, sq_te, y_te_old))
                    rec[dt]["erased_ctrl_probe"].append(_probe_mse(Ms_ers, sq_tr, y_tr_old, sq_te, y_te_old))
                    rec[dt]["randq0_var_probe"].append(_probe_mse(Ms_rnd, sq_tr, y_tr_old, sq_te, y_te_old))

    out = {}
    for dt in dts:
        s = {k: float(np.mean(v)) for k, v in rec[dt].items()}
        ci_var = _boot_ci_diff(rec[dt]["exp_probe"], rec[dt]["randq0_var_probe"], seed=dt)
        ci_q1_orth_naive = _boot_ci_diff(rec[dt]["orth_q1"], rec[dt]["naive_q1"], seed=dt + 1)
        ci_q1_orth_act = _boot_ci_diff(rec[dt]["orth_q1"], rec[dt]["act_q1"], seed=dt + 2)
        s["exp_minus_randq0_var_probe"] = ci_var
        s["orth_minus_naive_q1"] = ci_q1_orth_naive
        s["orth_minus_act_q1"] = ci_q1_orth_act
        out[f"dt={dt}"] = s
        print(
            f"  dt={dt:3d} | Q0: act={s['act_q0']:.4f} naive={s['naive_q0']:.4f} orth={s['orth_q0']:.4f} | "
            f"Q1: act={s['act_q1']:.4f} naive={s['naive_q1']:.4f} orth={s['orth_q1']:.4f} ({ci_q1_orth_naive['mean_diff']:+.4f} vs naive) | "
            f"probe: exp={s['exp_probe']:.4f} vs randVar={s['randq0_var_probe']:.4f} vs erased={s['erased_ctrl_probe']:.4f}",
            flush=True,
        )
    return {"horizons": out}


# ---------------------------------------------------------------------------
# Q3: Diagnose periodic-motion adaptation lag across periods P in {30, 60, 120}
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64); c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q3_periodic_lag() -> Dict[str, Any]:
    print("\n=== Q3: Diagnosing Periodic-Motion Adaptation Lag (P in {30, 60, 120}, 60 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 360, 60
    names = ("fixed_0.70", "fixed_0.85", "v3_delay4", "v3_fast_periodic")
    out = {}
    for P_per in (30, 60, 120):
        res_ov = {m: [] for m in names}
        res_lag = {m: [] for m in names}
        for seed in range(n_seeds):
            rng = np.random.default_rng(47300 + P_per * 10 + seed)
            Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
            U0 = Q0[:, :r].copy()
            Pts = []
            Cts = []
            for t in range(T):
                ang = 0.7 * math.sin(2.0 * math.pi * t / P_per)
                Ut = _skew_rot(dv, 0, 4, ang) @ U0
                Pt = Ut @ Ut.T; Pts.append(Pt)
                L = np.linalg.cholesky(2.0 * Pt + 0.35 * np.eye(dv))
                S = rng.normal(size=(24, dv)) @ L.T
                Cts.append((S.T @ S) / 24.0)
            for m in names:
                C = np.zeros((dv, dv)); Cf = np.zeros((dv, dv)); Cs = np.zeros((dv, dv))
                persist = 0; ovs = []; P_ests = []
                for t in range(T):
                    Ct = Cts[t]; Pt = Pts[t]
                    Cf = 0.65 * Cf + 0.35 * Ct; Cs = 0.92 * Cs + 0.08 * Ct
                    _, ef = np.linalg.eigh(Cf); Pf = ef[:, -r:] @ ef[:, -r:].T
                    _, es = np.linalg.eigh(Cs); Ps = es[:, -r:] @ es[:, -r:].T
                    gap = float(np.linalg.norm(Pf - Ps, "fro"))
                    persist = min(persist + 1, 12) if gap > 0.25 else max(persist - 1, 0)
                    if m == "fixed_0.70": gm = 0.70
                    elif m == "fixed_0.85": gm = 0.85
                    elif m == "v3_delay4": gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 4 else 0.95
                    else:
                        # Fast-periodic: lower gamma floor to 0.55 when gap stays persistently elevated
                        gm = float(np.clip(0.90 - 1.10 * max(0.0, gap - 0.12), 0.55, 0.94)) if persist >= 2 else 0.92
                    C = gm * C + (1.0 - gm) * Ct
                    _, ec = np.linalg.eigh(C)
                    Pe = ec[:, -r:] @ ec[:, -r:].T
                    P_ests.append(Pe)
                    ovs.append(float(np.trace(Pe @ Pt) / r))
                # Measure exact empirical lag (0..12 steps) maximizing overlap with Pt
                best_lag = 0; best_sc = -1.0
                for lag in range(0, 13):
                    sc = float(np.mean([np.trace(P_ests[t] @ Pts[t - lag]) / r for t in range(60, T)]))
                    if sc > best_sc:
                        best_sc = sc; best_lag = lag
                res_ov[m].append(float(np.mean(ovs[60:])))
                res_lag[m].append(float(best_lag))
        out[f"P={P_per}"] = {m: {"mean_overlap": float(np.mean(res_ov[m])), "mean_lag_steps": float(np.mean(res_lag[m]))} for m in names}
        print(f"  [P={P_per:3d}] " + " | ".join(f"{m}: ov={out[f'P={P_per}'][m]['mean_overlap']:.4f} lag={out[f'P={P_per}'][m]['mean_lag_steps']:.1f}" for m in names), flush=True)
    return {"n_seeds": n_seeds, "periods": out}


# ---------------------------------------------------------------------------
# Q4: Isolate causes of false scientific contradictions (4 conditions, n=209)
# ---------------------------------------------------------------------------
def run_q4_false_con_causes() -> Dict[str, Any]:
    print("\n=== Q4: Isolating Causes of False Scientific Contradictions (4 Conditions, n=209) ===", flush=True)
    doc_ids, doc_sents, doc_texts = [], [], []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); doc_ids.append(str(r["doc_id"])); doc_sents.append(r["abstract"])
            doc_texts.append((r.get("title", "") + " " + " ".join(r["abstract"])).strip())
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}
    pairs, seen = [], set()
    with open(SCIFACT_DIR / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); cid = r["id"]; claim = r["claim"].strip()
            for did, ev_list in r.get("evidence", {}).items():
                key = (cid, str(did))
                if key in seen or str(did) not in id_to_idx: continue
                labels = {e["label"] for e in ev_list if e.get("label") in ("SUPPORT", "CONTRADICT")}
                if len(labels) != 1: continue
                di = id_to_idx[str(did)]
                if not any(0 <= i < len(doc_sents[di]) for e in ev_list for i in e.get("sentences", [])): continue
                seen.add(key)
                pairs.append({"claim": claim, "gold_doc_idx": di})

    # Find lexical-overlap-matched NON-gold abstract per claim (hardest irrelevant distractor)
    stop = {"the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "as", "at", "from", "is", "are", "was", "were"}
    def _tok(s): return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2 and t not in stop}
    doc_toks = [_tok(t) for t in doc_texts]
    neg_re = re.compile(r"\b(no|not|never|none|cannot|decreases?|reduces?|lowers?|inhibits?|suppresses?|prevents?|blocks?|impairs?|fails?|lacks?|without|absent|worse|less)\b", re.I)
    is_neg = [bool(neg_re.search(p["claim"])) for p in pairs]

    lex_distractor = []
    for p in pairs:
        ct = _tok(p["claim"]); best_j = (p["gold_doc_idx"] + 1) % len(doc_toks); best_ov = -1
        for j, dt_ in enumerate(doc_toks):
            if j == p["gold_doc_idx"]: continue
            ov = len(ct & dt_)
            if ov > best_ov:
                best_ov = ov; best_j = j
        lex_distractor.append(" ".join(doc_sents[best_j][:2]))

    conds = {
        "empty_evidence": [("", p["claim"]) for p in pairs],
        "generic_neutral": [("The weather was mild and several unrelated administrative records were reviewed.", p["claim"]) for p in pairs],
        "unrelated_scifact": [(" ".join(doc_sents[(p["gold_doc_idx"] + 500) % len(doc_sents)][:2]), p["claim"]) for p in pairs],
        "lex_matched_unrelated": [(ev, p["claim"]) for ev, p in zip(lex_distractor, pairs)],
    }

    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    out = {}
    for cname, plist in conds.items():
        lgs = nli.predict(plist, batch_size=64, show_progress_bar=False)
        pr = [int(np.argmax(lg)) for lg in lgs]
        n_sup = sum(1 for x in pr if x == 1)
        n_con = sum(1 for x in pr if x == 0)
        n_neu = sum(1 for x in pr if x == 2)
        neg_con = sum(1 for x, ng in zip(pr, is_neg) if ng and x == 0)
        neg_tot = sum(is_neg)
        pos_con = sum(1 for x, ng in zip(pr, is_neg) if (not ng) and x == 0)
        pos_tot = len(is_neg) - neg_tot
        out[cname] = {
            "supported": n_sup, "contradicted": n_con, "neutral": n_neu,
            "false_con_rate_all": float(n_con / len(pr)),
            "false_con_rate_neg_claims": float(neg_con / max(neg_tot, 1)),
            "false_con_rate_pos_claims": float(pos_con / max(pos_tot, 1)),
        }
        print(f"  {cname:22s} | sup={n_sup:3d} con={n_con:3d} neu={n_neu:3d} | con_rate={out[cname]['false_con_rate_all']:.3f} (neg={out[cname]['false_con_rate_neg_claims']:.3f} vs pos={out[cname]['false_con_rate_pos_claims']:.3f})", flush=True)
    return {"n_pairs": len(pairs), "n_neg_claims": sum(is_neg), "conditions": out}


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

    q12 = run_q1_q2_orth_and_var_ctrl(K_all[:mid], K_all[mid:])
    q3 = run_q3_periodic_lag()
    q4 = run_q4_false_con_causes()

    payload = {
        "protocol": "research_round47_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_Q2_orth_reactivation_and_var_ctrl": q12,
        "Q3_periodic_lag_diagnosis": q3,
        "Q4_false_contradiction_causes": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
