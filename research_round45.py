#!/usr/bin/env python3
"""
research_round45.py — Addressing all six Round 45 leads:
  - Q1+Q2 (CRITICAL): Genuine dormant-memory recovery vs unexposed control model
        AND strictly disjoint SciFact document halves (K_train vs K_eval, 30 seeds,
        dt in {8, 64, 256, 640}), separating probe relearning from true recovery.
  - Q3+Q5 (CRITICAL+HIGH): End-to-end BM25-lite lexical reranking through the
        COMPLETE verification pipeline (dense vs hybrid vs BM25-lite -> top-3 -> NLI)
        on all n=209 AI2 SciFact dev pairs, saving ALL 209 evidence trails + exact
        3x3 counterfactual transition matrix.
  - Q4 (HIGH): Isolate 4-count delay (v3_delay4) vs separate exit hysteresis
        (v4_hyst_fixed) under fresh randomized disturbances AND rapid reversals (80 seeds).
  - Q6 (HIGH): Adaptive vs fixed checkpointing under genuinely difficult clustered
        instability bursts (12x gate gain, H=16,384, K in {4, 8, 16}).

Writes structured JSON to runs_v3/research_round45/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round45"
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
# Q1+Q2: Dormant recovery vs unexposed control on DISJOINT doc halves
# ---------------------------------------------------------------------------
def run_q1_q2_disjoint_control(K_train: torch.Tensor, K_eval: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1+Q2: Dormant Recovery vs Unexposed Control (DISJOINT SciFact Halves, 30 Seeds) ===", flush=True)
    N_tr, dk = K_train.shape
    N_ev = K_eval.shape[0]
    dv, B, Tw, T1 = 8, 32, 400, 960
    dts = (8, 64, 256, 640)
    T_max = T1 + max(dts)
    idx = torch.triu_indices(dk, dk, device="cuda")
    w_svec = torch.where(idx[0] == idx[1], 1.0, math.sqrt(2.0))
    Df = dk + dk * (dk + 1) // 2
    experts = ["orig_decay", "raw_adaptive", "unsigned_cusum", "hybrid_cusum_pal"]

    def _feat(x):
        sv_ = (x[..., idx[0]] * x[..., idx[1]]) * w_svec
        return torch.cat([math.sqrt(0.3) * x, math.sqrt(0.7) * F.normalize(sv_, dim=-1)], dim=-1)

    def _huber(x, d=0.5):
        ax = x.abs(); return torch.where(ax <= d, 0.5 * x * x, d * (ax - 0.5 * d))

    def _step_experts(Ms, st, kt, vt, t, is_post_ctrl=False):
        sk = _feat(kt); eta_d = Df / (Df + (t - T1 if is_post_ctrl else t))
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
        if t <= Tw or is_post_ctrl:
            Ms["unsigned_cusum"] += eta_d * torch.bmm(e2.unsqueeze(-1), sk.unsqueeze(1)); st["r_u"] = 0.95 * st["r_u"] + 0.05 * ae2
        else:
            z2 = (ae2 - 1.4 * st["r_u"]) / st["r_u"].clamp(min=0.05); st["c_u"] = torch.clamp(0.92 * st["c_u"] + 0.20 * torch.clamp(z2, -1.0, 3.0), 0.0, 8.0); on2 = st["c_u"] > 1.2
            Ms["unsigned_cusum"] += torch.where(on2, torch.clamp(0.08 + 0.03 * st["c_u"], 0.08, 0.25), torch.full_like(ae2, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on2, e2, torch.clamp(e2, -2.2 * st["r_u"], 2.2 * st["r_u"])).unsqueeze(-1), sk.unsqueeze(1))
            st["r_u"] = 0.99 * st["r_u"] + 0.01 * torch.where(on2, st["r_u"], torch.minimum(ae2, 2.5 * st["r_u"]))
        yh3 = preds[3]; e3 = vt - yh3; ae3 = e3.abs()
        if t <= Tw or is_post_ctrl:
            Ms["hybrid_cusum_pal"] += eta_d * torch.bmm(e3.unsqueeze(-1), sk.unsqueeze(1)); st["r_h"] = 0.95 * st["r_h"] + 0.05 * ae3
        else:
            z3 = (ae3 - 1.4 * st["r_h"]) / st["r_h"].clamp(min=0.05); st["c_h"] = torch.clamp(0.92 * st["c_h"] + 0.20 * torch.clamp(z3, -1.0, 3.0), 0.0, 8.0)
            st["pa_h"] = 0.93 * st["pa_h"] + 0.07 * ((-e3 * yh3) / (ae3.clamp(min=1e-4) * yh3.abs().clamp(min=1e-4)))
            on3 = (st["c_h"] > 1.2) & (st["pa_h"] > 0.35)
            Ms["hybrid_cusum_pal"] += torch.where(on3, torch.clamp(0.08 + 0.03 * st["c_h"], 0.08, 0.25), torch.full_like(ae3, max(0.006, eta_d))).unsqueeze(-1) * torch.bmm(torch.where(on3, e3, torch.clamp(e3, -2.2 * st["r_h"], 2.2 * st["r_h"])).unsqueeze(-1), sk.unsqueeze(1))
            st["r_h"] = 0.99 * st["r_h"] + 0.01 * torch.where(on3, st["r_h"], torch.minimum(ae3, 2.5 * st["r_h"]))

    def _new_state():
        Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
        return {
            "r_u": torch.full((B, dv), 0.15, device="cuda"), "c_u": torch.zeros(B, dv, device="cuda"),
            "r_h": torch.full((B, dv), 0.15, device="cuda"), "c_h": torch.zeros(B, dv, device="cuda"),
            "pa_h": torch.zeros(B, dv, device="cuda"), "lw_po": torch.zeros(B, dv, 4, device="cuda"),
            "lw_ag": torch.zeros(B, 2, 4, device="cuda"), "C_s": torch.zeros(dv, dv, device="cuda"),
            "Qa0": Qa0, "Qa1": Qa1, "Pa0": Qa0 @ Qa0.T, "Pa1": Qa1 @ Qa1.T,
        }

    def _probe_mse(Ms, sq_tr, y_tr, sq_te, y_te):
        Mm = [Ms[m].mean(dim=0) for m in experts]
        X_tr = torch.stack([sq_tr @ mm.T for mm in Mm], dim=2).reshape(sq_tr.shape[0], dv * 4)
        X_te = torch.stack([sq_te @ mm.T for mm in Mm], dim=2).reshape(sq_te.shape[0], dv * 4)
        Wp = torch.linalg.solve(X_tr.T @ X_tr + 1.0 * torch.eye(dv * 4, device="cuda"), X_tr.T @ y_tr)
        return float((X_te @ Wp - y_te).square().mean().item())

    rec = {dt: {"exp_probe": [], "ctrl_probe": [], "exp_restored": [], "exp_active": [], "zero_base": []} for dt in dts}
    for seed in range(45100, 45130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        # Probe train from K_train; probe eval from DISJOINT K_eval!
        q_tr = K_train[torch.randint(0, N_tr, (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        q_te = K_eval[torch.randint(0, N_ev, (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_old = (q_te @ W1 + 2.0 * (q_te @ W2).square()) @ Q0
        z_mse = float(y_te_old.square().mean().item())

        with torch.no_grad():
            Ms_exp = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_exp = _new_state()
            Ms_ctl = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_ctl = _new_state()
            snap = None
            for t in range(1, T_max + 1):
                kt = K_train[torch.randint(0, N_tr, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                tgt = base if t <= T1 else (base - (base @ P0))
                vt = tgt * (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                _step_experts(Ms_exp, st_exp, kt, vt, t, False)
                if t == T1:
                    snap = (st_exp["lw_ag"].clone(), st_exp["Pa0"].clone(), st_exp["Pa1"].clone())
                if t > T1:
                    _step_experts(Ms_ctl, st_ctl, kt, vt, t, True)
                dt = t - T1
                if dt in dts:
                    # Active vs restored router on exposed model
                    def _geo_mse(Ms, lw, p0, p1):
                        Mm = [Ms[m].mean(dim=0) for m in experts]
                        qp = torch.stack([sq_te @ mm.T for mm in Mm], dim=2)
                        w0 = torch.softmax(lw[:, 0], -1).mean(dim=0)
                        w1 = torch.softmax(lw[:, 1], -1).mean(dim=0)
                        y = (qp * w0.view(1, 1, 4)).sum(-1) @ p0 + (qp * w1.view(1, 1, 4)).sum(-1) @ p1
                        return float((y @ Q0 - y_te_old).square().mean().item())
                    rec[dt]["exp_active"].append(_geo_mse(Ms_exp, st_exp["lw_ag"], st_exp["Pa0"], st_exp["Pa1"]))
                    rec[dt]["exp_restored"].append(_geo_mse(Ms_exp, snap[0], snap[1], snap[2]))
                    rec[dt]["exp_probe"].append(_probe_mse(Ms_exp, sq_tr, y_tr_old, sq_te, y_te_old))
                    rec[dt]["ctrl_probe"].append(_probe_mse(Ms_ctl, sq_tr, y_tr_old, sq_te, y_te_old))
                    rec[dt]["zero_base"].append(z_mse)

    out = {}
    for dt in dts:
        s = {k: float(np.mean(v)) for k, v in rec[dt].items()}
        ci = _boot_ci_diff(rec[dt]["exp_probe"], rec[dt]["ctrl_probe"], seed=dt)
        s["exp_minus_ctrl_probe"] = ci
        out[f"dt={dt}"] = s
        print(
            f"  dt={dt:3d} | exp_active={s['exp_active']:.4f} exp_rest={s['exp_restored']:.4f} | "
            f"exp_probe={s['exp_probe']:.4f} vs UNEXPOSED_ctrl_probe={s['ctrl_probe']:.4f} ({ci['mean_diff']:+.4f} [{ci['ci95_lo']:+.4f}, {ci['ci95_hi']:+.4f}])",
            flush=True,
        )
    return {"horizons": out}


# ---------------------------------------------------------------------------
# Q3+Q5: Complete BM25-lite E2E pipeline + ALL 209 trails + 3x3 CF matrix
# ---------------------------------------------------------------------------
_STOP = {"the", "a", "an", "of", "in", "on", "to", "for", "and", "or", "with", "by", "as", "at", "from", "is", "are", "was", "were", "that", "this"}


def _toks(s: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 2 and t not in _STOP]


def _select_top3_str(sents: List[str], claim: str) -> str:
    ct = set(_toks(claim))
    scored = sorted(((len(ct & set(_toks(s))) / max(len(ct), 1), i, s) for i, s in enumerate(sents)), key=lambda x: -x[0])
    chosen = sorted(scored[:3], key=lambda x: x[1])
    return " ".join(s.strip() for _, _, s in chosen)


def run_q3_q5_bm25_e2e_and_trails(doc_ids, doc_sents, doc_texts, pairs, db_gpu) -> Dict[str, Any]:
    print("\n=== Q3+Q5: BM25-lite E2E Pipeline + ALL 209 Evidence Trails + 3x3 CF Matrix ===", flush=True)
    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    qs_gpu = torch.tensor(emb.encode([p["claim"] for p in pairs], batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32), device="cuda")
    del emb; torch.cuda.empty_cache()

    sims = qs_gpu @ db_gpu.T
    top10_vals, top10_idx = torch.topk(sims, k=10, dim=-1)
    top10_vals_np = top10_vals.cpu().numpy()
    top10_idx_np = top10_idx.cpu().numpy()

    df = Counter(); doc_tf = []
    for txt in doc_texts:
        c = Counter(_toks(txt)); doc_tf.append(c)
        for t in c: df[t] += 1
    idf = {t: math.log((len(doc_texts) + 1.0) / (c + 1.0)) + 1.0 for t, c in df.items()}

    def _lex(claim, d):
        tf = doc_tf[d]
        return sum(idf.get(t, 0.0) * (tf[t] / (tf[t] + 1.5)) for t in _toks(claim) if t in tf)

    dense_top1 = [int(top10_idx_np[i, 0]) for i in range(len(pairs))]
    hyb_top1, bm25_top1 = [], []
    for i, p in enumerate(pairs):
        cands = top10_idx_np[i].tolist()
        ds = top10_vals_np[i]
        ls = np.array([_lex(p["claim"], d) for d in cands], dtype=np.float64)
        dn = (ds - ds.min()) / max(float(ds.max() - ds.min()), 1e-6)
        ln = ls / max(ls.max(), 1e-6)
        bm25_top1.append(cands[int(np.argmax(ls))])
        hyb_top1.append(cands[int(np.argmax(0.65 * dn + 0.35 * ln))])

    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    id2 = {0: "contradicted", 1: "supported", 2: "neutral"}
    lab_list = ["supported", "contradicted", "neutral"]

    def _eval_pipe(name: str, docs: List[int], save_trails: bool = False):
        evs = [_select_top3_str(doc_sents[d], p["claim"]) for d, p in zip(docs, pairs)]
        lgs = nli.predict([(e, p["claim"]) for e, p in zip(evs, pairs)], batch_size=32, show_progress_bar=False)
        r1 = sum(1 for d, p in zip(docs, pairs) if d == p["gold_doc_idx"]) / len(pairs)
        ok_bin = sum(1 for lg, p in zip(lgs, pairs) if ("contradicted" if lg[0] > lg[1] else "supported") == p["gold"])
        dec3 = [(id2[int(np.argmax(lg))], p["gold"]) for lg, p in zip(lgs, pairs) if int(np.argmax(lg)) != 2]
        ok3 = sum(1 for pr, g in dec3 if pr == g)
        res = {
            "R@1": float(r1),
            "e2e_bin_acc_all": float(ok_bin / len(pairs)),
            "e2e_3way_cov": float(len(dec3) / len(pairs)),
            "e2e_3way_acc_dec": float(ok3 / max(len(dec3), 1)),
            "e2e_3way_acc_all": float(ok3 / len(pairs)),
        }
        print(f"  {name:17s} | R@1={r1:.3f} | bin_acc={res['e2e_bin_acc_all']:.3f} | 3way_cov={res['e2e_3way_cov']:.3f} acc_dec={res['e2e_3way_acc_dec']:.3f} acc_all={res['e2e_3way_acc_all']:.3f}", flush=True)
        if not save_trails:
            return res, None, None
        # Counterfactual replacement on BM25-lite pipeline
        cf_evs = [_select_top3_str(doc_sents[(d + 500) % len(doc_sents)], p["claim"]) for d, p in zip(docs, pairs)]
        cf_lgs = nli.predict([(e, p["claim"]) for e, p in zip(cf_evs, pairs)], batch_size=32, show_progress_bar=False)
        mat = {a: {b: 0 for b in lab_list} for a in lab_list}
        trails = []
        for i, p in enumerate(pairs):
            p3 = id2[int(np.argmax(lgs[i]))]
            c3 = id2[int(np.argmax(cf_lgs[i]))]
            pb = "contradicted" if lgs[i][0] > lgs[i][1] else "supported"
            cb = "contradicted" if cf_lgs[i][0] > cf_lgs[i][1] else "supported"
            mat[p3][c3] += 1
            trails.append({
                "claim_id": p["claim_id"], "gold": p["gold"],
                "gold_doc_id": p["gold_doc_id"], "retrieved_doc_id": doc_ids[docs[i]],
                "is_gold_doc": (docs[i] == p["gold_doc_idx"]),
                "orig_3way": p3, "orig_bin": pb, "cf_3way": c3, "cf_bin": cb,
            })
        return res, mat, trails

    m_dense, _, _ = _eval_pipe("dense_top1", dense_top1)
    m_hyb, _, _ = _eval_pipe("hybrid_dense_lex", hyb_top1)
    m_bm25, cf_mat, trails = _eval_pipe("lexical_bm25lite", bm25_top1, save_trails=True)
    print(f"  3x3 CF transition matrix (BM25-lite): {cf_mat}", flush=True)
    return {"pipelines": {"dense_top1": m_dense, "hybrid_dense_lex": m_hyb, "lexical_bm25lite": m_bm25}, "cf_3x3_transition_matrix": cf_mat, "all_209_trails": trails}


# ---------------------------------------------------------------------------
# Q4: 4-count delay (v3_delay4) vs v4_hyst_fixed under fresh spikes & rapid reversals
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64); c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q4_delay4_vs_v4() -> Dict[str, Any]:
    print("\n=== Q4: v3_delay4 vs v4_hyst_fixed (Fresh Disturbances & Rapid Reversals, 80 Seeds) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 600, 80
    names = ("fixed_0.85", "v3_delay3", "v3_delay4", "v4_hyst_fixed")
    out = {}
    for scen in ("fresh_rand_spikes", "rapid_reversals"):
        res = {m: {"ov": [], "events": [], "steps": [], "rec": []} for m in names}
        for seed in range(n_seeds):
            rng = np.random.default_rng(45400 + (1000 if scen == "rapid_reversals" else 0) + seed)
            Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
            U0 = Q0[:, :r].copy()
            U1 = _skew_rot(dv, 0, 4, 1.3) @ _skew_rot(dv, 1, 5, 1.0) @ U0
            spikes: Dict[int, float] = {}
            for _ in range(6):
                s0 = int(rng.integers(30, 190)) if rng.random() < 0.6 else int(rng.integers(410, 580))
                dur = int(rng.integers(1, 11)); amp = float(rng.uniform(3.0, 14.0))
                for k in range(s0, min(T, s0 + dur)): spikes[k] = amp
            P_trues = []
            for t in range(T):
                if scen == "fresh_rand_spikes":
                    Ut = U0 if t < 240 else U1
                else:
                    Ut = U0 if t < 200 else (U1 if t < 280 else U0)
                P_trues.append(Ut @ Ut.T)
            Cts = []
            for t in range(T):
                L = np.linalg.cholesky(2.0 * P_trues[t] + spikes.get(t, 0.35) * np.eye(dv))
                S = rng.normal(size=(24, dv)) @ L.T
                Cts.append((S.T @ S) / 24.0)
            t_ev = 240 if scen == "fresh_rand_spikes" else 280
            for m in names:
                C = np.zeros((dv, dv)); Cf = np.zeros((dv, dv)); Cs = np.zeros((dv, dv))
                persist = 0; fast = False; prev_fast = False; ev = st = 0; rec = None; ovs = []
                for t in range(T):
                    Ct = Cts[t]; Pt = P_trues[t]
                    Cf = 0.65 * Cf + 0.35 * Ct; Cs = 0.92 * Cs + 0.08 * Ct
                    _, ef = np.linalg.eigh(Cf); Pf = ef[:, -r:] @ ef[:, -r:].T
                    _, es = np.linalg.eigh(Cs); Ps = es[:, -r:] @ es[:, -r:].T
                    gap = float(np.linalg.norm(Pf - Ps, "fro"))
                    persist = min(persist + 1, 12) if gap > 0.25 else max(persist - 1, 0)
                    if m == "fixed_0.85": gm = 0.85
                    elif m == "v3_delay3": gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 3 else 0.95
                    elif m == "v3_delay4": gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if persist >= 4 else 0.95
                    else:
                        if not fast and persist >= 4: fast = True
                        elif fast and gap < 0.18: fast = False
                        gm = float(np.clip(0.95 - 0.85 * max(0.0, gap - 0.14), 0.68, 0.96)) if fast else 0.95
                    is_f = gm < 0.80
                    if t < 200 or t >= 400:
                        if is_f: st += 1
                        if is_f and not prev_fast: ev += 1
                    prev_fast = is_f
                    C = gm * C + (1.0 - gm) * Ct
                    _, ec = np.linalg.eigh(C)
                    om = float(np.trace((ec[:, -r:] @ ec[:, -r:].T) @ Pt) / r)
                    ovs.append(om)
                    if t >= t_ev and rec is None and om >= 0.98: rec = t - t_ev
                res[m]["ov"].append(float(np.mean(ovs[30:])))
                res[m]["events"].append(float(ev)); res[m]["steps"].append(float(st))
                res[m]["rec"].append(float(rec if rec is not None else 200))
        ci_v4_d4 = _boot_ci_diff(res["v4_hyst_fixed"]["ov"], res["v3_delay4"]["ov"], seed=1)
        out[scen] = {"summary": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in res.items()}, "v4_minus_delay4_ov": ci_v4_d4}
        print(f"  [{scen}]", flush=True)
        for m in names:
            s = out[scen]["summary"][m]
            print(f"    {m:15s} | ov={s['ov']:.4f} | ev={s['events']:4.2f} steps={s['steps']:5.2f} | rec={s['rec']:4.1f}", flush=True)
        print(f"    v4 - v3_delay4 = {ci_v4_d4['mean_diff']:+.5f} [{ci_v4_d4['ci95_lo']:+.5f}, {ci_v4_d4['ci95_hi']:+.5f}]", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q6: Adaptive vs fixed checkpointing under DIFFICULT 12x instability bursts
# ---------------------------------------------------------------------------
def run_q6_hard_instability() -> Dict[str, Any]:
    print("\n=== Q6: Adaptive vs Fixed Checkpointing under Hard 12x Instability Bursts (H=16,384) ===", flush=True)
    H, d, alpha = 16384, 8, 0.25
    I = np.eye(d, dtype=np.float64)
    rng = np.random.default_rng(45600)
    R = rng.normal(size=(d, d)); A = (R - R.T) * 0.12; w = rng.normal(size=d) * 0.45
    z0 = rng.normal(size=d); z0 /= np.linalg.norm(z0)
    def _is_hard_burst(t: int) -> bool:
        return (3000 <= t < 3400) or (11500 <= t < 11900)
    rows = []
    for K in (4, 8, 16):
        for mode in ("fixed", "adaptive"):
            buf = []; tau = 1.0; last_lg = 0.0; cum_lg = 0.0; stride = max(1, H // (K + 1))
            z = z0.copy()
            for t in range(H):
                wt = w * (12.0 if _is_hard_burst(t) else 1.0)
                k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, z))))))
                M = I - 0.5 * alpha * k * A; P = I + 0.5 * alpha * k * A
                Rm = np.linalg.solve(M, P); zn = Rm @ z
                if mode == "fixed":
                    if (t + 1) % stride == 0 and len(buf) < K and (t + 1) < H:
                        buf.append((t + 1, 0.0, zn.copy()))
                else:
                    kp = k * (1.0 - k)
                    u = np.linalg.solve(M, alpha * kp * (A @ (0.5 * (z + zn))))
                    v = Rm.T @ u; denom = 1.0 + float(np.dot(wt, v))
                    cum_lg += math.log(1.0 + (float(np.linalg.norm(v)) * float(np.linalg.norm(wt))) / max(abs(denom), 1e-6))
                    if cum_lg - last_lg >= tau:
                        buf.append((t + 1, cum_lg, zn.copy())); last_lg = cum_lg
                        while len(buf) > K:
                            bi = 0; bs = buf[1][1]
                            for i in range(1, len(buf) - 1):
                                sp = buf[i + 1][1] - buf[i - 1][1]
                                if sp < bs: bs = sp; bi = i
                            buf.pop(bi)
                        if len(buf) == K and cum_lg / float(K) > tau: tau *= 1.5
                z = zn
            ck_map = {st: arr for st, _, arr in buf}; zc = z.copy(); nc = 0
            for t in range(H - 1, -1, -1):
                if (t + 1) in ck_map: zc = ck_map[t + 1].copy()
                wt = w * (12.0 if _is_hard_burst(t) else 1.0); zp = zc.copy()
                for _ in range(16):
                    k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, zp))))))
                    zpn = np.linalg.solve(I + 0.5 * alpha * k * A, (I - 0.5 * alpha * k * A) @ zc)
                    if float(np.linalg.norm(zpn - zp)) < 1e-14: zp = zpn; break
                    zp = zpn
                else:
                    nc += 1
                zc = zp
            err = float(np.linalg.norm(zc - z0))
            rows.append({"K": K, "mode": mode, "z0_err": err, "solver_non_conv": nc, "ckpts": [s for s, _, _ in buf]})
            print(f"  K={K:2d} {mode:8s} | z0_err={err:.3e} | nc={nc}", flush=True)
    return {"H": H, "burst_gain": 12.0, "rows": rows}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
                pairs.append({"claim_id": cid, "gold_doc_id": str(did), "gold_doc_idx": di, "claim": claim, "gold": "supported" if "SUPPORT" in labels else "contradicted"})

    emb = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    db_np = emb.encode(doc_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del emb; torch.cuda.empty_cache()
    db_gpu = torch.tensor(db_np, device="cuda")
    _, _, Vt = np.linalg.svd(db_np, full_matrices=False)
    K_all = F.normalize(torch.tensor((db_np @ Vt[:16].T).astype(np.float32), device="cuda"), dim=-1)
    mid = K_all.shape[0] // 2
    q12 = run_q1_q2_disjoint_control(K_all[:mid], K_all[mid:])
    q35 = run_q3_q5_bm25_e2e_and_trails(doc_ids, doc_sents, doc_texts, pairs, db_gpu)
    q4 = run_q4_delay4_vs_v4()
    q6 = run_q6_hard_instability()

    payload = {
        "protocol": "research_round45_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_Q2_disjoint_dormant_vs_control": q12,
        "Q3_Q5_bm25_e2e_and_all_209_trails": q35,
        "Q4_delay4_vs_v4_hysteresis": q4,
        "Q6_hard_instability_ckpt": q6,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
