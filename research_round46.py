#!/usr/bin/env python3
"""
research_round46.py — Closing all six Round 46 priorities:
  - Q1+Q2+Q3 (CRITICAL): Matched-duration, matched-learning-rule dormant-memory
        control (T1 + dt total steps, identical eta_d & CUSUM warmup, disjoint
        SciFact halves K_train/K_eval, 30 seeds) + ZERO-SUPERVISION selective
        Q0 router reactivation (measuring both old Q0 MSE and unrelated Q1 MSE!).
  - Q4 (HIGH): Diagnose the 22 persistent false contradictions under unrelated
        evidence replacement across 3 independent offsets (+500, +1000, +1500),
        measuring negation/polarity marker rate and claim-only prior bias.
  - Q5 (HIGH): Complete-trajectory checkpoint accuracy (max_seg_err AND z0_err)
        across 10 independent randomized 12x-burst instability seeds (H=16,384,
        K in {4, 8, 16}).
  - Q6 (HIGH): Validate v3_delay4 vs fixed_0.85/v3_delay3/v4_hyst_fixed on longer
        nonstationary streams (T=2,400, 60 seeds, 7 consecutive regimes).

Writes structured JSON to runs_v3/research_round46/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round46"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_data" / "scifact_full" / "data"
R45_RESULTS = v2.REPO_ROOT / "runs_v3" / "research_round45" / "results.json"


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
# Q1+Q2+Q3: Matched-duration, matched-rule control + selective Q0 reactivation
# ---------------------------------------------------------------------------
def run_q1_q2_q3_matched_control(K_train: torch.Tensor, K_eval: torch.Tensor) -> Dict[str, Any]:
    print("\n=== Q1-Q3: Matched-Duration Control + Selective Zero-Supervision Q0 Reactivation (30 Seeds) ===", flush=True)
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

    def _new_state():
        Qa0 = torch.eye(dv, device="cuda")[:, :4]; Qa1 = torch.eye(dv, device="cuda")[:, 4:]
        return {
            "r_u": torch.full((B, dv), 0.15, device="cuda"), "c_u": torch.zeros(B, dv, device="cuda"),
            "r_h": torch.full((B, dv), 0.15, device="cuda"), "c_h": torch.zeros(B, dv, device="cuda"),
            "pa_h": torch.zeros(B, dv, device="cuda"), "lw_po": torch.zeros(B, dv, 4, device="cuda"),
            "lw_ag": torch.zeros(B, 2, 4, device="cuda"), "C_s": torch.zeros(dv, dv, device="cuda"),
            "Qa0": Qa0, "Qa1": Qa1, "Pa0": Qa0 @ Qa0.T, "Pa1": Qa1 @ Qa1.T,
        }

    def _step(Ms, st, kt, vt, t):
        # IDENTICAL learning rule, schedule eta_d, and Tw warmup for BOTH models!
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

    rec = {dt: {"exp_probe": [], "ctrl_probe": [], "act_q0": [], "sel_q0": [], "act_q1": [], "sel_q1": []} for dt in dts}
    for seed in range(46100, 46130):
        g = torch.Generator(device="cuda").manual_seed(seed)
        Q_mat, _ = torch.linalg.qr(torch.randn(dv, dv, device="cuda", generator=g))
        Q0 = Q_mat[:, :4]; Q1 = Q_mat[:, 4:]; P0 = Q0 @ Q0.T
        W1 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        W2 = torch.randn(dk, dv, device="cuda", generator=g) * 0.5
        q_tr = K_train[torch.randint(0, N_tr, (64,), device="cuda", generator=g)]; sq_tr = _feat(q_tr)
        y_tr_old = (q_tr @ W1 + 2.0 * (q_tr @ W2).square()) @ Q0
        q_te = K_eval[torch.randint(0, N_ev, (64,), device="cuda", generator=g)]; sq_te = _feat(q_te)
        y_te_base = q_te @ W1 + 2.0 * (q_te @ W2).square()
        y_te_old = y_te_base @ Q0; y_te_q1 = y_te_base @ Q1

        with torch.no_grad():
            Ms_exp = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_exp = _new_state()
            Ms_ctl = {m: torch.zeros(B, dv, Df, device="cuda") for m in experts}; st_ctl = _new_state()
            snap_lw0 = None; snap_Pa0 = None; snap_Pa1 = None
            for t in range(1, T_max + 1):
                kt = K_train[torch.randint(0, N_tr, (B,), device="cuda", generator=g)]
                base = kt @ W1 + 2.0 * (kt @ W2).square()
                erased = base - (base @ P0)
                flip = (1.0 - 2.0 * (torch.rand(B, 1, device="cuda", generator=g) < 0.15).float())
                vt_exp = (base if t <= T1 else erased) * flip
                vt_ctl = erased * flip  # MATCHED duration & schedule, NEVER saw Q0!
                _step(Ms_exp, st_exp, kt, vt_exp, t)
                _step(Ms_ctl, st_ctl, kt, vt_ctl, t)
                if t == T1:
                    snap_lw0 = st_exp["lw_ag"][:, 0].clone()
                    snap_Pa0 = st_exp["Pa0"].clone()
                    snap_Pa1 = st_exp["Pa1"].clone()
                dt = t - T1
                if dt in dts:
                    def _eval_sel(lw0, lw1, p0, p1):
                        Mm = [Ms_exp[m].mean(dim=0) for m in experts]
                        qp = torch.stack([sq_te @ mm.T for mm in Mm], dim=2)
                        w0 = torch.softmax(lw0, -1).mean(dim=0)
                        w1 = torch.softmax(lw1, -1).mean(dim=0)
                        y = (qp * w0.view(1, 1, 4)).sum(-1) @ p0 + (qp * w1.view(1, 1, 4)).sum(-1) @ p1
                        return float((y @ Q0 - y_te_old).square().mean().item()), float((y @ Q1 - y_te_q1).square().mean().item())
                    aq0, aq1 = _eval_sel(st_exp["lw_ag"][:, 0], st_exp["lw_ag"][:, 1], st_exp["Pa0"], st_exp["Pa1"])
                    # Selective reactivation: restore ONLY Q0 router slot, keep current Q1 slot!
                    sq0, sq1 = _eval_sel(snap_lw0, st_exp["lw_ag"][:, 1], snap_Pa0, st_exp["Pa1"])
                    rec[dt]["act_q0"].append(aq0); rec[dt]["sel_q0"].append(sq0)
                    rec[dt]["act_q1"].append(aq1); rec[dt]["sel_q1"].append(sq1)
                    rec[dt]["exp_probe"].append(_probe_mse(Ms_exp, sq_tr, y_tr_old, sq_te, y_te_old))
                    rec[dt]["ctrl_probe"].append(_probe_mse(Ms_ctl, sq_tr, y_tr_old, sq_te, y_te_old))

    out = {}
    for dt in dts:
        s = {k: float(np.mean(v)) for k, v in rec[dt].items()}
        ci_p = _boot_ci_diff(rec[dt]["exp_probe"], rec[dt]["ctrl_probe"], seed=dt)
        ci_s0 = _boot_ci_diff(rec[dt]["sel_q0"], rec[dt]["act_q0"], seed=dt + 1)
        ci_s1 = _boot_ci_diff(rec[dt]["sel_q1"], rec[dt]["act_q1"], seed=dt + 2)
        s["exp_minus_matched_ctrl_probe"] = ci_p
        s["sel_minus_act_q0"] = ci_s0
        s["sel_minus_act_q1"] = ci_s1
        out[f"dt={dt}"] = s
        print(
            f"  dt={dt:3d} | exp_probe={s['exp_probe']:.4f} vs MATCHED_ctrl={s['ctrl_probe']:.4f} ({ci_p['mean_diff']:+.4f}) | "
            f"sel_Q0: {s['act_q0']:.4f}->{s['sel_q0']:.4f} ({ci_s0['mean_diff']:+.4f}) | "
            f"Q1_static: {s['act_q1']:.4f}->{s['sel_q1']:.4f} ({ci_s1['mean_diff']:+.4f})",
            flush=True,
        )
    return {"horizons": out}


# ---------------------------------------------------------------------------
# Q4: Diagnose persistent false contradictions across 3 unrelated offsets
# ---------------------------------------------------------------------------
def run_q4_false_contradictions() -> Dict[str, Any]:
    print("\n=== Q4: Diagnosing Persistent False Contradictions under Unrelated Evidence ===", flush=True)
    r45 = json.loads(R45_RESULTS.read_text())
    trails = r45["Q3_Q5_bm25_e2e_and_all_209_trails"]["all_209_trails"]
    pers_con = [t for t in trails if t["cf_3way"] == "contradicted"]
    other_tr = [t for t in trails if t["cf_3way"] != "contradicted"]

    # Load claim texts & corpus
    claims_map = {}
    with open(SCIFACT_DIR / "claims_dev.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); claims_map[r["id"]] = r["claim"].strip()
    doc_ids, doc_sents = [], []
    with open(SCIFACT_DIR / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); doc_ids.append(str(r["doc_id"])); doc_sents.append(r["abstract"])
    id_to_idx = {d: i for i, d in enumerate(doc_ids)}

    neg_re = re.compile(r"\b(no|not|never|none|cannot|decreases?|reduces?|lowers?|inhibits?|suppresses?|prevents?|blocks?|impairs?|fails?|lacks?|without|absent|worse|less)\b", re.I)
    pc_neg = sum(1 for t in pers_con if neg_re.search(claims_map.get(t["claim_id"], "")))
    ot_neg = sum(1 for t in other_tr if neg_re.search(claims_map.get(t["claim_id"], "")))

    nli = CrossEncoder("cross-encoder/nli-MiniLM2-L6-H768", device="cuda")
    # Re-test ALL 209 claims against 3 independent unrelated document offsets
    offset_stats = {}
    for off in (500, 1000, 1500):
        cf_pairs = []
        for t in trails:
            di = (id_to_idx[t["retrieved_doc_id"]] + off) % len(doc_sents)
            ev = " ".join(s.strip() for s in doc_sents[di][:2])
            cf_pairs.append((ev, claims_map[t["claim_id"]]))
        lgs = nli.predict(cf_pairs, batch_size=64, show_progress_bar=False)
        preds = [int(np.argmax(lg)) for lg in lgs]
        offset_stats[f"offset_{off}"] = {
            "supported": sum(1 for p in preds if p == 1),
            "contradicted": sum(1 for p in preds if p == 0),
            "neutral": sum(1 for p in preds if p == 2),
        }
    print(f"  Persistent false contradictions in R45: n={len(pers_con)}/209 | neg/dec marker rate: {pc_neg}/{len(pers_con)} ({pc_neg/max(len(pers_con),1):.3f}) vs others: {ot_neg}/{len(other_tr)} ({ot_neg/max(len(other_tr),1):.3f})", flush=True)
    for k, v in offset_stats.items():
        print(f"  {k}: {v}", flush=True)
    return {
        "r45_persistent_contradicted_n": len(pers_con),
        "negation_marker_rate_false_con": float(pc_neg / max(len(pers_con), 1)),
        "negation_marker_rate_others": float(ot_neg / max(len(other_tr), 1)),
        "three_offset_counts": offset_stats,
        "sample_false_con_claims": [claims_map[t["claim_id"]] for t in pers_con[:8]],
    }


# ---------------------------------------------------------------------------
# Q5: Complete-trajectory checkpoint accuracy across 10 instability seeds
# ---------------------------------------------------------------------------
def run_q5_ckpt_10seeds() -> Dict[str, Any]:
    print("\n=== Q5: Complete-Trajectory Checkpoint Accuracy (max_seg_err & z0_err, 10 Seeds) ===", flush=True)
    H, d, alpha = 16384, 8, 0.25
    I = np.eye(d, dtype=np.float64)
    rows = []
    for K in (4, 8, 16):
        f_max, a_max, f_z0, a_z0 = [], [], [], []
        for seed in range(46500, 46510):
            rng = np.random.default_rng(seed)
            R = rng.normal(size=(d, d)); A = (R - R.T) * 0.12; w = rng.normal(size=d) * 0.45
            z0 = rng.normal(size=d); z0 /= np.linalg.norm(z0)
            b1 = int(rng.integers(1500, 6000)); b2 = int(rng.integers(9000, 14000))
            def _ib(t: int) -> bool: return (b1 <= t < b1 + 400) or (b2 <= t < b2 + 400)
            z_hist = np.empty((H + 1, d), dtype=np.float64); z_hist[0] = z0
            buf_a = []; tau = 1.0; last_lg = 0.0; cum_lg = 0.0
            z = z0.copy()
            for t in range(H):
                wt = w * (12.0 if _ib(t) else 1.0)
                k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, z))))))
                M = I - 0.5 * alpha * k * A; P = I + 0.5 * alpha * k * A
                Rm = np.linalg.solve(M, P); zn = Rm @ z
                kp = k * (1.0 - k)
                u = np.linalg.solve(M, alpha * kp * (A @ (0.5 * (z + zn))))
                v = Rm.T @ u; denom = 1.0 + float(np.dot(wt, v))
                cum_lg += math.log(1.0 + (float(np.linalg.norm(v)) * float(np.linalg.norm(wt))) / max(abs(denom), 1e-6))
                if cum_lg - last_lg >= tau:
                    buf_a.append((t + 1, cum_lg)); last_lg = cum_lg
                    while len(buf_a) > K:
                        bi = 0; bs = buf_a[1][1]
                        for i in range(1, len(buf_a) - 1):
                            sp = buf_a[i + 1][1] - buf_a[i - 1][1]
                            if sp < bs: bs = sp; bi = i
                        buf_a.pop(bi)
                    if len(buf_a) == K and cum_lg / float(K) > tau: tau *= 1.5
                z = zn; z_hist[t + 1] = z
            ck_f = [int(round(i * H / (K + 1))) for i in range(1, K + 1)]
            ck_a = [s for s, _ in buf_a]
            def _eval(ck):
                cs = set(ck); zc = z_hist[-1].copy(); me = 0.0
                for t in range(H - 1, -1, -1):
                    if (t + 1) in cs: zc = z_hist[t + 1].copy()
                    wt = w * (12.0 if _ib(t) else 1.0); zp = zc.copy()
                    for _ in range(16):
                        k = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(np.dot(wt, zp))))))
                        zpn = np.linalg.solve(I + 0.5 * alpha * k * A, (I - 0.5 * alpha * k * A) @ zc)
                        if float(np.linalg.norm(zpn - zp)) < 1e-14: zp = zpn; break
                        zp = zpn
                    zc = zp
                    e = float(np.linalg.norm(zc - z_hist[t]))
                    if e > me: me = e
                return me, float(np.linalg.norm(zc - z0))
            mef, zef = _eval(ck_f); mea, zea = _eval(ck_a)
            f_max.append(mef); a_max.append(mea); f_z0.append(zef); a_z0.append(zea)
        wins = sum(1 for fm, am in zip(f_max, a_max) if am < fm)
        row = {
            "K": K,
            "fixed_med_max_seg": float(np.median(f_max)), "adaptive_med_max_seg": float(np.median(a_max)),
            "fixed_med_z0": float(np.median(f_z0)), "adaptive_med_z0": float(np.median(a_z0)),
            "adaptive_wins_max_seg_of_10": wins,
        }
        rows.append(row)
        print(f"  K={K:2d} | max_seg: fixed={row['fixed_med_max_seg']:.3e} vs adapt={row['adaptive_med_max_seg']:.3e} (wins={wins}/10) | z0: fixed={row['fixed_med_z0']:.3e} vs adapt={row['adaptive_med_z0']:.3e}", flush=True)
    return {"H": H, "n_seeds": 10, "rows": rows}


# ---------------------------------------------------------------------------
# Q6: Long nonstationary stream (T=2,400, 60 seeds, 7 consecutive regimes)
# ---------------------------------------------------------------------------
def _skew_rot(dv: int, i: int, j: int, theta: float) -> np.ndarray:
    R = np.eye(dv, dtype=np.float64); c, s = math.cos(theta), math.sin(theta)
    R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def run_q6_long_nonstationary() -> Dict[str, Any]:
    print("\n=== Q6: Long Nonstationary Stream (T=2,400, 60 Seeds, 7 Regimes) ===", flush=True)
    dv, r, T, n_seeds = 8, 4, 2400, 60
    names = ("fixed_0.85", "v3_delay3", "v3_delay4", "v4_hyst_fixed")
    res = {m: [] for m in names}
    for seed in range(n_seeds):
        rng = np.random.default_rng(46600 + seed)
        Q0, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U0 = Q0[:, :r].copy(); U1 = _skew_rot(dv, 0, 4, 1.3) @ _skew_rot(dv, 1, 5, 1.0) @ U0
        U2 = _skew_rot(dv, 2, 6, 1.1) @ U1
        spikes = set()
        for _ in range(18):
            s0 = int(rng.integers(30, T - 20))
            for k in range(s0, min(T, s0 + int(rng.integers(1, 6)))): spikes.add(k)
        Cts, Pts = [], []
        for t in range(T):
            if t < 350: Ut = U0
            elif t < 700: Ut = U1
            elif t < 1100: Ut = _skew_rot(dv, 0, 4, 0.7 * math.sin(2.0 * math.pi * (t - 700) / 60.0)) @ U1
            elif t < 1450: Ut = U1
            elif t < 1800: Ut = U2
            elif t < 2100: Ut = U1
            else: Ut = U0
            Pt = Ut @ Ut.T; Pts.append(Pt)
            ns = 10.0 if t in spikes else 0.35
            L = np.linalg.cholesky(2.0 * Pt + ns * np.eye(dv))
            S = rng.normal(size=(24, dv)) @ L.T
            Cts.append((S.T @ S) / 24.0)
        for m in names:
            C = np.zeros((dv, dv)); Cf = np.zeros((dv, dv)); Cs = np.zeros((dv, dv))
            persist = 0; fast = False; ovs = []
            for t in range(T):
                Ct = Cts[t]; Pt = Pts[t]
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
                C = gm * C + (1.0 - gm) * Ct
                _, ec = np.linalg.eigh(C)
                ovs.append(float(np.trace((ec[:, -r:] @ ec[:, -r:].T) @ Pt) / r))
            res[m].append(float(np.mean(ovs[40:])))
    summary = {m: float(np.mean(res[m])) for m in names}
    ci_d4_f = _boot_ci_diff(res["v3_delay4"], res["fixed_0.85"], seed=1)
    ci_d4_v4 = _boot_ci_diff(res["v3_delay4"], res["v4_hyst_fixed"], seed=2)
    for m in names:
        print(f"  {m:15s} | ov={summary[m]:.4f}", flush=True)
    print(f"  delay4 - fixed_0.85 = {ci_d4_f['mean_diff']:+.5f} [{ci_d4_f['ci95_lo']:+.5f}, {ci_d4_f['ci95_hi']:+.5f}]", flush=True)
    print(f"  delay4 - v4_hyst    = {ci_d4_v4['mean_diff']:+.5f} [{ci_d4_v4['ci95_lo']:+.5f}, {ci_d4_v4['ci95_hi']:+.5f}]", flush=True)
    return {"T": T, "n_seeds": n_seeds, "summary": summary, "delay4_minus_fixed": ci_d4_f, "delay4_minus_v4": ci_d4_v4}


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

    q123 = run_q1_q2_q3_matched_control(K_all[:mid], K_all[mid:])
    q4 = run_q4_false_contradictions()
    q5 = run_q5_ckpt_10seeds()
    q6 = run_q6_long_nonstationary()

    payload = {
        "protocol": "research_round46_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_Q2_Q3_matched_control_selective_react": q123,
        "Q4_false_contradictions": q4,
        "Q5_ckpt_10seeds_max_seg": q5,
        "Q6_long_nonstationary_stream": q6,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
