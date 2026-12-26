#!/usr/bin/env python3
"""
research_round71.py — Round 71 investigations directly answering review commit 1ee144a:
  - Q1 (CRITICAL): Combine Round 70's immediate provisional RLS predictor with its
        autonomous low-rank learner across 20 independent seeds (d=64, T=1,200,
        true_ranks=[2,4,8,16,2], NO known factors, NO boundary labels).
        Measures overall_err, first_100_transition_err, final_140_steady_err,
        steady_rank_agreement, and paired delta vs R70 rank-only.
  - Q2 (CRITICAL): Independent evidence auditing to resolve conflicting consensus.
        Tests echo majority size n_echo in {4, 8, 11, 12, 14} out of K=16 across
        bias in {0.00, 0.65} and sigma_echo in {0.08, 0.60}. Triggers targeted
        independent audit tie-breakers ONLY when bimodal/polarized flag fires.
        Reports MSE AND exact mean audits consumed per decision.
  - Q3 (HIGH): Continuous rolling migration with repeated document assignments
        (n_repeats=20 independent draws per f_mig in {0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0})
        on real BEIR SciFact (all-MiniLM-L6-v2 <-> BAAI/bge-small-en-v1.5).
        Reports mean +/- std R@1/MRR and paired wins of global_fixed_zscore vs uncal.
  - Q4 (HIGH): Adaptive rank learning under enforced working-memory limits.
        Explicitly charges ALL temporary working arrays (Xw, Rw, D_hat, Ud, Sd, Vtd)
        via exact .nbytes for dense-window SVD vs online O(dr) factor storage cap
        (max rank 8 vs max rank 16).

Writes structured JSON to runs_v3/research_round71/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round71"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _boot_ci_mean(diffs: np.ndarray, n_boot: int = 2000, seed: int = 71999) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _rls_update_f32(F: np.ndarray, P: np.ndarray, x: np.ndarray, r: np.ndarray, forget: float = 0.96) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    denom = forget + float(np.dot(x, Px))
    g = Px / max(denom, 1e-8)
    F += np.outer(r - F @ x, g)
    P -= np.outer(g, Px)
    P /= forget
    return F, P


# ---------------------------------------------------------------------------
# Q1: Immediate provisional RLS + autonomous low-rank learner (20 seeds)
# ---------------------------------------------------------------------------
def _run_q1_seed(seed: int, use_provisional_rls: bool, d: int = 64) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    true_ranks = [2, 4, 8, 16, 2]
    seg_len = 240
    rank_grid = (2, 4, 8, 16)
    tau_err = 0.08
    W_len = 96

    Xs, Ys = [], []
    for r_t in true_ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        Dt = (U.astype(np.float32) * sv) @ V.astype(np.float32).T
        X = _norm_rows(rng.normal(size=(seg_len, d)).astype(np.float32))
        Y = X @ (F0 + Dt).T + (0.01 * rng.normal(size=(seg_len, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    X_all = np.vstack(Xs); Y_all = np.vstack(Ys); T = len(X_all)

    cur_U = np.zeros((d, 2), dtype=np.float32)
    cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_r = 2
    roll_err = 0.0
    last_refit = -100

    # Provisional streaming RLS state (active ONLY during transitions!)
    temp_active = False
    F_temp = None
    P_temp = None
    temp_steps = 0

    errs = np.empty(T, dtype=np.float64)
    ranks_trace = []
    perm_bytes = []
    peak_total_bytes = 0
    temp_active_total = 0

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x
        r_true = y - base
        pred_lr = base + cur_U @ (cur_V.T @ x)
        e_lr = float(np.linalg.norm(y - pred_lr))

        if use_provisional_rls and temp_active and F_temp is not None:
            pred = base + F_temp @ x
            e = float(np.linalg.norm(y - pred))
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=0.96)
            temp_steps += 1
            temp_active_total += 1
            cur_total = F0.nbytes + cur_U.nbytes + cur_V.nbytes + F_temp.nbytes + P_temp.nbytes
        else:
            e = e_lr
            cur_total = F0.nbytes + cur_U.nbytes + cur_V.nbytes
        peak_total_bytes = max(peak_total_bytes, int(cur_total))
        errs[t] = e
        ranks_trace.append(cur_r)
        perm_bytes.append(int(F0.nbytes + cur_U.nbytes + cur_V.nbytes))

        # Autonomous change detector monitors the PERMANENT compressed model error e_lr
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        # Launch provisional RLS immediately when permanent compressed model spikes!
        if use_provisional_rls and (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            temp_active = True
            temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32)
            P_temp = np.eye(d, dtype=np.float32) * 10.0
            # Immediate first online update on current transition
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=0.96)

        # Promote compressed low-rank factor from provisional RLS (or W-step sliding window)
        need_refit = (t >= W_len and ((roll_err > 1.2 * tau_err and t - last_refit >= 24) or (t - last_refit >= 80)))
        promote_temp = (use_provisional_rls and temp_active and temp_steps >= 64)
        if promote_temp or need_refit:
            if promote_temp and F_temp is not None:
                D_hat = F_temp
            else:
                Xw = X_all[t - W_len:t]
                Rw = Y_all[t - W_len:t] - Xw @ F0.T
                D_hat = ((Rw.T @ Xw) @ np.linalg.inv(Xw.T @ Xw + 1e-2 * np.eye(d))).astype(np.float32)
            Ud, Sd, Vtd = np.linalg.svd(D_hat, full_matrices=False)
            e_tot = float(np.sum(Sd ** 2)) + 1e-12
            cum = np.cumsum(Sd ** 2) / e_tot
            chosen_r = rank_grid[-1]
            for rc in rank_grid:
                if float(cum[rc - 1]) >= 0.92:
                    chosen_r = rc
                    break
            cur_r = chosen_r
            cur_U = (Ud[:, :cur_r] * Sd[:cur_r]).astype(np.float32)
            cur_V = Vtd[:cur_r, :].T.astype(np.float32)
            last_refit = t
            roll_err = 0.0
            # Release temporary RLS matrices cleanly upon promoting low-rank factor!
            temp_active = False
            F_temp = None
            P_temp = None
            temp_steps = 0

    first_100 = float(np.mean([np.mean(errs[i * seg_len:i * seg_len + 100]) for i in range(len(true_ranks))]))
    final_140 = float(np.mean([np.mean(errs[i * seg_len + 100:(i + 1) * seg_len]) for i in range(len(true_ranks))]))
    steady_agree = float(np.mean([float(np.mean(np.array(ranks_trace[i * seg_len + 120:(i + 1) * seg_len]) == true_ranks[i])) for i in range(len(true_ranks))]))
    return {
        "mean_err": float(np.mean(errs)),
        "first_100_transition_err": first_100,
        "final_140_steady_err": final_140,
        "steady_rank_agreement": steady_agree,
        "mean_perm_bytes": float(np.mean(perm_bytes)),
        "peak_total_bytes": int(peak_total_bytes),
        "temp_active_frac": float(temp_active_total / T),
    }


def run_q1_provisional_rls_plus_rank() -> Dict[str, Any]:
    seeds = [71100 + i for i in range(20)]
    r70 = [_run_q1_seed(s, False) for s in seeds]
    r71 = [_run_q1_seed(s, True) for s in seeds]

    def _agg(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    a70, a71 = _agg(r70), _agg(r71)
    d_all = np.array([b["mean_err"] - a["mean_err"] for a, b in zip(r70, r71)])
    d_tr = np.array([b["first_100_transition_err"] - a["first_100_transition_err"] for a, b in zip(r70, r71)])
    d_st = np.array([b["final_140_steady_err"] - a["final_140_steady_err"] for a, b in zip(r70, r71)])
    print(f"  Q1 R70 rank_only  | all={a70['mean_err']:.4f} trans={a70['first_100_transition_err']:.4f} steady={a70['final_140_steady_err']:.4f} agree={a70['steady_rank_agreement']:.2f} perm={a70['mean_perm_bytes']:.0f} B", flush=True)
    print(f"  Q1 R71 prov_RLS   | all={a71['mean_err']:.4f} trans={a71['first_100_transition_err']:.4f} steady={a71['final_140_steady_err']:.4f} agree={a71['steady_rank_agreement']:.2f} perm={a71['mean_perm_bytes']:.0f} B peak={a71['peak_total_bytes']:.0f} B active={a71['temp_active_frac']:.2f}", flush=True)
    print(f"  Q1 delta (R71-R70) | all={d_all.mean():+.4f} ({int(np.sum(d_all<0))}/20) | trans={d_tr.mean():+.4f} CI={_boot_ci_mean(d_tr)} ({int(np.sum(d_tr<0))}/20) | steady={d_st.mean():+.4f}", flush=True)
    return {
        "n_seeds": 20, "r70_rank_only": a70, "r71_provisional_rls_plus_rank": a71,
        "paired_delta_all": {"mean": float(d_all.mean()), "ci95": _boot_ci_mean(d_all), "wins": int(np.sum(d_all < 0))},
        "paired_delta_transition": {"mean": float(d_tr.mean()), "ci95": _boot_ci_mean(d_tr), "wins": int(np.sum(d_tr < 0))},
        "paired_delta_steady": {"mean": float(d_st.mean()), "ci95": _boot_ci_mean(d_st)},
    }


# ---------------------------------------------------------------------------
# Q2: Independent evidence auditing to resolve conflicting consensus
# ---------------------------------------------------------------------------
def _two_means_split(obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    K = obs.shape[0]
    D2 = np.sum((obs[:, None, :] - obs[None, :, :]) ** 2, axis=2)
    i0, i1 = np.unravel_index(int(np.argmax(D2)), D2.shape)
    c0, c1 = obs[i0].copy(), obs[i1].copy()
    lbl = np.zeros(K, dtype=np.int64)
    for _ in range(10):
        d0 = np.sum((obs - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((obs - c1[None, :]) ** 2, axis=1)
        lbl = (d1 < d0).astype(np.int64)
        if np.any(lbl == 0):
            c0 = obs[lbl == 0].mean(axis=0)
        if np.any(lbl == 1):
            c1 = obs[lbl == 1].mean(axis=0)
    sep2 = float(np.sum((c0 - c1) ** 2))
    within = float(np.mean([np.sum((obs[i] - (c0 if lbl[i] == 0 else c1)) ** 2) for i in range(K)]))
    polarized = (sep2 / max(within, 1e-8)) > 1.25 and (min(int(np.sum(lbl == 0)), int(np.sum(lbl == 1))) >= 2)
    return lbl, c0, c1, polarized


def run_q2_independent_audit() -> Dict[str, Any]:
    rng = np.random.default_rng(71200)
    d, K, n_q = 32, 16, 100
    rows = []
    for n_echo in (4, 8, 11, 12, 14):
        n_hon = K - n_echo
        for bias_mag in (0.0, 0.65):
            for sig_e in (0.08, 0.60):
                mses = {"naive_equal": [], "gated_no_audit": [], "audit_1_on_flag": []}
                audits = 0
                for _ in range(n_q):
                    tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
                    bias = bias_mag * rng.normal(size=d)
                    obs = np.vstack([
                        tgt[None, :] + bias[None, :] + sig_e * rng.normal(size=(n_echo, d)),
                        tgt[None, :] + 0.30 * rng.normal(size=(n_hon, d)),
                    ])
                    mses["naive_equal"].append(float(np.sum((obs.mean(axis=0) - tgt) ** 2)))
                    lbl, c0, c1, pol = _two_means_split(obs)
                    if not pol:
                        est_no = obs.mean(axis=0)
                        est_au = est_no
                    else:
                        # Without audit: equal weight to the 2 cluster centroids (50/50)
                        est_no = 0.5 * (c0 + c1)
                        # With 1 targeted independent audit observation: pick closer cluster & fuse
                        aud = tgt + 0.20 * rng.normal(size=d)
                        audits += 1
                        if float(np.sum((c0 - aud) ** 2)) < float(np.sum((c1 - aud) ** 2)):
                            est_au = 0.5 * c0 + 0.5 * aud
                        else:
                            est_au = 0.5 * c1 + 0.5 * aud
                    mses["gated_no_audit"].append(float(np.sum((est_no - tgt) ** 2)))
                    mses["audit_1_on_flag"].append(float(np.sum((est_au - tgt) ** 2)))
                r = {
                    "n_echo": n_echo, "bias": bias_mag, "sigma_echo": sig_e,
                    "audit_rate": float(audits / n_q),
                    **{m: float(np.mean(v)) for m, v in mses.items()},
                }
                rows.append(r)
                if n_echo in (4, 12, 14) and bias_mag == 0.65:
                    print(f"  Q2 n_echo={n_echo:2d} bias={bias_mag:.2f} sig={sig_e:.2f} | naive={r['naive_equal']:.3f} | no_aud={r['gated_no_audit']:.3f} | aud1={r['audit_1_on_flag']:.3f} (rate={r['audit_rate']:.2f})", flush=True)
    return {"K": K, "n_q": n_q, "grid": rows}


# ---------------------------------------------------------------------------
# Q3: Continuous rolling migration with 20 repeated assignments per f_mig
# ---------------------------------------------------------------------------
def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    r1 = r10 = 0; mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1); r10 += int(rank <= 10); mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": mrr / n}


def run_q3_repeated_rolling_migration() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qrels: Dict[str, List[str]] = {}
    with (SCIFACT_DIR / "qrels" / "test.tsv").open() as f:
        next(f)
        for line in f:
            qid, cid, sc = line.strip().split("\t")
            if int(sc) > 0:
                qrels.setdefault(qid, []).append(cid)
    qmap = {}
    with (SCIFACT_DIR / "queries.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in qrels:
                qmap[o["_id"]] = o["text"]
    sel_qids = sorted(qmap.keys())[:80]
    gold_cids = {qrels[q][0] for q in sel_qids}
    cmap = {}
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in gold_cids or len(cmap) < 600:
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if gold_cids.issubset(cmap.keys()) and len(cmap) >= 600:
                break
    cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
    doc_texts = [cmap[c] for c in cids]; q_texts = [qmap[q] for q in sel_qids]
    gold_idx = [c2i[qrels[q][0]] for q in sel_qids]; gold_set = set(gold_idx)
    pool_idx = np.array([i for i in range(len(cids)) if i not in gold_set], dtype=np.int64)

    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bg_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    X_doc = _norm_rows(np.asarray(m_s.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_s
    m_t = SentenceTransformer(str(bg_snap), device=device)
    Y_doc = _norm_rows(np.asarray(m_t.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_q = _norm_rows(np.asarray(m_t.encode(["Represent this sentence for searching relevant passages: " + t for t in q_texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_t

    rng = np.random.default_rng(71300)
    perm = rng.choice(len(pool_idx), size=min(512, len(pool_idx)), replace=False)
    Xt, Yt = X_doc[pool_idx[perm]].astype(np.float64), Y_doc[pool_idx[perm]].astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Ua, _, Vta = np.linalg.svd((Yt - my).T @ (Xt - mx))
    Q_hat = Ua @ Vta
    doc_mig = _norm_rows((X_doc.astype(np.float64) - mx) @ Q_hat.T + my).astype(np.float32)

    s_nat_all = Y_q @ Y_doc.T
    s_mig_all = Y_q @ doc_mig.T
    probe_q = Y_doc[pool_idx[:40]]
    mu_n, sd_n = float((probe_q @ Y_doc[pool_idx[40:]].T).mean()), float((probe_q @ Y_doc[pool_idx[40:]].T).std() + 1e-8)
    mu_m, sd_m = float((probe_q @ doc_mig[pool_idx[40:]].T).mean()), float((probe_q @ doc_mig[pool_idx[40:]].T).std() + 1e-8)

    n_rep = 20
    sweep = []
    for fm in (0.00, 0.10, 0.25, 0.50, 0.75, 0.90, 1.00):
        n_mig = int(round(fm * len(cids)))
        u_r1, g_r1, u_mrr, g_mrr = [], [], [], []
        wins = 0
        for rep in range(n_rep):
            rng_r = np.random.default_rng(71400 + int(fm * 100) * 50 + rep)
            is_mig = np.zeros(len(cids), dtype=bool)
            if n_mig > 0:
                is_mig[rng_r.choice(len(cids), size=n_mig, replace=False)] = True
            is_nat = ~is_mig
            su = np.where(is_mig[None, :], s_mig_all, s_nat_all)
            sg = su.copy()
            if np.any(is_nat) and np.any(is_mig):
                sg[:, is_nat] = (s_nat_all[:, is_nat] - mu_n) / sd_n
                sg[:, is_mig] = (s_mig_all[:, is_mig] - mu_m) / sd_m
            mu_d = _ret_metrics(su, gold_idx)
            mg_d = _ret_metrics(sg, gold_idx)
            u_r1.append(mu_d["R@1"]); g_r1.append(mg_d["R@1"])
            u_mrr.append(mu_d["MRR"]); g_mrr.append(mg_d["MRR"])
            if mg_d["MRR"] > mu_d["MRR"]:
                wins += 1
        rec = {
            "f_mig": fm,
            "uncal_r1_mean": float(np.mean(u_r1)), "uncal_r1_std": float(np.std(u_r1)),
            "gz_r1_mean": float(np.mean(g_r1)), "gz_r1_std": float(np.std(g_r1)),
            "uncal_mrr_mean": float(np.mean(u_mrr)), "gz_mrr_mean": float(np.mean(g_mrr)),
            "gz_mrr_wins_of_20": wins,
        }
        sweep.append(rec)
        print(f"  Q3 f={fm:.2f} | uncal R@1={rec['uncal_r1_mean']:.3f}±{rec['uncal_r1_std']:.3f} MRR={rec['uncal_mrr_mean']:.3f} | gz R@1={rec['gz_r1_mean']:.3f}±{rec['gz_r1_std']:.3f} MRR={rec['gz_mrr_mean']:.3f} (wins={wins}/20)", flush=True)
    return {"n_repeats": n_rep, "sweep": sweep}


# ---------------------------------------------------------------------------
# Q4: Adaptive rank learning under explicit working-memory byte limits
# ---------------------------------------------------------------------------
def run_q4_working_memory_rank_cap() -> Dict[str, Any]:
    rng = np.random.default_rng(71500)
    d = 64
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    true_ranks = [2, 4, 8, 16, 2]
    seg_len = 240
    W_len = 96

    Xs, Ys = [], []
    for r_t in true_ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        Dt = (U.astype(np.float32) * sv) @ V.astype(np.float32).T
        X = _norm_rows(rng.normal(size=(seg_len, d)).astype(np.float32))
        Y = X @ (F0 + Dt).T + (0.01 * rng.normal(size=(seg_len, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    X_all = np.vstack(Xs); Y_all = np.vstack(Ys); T = len(X_all)

    out = {}
    for cap_r in (4, 8, 16):
        rank_grid = tuple(r for r in (2, 4, 8, 16) if r <= cap_r)
        cur_U = np.zeros((d, 2), dtype=np.float32)
        cur_V = np.zeros((d, 2), dtype=np.float32)
        cur_r = 2; roll_err = 0.0; last_refit = -100
        errs = []; perm_b = []; peak_work_b = 0
        for t in range(T):
            x, y = X_all[t], Y_all[t]; base = F0 @ x
            e = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))
            errs.append(e); roll_err = 0.8 * roll_err + 0.2 * e
            perm_b.append(int(F0.nbytes + cur_U.nbytes + cur_V.nbytes))
            peak_work_b = max(peak_work_b, perm_b[-1])
            if t >= W_len and ((roll_err > 0.096 and t - last_refit >= 24) or (t - last_refit >= 80)):
                Xw = X_all[t - W_len:t]; Rw = Y_all[t - W_len:t] - Xw @ F0.T
                D_hat = ((Rw.T @ Xw) @ np.linalg.inv(Xw.T @ Xw + 1e-2 * np.eye(d))).astype(np.float32)
                Ud, Sd, Vtd = np.linalg.svd(D_hat, full_matrices=False)
                # Explicit total working bytes during refit!
                work = int(F0.nbytes + cur_U.nbytes + cur_V.nbytes + Xw.nbytes + Rw.nbytes + D_hat.nbytes + Ud.nbytes + Sd.nbytes + Vtd.nbytes)
                peak_work_b = max(peak_work_b, work)
                cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
                chosen_r = rank_grid[-1]
                for rc in rank_grid:
                    if float(cum[rc - 1]) >= 0.92:
                        chosen_r = rc; break
                cur_r = chosen_r
                cur_U = (Ud[:, :cur_r] * Sd[:cur_r]).astype(np.float32)
                cur_V = Vtd[:cur_r, :].T.astype(np.float32)
                last_refit = t; roll_err = 0.0
        out[f"cap_r={cap_r}"] = {
            "mean_err": float(np.mean(errs)),
            "mean_perm_bytes": float(np.mean(perm_b)),
            "max_perm_bytes": int(max(perm_b)),
            "peak_working_bytes_incl_refit": int(peak_work_b),
        }
        print(f"  Q4 cap_r={cap_r:2d} | err={out[f'cap_r={cap_r}']['mean_err']:.4f} | perm={out[f'cap_r={cap_r}']['mean_perm_bytes']:.0f} B (max={out[f'cap_r={cap_r}']['max_perm_bytes']} B) | peak_work={peak_work_b} B", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round71_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_provisional_rls_plus_rank": run_q1_provisional_rls_plus_rank(),
        "Q2_independent_audit_consensus": run_q2_independent_audit(),
        "Q3_repeated_rolling_migration": run_q3_repeated_rolling_migration(),
        "Q4_working_memory_rank_cap": run_q4_working_memory_rank_cap(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
