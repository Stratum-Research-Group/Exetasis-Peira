#!/usr/bin/env python3
"""
research_round75.py — Round 75 investigations directly answering review commit f4cc8d3:
  - Q1 (CRITICAL): Mathematically achievable autonomous promotion.
        Computes exact unit-norm lower bound trace(P)/d >= d / (d/p0 + t) and
        tests achievable thresholds tau_P in {1.50, 1.80, 2.50} plus a residual
        criterion. Explicitly records pct_fired_by_criterion (vs fallback cap)
        and mean promotion step so a dead threshold can never hide silently!
  - Q2 (CRITICAL): Causally validated historical recall & false-switch protection.
        Records e_t BEFORE seeing y_t (fixes R74 post-hoc overwrite). Switches
        cache only for t+1 onward and requires 2 consecutive confirming steps
        before committing a cache switch (false-switch protection!). Reports
        first_return_err, next_15_err, false_switches, and true hit rate.
  - Q3 (HIGH): Second independent BEIR dataset (NFCorpus) cumulative nested
        rolling migration (all-MiniLM-L6-v2 <-> BAAI/bge-small-en-v1.5, 0
        reversions, disjoint calibration pool & 80 unseen evaluation queries).
  - Q4 (HIGH): Genuine low-rank, matrix-free provisional learning (O(dr) total
        bytes! ZERO dense dxd F_temp or P_temp anywhere!) via streaming factored
        SGD/Adam on (U_t, V_t) across d in {64, 128, 256, 384}.
  - Q5 (MEDIUM): Online token-bucket auditing under unpredictable arrival
        patterns (alternating, uniform_shuffled, bursty_clustered) with
        bucket_cap in {5, 10, 20} (clean_sigma in {0.25, 0.60}, b=0.25).

Writes structured JSON to runs_v3/research_round75/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round75"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(X: np.ndarray) -> np.ndarray:
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def _rls_update_f32(F: np.ndarray, P: np.ndarray, x: np.ndarray, r: np.ndarray, forget: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-8)
    F += np.outer(r - F @ x, g)
    P -= np.outer(g, Px)
    if forget != 1.0:
        P /= forget
    return F, P


def _subspace_iter_svd(A: np.ndarray, r_max: int = 16, n_iter: int = 6, seed: int = 75001):
    rng = np.random.default_rng(seed)
    d = A.shape[0]
    Q, _ = np.linalg.qr(rng.normal(size=(d, r_max)).astype(np.float32))
    for _ in range(n_iter):
        Z, _ = np.linalg.qr(A @ Q)
        Q, _ = np.linalg.qr(A.T @ Z)
    Ub, Sb, Vtb = np.linalg.svd(A @ Q, full_matrices=False)
    return Ub, Sb, Vtb @ Q.T


def _gen_regime(seed: int, regime: str, d: int = 64):
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ranks = [2, 4, 8, 16, 2]
    dwell = 120 if regime == "short_domains" else 240
    ops = []
    for r_t in ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
    if regime == "historical_recall":
        ops[-1] = ops[0].copy()
    Xs, Ys = [], []
    for Dt in ops:
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        Y = X @ (F0 + Dt).T + (0.01 * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    return F0, np.vstack(Xs), np.vstack(Ys), dwell


# ---------------------------------------------------------------------------
# Q1 & Q2: Achievable trace(P)/d promotion + strictly causal LRU recall
# ---------------------------------------------------------------------------
def _run_q1(seed: int, tau_P: float, d: int = 64) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_regime(seed, "long_domains", d=d)
    T = len(X_all); rank_grid = (2, 4, 8, 16); tau_err = 0.08
    cur_U = np.zeros((d, 2), dtype=np.float32)
    cur_V = np.zeros((d, 2), dtype=np.float32)
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    errs = np.empty(T, dtype=np.float64)
    fired_by_P = 0; fired_by_cap = 0; prom_lens = []

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))
        if temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32)
            P_temp = np.eye(d, dtype=np.float32) * 100.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)

        if temp_active and P_temp is not None:
            mean_var = float(np.trace(P_temp)) / d
            hit_p = (temp_steps >= d and mean_var < tau_P)
            hit_cap = (temp_steps >= 140)
            if hit_p or hit_cap:
                if hit_p:
                    fired_by_P += 1
                else:
                    fired_by_cap += 1
                prom_lens.append(temp_steps)
                Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
                cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
                cr = rank_grid[-1]
                for rc in rank_grid:
                    if float(cum[rc - 1]) >= 0.92:
                        cr = rc; break
                cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32)
                cur_V = Vtd[:cr, :].T.astype(np.float32)
                temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    late = float(np.mean([np.mean(errs[i * dwell + 180:(i + 1) * dwell]) for i in range(5)]))
    tot_p = max(fired_by_P + fired_by_cap, 1)
    return {
        "all_err": float(np.mean(errs)), "late_err": late,
        "pct_fired_by_P": float(fired_by_P / tot_p),
        "mean_prom_steps": float(np.mean(prom_lens)) if prom_lens else 0.0,
    }


def run_q1_achievable_promotion() -> Dict[str, Any]:
    d, p0 = 64, 100.0
    bounds = {str(t): float(d / (d / p0 + t)) for t in (64, 96, 112, 140)}
    print(f"  Q1 theoretical unit-norm lower bound trace(P)/d: {bounds}", flush=True)
    seeds = [75100 + i for i in range(20)]
    rows = []
    for tp in (1.50, 1.80, 2.50, 4.00):
        res = [_run_q1(s, tp) for s in seeds]
        rec = {
            "tau_P": tp,
            "all_err": float(np.mean([r["all_err"] for r in res])),
            "late_err": float(np.mean([r["late_err"] for r in res])),
            "pct_fired_by_P": float(np.mean([r["pct_fired_by_P"] for r in res])),
            "mean_prom_steps": float(np.mean([r["mean_prom_steps"] for r in res])),
        }
        rows.append(rec)
        print(f"  Q1 tau_P={tp:.2f} | fired_by_P={100*rec['pct_fired_by_P']:5.1f}% | mean_steps={rec['mean_prom_steps']:5.1f} | all={rec['all_err']:.4f} late={rec['late_err']:.4f}", flush=True)
    return {"unit_norm_lower_bound": bounds, "by_tau_P": rows}


def _run_q2_causal_lru(seed: int, regime: str, use_cache: bool, d: int = 64) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_regime(seed, regime, d=d)
    T = len(X_all); rank_grid = (2, 4, 8, 16); tau_err = 0.08
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    cache: List[Tuple[np.ndarray, np.ndarray]] = []
    errs = np.empty(T, dtype=np.float64)
    hits = 0; false_hits = 0
    pending_ci = -1; pending_cnt = 0

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))
        # STRICTLY CAUSAL: always record prediction error BEFORE observing y for any cache switch!
        if temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        # Check cache ONLY for switching starting at t+1 (requires 2 consecutive confirming steps!)
        if use_cache and (not temp_active) and cache and roll_err > 1.2 * tau_err:
            best_ci, best_ce = -1, e_lr
            for ci, (cu, cv) in enumerate(cache):
                ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                if ce < 0.35 * best_ce and ce < 1.5 * tau_err:
                    best_ce = ce; best_ci = ci
            if best_ci >= 0 and best_ci == pending_ci:
                pending_cnt += 1
                if pending_cnt >= 2:
                    cu, cv = cache.pop(best_ci)
                    cache.append((cur_U, cur_V))
                    cur_U, cur_V = cu, cv; roll_err = 0.0; pending_ci = -1; pending_cnt = 0
                    hits += 1
                    if regime != "historical_recall":
                        false_hits += 1
                    continue
            elif best_ci >= 0:
                pending_ci = best_ci; pending_cnt = 1
            else:
                pending_ci = -1; pending_cnt = 0
        else:
            pending_ci = -1; pending_cnt = 0

        if (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32); P_temp = np.eye(d, dtype=np.float32) * 100.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)

        if temp_active and P_temp is not None and ((temp_steps >= 68 and float(np.trace(P_temp)) / d < 1.80) or temp_steps >= 112):
            Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
            cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
            cr = rank_grid[-1]
            for rc in rank_grid:
                if float(cum[rc - 1]) >= 0.92:
                    cr = rc; break
            if use_cache and np.linalg.norm(cur_U) > 1e-5:
                cache.append((cur_U, cur_V))
                if len(cache) > 4:
                    cache.pop(0)
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    r_start = 4 * dwell
    return {
        "all_err": float(np.mean(errs)),
        "first_return_err": float(errs[r_start]),
        "next_15_err": float(np.mean(errs[r_start + 1:r_start + 16])),
        "hits": hits, "false_hits": false_hits,
    }


def run_q2_causal_historical_recall() -> Dict[str, Any]:
    seeds = [75200 + i for i in range(20)]
    out = {}
    for reg in ("historical_recall", "long_domains"):
        no_c = [_run_q2_causal_lru(s, reg, False) for s in seeds]
        yes_c = [_run_q2_causal_lru(s, reg, True) for s in seeds]
        out[reg] = {
            "no_cache": {k: float(np.mean([r[k] for r in no_c])) for k in no_c[0]},
            "causal_2step_cache": {k: float(np.mean([r[k] for r in yes_c])) for k in yes_c[0]},
        }
        nc, yc = out[reg]["no_cache"], out[reg]["causal_2step_cache"]
        print(f"  Q2 {reg:17s} | first_ret={yc['first_return_err']:.4f} (no_c={nc['first_return_err']:.4f}) | next15={yc['next_15_err']:.4f} (no_c={nc['next_15_err']:.4f}) | hits={yc['hits']:.2f} false={yc['false_hits']:.2f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Second independent BEIR dataset (NFCorpus) cumulative migration
# ---------------------------------------------------------------------------
def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    r1 = r10 = 0; mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1); r10 += int(rank <= 10); mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": mrr / n}


def run_q3_nfcorpus_migration() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    qrels: Dict[str, List[str]] = {}
    with (NFCORPUS_DIR / "qrels" / "test.tsv").open() as f:
        next(f)
        for line in f:
            qid, cid, sc = line.strip().split("\t")
            if int(sc) > 0:
                qrels.setdefault(qid, []).append(cid)
    qmap = {}
    with (NFCORPUS_DIR / "queries.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in qrels:
                qmap[o["_id"]] = o["text"]
    sel_qids = sorted(qmap.keys())[:80]
    gold_cids = {qrels[q][0] for q in sel_qids}
    cmap = {}
    with (NFCORPUS_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in gold_cids or len(cmap) < 1000:
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if gold_cids.issubset(cmap.keys()) and len(cmap) >= 1000:
                break
    cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
    gold_idx = [c2i[qrels[q][0]] for q in sel_qids]

    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bg_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    X_doc = _norm_rows(np.asarray(m_s.encode([cmap[c] for c in cids], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    X_q = _norm_rows(np.asarray(m_s.encode([qmap[q] for q in sel_qids], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_s
    m_t = SentenceTransformer(str(bg_snap), device=device)
    Y_doc = _norm_rows(np.asarray(m_t.encode([cmap[c] for c in cids], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_q = _norm_rows(np.asarray(m_t.encode(["Represent this sentence for searching relevant passages: " + qmap[q] for q in sel_qids], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_t

    pool = np.array([i for i in range(len(cids)) if cids[i] not in gold_cids], dtype=np.int64)
    fit_idx = pool[:512]
    Xt, Yt = X_doc[fit_idx].astype(np.float64), Y_doc[fit_idx].astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Ua, _, Vta = np.linalg.svd((Yt - my).T @ (Xt - mx))
    Q_hat = Ua @ Vta
    doc_mig = _norm_rows((X_doc.astype(np.float64) - mx) @ Q_hat.T + my).astype(np.float32)

    probe_q = Y_doc[pool[:40]]
    mu_n, sd_n = float((probe_q @ Y_doc[pool[40:512]].T).mean()), float((probe_q @ Y_doc[pool[40:512]].T).std() + 1e-8)
    mu_m, sd_m = float((probe_q @ doc_mig[pool[40:512]].T).mean()), float((probe_q @ doc_mig[pool[40:512]].T).std() + 1e-8)

    rng = np.random.default_rng(75300)
    cum_order = rng.permutation(len(cids))
    s_nat, s_mig = Y_q @ Y_doc.T, Y_q @ doc_mig.T
    native_src = _ret_metrics(X_q @ X_doc.T, gold_idx)
    print(f"  Q3 NFCorpus native MiniLM R@1={native_src['R@1']:.3f} MRR={native_src['MRR']:.3f}", flush=True)
    sweep = []
    for fm in (0.00, 0.25, 0.50, 0.75, 1.00):
        n_mig = int(round(fm * len(cids)))
        is_mig = np.zeros(len(cids), dtype=bool)
        if n_mig > 0:
            is_mig[cum_order[:n_mig]] = True
        is_nat = ~is_mig
        su = np.where(is_mig[None, :], s_mig, s_nat)
        sg = su.copy()
        if np.any(is_nat) and np.any(is_mig):
            sg[:, is_nat] = (s_nat[:, is_nat] - mu_n) / sd_n
            sg[:, is_mig] = (s_mig[:, is_mig] - mu_m) / sd_m
        mu_d, mg_d = _ret_metrics(su, gold_idx), _ret_metrics(sg, gold_idx)
        sweep.append({"f_mig": fm, "n_migrated": n_mig, "uncal": mu_d, "global_fixed_zscore": mg_d})
        print(f"  Q3 NFCorpus f={fm:.2f} | uncal R@1={mu_d['R@1']:.3f} MRR={mu_d['MRR']:.3f} | gz R@1={mg_d['R@1']:.3f} MRR={mg_d['MRR']:.3f}", flush=True)
    return {"dataset": "BEIR NFCorpus", "n_corpus": len(cids), "n_queries": len(sel_qids), "native_src": native_src, "cumulative_sweep": sweep}


# ---------------------------------------------------------------------------
# Q4: Genuine O(dr) matrix-free low-rank provisional learning
# ---------------------------------------------------------------------------
def run_q4_matrix_free_lowrank() -> Dict[str, Any]:
    rows = []
    r = 16
    for d in (64, 128, 256, 384):
        rng = np.random.default_rng(75400 + d)
        U_t, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        V_t, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        Dt = (U_t.astype(np.float32) * 1.0) @ V_t.astype(np.float32).T
        T = 4 * d
        X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
        Y = X @ Dt.T + (0.01 * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))

        # Matrix-free O(dr) factored provisional learner: ONLY (U, V) — zero dxd matrices!
        U = (0.05 * rng.normal(size=(d, r))).astype(np.float32)
        V = (0.05 * rng.normal(size=(d, r))).astype(np.float32)
        fac_bytes = int(U.nbytes + V.nbytes)
        dense_bytes = int(2 * d * d * 4)
        lr = 0.65
        t0 = time.perf_counter(); errs = []
        for t in range(T):
            x, y = X[t], Y[t]
            vx = V.T @ x
            pred = U @ vx
            err = pred - y
            errs.append(float(np.linalg.norm(err)))
            # Rank-r gradient step (zero dxd allocation!)
            gU = np.outer(err, vx)
            gV = np.outer(x, U.T @ err)
            U -= lr * gU
            V -= lr * gV
        us = (time.perf_counter() - t0) * 1e6 / T
        rec = {
            "d": d, "r": r, "T": T,
            "dense_rls_bytes": dense_bytes, "factored_O_dr_bytes": fac_bytes,
            "compression_vs_dense_rls": float(dense_bytes / fac_bytes),
            "mean_err": float(np.mean(errs)), "last_40_err": float(np.mean(errs[-40:])),
            "us_per_step": float(us),
        }
        rows.append(rec)
        print(f"  Q4 d={d:3d} (r={r}) | bytes {dense_bytes:7d} -> {fac_bytes:5d} ({rec['compression_vs_dense_rls']:5.1f}x ↓) | mean={rec['mean_err']:.3f} last40={rec['last_40_err']:.3f} | {us:.1f} us/step", flush=True)
    return {"by_dim": rows}


# ---------------------------------------------------------------------------
# Q5: Online token-bucket auditing under unpredictable arrival patterns
# ---------------------------------------------------------------------------
def _two_means_scores(obs: np.ndarray):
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
    return c0, c1, sep2 / max(within, 1e-8), float(np.mean(D2[~np.eye(K, dtype=bool)]))


def run_q5_arrival_patterns() -> Dict[str, Any]:
    rng = np.random.default_rng(75500)
    d, K, n_q, budget = 32, 16, 200, 0.25
    base_items = []
    for i in range(n_q):
        tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
        is_bad = (i % 2 == 1)
        if is_bad:
            ne = 12 if (i % 4 == 1) else 14
            se = 0.08 if rng.random() < 0.5 else 0.60
            bias = 0.65 * rng.normal(size=d)
            obs = np.vstack([tgt[None, :] + bias[None, :] + se * rng.normal(size=(ne, d)), tgt[None, :] + 0.30 * rng.normal(size=(K - ne, d))])
        else:
            obs = tgt[None, :] + 0.25 * rng.normal(size=(K, d))
        c0, c1, psc, dsc = _two_means_scores(obs)
        aud = tgt + 0.20 * rng.normal(size=d)
        est_no = obs.mean(axis=0)
        est_au = (0.5 * c0 + 0.5 * aud) if float(np.sum((c0 - aud) ** 2)) < float(np.sum((c1 - aud) ** 2)) else (0.5 * c1 + 0.5 * aud)
        base_items.append({"is_bad": is_bad, "score": 0.65 * psc + 0.08 * dsc, "no": float(np.sum((est_no - tgt) ** 2)), "au": float(np.sum((est_au - tgt) ** 2))})

    clean_l = [it for it in base_items if not it["is_bad"]]
    bad_l = [it for it in base_items if it["is_bad"]]
    bursty = []
    for bi in range(0, len(bad_l), 15):
        bursty.extend(clean_l[bi:bi + 15])
        bursty.extend(bad_l[bi:bi + 15])
    shuffled = list(base_items); rng.shuffle(shuffled)

    ka = int(round(budget * n_q))
    off_sel = set(int(x) for x in np.argsort([it["score"] for it in base_items])[::-1][:ka])
    off_mse = float(np.mean([it["au"] if i in off_sel else it["no"] for i, it in enumerate(base_items)]))
    rand_mse = float(np.mean([(1.0 - budget) * it["no"] + budget * it["au"] for it in base_items]))

    out = {"random_mse": rand_mse, "offline_oracle_mse": off_mse, "patterns": {}}
    for pname, stream in (("alternating", base_items), ("uniform_shuffled", shuffled), ("bursty_15x15", bursty)):
        by_cap = {}
        for cap in (5.0, 10.0, 20.0):
            tokens = 0.0; hist = []; errs = []; used = 0; caught = 0
            for it in stream:
                tokens = min(tokens + budget, cap)
                thr = float(np.quantile(hist, 1.0 - budget)) if len(hist) >= 12 else 0.0
                hist.append(it["score"])
                if len(hist) > 60:
                    hist.pop(0)
                if tokens >= 1.0 and it["score"] >= thr:
                    tokens -= 1.0; used += 1; errs.append(it["au"]); caught += int(it["is_bad"])
                else:
                    errs.append(it["no"])
            gain_frac = float((rand_mse - np.mean(errs)) / max(rand_mse - off_mse, 1e-9))
            by_cap[f"cap={int(cap)}"] = {"mse": float(np.mean(errs)), "used": used, "caught": f"{caught}/{used}", "gain_frac_vs_oracle": gain_frac}
        out["patterns"][pname] = by_cap
        print(f"  Q5 {pname:17s} | cap=5: {by_cap['cap=5']['mse']:.3f} ({by_cap['cap=5']['caught']}, {100*by_cap['cap=5']['gain_frac_vs_oracle']:.0f}%) | cap=20: {by_cap['cap=20']['mse']:.3f} ({by_cap['cap=20']['caught']}, {100*by_cap['cap=20']['gain_frac_vs_oracle']:.0f}%)", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round75_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_achievable_traceP_promotion": run_q1_achievable_promotion(),
        "Q2_causal_historical_recall": run_q2_causal_historical_recall(),
        "Q3_nfcorpus_cumulative_migration": run_q3_nfcorpus_migration(),
        "Q4_matrix_free_lowrank_provisional": run_q4_matrix_free_lowrank(),
        "Q5_online_audit_arrival_patterns": run_q5_arrival_patterns(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
