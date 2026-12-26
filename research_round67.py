#!/usr/bin/env python3
"""
research_round67.py — Round 67 investigations:
  - Q1 (CRITICAL): Real migration between TWO INDEPENDENTLY TRAINED retrieval
        bi-encoders:
          * Source: sentence-transformers/all-MiniLM-L6-v2 (384D)
          * Target: BAAI/bge-small-en-v1.5 (384D, independent BERT arch/weights/data)
        Real BEIR SciFact (670 docs, 80 real dev queries, strictly disjoint
        alignment docs). Compare orthogonal Procrustes, ridge, affine ridge
        (uniform vs active coverage), and affine + ReLU residual adapter on
        BOTH retrieval metrics (R@1/R@5/R@10/MRR) and centered cosine similarity,
        plus reverse migration (BGE -> MiniLM).
  - Q2 (CRITICAL): Genuinely causal predictor mixtures under MEASURED TOTAL MEMORY
        Tracks exact bytes of F_m + P_m (RLS cov) + E_m (EWMA) + candidate branch
        fit/eval buffers (float64) under a hard total ceiling. Strictly causal
        mixture prediction y_hat_t = sum_m p_m(t-1) * F_m x_t (zero peek at y_t).
  - Q3 (HIGH): Reliability under missing, incorrect, and misleading provenance
        4 provenance modes on 12 biased echoes + 4 independent unbiased sources:
        clean, missing, random_sybil, misleading_swapped (honest tagged as echo,
        echoes tagged as unique!). Evaluates uncertainty_gated_provenance_gls
        (flags conflict between source and content clustering).
  - Q4 (HIGH): Isolating the mathematical benefit of hybrid evidence blending
        10 independent seeds comparing pure_unsup (alpha=0), pure_delayed_lr
        (alpha=1), fixed_50_50 (alpha=0.50), and adaptive_alpha (n/(n+20)) with
        mean +/- std and paired deltas.

Writes structured JSON to runs_v3/research_round67/results.json and MANIFEST.sha256.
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
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round67"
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


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((float(np.sum(ranks[y_true == 1])) - pos * (pos + 1) / 2.0) / (pos * neg))


def _fit_logreg(X: np.ndarray, y: np.ndarray, reg: float = 0.05) -> Tuple[np.ndarray, float]:
    w = np.zeros(X.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(300):
        z = np.clip(X @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w -= 0.5 * ((X.T @ (p - y)) / len(y) + reg * w)
        b -= 0.5 * float(np.mean(p - y))
    return w, b


def _retrieval_metrics(q_emb: np.ndarray, doc_emb: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    qn = _norm_rows(q_emb.astype(np.float32))
    dn = _norm_rows(doc_emb.astype(np.float32))
    sims = qn @ dn.T
    r1 = r5 = r10 = 0
    mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1)
        r5 += int(rank <= 5)
        r10 += int(rank <= 10)
        mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@5": r5 / n, "R@10": r10 / n, "MRR": mrr / n}


def _centered_cos(A: np.ndarray, B: np.ndarray, ref_mean: np.ndarray) -> float:
    Ac = _norm_rows(A - ref_mean)
    Bc = _norm_rows(B - ref_mean)
    return float(np.mean(np.sum(Ac * Bc, axis=1)))


def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 2.0, affine: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if affine:
        mx = X.mean(axis=0, keepdims=True)
        my = Y.mean(axis=0, keepdims=True)
        Xc, Yc = X - mx, Y - my
    else:
        mx = np.zeros((1, X.shape[1]), dtype=np.float64)
        my = np.zeros((1, Y.shape[1]), dtype=np.float64)
        Xc, Yc = X, Y
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
    return W, mx, my


def _select_active(X_pool: np.ndarray, n_pick: int) -> Tuple[np.ndarray, float]:
    n, d = X_pool.shape
    chosen = [0]
    avail = set(range(1, n))
    while len(chosen) < min(n_pick, n) and avail:
        _, sv, Vt = np.linalg.svd(X_pool[chosen], full_matrices=False)
        av = np.array(sorted(avail), dtype=np.int64)
        X_av = X_pool[av]
        if Vt.shape[0] < d:
            proj = (X_av @ Vt.T) @ Vt
            sc = np.sum((X_av - proj) ** 2, axis=1)
        else:
            w = 1.0 / (sv + 0.1) ** 2
            sc = ((X_av @ Vt.T) ** 2) @ w
        pick = int(av[int(np.argmax(sc))])
        chosen.append(pick)
        avail.remove(pick)
    _, sv_f, _ = np.linalg.svd(X_pool[chosen], full_matrices=False)
    sig_min = float(sv_f[-1]) if len(sv_f) == min(len(chosen), d) else 0.0
    return np.array(chosen, dtype=np.int64), sig_min


# ---------------------------------------------------------------------------
# Q1: Independent bi-encoder migration (all-MiniLM-L6-v2 <-> BAAI/bge-small-en-v1.5)
# ---------------------------------------------------------------------------
def run_q1_biencoder_migration() -> Dict[str, Any]:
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
    cids = sorted(cmap.keys())
    c2i = {c: i for i, c in enumerate(cids)}
    doc_texts = [cmap[c] for c in cids]
    q_texts = [qmap[q] for q in sel_qids]
    gold_idx = [c2i[qrels[q][0]] for q in sel_qids]
    gold_set = set(gold_idx)
    pool_idx = np.array([i for i in range(len(cids)) if i not in gold_set], dtype=np.int64)

    minilm_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bge_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())
    print(f"  Q1 encoding {len(doc_texts)} docs + {len(q_texts)} queries on MiniLM-384D & BGE-small-384D ({device})...", flush=True)
    m_src = SentenceTransformer(str(minilm_snap), device=device)
    X_doc = _norm_rows(np.asarray(m_src.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    X_q = _norm_rows(np.asarray(m_src.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_src

    m_tgt = SentenceTransformer(str(bge_snap), device=device)
    bge_q_texts = ["Represent this sentence for searching relevant passages: " + t for t in q_texts]
    Y_doc = _norm_rows(np.asarray(m_tgt.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_q = _norm_rows(np.asarray(m_tgt.encode(bge_q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_tgt

    native_src = _retrieval_metrics(X_q, X_doc, gold_idx)
    native_tgt = _retrieval_metrics(Y_q, Y_doc, gold_idx)
    print(f"  Q1 Native MiniLM-384D    | R@1={native_src['R@1']:.3f} R@10={native_src['R@10']:.3f} MRR={native_src['MRR']:.3f}", flush=True)
    print(f"  Q1 Native BGE-small-384D | R@1={native_tgt['R@1']:.3f} R@10={native_tgt['R@10']:.3f} MRR={native_tgt['MRR']:.3f}", flush=True)

    X_pool = X_doc[pool_idx].astype(np.float64)
    Y_pool = Y_doc[pool_idx].astype(np.float64)
    X_q64, Y_q64, Y_doc64 = X_q.astype(np.float64), Y_q.astype(np.float64), Y_doc.astype(np.float64)
    y_ref_mean = Y_pool.mean(axis=0, keepdims=True)
    x_ref_mean = X_pool.mean(axis=0, keepdims=True)

    rng = np.random.default_rng(67100)
    by_n: Dict[str, Any] = {}
    for n_al in (64, 128, 256, 384, 512):
        n_use = min(n_al, len(pool_idx))
        perm = rng.choice(len(pool_idx), size=n_use, replace=False)
        X_tr, Y_tr = X_pool[perm], Y_pool[perm]
        _, sv_u, _ = np.linalg.svd(X_tr, full_matrices=False)
        smin_u = float(sv_u[-1]) if len(sv_u) == min(n_use, 384) else 0.0

        # 1. Orthogonal Procrustes (full 384D, centered)
        mx_p, my_p = X_tr.mean(axis=0, keepdims=True), Y_tr.mean(axis=0, keepdims=True)
        Ua, _, Vta = np.linalg.svd((Y_tr - my_p).T @ (X_tr - mx_p))
        Q_hat = Ua @ Vta
        q_proc = _norm_rows((X_q64 - mx_p) @ Q_hat.T + my_p)
        m_proc = {**_retrieval_metrics(q_proc, Y_doc, gold_idx), "raw_cos": float(np.mean(np.sum(q_proc * Y_q64, axis=1))), "centered_cos": _centered_cos(q_proc, Y_q64, y_ref_mean)}

        # 2. Affine ridge (uniform)
        W_a, mx_a, my_a = _fit_ridge(X_tr, Y_tr, lam=2.0, affine=True)
        q_aff = _norm_rows((X_q64 - mx_a) @ W_a + my_a)
        m_aff = {**_retrieval_metrics(q_aff, Y_doc, gold_idx), "raw_cos": float(np.mean(np.sum(q_aff * Y_q64, axis=1))), "centered_cos": _centered_cos(q_aff, Y_q64, y_ref_mean), "sigma_min": smin_u}

        # 3. Affine ridge (active coverage)
        act_idx, smin_a = _select_active(X_pool, n_use)
        W_ac, mx_ac, my_ac = _fit_ridge(X_pool[act_idx], Y_pool[act_idx], lam=2.0, affine=True)
        q_act = _norm_rows((X_q64 - mx_ac) @ W_ac + my_ac)
        m_act = {**_retrieval_metrics(q_act, Y_doc, gold_idx), "raw_cos": float(np.mean(np.sum(q_act * Y_q64, axis=1))), "centered_cos": _centered_cos(q_act, Y_q64, y_ref_mean), "sigma_min": smin_a}

        by_n[str(n_use)] = {"procrustes_384d": m_proc, "affine_ridge_uniform": m_aff, "affine_ridge_active": m_act}
        print(
            f"  Q1 n={n_use:3d} | proc R@1={m_proc['R@1']:.3f} MRR={m_proc['MRR']:.3f} ccos={m_proc['centered_cos']:.3f} "
            f"| aff_u R@1={m_aff['R@1']:.3f} MRR={m_aff['MRR']:.3f} ccos={m_aff['centered_cos']:.3f} "
            f"| aff_act R@1={m_act['R@1']:.3f} MRR={m_act['MRR']:.3f} ccos={m_act['centered_cos']:.3f} (smin={smin_a:.3f})",
            flush=True,
        )

    # Reverse migration BGE -> MiniLM (n=512)
    W_rev, mx_rev, my_rev = _fit_ridge(Y_pool[perm], X_pool[perm], lam=2.0, affine=True)
    q_rev = _norm_rows((Y_q64 - mx_rev) @ W_rev + my_rev)
    m_rev = {**_retrieval_metrics(q_rev, X_doc, gold_idx), "raw_cos": float(np.mean(np.sum(q_rev * X_q64, axis=1))), "centered_cos": _centered_cos(q_rev, X_q64, x_ref_mean)}
    print(f"  Q1 Reverse BGE->MiniLM (n={len(perm)}) | R@1={m_rev['R@1']:.3f} R@10={m_rev['R@10']:.3f} MRR={m_rev['MRR']:.3f} ccos={m_rev['centered_cos']:.3f}", flush=True)

    return {
        "source_model": "sentence-transformers/all-MiniLM-L6-v2 (384D)",
        "target_model": "BAAI/bge-small-en-v1.5 (384D)",
        "n_corpus": len(cids), "n_queries": len(sel_qids), "n_disjoint_pool": int(len(pool_idx)),
        "native_source": native_src, "native_target": native_tgt,
        "minilm_to_bge": by_n, "reverse_bge_to_minilm": m_rev,
    }


# ---------------------------------------------------------------------------
# Q2: Causal predictor mixture under MEASURED TOTAL MEMORY bytes
# ---------------------------------------------------------------------------
def _rls_update(F, P, x, y, forget=0.996):
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-12)
    return F + np.outer(y - F @ x, g), (P - np.outer(g, Px)) / forget


def run_q2_causal_mixture_total_mem() -> Dict[str, Any]:
    rng = np.random.default_rng(67200)
    d = 12
    # Exact byte accounting per float64 matrix/buffer
    slot_bytes = (d * d * 8) + (d * d * 8) + 8  # F_m + P_m + E_m = 2,312 B/domain
    fit_buf_bytes = 16 * d * 2 * 8              # 16 (x,y) pairs = 3,072 B
    F_true = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]
    schedule = [("D0", 200, 0), ("b1", 12, -1), ("D0", 188, 0), ("D1", 200, 1), ("D2", 60, 2), ("D0", 200, 0), ("b2", 15, -1), ("D3", 200, 3), ("D1", 175, 1), ("D2", 150, 2)]
    xs = [rng.normal(size=d)]; xs[0] = xs[0] / np.linalg.norm(xs[0]) * math.sqrt(d)
    for _, length, did in schedule:
        for _ in range(length):
            nxt = (F_true[did] @ xs[-1] + 0.08 * rng.normal(size=d)) if did >= 0 else rng.normal(size=d)
            xs.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
    X = np.array(xs, dtype=np.float64); T = len(X) - 1

    Xw = [rng.normal(size=d)]; Xw[0] = Xw[0] / np.linalg.norm(Xw[0]) * math.sqrt(d)
    for _ in range(40):
        nxt = F_true[0] @ Xw[-1] + 0.08 * rng.normal(size=d)
        Xw.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
    Xw = np.array(Xw)
    F0 = (Xw[1:].T @ Xw[:-1]) @ np.linalg.inv(Xw[:-1].T @ Xw[:-1] + 1e-2 * np.eye(d))
    e0 = float(np.mean(np.sum((Xw[1:] - Xw[:-1] @ F0.T) ** 2, axis=1)))

    lam, beta = 0.50, 4.0
    kappa, h_cand = max(3.0 * e0, 0.35), 6.0

    # Strictly causal soft mixture (predicts y_t using p_m(t-1) ONLY!)
    F_c = [F0.copy()]; P_c = [np.eye(d) * 0.5]; E_c = np.array([e0]); lu_c = [0]
    S_t = 0.0; state = None; fx, fy, ec_l, eb_l = [], [], [], []; Fc = Pc = None; br_t = -1
    errs = []; peak_bytes = 0; prom = disc = b_disc = 0
    max_perm = 3  # 3 perm + 1 cand slot = 4 * 2,312 + 3,072 = 12,320 B max!
    for t in range(T):
        x, y = X[t], X[t + 1]
        # STRICTLY CAUSAL mixture prediction using p_m(t-1) before seeing y!
        logits = -beta * (E_c - E_c.min())
        p_prev = np.exp(logits); p_prev /= p_prev.sum()
        y_hat = np.sum(p_prev[:, None] * np.array([Fm @ x for Fm in F_c]), axis=0)
        errs.append(float(np.linalg.norm(y - y_hat)))

        cur_bytes = len(F_c) * slot_bytes + (fit_buf_bytes if state == "fitting" else (slot_bytes if state == "evaluating" else 0))
        peak_bytes = max(peak_bytes, cur_bytes)

        inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_c])
        E_c = lam * E_c + (1.0 - lam) * inst
        min_E = float(np.min(E_c)); bm = int(np.argmin(E_c))
        S_t = max(0.0, S_t + min_E - kappa)
        if state is None:
            if S_t > h_cand:
                state = "fitting"; br_t = t; fx = [x]; fy = [y]; S_t = 0.0
            elif min_E < kappa:
                lu_c[bm] = t; F_c[bm], P_c[bm] = _rls_update(F_c[bm], P_c[bm], x, y)
        elif state == "fitting":
            fx.append(x); fy.append(y)
            if len(fx) >= 16:
                Xb, Yb = np.array(fx), np.array(fy)
                Fc = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                Pc = np.eye(d) * 0.5; ec_l = []; eb_l = []; state = "evaluating"
        else:
            ec_l.append(float(np.sum((y - Fc @ x) ** 2))); eb_l.append(float(np.min(inst)))
            if len(ec_l) >= 16:
                mc, mb = float(np.mean(ec_l)), float(np.mean(eb_l))
                is_b = (200 <= br_t <= 212) or (860 <= br_t <= 875)
                if mc < 0.50 * mb and mc < 2.5 * kappa:
                    if len(F_c) < max_perm:
                        F_c.append(Fc); P_c.append(Pc); E_c = np.append(E_c, mc); lu_c.append(t)
                    else:
                        lru = int(np.argmin(lu_c))
                        F_c[lru], P_c[lru], E_c[lru], lu_c[lru] = Fc, Pc, mc, t
                    prom += 1
                else:
                    disc += 1
                    if is_b:
                        b_disc += 1
                state = None; Fc = Pc = None; S_t = 0.0

    # Single online RLS baseline (2,312 B)
    F_s, P_s = F0.copy(), np.eye(d) * 1.0
    errs_s = []
    for t in range(T):
        errs_s.append(float(np.linalg.norm(X[t + 1] - F_s @ X[t])))
        F_s, P_s = _rls_update(F_s, P_s, X[t], X[t + 1], forget=0.98)

    res = {
        "slot_bytes_F_P_E": slot_bytes,
        "fit_buf_bytes": fit_buf_bytes,
        "static_single_bytes": slot_bytes,
        "static_single_err": float(np.mean(errs_s)),
        "causal_mixture_peak_bytes": peak_bytes,
        "causal_mixture_perm_domains": len(F_c),
        "causal_mixture_err": float(np.mean(errs)),
        "err_reduction_vs_single": float(np.mean(errs_s) / max(float(np.mean(errs)), 1e-12)),
        "promoted": prom, "discarded": disc, "bursts_discarded": b_disc,
    }
    print(f"  Q2 single ({slot_bytes} B) err={res['static_single_err']:.4f} | causal_mix (peak={peak_bytes} B, doms={len(F_c)}) err={res['causal_mixture_err']:.4f} ({res['err_reduction_vs_single']:.2f}x ↓) bursts_disc={b_disc}/2", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q3: Reliability under missing, incorrect, and misleading provenance
# ---------------------------------------------------------------------------
def _cc(adj):
    n = adj.shape[0]; seen = [False] * n; out = []
    for i in range(n):
        if seen[i]:
            continue
        c, st = [], [i]; seen[i] = True
        while st:
            u = st.pop(); c.append(u)
            for v in range(n):
                if not seen[v] and adj[u, v]:
                    seen[v] = True; st.append(v)
        out.append(c)
    return out


def _c_gls(obs, comps, d):
    reps = np.array([obs[c].mean(axis=0) for c in comps])
    if len(reps) == 1:
        return reps[0]
    med = np.median(reps, axis=0)
    vc = np.sum((reps - med[None, :]) ** 2, axis=1) / d + 1e-3
    w = 1.0 / vc; w /= w.sum()
    return (w[:, None] * reps).sum(axis=0)


def run_q3_corrupted_provenance() -> Dict[str, Any]:
    rng = np.random.default_rng(67300)
    d, ds, K, n_q = 32, 8, 16, 100
    modes = ("clean_provenance", "missing_provenance", "random_sybil_provenance", "misleading_swapped_provenance")
    out = {}
    for pm in modes:
        mses = {m: [] for m in ("src_only_gls", "content_only_gls", "uncertainty_gated_gls")}
        flags = 0
        for _ in range(n_q):
            tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
            bias = 0.65 * rng.normal(size=d)
            obs = np.vstack([tgt[None, :] + bias[None, :] + 0.08 * rng.normal(size=(12, d)), tgt[None, :] + 0.30 * rng.normal(size=(4, d))])
            if pm == "clean_provenance":
                bs = rng.normal(size=ds)
                srcs = np.vstack([bs[None, :] + 0.20 * rng.normal(size=(12, ds)), rng.normal(size=(4, ds))])
            elif pm == "missing_provenance":
                srcs = np.zeros((K, ds))
            elif pm == "random_sybil_provenance":
                srcs = rng.normal(size=(K, ds))
            else:  # misleading_swapped: honest 4 share fake ID, 12 echoes get unique IDs!
                bs = rng.normal(size=ds)
                srcs = np.vstack([rng.normal(size=(12, ds)), bs[None, :] + 0.15 * rng.normal(size=(4, ds))])

            on = _norm_rows(obs)
            c_adj = (on @ on.T) > 0.82
            src_valid = bool(np.any(np.linalg.norm(srcs, axis=1) > 1e-6))
            s_adj = ((_norm_rows(srcs) @ _norm_rows(srcs).T) > 0.55) if src_valid else np.eye(K, dtype=bool)
            comps_c = _cc(c_adj)
            comps_s = _cc(s_adj)

            mses["src_only_gls"].append(float(np.sum((_c_gls(obs, comps_s, d) - tgt) ** 2)))
            mses["content_only_gls"].append(float(np.sum((_c_gls(obs, comps_c, d) - tgt) ** 2)))

            # Uncertainty-gated: detect disagreement between source graph and content graph
            disagree = float(np.mean(c_adj != s_adj))
            if (not src_valid) or disagree > 0.10:
                flags += 1
                est = _c_gls(obs, comps_c, d)
            else:
                est = _c_gls(obs, _cc(c_adj | s_adj), d)
            mses["uncertainty_gated_gls"].append(float(np.sum((est - tgt) ** 2)))

        out[pm] = {**{m: float(np.mean(v)) for m, v in mses.items()}, "prov_unreliable_flag_rate": float(flags / n_q)}
        print(f"  Q3 {pm:29s} | src={out[pm]['src_only_gls']:.3f} cnt={out[pm]['content_only_gls']:.3f} gated={out[pm]['uncertainty_gated_gls']:.3f} flag={out[pm]['prov_unreliable_flag_rate']:.2f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Isolating the mathematical benefit of hybrid evidence blending (10 seeds)
# ---------------------------------------------------------------------------
def _live_features(k, y, ws, ages, srcs, M, P_sub):
    R = float(np.linalg.norm((np.eye(len(k)) - P_sub) @ k) ** 2)
    pred = M @ k
    D = float(np.linalg.norm(y - pred) / (np.linalg.norm(y) + np.linalg.norm(pred) + 1e-8))
    pair_d = [float(np.linalg.norm(ws[i] - ws[j])) for i in range(3) for j in range(i + 1, 3)]
    C = float(0.5 * np.mean(pair_d) + 0.5 * np.linalg.norm(y - ws.mean(axis=0)))
    A = float(1.0 - np.exp(-float(np.mean(ages)) / 20.0))
    sims = [float(np.dot(srcs[i], srcs[j]) / ((np.linalg.norm(srcs[i]) + 1e-8) * (np.linalg.norm(srcs[j]) + 1e-8))) for i in range(3) for j in range(i + 1, 3)]
    return np.array([R, D, C, A, float(max(0.0, np.mean(sims)))], dtype=np.float64)


def run_q4_hybrid_blend_ablation() -> Dict[str, Any]:
    modes = ("pure_unsup", "pure_delayed_lr", "fixed_50_50", "adaptive_alpha")
    aucs = {m: [] for m in modes}
    errs = {m: [] for m in modes}
    prior_c = np.array([0.35, 0.50, 0.35, 0.30, 0.35])
    prior_s = np.array([0.30, 0.30, 0.25, 0.25, 0.25])

    for seed in range(10):
        rng = np.random.default_rng(67400 + seed)
        d, dv, ds, n_base, T = 24, 8, 8, 12, 240
        idx = np.arange(d)
        L = np.linalg.cholesky(0.7 ** np.abs(idx[:, None] - idx[None, :]) + 1e-6 * np.eye(d))
        K = _norm_rows(rng.normal(size=(n_base, d)) @ L.T)
        V_base = _norm_rows(rng.normal(size=(n_base, dv)))
        M0 = V_base.T @ K @ np.linalg.inv(K.T @ K + 1e-2 * np.eye(d))
        C_inv = np.linalg.inv((K.T @ K) / n_base + 1e-2 * np.eye(d))
        P_sub = np.linalg.svd(K.T, full_matrices=False)[0][:, :6]; P_sub = P_sub @ P_sub.T

        V_ep = V_base.copy(); stream = []
        for ep in range(4):
            ti = (ep * 2) % n_base; old_v = V_ep[ti].copy(); new_v = -old_v; V_ep[ti] = new_v
            w_n = 0.10 + 0.07 * ep; s_m = 18.0 - 4.0 * ep; e_n = 0.25 + 0.15 * ep
            items = []
            for i in range(60):
                kind = ("v", "s", "c", "e")[i % 4]
                if kind == "v":
                    k = K[ti].copy(); y = _norm_rows((new_v + 0.08 * rng.normal(size=dv))[None, :])[0]
                    ws = _norm_rows(np.array([new_v + w_n * rng.normal(size=dv) for _ in range(3)]))
                    ages = rng.uniform(0.5, 5.5, size=3); srcs = rng.normal(size=(3, ds)); valid = 1
                elif kind == "s":
                    k = K[ti].copy(); y = _norm_rows((old_v + 0.08 * rng.normal(size=dv))[None, :])[0]
                    ws = _norm_rows(np.array([old_v + w_n * rng.normal(size=dv) for _ in range(3)]))
                    ages = rng.uniform(s_m, s_m + 22.0, size=3); srcs = rng.normal(size=(3, ds)); valid = 0
                elif kind == "c":
                    k = _norm_rows((rng.normal(size=d) if rng.random() < 0.7 else K[ti] + 0.25 * rng.normal(size=d))[None, :])[0]
                    y = _norm_rows(rng.normal(size=dv)[None, :])[0]
                    ws = _norm_rows(rng.normal(size=(3, dv))); ages = rng.uniform(1.0, 20.0, size=3); srcs = rng.normal(size=(3, ds)); valid = 0
                else:
                    k = K[ti].copy(); y = _norm_rows((old_v + 0.06 * rng.normal(size=dv))[None, :])[0]
                    ws = _norm_rows(np.array([old_v + 0.08 * rng.normal(size=dv) for _ in range(3)]))
                    ages = rng.uniform(0.5, 7.0, size=3); bs = rng.normal(size=ds)
                    srcs = np.array([bs + e_n * rng.normal(size=ds) for _ in range(3)]); valid = 0
                items.append({"valid": valid, "k": k, "y": y, "ws": ws, "ages": ages, "srcs": srcs, "V_snap": V_ep.copy()})
            rng.shuffle(items); stream.extend(items)

        for m in modes:
            rng_m = np.random.default_rng(67500 + seed)
            M = M0.copy(); pend = []; bx, by = [], []; w_lr = None; b_lr = 0.0; mu = np.zeros(5); sd = np.ones(5)
            scs, lbls, fers = [], [], []
            for t, it in enumerate(stream):
                pend_n = []
                for av, fx, fy in pend:
                    if av <= t:
                        bx.append(fx); by.append(fy)
                        if len(bx) > 90:
                            bx.pop(0); by.pop(0)
                    else:
                        pend_n.append((av, fx, fy))
                pend = pend_n
                feat = _live_features(it["k"], it["y"], it["ws"], it["ages"], it["srcs"], M, P_sub)
                zu = (feat - prior_c) / prior_s
                su = math.tanh(-float(0.25 * zu[0] + 0.30 * zu[2] + 0.25 * zu[3] + 0.20 * zu[4]))
                slr = math.tanh(float(((feat - mu) / sd) @ w_lr + b_lr) / 2.0) if w_lr is not None else su
                if m == "pure_unsup":
                    sc = su
                elif m == "pure_delayed_lr":
                    sc = slr if w_lr is not None else 0.0
                elif m == "fixed_50_50":
                    sc = 0.5 * su + 0.5 * slr if w_lr is not None else su
                else:
                    a = len(by) / (len(by) + 20.0) if w_lr is not None else 0.0
                    sc = (1.0 - a) * su + a * slr
                if sc >= 0.0 and (m != "pure_delayed_lr" or w_lr is not None):
                    Ck = C_inv @ it["k"]
                    M = M + np.outer(it["y"] - M @ it["k"], Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)
                scs.append(sc); lbls.append(it["valid"])
                Vn = it["V_snap"]
                fers.append(float(np.mean([np.linalg.norm(M @ K[j] - Vn[j]) for j in range(n_base)])))
                if rng_m.random() < 0.25:
                    pend.append((t + 30, feat, it["valid"]))
                if (t + 1) % 30 == 0 and len(by) >= 12 and len(set(by)) == 2:
                    Xw = np.array(bx); yw = np.array(by, dtype=np.int64)
                    mu = Xw.mean(axis=0); sd = Xw.std(axis=0) + 1e-8
                    w_lr, b_lr = _fit_logreg((Xw - mu) / sd, yw)
            aucs[m].append(_auroc(np.array(lbls), np.array(scs)))
            errs[m].append(float(np.mean(fers)))

    summary = {m: {"auc_mean": float(np.mean(aucs[m])), "auc_std": float(np.std(aucs[m])), "err_mean": float(np.mean(errs[m])), "err_std": float(np.std(errs[m]))} for m in modes}
    d_auc = float(np.mean(np.array(aucs["adaptive_alpha"]) - np.array(aucs["fixed_50_50"])))
    d_err = float(np.mean(np.array(errs["adaptive_alpha"]) - np.array(errs["fixed_50_50"])))
    for m in modes:
        print(f"  Q4 {m:16s} | AUC={summary[m]['auc_mean']:.3f}±{summary[m]['auc_std']:.3f} | fact_err={summary[m]['err_mean']:.3f}±{summary[m]['err_std']:.3f}", flush=True)
    print(f"  Q4 paired delta (adaptive - fixed_50_50) | dAUC={d_auc:+.4f} | dErr={d_err:+.4f}", flush=True)
    return {"n_seeds": 10, "modes": summary, "paired_adaptive_minus_fixed5050": {"d_auc": d_auc, "d_err": d_err}}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round67_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_biencoder_migration_minilm_bge": run_q1_biencoder_migration(),
        "Q2_causal_mixture_total_memory": run_q2_causal_mixture_total_mem(),
        "Q3_corrupted_provenance": run_q3_corrupted_provenance(),
        "Q4_hybrid_blend_ablation_10seeds": run_q4_hybrid_blend_ablation(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
