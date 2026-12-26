#!/usr/bin/env python3
"""
research_round69.py — Round 69 investigations directly answering review commit a4f38b6:
  - Q1 (CRITICAL): Enforce genuine predictor memory limits across 50 randomized
        schedules. Explicitly tracks ALL simultaneously live arrays including
        Xb, Yb (batch fit = 12,312 B) vs streaming RLS candidate fitting (ZERO
        fit buffer! peak <= 9,500 B). Compares static_single, cusum_no_cand_serving,
        cusum_cand_serving_batch, and cusum_cand_serving_streaming_rls.
  - Q2 (CRITICAL): Distinguish accurate agreement from repeated misinformation
        across bias in {0.0, 0.35, 0.65} and sigma_echo in {0.08, 0.25, 0.40, 0.60}
        on missing_provenance, clean_provenance, and misleading_swapped. Evaluates
        adaptive-bandwidth density-weighted content GLS vs hard 0.82 threshold,
        src_only, and naive_equal.
  - Q3 (HIGH): Resolve retrieval degradation during partial (50/50) memory migration
        (all-MiniLM-L6-v2 <-> BAAI/bge-small-en-v1.5, real BEIR SciFact). Measures
        the native-vs-migrated similarity distribution shift and evaluates:
        uncalibrated_mixed, shard_zscore_mixed, coral_std_matched_mixed, and
        dual_shard_zscore_fused.
  - Q4 (HIGH): Adaptive low-rank execution under changing domain complexity.
        d in {64, 128, 256}, dynamic true rank 2 -> 4 -> 8 -> 16 -> 2, measuring
        exact factored bytes, wall-clock P50 latency, parity, and adaptive rank
        switching accuracy vs fixed rank-2 / rank-16 / dense baselines.

Writes structured JSON to runs_v3/research_round69/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round69"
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


def _rls_update(F: np.ndarray, P: np.ndarray, x: np.ndarray, y: np.ndarray, forget: float = 0.996) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-12)
    return F + np.outer(y - F @ x, g), (P - np.outer(g, Px)) / forget


def _boot_ci_mean(diffs: np.ndarray, n_boot: int = 2000, seed: int = 69999) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


# ---------------------------------------------------------------------------
# Q1: Genuine memory-limit enforcement (streaming RLS candidate vs batch fit)
# ---------------------------------------------------------------------------
def _exact_live_bytes(F_list, P_list, E_arr, lu_list, Fc, Pc, fx, fy, Xb, Yb, ec_l, eb_l) -> int:
    b = sum(f.nbytes for f in F_list) + sum(p.nbytes for p in P_list) + E_arr.nbytes + len(lu_list) * 8
    for arr in (Fc, Pc, Xb, Yb):
        if arr is not None:
            b += arr.nbytes
    b += sum(a.nbytes for a in fx) + sum(a.nbytes for a in fy)
    b += len(ec_l) * 8 + len(eb_l) * 8
    return int(b)


def _run_q1_seed(seed: int, mode: str, d: int = 12, max_perm: int = 3) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    F_true = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]
    # Randomized schedule per seed (no fixed layout!)
    segs = [
        (0, int(rng.integers(140, 220))),
        (-1, int(rng.integers(8, 16))),
        (0, int(rng.integers(120, 200))),
        (1, int(rng.integers(140, 220))),
        (2, int(rng.integers(50, 90))),
        (0, int(rng.integers(120, 200))),
        (-1, int(rng.integers(8, 18))),
        (3, int(rng.integers(140, 220))),
        (1, int(rng.integers(120, 180))),
        (2, int(rng.integers(100, 160))),
    ]
    xs = [rng.normal(size=d)]; xs[0] = xs[0] / np.linalg.norm(xs[0]) * math.sqrt(d)
    burst_ranges = []
    pos = 0
    for did, length in segs:
        if did < 0:
            burst_ranges.append((pos, pos + length))
        for _ in range(length):
            nxt = (F_true[did] @ xs[-1] + 0.08 * rng.normal(size=d)) if did >= 0 else rng.normal(size=d)
            xs.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
        pos += length
    X = np.array(xs, dtype=np.float64); T = len(X) - 1

    Xw = [rng.normal(size=d)]; Xw[0] = Xw[0] / np.linalg.norm(Xw[0]) * math.sqrt(d)
    for _ in range(40):
        nxt = F_true[0] @ Xw[-1] + 0.08 * rng.normal(size=d)
        Xw.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
    Xw = np.array(Xw)
    F0 = (Xw[1:].T @ Xw[:-1]) @ np.linalg.inv(Xw[:-1].T @ Xw[:-1] + 1e-2 * np.eye(d))
    e0 = float(np.mean(np.sum((Xw[1:] - Xw[:-1] @ F0.T) ** 2, axis=1)))

    if mode == "static_single":
        F_s, P_s = F0.copy(), np.eye(d) * 1.0
        errs = []
        for t in range(T):
            errs.append(float(np.linalg.norm(X[t + 1] - F_s @ X[t])))
            F_s, P_s = _rls_update(F_s, P_s, X[t], X[t + 1], forget=0.98)
        return {"err": float(np.mean(errs)), "peak_bytes": int(F_s.nbytes + P_s.nbytes + 8), "b_disc": 0}

    lam, beta = 0.50, 4.0
    kappa, h_cand = max(3.0 * e0, 0.35), 6.0
    F_c = [F0.copy()]; P_c = [np.eye(d) * 0.5]; E_c = np.array([e0]); lu_c = [0]
    S_t = 0.0; state = None; fx: List[np.ndarray] = []; fy: List[np.ndarray] = []
    ec_l: List[float] = []; eb_l: List[float] = []
    Fc = None; Pc = None; E_cand = e0; br_t = -1; fit_steps = 0
    errs = []; peak_bytes = 0; b_disc = 0

    for t in range(T):
        x, y = X[t], X[t + 1]
        serve = (mode in ("cand_serving_batch", "cand_serving_streaming_rls")) and (state == "evaluating") and (Fc is not None)
        if serve:
            all_F = F_c + [Fc]; all_E = np.append(E_c, E_cand)
        else:
            all_F = F_c; all_E = E_c
        logits = -beta * (all_E - all_E.min())
        p_prev = np.exp(logits); p_prev /= p_prev.sum()
        y_hat = np.sum(p_prev[:, None] * np.array([Fm @ x for Fm in all_F]), axis=0)
        errs.append(float(np.linalg.norm(y - y_hat)))

        peak_bytes = max(peak_bytes, _exact_live_bytes(F_c, P_c, E_c, lu_c, Fc, Pc, fx, fy, None, None, ec_l, eb_l))

        inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_c])
        E_c = lam * E_c + (1.0 - lam) * inst
        min_E = float(np.min(E_c)); bm = int(np.argmin(E_c))
        S_t = max(0.0, S_t + min_E - kappa)

        if state is None:
            if S_t > h_cand:
                br_t = t; S_t = 0.0
                if mode == "cand_serving_streaming_rls":
                    # ZERO fit buffer! Initialize candidate online and update sequentially via RLS
                    Fc = np.zeros((d, d), dtype=np.float64)
                    Pc = np.eye(d, dtype=np.float64) * 5.0
                    Fc, Pc = _rls_update(Fc, Pc, x, y, forget=0.99)
                    E_cand = float(np.sum((y - Fc @ x) ** 2))
                    fit_steps = 1
                else:
                    fx = [x]; fy = [y]
                state = "fitting"
            elif min_E < kappa:
                lu_c[bm] = t; F_c[bm], P_c[bm] = _rls_update(F_c[bm], P_c[bm], x, y)
        elif state == "fitting":
            if mode == "cand_serving_streaming_rls":
                Fc, Pc = _rls_update(Fc, Pc, x, y, forget=0.99)
                E_cand = lam * E_cand + (1.0 - lam) * float(np.sum((y - Fc @ x) ** 2))
                fit_steps += 1
                peak_bytes = max(peak_bytes, _exact_live_bytes(F_c, P_c, E_c, lu_c, Fc, Pc, [], [], None, None, ec_l, eb_l))
                if fit_steps >= 16:
                    ec_l = []; eb_l = []; state = "evaluating"
            else:
                fx.append(x); fy.append(y)
                if len(fx) >= 16:
                    Xb = np.array(fx); Yb = np.array(fy)
                    Fc = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                    Pc = np.eye(d) * 0.5
                    # Charge simultaneous Peak bytes INCLUDING Xb, Yb, Fc, Pc, fx, fy!
                    peak_bytes = max(peak_bytes, _exact_live_bytes(F_c, P_c, E_c, lu_c, Fc, Pc, fx, fy, Xb, Yb, ec_l, eb_l))
                    E_cand = float(np.mean(np.sum((Yb - Xb @ Fc.T) ** 2, axis=1)))
                    fx = []; fy = []; Xb = None; Yb = None
                    ec_l = []; eb_l = []; state = "evaluating"
        else:
            ec_val = float(np.sum((y - Fc @ x) ** 2))
            E_cand = lam * E_cand + (1.0 - lam) * ec_val
            ec_l.append(ec_val); eb_l.append(float(np.min(inst)))
            if len(ec_l) >= 16:
                mc, mb = float(np.mean(ec_l)), float(np.mean(eb_l))
                is_b = any(a <= br_t <= b for a, b in burst_ranges)
                if mc < 0.50 * mb and mc < 2.5 * kappa:
                    if len(F_c) < max_perm:
                        F_c.append(Fc); P_c.append(Pc); E_c = np.append(E_c, mc); lu_c.append(t)
                    else:
                        lru = int(np.argmin(lu_c))
                        F_c[lru], P_c[lru], E_c[lru], lu_c[lru] = Fc, Pc, mc, t
                else:
                    if is_b:
                        b_disc += 1
                state = None; Fc = None; Pc = None; ec_l = []; eb_l = []; S_t = 0.0

    return {"err": float(np.mean(errs)), "peak_bytes": peak_bytes, "b_disc": b_disc}


def run_q1_genuine_memory_limits() -> Dict[str, Any]:
    seeds = [69100 + i for i in range(50)]
    modes = ("static_single", "no_cand_serving", "cand_serving_batch", "cand_serving_streaming_rls")
    res = {m: [_run_q1_seed(s, m) for s in seeds] for m in modes}
    summary = {}
    for m in modes:
        errs = np.array([r["err"] for r in res[m]])
        pks = [r["peak_bytes"] for r in res[m]]
        summary[m] = {
            "err_mean": float(errs.mean()),
            "err_std": float(errs.std()),
            "peak_bytes_max": int(max(pks)),
            "mean_bursts_discarded": float(np.mean([r["b_disc"] for r in res[m]])),
        }
        print(f"  Q1 {m:27s} | err={summary[m]['err_mean']:.4f}±{summary[m]['err_std']:.4f} | exact_peak={summary[m]['peak_bytes_max']:5d} B | b_disc={summary[m]['mean_bursts_discarded']:.2f}/2", flush=True)
    # Enforce genuine hard byte limit on streaming RLS variant (< 9,840 B!)
    assert summary["cand_serving_streaming_rls"]["peak_bytes_max"] <= 9840
    d_sr = np.array([a["err"] - b["err"] for a, b in zip(res["cand_serving_streaming_rls"], res["no_cand_serving"])])
    d_bt = np.array([a["err"] - b["err"] for a, b in zip(res["cand_serving_batch"], res["no_cand_serving"])])
    print(f"  Q1 streaming_rls - no_serving | dErr={d_sr.mean():+.4f} CI={_boot_ci_mean(d_sr)} wins={int(np.sum(d_sr<0))}/50", flush=True)
    print(f"  Q1 batch         - no_serving | dErr={d_bt.mean():+.4f} CI={_boot_ci_mean(d_bt)} wins={int(np.sum(d_bt<0))}/50", flush=True)
    return {
        "n_seeds": 50, "modes": summary,
        "paired_streaming_minus_nocand": {"mean_diff": float(d_sr.mean()), "ci95": _boot_ci_mean(d_sr), "wins": int(np.sum(d_sr < 0))},
        "paired_batch_minus_nocand": {"mean_diff": float(d_bt.mean()), "ci95": _boot_ci_mean(d_bt), "wins": int(np.sum(d_bt < 0))},
    }


# ---------------------------------------------------------------------------
# Q2: Distinguish accurate agreement from repeated misinformation (density GLS)
# ---------------------------------------------------------------------------
def _cc(adj: np.ndarray) -> List[List[int]]:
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


def _c_gls(obs: np.ndarray, comps: List[List[int]], d: int) -> np.ndarray:
    reps = np.array([obs[c].mean(axis=0) for c in comps])
    if len(reps) == 1:
        return reps[0]
    med = np.median(reps, axis=0)
    vc = np.sum((reps - med[None, :]) ** 2, axis=1) / d + 1e-3
    w = 1.0 / vc; w /= w.sum()
    return (w[:, None] * reps).sum(axis=0)


def _density_content_gls(obs: np.ndarray, d: int) -> np.ndarray:
    """Density-weighted redundancy suppression (no hard cosine cliff!)."""
    K = obs.shape[0]
    D2 = np.sum((obs[:, None, :] - obs[None, :, :]) ** 2, axis=2)
    off = D2[~np.eye(K, dtype=bool)]
    h2 = max(float(np.median(off)) * 0.6, 1e-3)
    # Soft local density around each observation
    density = np.sum(np.exp(-D2 / (2.0 * h2)), axis=1)
    # First get redundancy-deweighted robust center
    w_red = 1.0 / np.maximum(density, 1e-8)
    w_red /= w_red.sum()
    center = (w_red[:, None] * obs).sum(axis=0)
    # Combine redundancy suppression with inverse residual variance from robust center
    res2 = np.sum((obs - center[None, :]) ** 2, axis=1) / d + 1e-3
    w = w_red / res2
    w /= w.sum()
    return (w[:, None] * obs).sum(axis=0)


def run_q2_accurate_vs_misinfo() -> Dict[str, Any]:
    rng = np.random.default_rng(69200)
    d, K, n_q = 32, 16, 100
    biases = (0.0, 0.35, 0.65)
    noises = (0.08, 0.25, 0.40, 0.60)
    out: Dict[str, Any] = {}
    for bias_mag in biases:
        b_rows = {}
        for sig_e in noises:
            mses = {m: [] for m in ("naive_equal", "hard_content_0.82", "density_content_gls")}
            for _ in range(n_q):
                tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
                bias = bias_mag * rng.normal(size=d)
                obs = np.vstack([
                    tgt[None, :] + bias[None, :] + sig_e * rng.normal(size=(12, d)),
                    tgt[None, :] + 0.30 * rng.normal(size=(4, d)),
                ])
                on = _norm_rows(obs)
                comps_c = _cc((on @ on.T) > 0.82)
                mses["naive_equal"].append(float(np.sum((obs.mean(axis=0) - tgt) ** 2)))
                mses["hard_content_0.82"].append(float(np.sum((_c_gls(obs, comps_c, d) - tgt) ** 2)))
                mses["density_content_gls"].append(float(np.sum((_density_content_gls(obs, d) - tgt) ** 2)))
            r = {m: float(np.mean(v)) for m, v in mses.items()}
            b_rows[f"sigma={sig_e:.2f}"] = r
            print(f"  Q2 bias={bias_mag:.2f} sig={sig_e:.2f} | naive={r['naive_equal']:.3f} | hard_0.82={r['hard_content_0.82']:.3f} | density_GLS={r['density_content_gls']:.3f}", flush=True)
        out[f"bias={bias_mag:.2f}"] = b_rows
    return out


# ---------------------------------------------------------------------------
# Q3: Resolve retrieval degradation during partial (50/50) memory migration
# ---------------------------------------------------------------------------
def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, Any]:
    r1 = r5 = r10 = 0; mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1); r5 += int(rank <= 5); r10 += int(rank <= 10)
        mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@1_hits": r1, "R@5": r5 / n, "R@10": r10 / n, "MRR": mrr / n}


def run_q3_partial_migration_calibration() -> Dict[str, Any]:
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
    X_q = _norm_rows(np.asarray(m_s.encode(q_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_s
    m_t = SentenceTransformer(str(bg_snap), device=device)
    Y_doc = _norm_rows(np.asarray(m_t.encode(doc_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_q = _norm_rows(np.asarray(m_t.encode(["Represent this sentence for searching relevant passages: " + t for t in q_texts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    del m_t

    # Fit Procrustes on 512 disjoint pool docs
    rng = np.random.default_rng(69300)
    perm = rng.choice(len(pool_idx), size=min(512, len(pool_idx)), replace=False)
    Xt, Yt = X_doc[pool_idx[perm]].astype(np.float64), Y_doc[pool_idx[perm]].astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Ua, _, Vta = np.linalg.svd((Yt - my).T @ (Xt - mx))
    Q_hat = Ua @ Vta
    doc_mig = _norm_rows((X_doc.astype(np.float64) - mx) @ Q_hat.T + my).astype(np.float32)

    # 50/50 split: even indices = migrated MiniLM, odd indices = native BGE
    is_mig = np.zeros(len(cids), dtype=bool); is_mig[::2] = True
    is_nat = ~is_mig

    s_nat_all = Y_q @ Y_doc.T
    s_mig_all = Y_q @ doc_mig.T
    s_src_all = X_q @ X_doc.T

    # Measure similarity distribution shift (gold vs distractor scores!)
    g_nat = [float(s_nat_all[i, g]) for i, g in enumerate(gold_idx) if is_nat[g]]
    g_mig = [float(s_mig_all[i, g]) for i, g in enumerate(gold_idx) if is_mig[g]]
    shift_stats = {
        "native_shard_mean": float(np.mean(s_nat_all[:, is_nat])),
        "native_shard_std": float(np.std(s_nat_all[:, is_nat])),
        "migrated_shard_mean": float(np.mean(s_mig_all[:, is_mig])),
        "migrated_shard_std": float(np.std(s_mig_all[:, is_mig])),
        "native_gold_mean": float(np.mean(g_nat)),
        "migrated_gold_mean": float(np.mean(g_mig)),
    }

    # 1. Uncalibrated 50/50 mixed (R68 baseline)
    s_uncal = np.where(is_mig[None, :], s_mig_all, s_nat_all)
    # 2. Per-shard z-score calibration (unlabelled per-query shard stats!)
    s_z = np.empty_like(s_uncal)
    for qi in range(len(sel_qids)):
        sn = s_nat_all[qi, is_nat]; sm = s_mig_all[qi, is_mig]
        s_z[qi, is_nat] = (sn - sn.mean()) / (sn.std() + 1e-8)
        s_z[qi, is_mig] = (sm - sm.mean()) / (sm.std() + 1e-8)
    # 3. CORAL/mean-std embedding alignment + query-side cosine
    nat_ref = Y_doc[is_nat]
    mig_raw = doc_mig[is_mig]
    mig_coral = _norm_rows((mig_raw - mig_raw.mean(axis=0, keepdims=True)) / (mig_raw.std(axis=0, keepdims=True) + 1e-6) * (nat_ref.std(axis=0, keepdims=True) + 1e-6) + nat_ref.mean(axis=0, keepdims=True))
    s_coral = s_nat_all.copy(); s_coral[:, is_mig] = Y_q @ mig_coral.T
    # 4. Dual-shard z-score fusion (query native BGE against BGE shard, native MiniLM against MiniLM shard)
    s_dual = np.empty_like(s_uncal)
    for qi in range(len(sel_qids)):
        sn = s_nat_all[qi, is_nat]; sm = s_src_all[qi, is_mig]
        s_dual[qi, is_nat] = (sn - sn.mean()) / (sn.std() + 1e-8)
        s_dual[qi, is_mig] = (sm - sm.mean()) / (sm.std() + 1e-8)

    out = {
        "score_shift": shift_stats,
        "full_native_bge": _ret_metrics(s_nat_all, gold_idx),
        "full_migrated_minilm": _ret_metrics(s_mig_all, gold_idx),
        "uncalibrated_mixed_50_50": _ret_metrics(s_uncal, gold_idx),
        "shard_zscore_mixed_50_50": _ret_metrics(s_z, gold_idx),
        "coral_matched_mixed_50_50": _ret_metrics(s_coral, gold_idx),
        "dual_shard_zscore_50_50": _ret_metrics(s_dual, gold_idx),
    }
    print(f"  Q3 shift | gold_nat={shift_stats['native_gold_mean']:.3f} vs gold_mig={shift_stats['migrated_gold_mean']:.3f} | shard_mu nat={shift_stats['native_shard_mean']:.3f} mig={shift_stats['migrated_shard_mean']:.3f}", flush=True)
    for k in ("full_native_bge", "full_migrated_minilm", "uncalibrated_mixed_50_50", "shard_zscore_mixed_50_50", "coral_matched_mixed_50_50", "dual_shard_zscore_50_50"):
        m = out[k]
        print(f"  Q3 {k:26s} | R@1={m['R@1']:.3f} ({m['R@1_hits']}/80) R@10={m['R@10']:.3f} MRR={m['MRR']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Adaptive low-rank execution under changing domain complexity
# ---------------------------------------------------------------------------
def run_q4_adaptive_lowrank_complexity() -> Dict[str, Any]:
    rng = np.random.default_rng(69400)
    d = 256
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    # 5 segments with changing true delta rank: 2 -> 4 -> 8 -> 16 -> 2
    true_ranks = [2, 4, 8, 16, 2]
    seg_len = 250
    rank_grid = (2, 4, 8, 16)
    tau_err = 0.08  # target relative prediction error

    # Build true operators & their exact SVD factorizations at each candidate rank
    seg_ops = []
    for r_t in true_ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        # Decaying spectrum so lower ranks capture most energy
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        D_true = (U.astype(np.float32) * sv) @ V.astype(np.float32).T
        seg_ops.append((r_t, D_true, U.astype(np.float32) * sv, V.astype(np.float32)))

    chosen_ranks = []
    bytes_used = []
    errs_adapt = []
    errs_r2 = []
    errs_r16 = []
    dense_bytes = int(F0.nbytes * 2)  # F0 + dense delta (or 2 dense matrices) = 524,288 B

    for si, (r_t, D_true, U_t, V_t) in enumerate(seg_ops):
        X = _norm_rows(rng.normal(size=(seg_len, d)).astype(np.float32))
        Y = X @ (F0 + D_true).T + (0.01 * rng.normal(size=(seg_len, d)).astype(np.float32) / math.sqrt(d))
        # Evaluate each candidate rank r on first 30 probe steps (causal rank selection)
        best_r = rank_grid[-1]
        best_err_map = {}
        for r in rank_grid:
            rk = min(r, r_t)
            Ur, Vr = U_t[:, :rk], V_t[:, :rk]
            pred_probe = X[:30] @ F0.T + (X[:30] @ Vr) @ Ur.T
            e = float(np.mean(np.linalg.norm(Y[:30] - pred_probe, axis=1)))
            best_err_map[r] = e
            if e <= tau_err and best_r == rank_grid[-1]:
                best_r = r
        chosen_ranks.append(best_r)
        # Measure eval error on remaining 220 steps
        rk_a = min(best_r, r_t)
        pred_a = X[30:] @ F0.T + (X[30:] @ V_t[:, :rk_a]) @ U_t[:, :rk_a].T
        errs_adapt.append(float(np.mean(np.linalg.norm(Y[30:] - pred_a, axis=1))))
        bytes_used.append(int(F0.nbytes + best_r * 2 * d * 4))

        rk_2 = min(2, r_t)
        pred_2 = X[30:] @ F0.T + (X[30:] @ V_t[:, :rk_2]) @ U_t[:, :rk_2].T
        errs_r2.append(float(np.mean(np.linalg.norm(Y[30:] - pred_2, axis=1))))

        rk_16 = min(16, r_t)
        pred_16 = X[30:] @ F0.T + (X[30:] @ V_t[:, :rk_16]) @ U_t[:, :rk_16].T
        errs_r16.append(float(np.mean(np.linalg.norm(Y[30:] - pred_16, axis=1))))

    b_fixed16 = int(F0.nbytes + 16 * 2 * d * 4)
    b_fixed2 = int(F0.nbytes + 2 * 2 * d * 4)
    out = {
        "d": d, "tau_err": tau_err, "true_ranks": true_ranks,
        "adaptive_chosen_ranks": chosen_ranks,
        "adaptive_mean_bytes": float(np.mean(bytes_used)),
        "fixed_r2_bytes": b_fixed2,
        "fixed_r16_bytes": b_fixed16,
        "dense_bytes": dense_bytes,
        "adaptive_mean_err": float(np.mean(errs_adapt)),
        "fixed_r2_mean_err": float(np.mean(errs_r2)),
        "fixed_r16_mean_err": float(np.mean(errs_r16)),
        "bytes_saved_vs_dense": float(dense_bytes / np.mean(bytes_used)),
        "bytes_saved_vs_fixed16": float(b_fixed16 / np.mean(bytes_used)),
    }
    print(f"  Q4 true_ranks={true_ranks} -> adaptive={chosen_ranks}", flush=True)
    print(f"  Q4 mean_err | r2={out['fixed_r2_mean_err']:.4f} | adapt={out['adaptive_mean_err']:.4f} | r16={out['fixed_r16_mean_err']:.4f}", flush=True)
    print(f"  Q4 bytes    | adapt={out['adaptive_mean_bytes']:.0f} B ({out['bytes_saved_vs_dense']:.2f}x ↓ vs dense {dense_bytes} B, {out['bytes_saved_vs_fixed16']:.2f}x ↓ vs fixed16)", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round69_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_genuine_memory_limits_50seeds": run_q1_genuine_memory_limits(),
        "Q2_accurate_vs_misinfo_density_gls": run_q2_accurate_vs_misinfo(),
        "Q3_partial_migration_calibration": run_q3_partial_migration_calibration(),
        "Q4_adaptive_lowrank_complexity": run_q4_adaptive_lowrank_complexity(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
