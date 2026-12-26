#!/usr/bin/env python3
"""
research_round63.py — Round 63 investigations:
  - Q1 (CRITICAL): Equal-storage reversible branching (R11+R13+R16)
        Strict permanent storage cap (max_domains=4, 4,608 B for 12x12 float64 F_m).
        Compare static_single_F, naive_spawn_capped_4 (FIFO/LRU replace when full),
        and cusum_reversible_capped_4 (warm-start settled + exact S_t + reversible
        candidate branch). Track permanent bytes, peak total bytes (incl. branch),
        bursts rejected, revisits reused, and mean prediction error.
  - Q2 (CRITICAL): Hybrid evidence recalibration (R9+R17)
        Confidence-weighted blend s_hyb = (1-alpha)*s_unsup + alpha*s_lr with
        alpha(n) = n/(n + n0) across p_label in {0.05, 0.10, 0.25, 0.50} at
        delay=30 steps on 4 drifting epochs (240 updates). Compare static_R9_frozen,
        unsupervised_U_geom_live, dynamic_recal_R9, and hybrid_U_plus_delayed_R9.
  - Q3 (HIGH): Reliability-aware covariance-weighted reconstruction (exact GLS)
        w = (Sigma^-1 1) / (1^T Sigma^-1 1)
        Test 3 scenarios (K=16, d=32, n_q=100):
          (a) repeated_accurate      (12 independent low-noise + 4 high-noise)
          (b) repeated_misinfo_echo  (12 correlated biased echoes + 4 indep unbiased)
          (c) unbiased_corr_hetero   (12 correlated unbiased + 4 indep unbiased)
        Compare naive_equal, oracle_gls, oracle_gls_nonneg, empirical_reg_gls,
        and hybrid_src_cov_gls (source-correlation-aware covariance).
  - Q4 (HIGH): Migration failure boundaries beyond isotropic synthetic data
        Test isotropic_baseline (n_trials=250 to tighten Clopper-Pearson bound),
        anisotropic_keys (power-law spectrum), heavy_tail_outliers (10% 5x noise),
        and subspace_shifted_48d (48D rank-deficient alignment distribution).

Writes structured JSON to runs_v3/research_round63/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round63"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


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


def _best_f1_thresh(scores: np.ndarray, labels: np.ndarray) -> float:
    best_t, best_f1 = float(np.median(scores)), -1.0
    for t in np.quantile(scores, np.linspace(0.05, 0.95, 37)):
        pred = (scores >= t).astype(np.int64)
        tp = int(np.sum((pred == 1) & (labels == 1)))
        fp = int(np.sum((pred == 1) & (labels == 0)))
        fn = int(np.sum((pred == 0) & (labels == 1)))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _rls_update(F: np.ndarray, P: np.ndarray, x: np.ndarray, y: np.ndarray, forget: float = 0.996) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    denom = forget + float(np.dot(x, Px))
    g = Px / max(denom, 1e-12)
    return F + np.outer(y - F @ x, g), (P - np.outer(g, Px)) / forget


def _gls_weights(Sigma: np.ndarray, ridge: float = 1e-3, nonneg: bool = False) -> np.ndarray:
    K = Sigma.shape[0]
    S = 0.5 * (Sigma + Sigma.T) + ridge * np.eye(K)
    ones = np.ones(K, dtype=np.float64)
    w = np.linalg.solve(S, ones)
    w = w / max(float(np.dot(ones, w)), 1e-12)
    if nonneg:
        w = np.maximum(w, 0.0)
        s = float(w.sum())
        w = w / s if s > 1e-12 else ones / K
    return w


# ---------------------------------------------------------------------------
# Q1: Equal-storage reversible branching
# ---------------------------------------------------------------------------
def run_q1_equal_storage_branching() -> Dict[str, Any]:
    rng = np.random.default_rng(63100)
    d = 12
    bytes_per_F = d * d * 8  # float64 operator matrix = 1,152 B
    max_doms = 4
    F_true = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]

    schedule = [
        ("D0", 200, 0),
        ("burst1", 12, -1),
        ("D0", 188, 0),
        ("D1", 200, 1),
        ("D2_short", 60, 2),
        ("D0", 200, 0),
        ("burst2", 15, -1),
        ("D3", 200, 3),
        ("D1", 175, 1),
        ("D2_short", 150, 2),
    ]
    xs = [rng.normal(size=d)]
    xs[0] = xs[0] / np.linalg.norm(xs[0]) * math.sqrt(d)
    for _, length, dom_id in schedule:
        for _ in range(length):
            nxt = (F_true[dom_id] @ xs[-1] + 0.08 * rng.normal(size=d)) if dom_id >= 0 else rng.normal(size=d)
            xs.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
    X = np.array(xs, dtype=np.float64)
    T = len(X) - 1

    # Seed ONLY D0 from 40 pre-stream transitions (well-conditioned warm-start)
    Xw = [rng.normal(size=d)]
    Xw[0] = Xw[0] / np.linalg.norm(Xw[0]) * math.sqrt(d)
    for _ in range(40):
        nxt = F_true[0] @ Xw[-1] + 0.08 * rng.normal(size=d)
        Xw.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
    Xw = np.array(Xw)
    F0_init = (Xw[1:].T @ Xw[:-1]) @ np.linalg.inv(Xw[:-1].T @ Xw[:-1] + 1e-2 * np.eye(d))
    e0_base = float(np.mean(np.sum((Xw[1:] - Xw[:-1] @ F0_init.T) ** 2, axis=1)))

    # 1. static_single_F (1 domain = 1,152 B)
    F_s, P_s = F0_init.copy(), np.eye(d) * 1.0
    errs_single = []
    for t in range(T):
        errs_single.append(float(np.linalg.norm(X[t + 1] - F_s @ X[t])))
        F_s, P_s = _rls_update(F_s, P_s, X[t], X[t + 1], forget=0.98)

    # 2. naive_spawn_capped_4 (hard cap at 4 domains; evicts LRU when full)
    lam = 0.50
    tau_new = max(6.0 * e0_base, 0.50)
    F_n = [F0_init.copy()]; P_n = [np.eye(d) * 0.5]; E_n = np.array([e0_base]); last_used = [0]
    nx, ny = [], []
    cool_n = 0; errs_n = []; spawns_n = 0; evict_n = 0
    for t in range(T):
        x, y = X[t], X[t + 1]
        bm = int(np.argmin(E_n))
        errs_n.append(float(np.linalg.norm(y - F_n[bm] @ x)))
        inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_n])
        E_n = lam * E_n + (1.0 - lam) * inst
        if cool_n > 0:
            cool_n -= 1
        if float(np.min(E_n)) > tau_new and cool_n == 0:
            nx.append(x); ny.append(y)
            if len(nx) >= 10:
                Xb, Yb = np.array(nx), np.array(ny)
                Fn = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                en = float(np.mean(np.sum((Yb - Xb @ Fn.T) ** 2, axis=1)))
                if len(F_n) < max_doms:
                    F_n.append(Fn); P_n.append(np.eye(d) * 0.5); E_n = np.append(E_n, en); last_used.append(t)
                else:
                    lru = int(np.argmin(last_used))
                    F_n[lru] = Fn; P_n[lru] = np.eye(d) * 0.5; E_n[lru] = en; last_used[lru] = t; evict_n += 1
                spawns_n += 1; nx.clear(); ny.clear(); cool_n = 15
        else:
            nx.clear(); ny.clear(); last_used[bm] = t
            F_n[bm], P_n[bm] = _rls_update(F_n[bm], P_n[bm], x, y)

    # 3. cusum_reversible_capped_4
    kappa = max(3.0 * e0_base, 0.35)
    h_cand, fit_len, eval_len = 6.0, 16, 16
    F_c = [F0_init.copy()]; P_c = [np.eye(d) * 0.5]; E_c = np.array([e0_base]); lu_c = [0]
    S_t = 0.0; br_state = None; br_fx = []; br_fy = []; ec_l = []; eb_l = []; F_cand = None; P_cand = None; br_t = -1
    errs_c = []; peak_total = 1; promoted = 0; discarded = 0; burst_disc = 0; evict_c = 0
    burst_ranges = [(200, 212), (860, 875)]
    for t in range(T):
        x, y = X[t], X[t + 1]
        bm = int(np.argmin(E_c))
        eb_sq = float(np.sum((y - F_c[bm] @ x) ** 2))
        if br_state == "evaluating" and F_cand is not None:
            errs_c.append(float(np.sqrt(min(eb_sq, float(np.sum((y - F_cand @ x) ** 2))))))
        else:
            errs_c.append(float(np.sqrt(eb_sq)))
        inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_c])
        E_c = lam * E_c + (1.0 - lam) * inst
        min_E = float(np.min(E_c))
        S_t = max(0.0, S_t + min_E - kappa)
        if br_state is None:
            if S_t > h_cand:
                br_state = "fitting"; br_t = t; br_fx = [x]; br_fy = [y]; S_t = 0.0
            elif min_E < kappa:
                lu_c[bm] = t
                F_c[bm], P_c[bm] = _rls_update(F_c[bm], P_c[bm], x, y)
        elif br_state == "fitting":
            br_fx.append(x); br_fy.append(y)
            if len(br_fx) >= fit_len:
                Xb, Yb = np.array(br_fx), np.array(br_fy)
                F_cand = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                P_cand = np.eye(d) * 0.5; ec_l = []; eb_l = []; br_state = "evaluating"
                peak_total = max(peak_total, len(F_c) + 1)
        elif br_state == "evaluating":
            peak_total = max(peak_total, len(F_c) + 1)
            ec_l.append(float(np.sum((y - F_cand @ x) ** 2)))
            eb_l.append(float(np.min(inst)))
            if len(ec_l) >= eval_len:
                mc, mb = float(np.mean(ec_l)), float(np.mean(eb_l))
                is_b = any(a <= br_t <= b for a, b in burst_ranges)
                if mc < 0.50 * mb and mc < 2.5 * kappa:
                    if len(F_c) < max_doms:
                        F_c.append(F_cand); P_c.append(P_cand); E_c = np.append(E_c, mc); lu_c.append(t)
                    else:
                        lru = int(np.argmin(lu_c))
                        F_c[lru] = F_cand; P_c[lru] = P_cand; E_c[lru] = mc; lu_c[lru] = t; evict_c += 1
                    promoted += 1
                else:
                    discarded += 1
                    if is_b:
                        burst_disc += 1
                br_state = None; F_cand = None; P_cand = None; S_t = 0.0

    out = {
        "bytes_per_operator": bytes_per_F,
        "budget_max_domains": max_doms,
        "budget_permanent_bytes": max_doms * bytes_per_F,
        "static_single_F": {"permanent_domains": 1, "permanent_bytes": bytes_per_F, "mean_pred_err": float(np.mean(errs_single))},
        "naive_spawn_capped_4": {
            "permanent_domains": len(F_n), "permanent_bytes": len(F_n) * bytes_per_F,
            "spawns_total": spawns_n, "evictions": evict_n, "mean_pred_err": float(np.mean(errs_n)),
        },
        "cusum_reversible_capped_4": {
            "permanent_domains": len(F_c), "permanent_bytes": len(F_c) * bytes_per_F,
            "peak_total_domains_incl_branch": peak_total, "peak_total_bytes": peak_total * bytes_per_F,
            "promoted": promoted, "discarded": discarded, "bursts_discarded": burst_disc,
            "evictions": evict_c, "mean_pred_err": float(np.mean(errs_c)),
        },
    }
    print(f"  Q1 static_single_F           | doms=1 ({bytes_per_F} B) | err={out['static_single_F']['mean_pred_err']:.4f}", flush=True)
    print(f"  Q1 naive_spawn_capped_4      | doms={len(F_n)} ({len(F_n)*bytes_per_F} B) | spawns={spawns_n} evict={evict_n} | err={out['naive_spawn_capped_4']['mean_pred_err']:.4f}", flush=True)
    print(f"  Q1 cusum_reversible_capped_4 | doms={len(F_c)} ({len(F_c)*bytes_per_F} B, peak={peak_total}) | prom={promoted} disc={discarded} (burst={burst_disc}) evict={evict_c} | err={out['cusum_reversible_capped_4']['mean_pred_err']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Hybrid evidence recalibration (label-free prior + delayed sparse audit)
# ---------------------------------------------------------------------------
def _live_features(k, y, ws, ages, srcs, M, P_sub):
    R = float(np.linalg.norm((np.eye(len(k)) - P_sub) @ k) ** 2)
    pred = M @ k
    D = float(np.linalg.norm(y - pred) / (np.linalg.norm(y) + np.linalg.norm(pred) + 1e-8))
    w_mean = ws.mean(axis=0)
    pair_d = [float(np.linalg.norm(ws[i] - ws[j])) for i in range(3) for j in range(i + 1, 3)]
    C = float(0.5 * np.mean(pair_d) + 0.5 * np.linalg.norm(y - w_mean))
    A = float(1.0 - np.exp(-float(np.mean(ages)) / 20.0))
    sims = [float(np.dot(srcs[i], srcs[j]) / ((np.linalg.norm(srcs[i]) + 1e-8) * (np.linalg.norm(srcs[j]) + 1e-8))) for i in range(3) for j in range(i + 1, 3)]
    E = float(max(0.0, np.mean(sims)))
    return np.array([R, D, C, A, E], dtype=np.float64)


def run_q2_hybrid_recal() -> Dict[str, Any]:
    rng = np.random.default_rng(63200)
    d, dv, ds, n_base = 24, 8, 8, 12
    idx = np.arange(d)
    L = np.linalg.cholesky(0.7 ** np.abs(idx[:, None] - idx[None, :]) + 1e-6 * np.eye(d))
    K = rng.normal(size=(n_base, d)) @ L.T; K /= np.linalg.norm(K, axis=1, keepdims=True)
    V_base = rng.normal(size=(n_base, dv)); V_base /= np.linalg.norm(V_base, axis=1, keepdims=True)
    M0 = V_base.T @ K @ np.linalg.inv(K.T @ K + 1e-2 * np.eye(d))
    C_inv = np.linalg.inv((K.T @ K) / n_base + 1e-2 * np.eye(d))
    P_sub = np.linalg.svd(K.T, full_matrices=False)[0][:, :6]
    P_sub = P_sub @ P_sub.T

    n_per_ep = 60
    epoch_cfgs = [
        {"flip_idx": 0, "w_noise": 0.10, "stale_min": 18.0, "echo_noise": 0.25},
        {"flip_idx": 2, "w_noise": 0.18, "stale_min": 11.0, "echo_noise": 0.45},
        {"flip_idx": 5, "w_noise": 0.26, "stale_min": 8.0,  "echo_noise": 0.60},
        {"flip_idx": 7, "w_noise": 0.30, "stale_min": 6.5,  "echo_noise": 0.72},
    ]
    V_ep = V_base.copy(); stream = []
    for ep, cfg in enumerate(epoch_cfgs):
        old_v = V_ep[cfg["flip_idx"]].copy(); new_v = -old_v; V_ep[cfg["flip_idx"]] = new_v
        ep_items = []
        for i in range(n_per_ep):
            kind = ("verified", "stale", "corrupted", "echo")[i % 4]; ti = cfg["flip_idx"]
            if kind == "verified":
                k = K[ti].copy(); y = new_v + 0.08 * rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = np.array([new_v + cfg["w_noise"] * rng.normal(size=dv) for _ in range(3)]); ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(0.5, 5.5, size=3); srcs = rng.normal(size=(3, ds)); valid = 1
            elif kind == "stale":
                k = K[ti].copy(); y = old_v + 0.08 * rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = np.array([old_v + cfg["w_noise"] * rng.normal(size=dv) for _ in range(3)]); ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(cfg["stale_min"], cfg["stale_min"] + 25.0, size=3); srcs = rng.normal(size=(3, ds)); valid = 0
            elif kind == "corrupted":
                k = rng.normal(size=d) if rng.random() < 0.7 else K[ti] + 0.25 * rng.normal(size=d); k /= np.linalg.norm(k)
                y = rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = rng.normal(size=(3, dv)); ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(1.0, 20.0, size=3); srcs = rng.normal(size=(3, ds)); valid = 0
            else:
                k = K[ti].copy(); y = old_v + 0.06 * rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = np.array([old_v + 0.08 * rng.normal(size=dv) for _ in range(3)]); ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(0.5, 7.0, size=3); bsrc = rng.normal(size=ds)
                srcs = np.array([bsrc + cfg["echo_noise"] * rng.normal(size=ds) for _ in range(3)]); valid = 0
            ep_items.append({"ep": ep, "valid": valid, "k": k, "y": y, "ws": ws, "ages": ages, "srcs": srcs, "V_snap": V_ep.copy()})
        rng.shuffle(ep_items); stream.extend(ep_items)

    def _run(mode: str, p_label: float, delay: int = 30, seed: int = 63210) -> Dict[str, Any]:
        rng_m = np.random.default_rng(seed)
        M = M0.copy(); pending = []; buf_X = []; buf_y = []
        mu = np.zeros(5); sd = np.ones(5); w_lr = np.zeros(5); b_lr = 0.0; thr = 0.0
        n_post0 = 0
        ep_scores, ep_labels, ep_preds, ep_ferr = [], [], [], []
        ep_aucs, ep_f1s, ep_ferrs = [], [], []
        for step, it in enumerate(stream):
            ep = it["ep"]
            still = []
            for av, fx, fy in pending:
                if av <= step:
                    buf_X.append(fx); buf_y.append(fy); n_post0 += 1
                    if len(buf_X) > 90:
                        buf_X.pop(0); buf_y.pop(0)
                else:
                    still.append((av, fx, fy))
            pending = still

            feat = _live_features(it["k"], it["y"], it["ws"], it["ages"], it["srcs"], M, P_sub)
            if ep == 0:
                buf_X.append(feat); buf_y.append(it["valid"])
                if it["valid"] == 1:
                    Ck = C_inv @ it["k"]
                    M = M + np.outer(it["y"] - M @ it["k"], Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)
                if step == n_per_ep - 1:
                    X0 = np.array(buf_X); y0 = np.array(buf_y, dtype=np.int64)
                    mu = X0.mean(axis=0); sd = X0.std(axis=0) + 1e-8
                    X0s = (X0 - mu) / sd
                    w_lr, b_lr = _fit_logreg(X0s, y0); thr = _best_f1_thresh(X0s @ w_lr + b_lr, y0)
                continue

            xs = (feat - mu) / sd
            s_unsup = -float(0.25 * xs[0] + 0.30 * xs[2] + 0.25 * xs[3] + 0.20 * xs[4])
            s_lr = float(xs @ w_lr + b_lr)
            if mode == "static":
                score, accept = s_lr, s_lr >= thr
            elif mode == "unsup":
                score, accept = s_unsup, s_unsup >= 0.25
            elif mode == "dynamic":
                score, accept = s_lr, s_lr >= thr
            else:  # hybrid: blend label-free prior with delayed calibrated logistic
                alpha = n_post0 / (n_post0 + 20.0)
                # Normalize s_lr into comparable scale via tanh
                score = (1.0 - alpha) * math.tanh(s_unsup) + alpha * math.tanh(s_lr / 2.0)
                accept = score >= 0.15

            if accept:
                Ck = C_inv @ it["k"]
                M = M + np.outer(it["y"] - M @ it["k"], Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)
            ep_scores.append(score); ep_labels.append(it["valid"]); ep_preds.append(int(accept))
            Vn = it["V_snap"]
            ep_ferr.append(float(np.mean([np.linalg.norm(M @ K[j] - Vn[j]) for j in range(n_base)])))
            if rng_m.random() < p_label:
                pending.append((step + delay, feat, it["valid"]))
            if (step + 1) % n_per_ep == 0:
                yl = np.array(ep_labels); pr = np.array(ep_preds); sc = np.array(ep_scores)
                tp = int(np.sum((pr == 1) & (yl == 1))); fp = int(np.sum((pr == 1) & (yl == 0))); fn = int(np.sum((pr == 0) & (yl == 1)))
                ep_aucs.append(_auroc(yl, sc)); ep_f1s.append(float(2 * tp / max(2 * tp + fp + fn, 1))); ep_ferrs.append(float(np.mean(ep_ferr)))
                ep_scores, ep_labels, ep_preds, ep_ferr = [], [], [], []
                if mode in ("dynamic", "hybrid") and len(buf_y) >= 20 and len(set(buf_y)) == 2:
                    Xw = np.array(buf_X); yw = np.array(buf_y, dtype=np.int64)
                    mu = Xw.mean(axis=0); sd = Xw.std(axis=0) + 1e-8
                    Xws = (Xw - mu) / sd
                    w_lr, b_lr = _fit_logreg(Xws, yw); thr = _best_f1_thresh(Xws @ w_lr + b_lr, yw)
        return {"mean_auc": float(np.mean(ep_aucs)), "ep3_auc": float(ep_aucs[-1]), "ep3_f1": float(ep_f1s[-1]), "mean_fact_err": float(np.mean(ep_ferrs))}

    baselines = {"static_R9_frozen": _run("static", 0.0), "unsupervised_U_geom_live": _run("unsup", 0.0)}
    by_p = []
    for pl in (0.05, 0.10, 0.25, 0.50):
        dyn = _run("dynamic", pl, delay=30, seed=63250 + int(pl * 100))
        hyb = _run("hybrid", pl, delay=30, seed=63250 + int(pl * 100))
        by_p.append({"p_label": pl, "dynamic": dyn, "hybrid": hyb})
        print(f"  Q2 p_lbl={pl:.2f} | dyn: AUC={dyn['mean_auc']:.3f} ep3={dyn['ep3_auc']:.3f} err={dyn['mean_fact_err']:.3f} | hyb: AUC={hyb['mean_auc']:.3f} ep3={hyb['ep3_auc']:.3f} err={hyb['mean_fact_err']:.3f}", flush=True)
    print(f"  Q2 baselines | static={baselines['static_R9_frozen']['mean_auc']:.3f} | unsup={baselines['unsupervised_U_geom_live']['mean_auc']:.3f} err={baselines['unsupervised_U_geom_live']['mean_fact_err']:.3f}", flush=True)
    return {"delay": 30, "baselines": baselines, "by_p_label": by_p}


# ---------------------------------------------------------------------------
# Q3: Reliability-aware covariance-weighted reconstruction (exact GLS)
# ---------------------------------------------------------------------------
def run_q3_covariance_weighted_gls() -> Dict[str, Any]:
    rng = np.random.default_rng(63300)
    d, ds, K, n_q = 32, 8, 16, 100

    scenarios = ("repeated_accurate", "repeated_misinfo_echo", "unbiased_corr_hetero")
    estimators = ("naive_equal", "oracle_gls", "oracle_gls_nonneg", "empirical_reg_gls", "hybrid_src_cov_gls")
    out: Dict[str, Any] = {}

    for scen in scenarios:
        mses = {e: [] for e in estimators}
        w_echo_frac = {e: [] for e in estimators}  # fraction of weight placed on first 12 observations

        for qi in range(n_q):
            tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
            if scen == "repeated_accurate":
                # 12 independent accurate (low noise 0.10) + 4 independent noisy (0.60)
                obs_12 = tgt[None, :] + 0.10 * rng.normal(size=(12, d))
                obs_4 = tgt[None, :] + 0.60 * rng.normal(size=(4, d))
                srcs = rng.normal(size=(K, ds))  # all 16 independent
                Sigma_true = np.diag([0.10 ** 2] * 12 + [0.60 ** 2] * 4)
            elif scen == "repeated_misinfo_echo":
                # 12 correlated biased echoes (bias 0.65, noise 0.10) + 4 indep unbiased (0.35)
                bias = 0.65 * rng.normal(size=d)
                obs_12 = tgt[None, :] + bias[None, :] + 0.10 * rng.normal(size=(12, d))
                obs_4 = tgt[None, :] + 0.35 * rng.normal(size=(4, d))
                bsrc = rng.normal(size=ds)
                srcs = np.vstack([bsrc[None, :] + 0.20 * rng.normal(size=(12, ds)), rng.normal(size=(4, ds))])
                # Note: true error covariance treats echo copies as strongly correlated around bias
                S12 = (0.10 ** 2) * np.eye(12) + 0.65 ** 2 * np.ones((12, 12))
                Sigma_true = np.block([[S12, np.zeros((12, 4))], [np.zeros((4, 12)), (0.35 ** 2) * np.eye(4)]])
            else:  # unbiased_corr_hetero
                z_sh = rng.normal(size=d)
                obs_12 = tgt[None, :] + 0.40 * (math.sqrt(0.80) * z_sh[None, :] + math.sqrt(0.20) * rng.normal(size=(12, d)))
                obs_4 = tgt[None, :] + 0.40 * rng.normal(size=(4, d))
                bsrc = rng.normal(size=ds)
                srcs = np.vstack([bsrc[None, :] + 0.35 * rng.normal(size=(12, ds)), rng.normal(size=(4, ds))])
                S12 = (0.40 ** 2) * (0.20 * np.eye(12) + 0.80 * np.ones((12, 12)))
                Sigma_true = np.block([[S12, np.zeros((12, 4))], [np.zeros((4, 12)), (0.40 ** 2) * np.eye(4)]])

            obs = np.vstack([obs_12, obs_4])
            # Empirical residual covariance estimated purely from observations (centered at mean)
            R_emp = obs - obs.mean(axis=0, keepdims=True)
            Sigma_emp = (R_emp @ R_emp.T) / d
            Sigma_emp_reg = 0.7 * Sigma_emp + 0.3 * np.diag(np.diag(Sigma_emp))

            # Hybrid source-aware covariance: modulate empirical variance by source-embedding correlation!
            sn = srcs / (np.linalg.norm(srcs, axis=1, keepdims=True) + 1e-8)
            C_src = np.clip(sn @ sn.T, 0.0, 1.0)
            np.fill_diagonal(C_src, 1.0)
            Sigma_hyb = np.diag(np.maximum(np.diag(Sigma_emp), 1e-3)) + 0.5 * (C_src - np.eye(K)) * float(np.median(np.diag(Sigma_emp)))

            ws = {
                "naive_equal": np.ones(K) / K,
                "oracle_gls": _gls_weights(Sigma_true, ridge=1e-4, nonneg=False),
                "oracle_gls_nonneg": _gls_weights(Sigma_true, ridge=1e-4, nonneg=True),
                "empirical_reg_gls": _gls_weights(Sigma_emp_reg, ridge=1e-3, nonneg=True),
                "hybrid_src_cov_gls": _gls_weights(Sigma_hyb, ridge=1e-3, nonneg=True),
            }
            for e, w in ws.items():
                x_hat = (w[:, None] * obs).sum(axis=0)
                mses[e].append(float(np.sum((x_hat - tgt) ** 2)))
                w_echo_frac[e].append(float(np.sum(w[:12])))

        out[scen] = {
            e: {"mean_mse": float(np.mean(mses[e])), "mean_w_group12": float(np.mean(w_echo_frac[e]))}
            for e in estimators
        }
        print(
            f"  Q3 {scen:22s} | naive={out[scen]['naive_equal']['mean_mse']:.3f} "
            f"| ora_gls={out[scen]['oracle_gls']['mean_mse']:.3f} "
            f"| emp_gls={out[scen]['empirical_reg_gls']['mean_mse']:.3f} (w12={out[scen]['empirical_reg_gls']['mean_w_group12']:.2f}) "
            f"| hyb_src={out[scen]['hybrid_src_cov_gls']['mean_mse']:.3f} (w12={out[scen]['hybrid_src_cov_gls']['mean_w_group12']:.2f})",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Migration failure boundaries beyond isotropic synthetic distribution
# ---------------------------------------------------------------------------
def run_q4_migration_boundaries() -> Dict[str, Any]:
    d = 64
    tau_core, tau_rare = 2.0, 0.8
    rng_m = np.random.default_rng(63400)
    Q, _ = np.linalg.qr(rng_m.normal(size=(d, d)))
    V, _ = np.linalg.qr(rng_m.normal(size=(d, d)))
    M_src = (
        Q[:, :8] @ np.diag(np.linspace(10.0, 5.0, 8)) @ V[:, :8].T
        + Q[:, 8:12] @ np.diag([0.8, 0.7, 0.6, 0.5]) @ V[:, 8:12].T
        + 0.04 * rng_m.normal(size=(d, d))
    )
    k_rare, k_core = V[:, 8:12], V[:, :8]
    U, S, Vt = np.linalg.svd(M_src, full_matrices=False)
    M_12 = (U[:, :12] * S[:12]) @ Vt[:12, :]

    dists = [
        ("isotropic_baseline", 250, [64, 80, 96, 128]),
        ("anisotropic_keys", 40, [64, 80, 96, 128, 192]),
        ("heavy_tail_outliers", 40, [64, 80, 96, 128, 192]),
        ("subspace_shifted_48d", 40, [64, 80, 96, 128, 192]),
    ]
    out: Dict[str, Any] = {"d": d, "k": 12, "storage_bytes": 12 * (2 * d) * 4, "tau_core": tau_core, "tau_rare": tau_rare, "distributions": {}}

    for name, n_trials, n_grid in dists:
        rows = []
        for n_al in n_grid:
            fails = 0; c_errs = []; r_errs = []
            for tr in range(n_trials):
                dist_idx = ("isotropic_baseline", "anisotropic_keys", "heavy_tail_outliers", "subspace_shifted_48d").index(name)
                rng_t = np.random.default_rng(63500 + dist_idx * 10000 + n_al * 300 + tr)
                Q_mig, _ = np.linalg.qr(rng_t.normal(size=(d, d)))
                if name == "isotropic_baseline":
                    X_al = rng_t.normal(size=(n_al, d))
                elif name == "anisotropic_keys":
                    scales = 1.0 / (np.arange(1, d + 1) ** 1.0)
                    X_al = rng_t.normal(size=(n_al, d)) * scales[None, :]
                elif name == "heavy_tail_outliers":
                    X_al = rng_t.normal(size=(n_al, d))
                else:  # subspace_shifted_48d
                    B_sub, _ = np.linalg.qr(rng_t.normal(size=(d, 48)))
                    X_al = rng_t.normal(size=(n_al, 48)) @ B_sub.T
                X_al /= np.linalg.norm(X_al, axis=1, keepdims=True) + 1e-8
                noise = 0.02 * rng_t.normal(size=(n_al, d)) / math.sqrt(d)
                if name == "heavy_tail_outliers":
                    out_mask = rng_t.random(n_al) < 0.10
                    noise[out_mask] *= 5.0
                Y_al = X_al @ Q_mig.T + noise
                Ua, _, Vta = np.linalg.svd(Y_al.T @ X_al)
                Q_hat = Ua @ Vta
                M_mig = Q_hat @ M_12
                ce = float(np.linalg.norm(M_mig @ k_core - (Q_mig @ M_src) @ k_core, "fro"))
                re = float(np.linalg.norm(M_mig @ k_rare - (Q_mig @ M_src) @ k_rare, "fro"))
                c_errs.append(ce); r_errs.append(re)
                if ce > tau_core or re > tau_rare:
                    fails += 1
            rows.append({
                "n_align": n_al, "n_trials": n_trials, "fails": fails,
                "p_fail": float(fails / n_trials),
                "core_p95": float(np.percentile(c_errs, 95)),
                "rare_p95": float(np.percentile(r_errs, 95)),
            })
        out["distributions"][name] = rows
        summary = " | ".join(f"n={r['n_align']}: pf={r['p_fail']:.3f}(c95={r['core_p95']:.2f})" for r in rows)
        print(f"  Q4 {name:21s} ({n_trials:3d}t) | {summary}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round63_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_equal_storage_reversible_branching": run_q1_equal_storage_branching(),
        "Q2_hybrid_evidence_recalibration": run_q2_hybrid_recal(),
        "Q3_covariance_weighted_gls": run_q3_covariance_weighted_gls(),
        "Q4_migration_failure_boundaries": run_q4_migration_boundaries(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
