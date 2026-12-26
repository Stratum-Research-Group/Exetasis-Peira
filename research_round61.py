#!/usr/bin/env python3
"""
research_round61.py — Round 61 investigations:
  - Q1 (CRITICAL): Dynamic evidence calibration as memory evolves (R9+R17)
        Multi-epoch evolving stream (4 epochs, shifting truth facts, drifting noise
        and echo-chamber rates). Compare blind_R17, static_R9_frozen (calibrated once
        at epoch 0), unsupervised_U_geom_live, and dynamic_recal_R9 (causal sliding-
        window recalibration on live evolving M_t and P_t). Track per-epoch AUROC,
        F1, bad_rejected, and stream-average true-state error across ALL base facts.
  - Q2 (CRITICAL): Continuous temporal domain discovery (R8+R12+R16+R9+R13)
        Exact proposed equations:
          E_m(t) = lam * E_m(t-1) + (1 - lam) * ||x_t - F_m x_{t-1}||^2
          p_m(t) = exp(-beta * E_m(t)) / sum_j exp(-beta * E_j(t))
          H_t    = -sum_m p_m(t) log p_m(t)
        1,200-step boundary-free stream across 4 completely overlapping 12D domains
        (D0 -> D1 -> D2 -> D3 -> D0 -> D2). Only D0 seeded at t=0. Compare
        static_single_F, fixed_2_domain_soft, and entropy_triggered_spawn (with
        abstention when H_t is high, domain spawning on sustained novelty, and
        revisit reuse). Also ablate (lam, beta).
  - Q3 (HIGH): Multi-observation reconstruction under severe noise (R13+R15+R20)
        32,000 normalized 32D vectors across 8 4D regions. Sweep K in {1,2,4,8,16}
        independent noisy observations at sigma in {0.50, 0.75, 1.00, 1.50}. Compare
        exhaustive averaged-query oracle, adaptive_margin_r20 averaged-query, and
        per-observation score consensus routing.
  - Q4 (HIGH): Full-rank migration optimisation within explicit storage budgets (R14+R18)
        Break Round 60's noisy Procrustes alignment floor by sweeping alignment pair
        count n_align in {48, 64, 96, 128, 256, 512} and rank k in {4, 8, 12, 16, 32, 64}
        with exact float32 byte accounting. Identify minimum (n_align, k, bytes)
        achieving dual budget (core_err <= 2.0, rare_err <= 0.8), plus compare
        core/rare-weighted Procrustes vs standard unweighted Procrustes.

Writes structured JSON to runs_v3/research_round61/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round61"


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


# ---------------------------------------------------------------------------
# Q1: Dynamic evidence calibration as memory evolves
# ---------------------------------------------------------------------------
def _live_features(
    k: np.ndarray,
    y: np.ndarray,
    witnesses: np.ndarray,
    ages: np.ndarray,
    srcs: np.ndarray,
    M: np.ndarray,
    P_sub: np.ndarray,
) -> np.ndarray:
    R = float(np.linalg.norm((np.eye(len(k)) - P_sub) @ k) ** 2)
    pred = M @ k
    D = float(np.linalg.norm(y - pred) / (np.linalg.norm(y) + np.linalg.norm(pred) + 1e-8))
    w_mean = witnesses.mean(axis=0)
    pair_d = [float(np.linalg.norm(witnesses[i] - witnesses[j])) for i in range(3) for j in range(i + 1, 3)]
    C = float(0.5 * np.mean(pair_d) + 0.5 * np.linalg.norm(y - w_mean))
    A = float(1.0 - np.exp(-float(np.mean(ages)) / 20.0))
    sims = [
        float(np.dot(srcs[i], srcs[j]) / ((np.linalg.norm(srcs[i]) + 1e-8) * (np.linalg.norm(srcs[j]) + 1e-8)))
        for i in range(3) for j in range(i + 1, 3)
    ]
    E = float(max(0.0, np.mean(sims)))
    return np.array([R, D, C, A, E], dtype=np.float64)


def run_q1_dynamic_calibration() -> Dict[str, Any]:
    rng = np.random.default_rng(61100)
    d, dv, ds, n_base = 24, 8, 8, 12
    idx = np.arange(d)
    L = np.linalg.cholesky(0.7 ** np.abs(idx[:, None] - idx[None, :]) + 1e-6 * np.eye(d))
    K = rng.normal(size=(n_base, d)) @ L.T
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    V_base = rng.normal(size=(n_base, dv))
    V_base /= np.linalg.norm(V_base, axis=1, keepdims=True)

    M0 = V_base.T @ K @ np.linalg.inv(K.T @ K + 1e-2 * np.eye(d))
    C_inv = np.linalg.inv((K.T @ K) / n_base + 1e-2 * np.eye(d))
    P_sub = np.linalg.svd(K.T, full_matrices=False)[0][:, :6]
    P_sub = P_sub @ P_sub.T

    # 4 evolving epochs (60 updates each = 240 total)
    # Facts shift over epochs; witness noise, stale age, and echo-chamber strength drift!
    n_epochs, n_per_ep = 4, 60
    epoch_cfgs = [
        {"flip_idx": 0, "w_noise": 0.10, "stale_min": 18.0, "echo_noise": 0.25},
        {"flip_idx": 2, "w_noise": 0.18, "stale_min": 11.0, "echo_noise": 0.45},
        {"flip_idx": 5, "w_noise": 0.26, "stale_min": 8.0,  "echo_noise": 0.60},
        {"flip_idx": 7, "w_noise": 0.30, "stale_min": 6.5,  "echo_noise": 0.72},
    ]

    V_true_ep = V_base.copy()
    stream: List[Dict[str, Any]] = []
    for ep, cfg in enumerate(epoch_cfgs):
        # Fact flips to a new ground truth at the start of each epoch
        old_v = V_true_ep[cfg["flip_idx"]].copy()
        new_v = -old_v
        V_true_ep[cfg["flip_idx"]] = new_v
        ep_items = []
        for i in range(n_per_ep):
            kind = ("verified", "stale", "corrupted", "echo")[i % 4]
            t_idx = cfg["flip_idx"]
            if kind == "verified":
                k = K[t_idx].copy()
                y = new_v + 0.08 * rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = np.array([new_v + cfg["w_noise"] * rng.normal(size=dv) for _ in range(3)])
                ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(0.5, 5.5, size=3)
                srcs = rng.normal(size=(3, ds))
                valid = 1
            elif kind == "stale":
                k = K[t_idx].copy()
                y = old_v + 0.08 * rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = np.array([old_v + cfg["w_noise"] * rng.normal(size=dv) for _ in range(3)])
                ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(cfg["stale_min"], cfg["stale_min"] + 25.0, size=3)
                srcs = rng.normal(size=(3, ds))
                valid = 0
            elif kind == "corrupted":
                k = rng.normal(size=d) if rng.random() < 0.7 else K[t_idx] + 0.25 * rng.normal(size=d)
                k /= np.linalg.norm(k)
                y = rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = rng.normal(size=(3, dv)); ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(1.0, 20.0, size=3)
                srcs = rng.normal(size=(3, ds))
                valid = 0
            else:  # echo
                k = K[t_idx].copy()
                y = old_v + 0.06 * rng.normal(size=dv); y /= np.linalg.norm(y)
                ws = np.array([old_v + 0.08 * rng.normal(size=dv) for _ in range(3)])
                ws /= np.linalg.norm(ws, axis=1, keepdims=True)
                ages = rng.uniform(0.5, 7.0, size=3)
                bsrc = rng.normal(size=ds)
                srcs = np.array([bsrc + cfg["echo_noise"] * rng.normal(size=ds) for _ in range(3)])
                valid = 0
            ep_items.append({
                "ep": ep, "kind": kind, "valid": valid,
                "k": k, "y": y, "ws": ws, "ages": ages, "srcs": srcs,
                "V_snapshot": V_true_ep.copy(),
            })
        rng.shuffle(ep_items)
        stream.extend(ep_items)

    # Run each verifier across all 4 epochs (evaluate on epochs 1..3; epoch 0 bootstraps calibration)
    def _run_mode(mode: str) -> Dict[str, Any]:
        M = M0.copy()
        buf_X: List[np.ndarray] = []
        buf_y: List[int] = []
        # Initial model parameters (fitted at end of epoch 0)
        mu = np.zeros(5); sd = np.ones(5)
        w_lr = np.zeros(5); b_lr = 0.0; thr = 0.0

        ep_stats: List[Dict[str, Any]] = []
        ep_scores: List[float] = []
        ep_labels: List[int] = []
        ep_preds: List[int] = []
        ep_all_fact_errs: List[float] = []

        for step, it in enumerate(stream):
            ep = it["ep"]
            feat = _live_features(it["k"], it["y"], it["ws"], it["ages"], it["srcs"], M, P_sub)

            if ep == 0:
                # Bootstrap audit buffer using epoch 0 (no unfair peeking into future epochs)
                buf_X.append(feat)
                buf_y.append(it["valid"])
                # Apply ground-truth update during bootstrap only for static/dynamic parity
                if it["valid"] == 1:
                    err = it["y"] - M @ it["k"]
                    Ck = C_inv @ it["k"]
                    M = M + np.outer(err, Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)
                if step == n_per_ep - 1:
                    X0 = np.array(buf_X); y0 = np.array(buf_y, dtype=np.int64)
                    mu = X0.mean(axis=0); sd = X0.std(axis=0) + 1e-8
                    X0s = (X0 - mu) / sd
                    w_lr, b_lr = _fit_logreg(X0s, y0)
                    thr = _best_f1_thresh(X0s @ w_lr + b_lr, y0)
                continue

            xs = (feat - mu) / sd
            if mode == "blind_R17":
                score, accept = 1.0, True
            elif mode == "unsupervised_U_geom_live":
                # Fixed weights on live standardized features (no logistic fit)
                score = -float(0.25 * xs[0] + 0.30 * xs[2] + 0.25 * xs[3] + 0.20 * xs[4])
                accept = score >= 0.25
            else:
                score = float(xs @ w_lr + b_lr)
                accept = score >= thr

            if accept:
                err = it["y"] - M @ it["k"]
                Ck = C_inv @ it["k"]
                M = M + np.outer(err, Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)

            ep_scores.append(score)
            ep_labels.append(it["valid"])
            ep_preds.append(int(accept))
            # Track stream-average error across ALL n_base facts (eliminates final-step artifact)
            V_now = it["V_snapshot"]
            ep_all_fact_errs.append(float(np.mean([np.linalg.norm(M @ K[j] - V_now[j]) for j in range(n_base)])))

            # Causal delayed audit adds resolved item to sliding window buffer (for dynamic mode only)
            buf_X.append(feat)
            buf_y.append(it["valid"])
            if len(buf_X) > 90:
                buf_X.pop(0); buf_y.pop(0)

            # End of epoch logging & dynamic recalibration
            if (step + 1) % n_per_ep == 0:
                yl = np.array(ep_labels, dtype=np.int64)
                pr = np.array(ep_preds, dtype=np.int64)
                sc = np.array(ep_scores, dtype=np.float64)
                tp = int(np.sum((pr == 1) & (yl == 1)))
                fp = int(np.sum((pr == 1) & (yl == 0)))
                tn = int(np.sum((pr == 0) & (yl == 0)))
                fn = int(np.sum((pr == 0) & (yl == 1)))
                ep_stats.append({
                    "epoch": ep,
                    "auroc": _auroc(yl, sc),
                    "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
                    "verified_accepted": f"{tp}/{tp + fn}",
                    "bad_rejected": f"{tn}/{tn + fp}",
                    "mean_all_fact_err": float(np.mean(ep_all_fact_errs)),
                })
                ep_scores, ep_labels, ep_preds, ep_all_fact_errs = [], [], [], []
                if mode == "dynamic_recal_R9":
                    Xw = np.array(buf_X); yw = np.array(buf_y, dtype=np.int64)
                    mu = Xw.mean(axis=0); sd = Xw.std(axis=0) + 1e-8
                    Xws = (Xw - mu) / sd
                    w_lr, b_lr = _fit_logreg(Xws, yw)
                    thr = _best_f1_thresh(Xws @ w_lr + b_lr, yw)

        return {
            "per_epoch": ep_stats,
            "mean_auroc_ep1_3": float(np.mean([e["auroc"] for e in ep_stats])),
            "mean_f1_ep1_3": float(np.mean([e["f1"] for e in ep_stats])),
            "mean_all_fact_err_ep1_3": float(np.mean([e["mean_all_fact_err"] for e in ep_stats])),
            "ep3_auroc": float(ep_stats[-1]["auroc"]),
            "ep3_f1": float(ep_stats[-1]["f1"]),
        }

    out = {}
    for m in ("blind_R17", "unsupervised_U_geom_live", "static_R9_frozen", "dynamic_recal_R9"):
        r = _run_mode(m)
        out[m] = r
        print(
            f"  Q1 {m:25s} | mean_AUC={r['mean_auroc_ep1_3']:.3f} mean_F1={r['mean_f1_ep1_3']:.3f} "
            f"| ep3_AUC={r['ep3_auroc']:.3f} ep3_F1={r['ep3_f1']:.3f} | fact_err={r['mean_all_fact_err_ep1_3']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Continuous temporal domain discovery (exact E_m, p_m, H_t equations)
# ---------------------------------------------------------------------------
def _rls_update(F: np.ndarray, P_rls: np.ndarray, x: np.ndarray, y: np.ndarray, forget: float = 0.995) -> Tuple[np.ndarray, np.ndarray]:
    Px = P_rls @ x
    denom = forget + float(np.dot(x, Px))
    g = Px / max(denom, 1e-12)
    err = y - F @ x
    F_new = F + np.outer(err, g)
    P_new = (P_rls - np.outer(g, Px)) / forget
    return F_new, P_new


def run_q2_continuous_domain_discovery() -> Dict[str, Any]:
    rng = np.random.default_rng(61200)
    d = 12
    # 4 completely overlapping norm-preserving dynamical operators in the SAME R^12 space
    F_true = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]
    schedule = [
        (0, 200),  # D0 (known seed)
        (1, 200),  # D1 (new)
        (2, 200),  # D2 (new)
        (3, 200),  # D3 (new)
        (0, 200),  # D0 (revisit — should reuse, NOT spawn duplicate!)
        (2, 200),  # D2 (revisit — should reuse, NOT spawn duplicate!)
    ]
    xs = [rng.normal(size=d)]
    xs[0] = xs[0] / np.linalg.norm(xs[0]) * math.sqrt(d)
    dom_true = []
    for dom_id, length in schedule:
        for _ in range(length):
            nxt = F_true[dom_id] @ xs[-1] + 0.08 * rng.normal(size=d)
            nxt = nxt / np.linalg.norm(nxt) * math.sqrt(d)
            xs.append(nxt)
            dom_true.append(dom_id)
    X = np.array(xs, dtype=np.float64)  # (T+1, d)
    dom_true = np.array(dom_true, dtype=np.int64)
    T = len(dom_true)

    # Pre-warm ONLY domain 0 from 25 transitions before stream starts
    Xw = [rng.normal(size=d)]
    Xw[0] = Xw[0] / np.linalg.norm(Xw[0]) * math.sqrt(d)
    for _ in range(25):
        nxt = F_true[0] @ Xw[-1] + 0.08 * rng.normal(size=d)
        nxt = nxt / np.linalg.norm(nxt) * math.sqrt(d)
        Xw.append(nxt)
    Xw = np.array(Xw)
    F0_init = (Xw[1:].T @ Xw[:-1]) @ np.linalg.inv(Xw[:-1].T @ Xw[:-1] + 1e-2 * np.eye(d))
    e0_baseline = float(np.mean(np.sum((Xw[1:] - Xw[:-1] @ F0_init.T) ** 2, axis=1)))
    tau_auto = max(6.0 * e0_baseline, 0.50)  # causal baseline-relative novelty gate

    # 1. Baseline: static_single_F (continuous RLS with single operator)
    F_s = F0_init.copy()
    P_s = np.eye(d) * 1.0
    errs_single = []
    for t in range(T):
        x, y = X[t], X[t + 1]
        errs_single.append(float(np.linalg.norm(y - F_s @ x)))
        F_s, P_s = _rls_update(F_s, P_s, x, y, forget=0.98)

    # 2. Baseline: fixed_2_domain_soft (soft EM with max 2 domains, no spawning)
    F_2 = [F0_init.copy(), np.zeros((d, d))]
    P_2 = [np.eye(d) * 0.5, np.eye(d) * 2.0]
    E_2 = np.array([0.05, 1.0])
    lam_b, beta_b = 0.80, 4.0
    errs_fixed2 = []
    for t in range(T):
        x, y = X[t], X[t + 1]
        inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_2])
        pred_mix = np.sum(np.exp(-beta_b * (E_2 - E_2.min()))[:, None] * np.array([Fm @ x for Fm in F_2]), axis=0)
        pred_mix /= max(float(np.sum(np.exp(-beta_b * (E_2 - E_2.min())))), 1e-12)
        errs_fixed2.append(float(np.linalg.norm(y - pred_mix)))
        E_2 = lam_b * E_2 + (1.0 - lam_b) * inst
        logits = -beta_b * (E_2 - E_2.min())
        pm = np.exp(logits); pm /= pm.sum()
        j = int(np.argmax(pm))
        F_2[j], P_2[j] = _rls_update(F_2[j], P_2[j], x, y, forget=0.995)

    # 3. Proposed: entropy_triggered_spawn with exact (E_m, p_m, H_t)
    def _run_adaptive(lam: float, beta: float, tau_new: float = 0.35, min_novel_steps: int = 16) -> Dict[str, Any]:
        F_list = [F0_init.copy()]
        P_list = [np.eye(d) * 0.5]
        E_arr = np.array([0.05], dtype=np.float64)
        novel_streak = 0
        cooldown = 0
        novel_x: List[np.ndarray] = []
        novel_y: List[np.ndarray] = []

        errs = []
        entropies = []
        assigned = []
        spawn_times = []
        abstain_steps = 0
        switch_points = [200, 400, 600, 800, 1000]

        for t in range(T):
            x, y = X[t], X[t + 1]
            # One-step prediction using current active posterior p_m(t-1)
            logits_prev = -beta * (E_arr - E_arr.min())
            p_prev = np.exp(logits_prev); p_prev /= p_prev.sum()
            preds = np.array([Fm @ x for Fm in F_list])
            y_hat = np.sum(p_prev[:, None] * preds, axis=0)
            errs.append(float(np.linalg.norm(y - y_hat)))

            # Instantaneous squared errors & exact E_m(t) update
            inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_list])
            E_arr = lam * E_arr + (1.0 - lam) * inst

            # Exact posterior p_m(t) and Shannon entropy H_t
            logits = -beta * (E_arr - E_arr.min())
            p_m = np.exp(logits); p_m /= p_m.sum()
            H_t = float(-np.sum(p_m * np.log(np.maximum(p_m, 1e-15))))
            entropies.append(H_t)

            if cooldown > 0:
                cooldown -= 1

            min_E = float(np.min(E_arr))
            best_m = int(np.argmin(E_arr))
            assigned.append(best_m)

            # Novelty & entropy-triggered control
            if min_E > tau_new and cooldown == 0:
                novel_streak += 1
                novel_x.append(x); novel_y.append(y)
                abstain_steps += 1
                if novel_streak >= min_novel_steps:
                    # Spawn new domain strictly from clean post-switch novel observations
                    Xb = np.array(novel_x)
                    Yb = np.array(novel_y)
                    F_new = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                    F_list.append(F_new)
                    P_list.append(np.eye(d) * 0.5)
                    new_err = float(np.mean(np.sum((Yb - Xb @ F_new.T) ** 2, axis=1)))
                    E_arr = np.append(E_arr, new_err)
                    spawn_times.append(t)
                    novel_streak = 0
                    novel_x.clear(); novel_y.clear()
                    cooldown = 20
            else:
                novel_streak = 0
                novel_x.clear(); novel_y.clear()
                # Abstain from updating when entropy is high (ambiguous transition)
                max_H = math.log(max(len(F_list), 2))
                if len(F_list) > 1 and H_t > 0.70 * max_H:
                    abstain_steps += 1
                else:
                    F_list[best_m], P_list[best_m] = _rls_update(F_list[best_m], P_list[best_m], x, y, forget=0.996)

        # Entropy around switch boundaries vs stationary interior
        bd_mask = np.zeros(T, dtype=bool)
        for sp in switch_points:
            bd_mask[sp:min(sp + 25, T)] = True
        H_arr = np.array(entropies)
        H_boundary = float(np.mean(H_arr[bd_mask]))
        H_stationary = float(np.mean(H_arr[~bd_mask]))

        # Revisit check: compare modal assigned domain on D0 (100..199 vs 900..999) and D2 (500..599 vs 1100..1199)
        def _mode(a: List[int]) -> int:
            vals, cnts = np.unique(a, return_counts=True)
            return int(vals[np.argmax(cnts)])
        d0_revisit_match = (_mode(assigned[100:199]) == _mode(assigned[900:999]))
        d2_revisit_match = (_mode(assigned[500:599]) == _mode(assigned[1100:1199]))

        return {
            "lam": lam,
            "beta": beta,
            "n_domains_discovered": len(F_list),
            "spawn_times": spawn_times,
            "mean_pred_err": float(np.mean(errs)),
            "stationary_pred_err": float(np.mean(np.array(errs)[~bd_mask])),
            "abstain_steps": abstain_steps,
            "H_boundary_mean": H_boundary,
            "H_stationary_mean": H_stationary,
            "H_boundary_ratio": float(H_boundary / max(H_stationary, 1e-8)),
            "d0_revisit_reused": bool(d0_revisit_match),
            "d2_revisit_reused": bool(d2_revisit_match),
            "err_reduction_vs_single": float(np.mean(errs_single) / max(np.mean(errs), 1e-12)),
        }

    main_res = _run_adaptive(lam=0.80, beta=4.0, tau_new=tau_auto, min_novel_steps=16)
    ablation = []
    for lam in (0.50, 0.80, 0.90):
        for beta in (2.0, 4.0, 8.0):
            r = _run_adaptive(lam=lam, beta=beta, tau_new=tau_auto, min_novel_steps=16)
            ablation.append({
                "lam": lam, "beta": beta,
                "n_domains": r["n_domains_discovered"],
                "mean_pred_err": r["mean_pred_err"],
                "H_boundary_ratio": r["H_boundary_ratio"],
                "revisits_ok": int(r["d0_revisit_reused"]) + int(r["d2_revisit_reused"]),
            })

    print(f"  Q2 static_single_F          | err={np.mean(errs_single):.4f}", flush=True)
    print(f"  Q2 fixed_2_domain_soft      | err={np.mean(errs_fixed2):.4f}", flush=True)
    print(
        f"  Q2 entropy_triggered_spawn  | domains={main_res['n_domains_discovered']}/4 | err={main_res['mean_pred_err']:.4f} "
        f"({main_res['err_reduction_vs_single']:.2f}x ↓) | spawns={main_res['spawn_times']} "
        f"| H_bd/H_st={main_res['H_boundary_ratio']:.2f}x | reuse D0={main_res['d0_revisit_reused']} D2={main_res['d2_revisit_reused']}",
        flush=True,
    )
    return {
        "T": T,
        "true_domains": 4,
        "switch_points": [200, 400, 600, 800, 1000],
        "static_single_F_err": float(np.mean(errs_single)),
        "fixed_2_domain_soft_err": float(np.mean(errs_fixed2)),
        "entropy_triggered_spawn": main_res,
        "lam_beta_ablation": ablation,
    }


# ---------------------------------------------------------------------------
# Q3: Multi-observation reconstruction under severe noise
# ---------------------------------------------------------------------------
def run_q3_multi_observation() -> Dict[str, Any]:
    rng = np.random.default_rng(61300)
    d, n_reg, n_per = 32, 8, 4000
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Us = [Q[:, i * 4:(i + 1) * 4].astype(np.float32) for i in range(n_reg)]
    db = np.empty((n_reg, n_per, d), dtype=np.float32)
    for i in range(n_reg):
        X = (rng.normal(size=(n_per, 4)) @ Us[i].T) + 0.10 * rng.normal(size=(n_per, d))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        db[i] = X.astype(np.float32)
    db_flat = db.reshape(n_reg * n_per, d)

    n_q = 80
    sigmas = [0.50, 0.75, 1.00, 1.50]
    Ks = [1, 2, 4, 8, 16]
    out: Dict[str, Any] = {"N_total": n_reg * n_per, "n_queries": n_q, "by_sigma": {}}

    for sig in sigmas:
        sig_res: Dict[str, Any] = {}
        for K in Ks:
            stats = {m: {"nn": 0, "mse": 0.0, "scanned": 0} for m in ("exhaustive_avg", "adaptive_avg_r20", "consensus_r20")}
            for qi in range(n_q):
                gi = qi % n_reg
                vi = (qi * 17) % n_per
                target = db[gi, vi]
                target_g = gi * n_per + vi
                obs = target[None, :] + (sig * rng.normal(size=(K, d))).astype(np.float32)
                obs /= np.linalg.norm(obs, axis=1, keepdims=True) + 1e-8

                q_avg = obs.mean(axis=0)
                q_avg /= np.linalg.norm(q_avg) + 1e-8

                # 1. Exhaustive oracle on averaged observation
                sims_ex = db_flat @ q_avg
                g_ex = int(np.argmax(sims_ex))
                stats["exhaustive_avg"]["nn"] += int(g_ex == target_g)
                stats["exhaustive_avg"]["mse"] += float(np.sum((db_flat[g_ex] - target) ** 2))
                stats["exhaustive_avg"]["scanned"] += n_reg * n_per

                # 2. Adaptive margin R20 on averaged observation
                sc = np.array([float(np.sum((u.T @ q_avg) ** 2)) for u in Us])
                order = np.argsort(sc)[::-1]
                margin = float(sc[order[0]] - sc[order[1]])
                breadth = 1 if margin > 0.18 else (2 if margin > 0.10 else (4 if margin > 0.04 else 8))
                best_sim, best_g = -1e9, -1
                for r in order[:breadth]:
                    sims = db[r] @ q_avg
                    j = int(np.argmax(sims))
                    if sims[j] > best_sim:
                        best_sim = float(sims[j])
                        best_g = int(r * n_per + j)
                stats["adaptive_avg_r20"]["nn"] += int(best_g == target_g)
                stats["adaptive_avg_r20"]["mse"] += float(np.sum((db_flat[best_g] - target) ** 2))
                stats["adaptive_avg_r20"]["scanned"] += breadth * n_per

                # 3. Per-observation consensus routing (mean subspace energy across K obs)
                sc_c = np.mean([[float(np.sum((u.T @ o) ** 2)) for u in Us] for o in obs], axis=0)
                ord_c = np.argsort(sc_c)[::-1]
                m_c = float(sc_c[ord_c[0]] - sc_c[ord_c[1]])
                br_c = 1 if m_c > 0.10 else (2 if m_c > 0.05 else (4 if m_c > 0.02 else 8))
                best_sim_c, best_g_c = -1e9, -1
                for r in ord_c[:br_c]:
                    sims = (db[r] @ obs.T).mean(axis=1)
                    j = int(np.argmax(sims))
                    if sims[j] > best_sim_c:
                        best_sim_c = float(sims[j])
                        best_g_c = int(r * n_per + j)
                stats["consensus_r20"]["nn"] += int(best_g_c == target_g)
                stats["consensus_r20"]["mse"] += float(np.sum((db_flat[best_g_c] - target) ** 2))
                stats["consensus_r20"]["scanned"] += br_c * n_per

            sig_res[f"K={K}"] = {
                m: {
                    "top1_nn_recall": float(v["nn"] / n_q),
                    "recon_mse": float(v["mse"] / n_q),
                    "mean_vecs_scanned": float(v["scanned"] / n_q),
                    "scan_reduction": float((n_reg * n_per) / (v["scanned"] / n_q)),
                }
                for m, v in stats.items()
            }
        out["by_sigma"][f"{sig:.2f}"] = sig_res
        k1 = sig_res["K=1"]["adaptive_avg_r20"]
        k16 = sig_res["K=16"]["adaptive_avg_r20"]
        k16_c = sig_res["K=16"]["consensus_r20"]
        print(
            f"  Q3 sig={sig:.2f} | K=1 adapt_nn={k1['top1_nn_recall']:.3f} mse={k1['recon_mse']:.3f} "
            f"-> K=16 adapt_nn={k16['top1_nn_recall']:.3f} mse={k16['recon_mse']:.3f} ({k16['scan_reduction']:.2f}x ↓) "
            f"| cons_nn={k16_c['top1_nn_recall']:.3f} ({k16_c['scan_reduction']:.2f}x ↓)",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Full-rank migration optimisation within explicit storage budgets
# ---------------------------------------------------------------------------
def run_q4_full_rank_migration() -> Dict[str, Any]:
    rng = np.random.default_rng(61400)
    d = 64
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    M_src = (
        Q[:, :8] @ np.diag(np.linspace(10.0, 5.0, 8)) @ V[:, :8].T
        + Q[:, 8:12] @ np.diag([0.8, 0.7, 0.6, 0.5]) @ V[:, 8:12].T
        + 0.04 * rng.normal(size=(d, d))
    )
    k_rare = V[:, 8:12]
    k_core = V[:, :8]
    Q_mig, _ = np.linalg.qr(rng.normal(size=(d, d)))
    y_rare_tgt = (Q_mig @ M_src) @ k_rare
    y_core_tgt = (Q_mig @ M_src) @ k_core
    U, S, Vt = np.linalg.svd(M_src, full_matrices=False)

    # Full matrix float32 bytes = d*d*4 = 16,384 B; low-rank k float32 = k*(d+d)*4 B
    full_bytes = d * d * 4
    tau_core, tau_rare = 2.0, 0.8

    n_align_grid = [48, 64, 96, 128, 256, 512]
    k_grid = [4, 8, 12, 16, 32, 64]

    sweep = []
    min_feasible = None
    for n_al in n_align_grid:
        rng_a = np.random.default_rng(61450 + n_al)
        X_al = rng_a.normal(size=(n_al, d))
        X_al /= np.linalg.norm(X_al, axis=1, keepdims=True)
        Y_al = X_al @ Q_mig.T + 0.02 * rng_a.normal(size=(n_al, d)) / math.sqrt(d)
        # Standard Procrustes
        Ua, _, Vta = np.linalg.svd(Y_al.T @ X_al)
        Q_hat = Ua @ Vta

        # Also test core-anchored alignment (half random, half from core output manifold)
        X_al_c = rng_a.normal(size=(n_al, d))
        X_al_c[:n_al // 2] = rng_a.normal(size=(n_al // 2, 8)) @ Q[:, :8].T
        X_al_c /= np.linalg.norm(X_al_c, axis=1, keepdims=True)
        Y_al_c = X_al_c @ Q_mig.T + 0.02 * rng_a.normal(size=(n_al, d)) / math.sqrt(d)
        Uc, _, Vtc = np.linalg.svd(Y_al_c.T @ X_al_c)
        Q_hat_core = Uc @ Vtc

        row_k = {}
        for k in k_grid:
            M_k = M_src if k == d else (U[:, :k] * S[:k]) @ Vt[:k, :]
            bytes_k = full_bytes if k == d else k * (2 * d) * 4
            M_std = Q_hat @ M_k
            c_err = float(np.linalg.norm(M_std @ k_core - y_core_tgt, "fro"))
            r_err = float(np.linalg.norm(M_std @ k_rare - y_rare_tgt, "fro"))
            M_ca = Q_hat_core @ M_k
            c_err_ca = float(np.linalg.norm(M_ca @ k_core - y_core_tgt, "fro"))
            r_err_ca = float(np.linalg.norm(M_ca @ k_rare - y_rare_tgt, "fro"))
            feas = bool(c_err <= tau_core and r_err <= tau_rare)
            feas_ca = bool(c_err_ca <= tau_core and r_err_ca <= tau_rare)
            row_k[f"k={k}"] = {
                "storage_bytes": bytes_k,
                "core_err": c_err,
                "rare_err": r_err,
                "feasible": feas,
                "core_anchored_core_err": c_err_ca,
                "core_anchored_rare_err": r_err_ca,
                "core_anchored_feasible": feas_ca,
            }
            if feas and (min_feasible is None or bytes_k < min_feasible["storage_bytes"] or (bytes_k == min_feasible["storage_bytes"] and n_al < min_feasible["n_align"])):
                min_feasible = {"n_align": n_al, "k": k, "storage_bytes": bytes_k, "core_err": c_err, "rare_err": r_err}

        full_pt = row_k["k=64"]
        print(
            f"  Q4 n_align={n_al:3d} (full k=64, {full_bytes} B) | std: core={full_pt['core_err']:.3f} rare={full_pt['rare_err']:.3f} ok={full_pt['feasible']} "
            f"| anchored: core={full_pt['core_anchored_core_err']:.3f} rare={full_pt['core_anchored_rare_err']:.3f} ok={full_pt['core_anchored_feasible']}",
            flush=True,
        )
        sweep.append({"n_align": n_al, "results_by_k": row_k})

    print(f"  Q4 min_feasible dual budget (core<={tau_core}, rare<={tau_rare}): {min_feasible}", flush=True)
    return {
        "d": d,
        "full_matrix_bytes_f32": full_bytes,
        "tau_core": tau_core,
        "tau_rare": tau_rare,
        "sweep": sweep,
        "min_feasible_std": min_feasible,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round61_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_dynamic_evidence_calibration": run_q1_dynamic_calibration(),
        "Q2_continuous_temporal_domain_discovery": run_q2_continuous_domain_discovery(),
        "Q3_multi_observation_reconstruction": run_q3_multi_observation(),
        "Q4_full_rank_migration_optimisation": run_q4_full_rank_migration(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
