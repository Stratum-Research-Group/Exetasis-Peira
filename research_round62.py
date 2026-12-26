#!/usr/bin/env python3
"""
research_round62.py — Round 62 investigations:
  - Q1 (CRITICAL): Adaptive temporal domain creation via CUSUM reversible candidate
        branch (R11 + R13 + R16 + R9 + R17):
          S_t = max(0, S_{t-1} + min_m E_m(t) - kappa)
        When S_t > h_candidate, open a temporary reversible hypothesis branch F_cand.
        Promote to permanent memory ONLY if independent subsequent observations
        demonstrate sufficient predictive improvement; otherwise discard/rollback.
        Stream (T=1,400) includes 4 genuine domains, 2 short-lived transient bursts
        (12 and 15 steps), 1 short-lived genuine context (60 steps), and revisits.
  - Q2 (CRITICAL): Delayed evidence recalibration with incomplete & delayed labels
        Sweep audit delay delta in {0, 15, 30, 60} and label coverage p_label in
        {1.00, 0.50, 0.25, 0.10} across 4 evolving epochs (240 updates). Compare
        against static_R9_frozen and label-free unsupervised_U_geom_live.
  - Q3 (HIGH): Correlation-aware reconstruction from repeated observations
        (a) Homogeneous equicorrelated sweep rho in {0.0, 0.3, 0.6, 0.85, 0.95} at
            K=16, sigma=0.50 (compare measured recovery vs N_eff = K/(1+(K-1)rho)).
        (b) Heterogeneous echo-cluster (12 correlated noisy copies + 4 independent
            observations): compare naive_equal_avg vs redundancy-deweighted
            correlation_aware_avg (computed purely from observed vectors).
  - Q4 (HIGH): Migration reliability margins — minimum storage for controlled P_fail
        n_trials=60 independent random seeds across n_align in {48,64,80,96,128,192}
        and k in {8,12,16,20,24,32,64} (d=64, tau_core=2.0, tau_rare=0.8). Measure
        P_fail, P50/P95/P99 errors, and minimum (n_align, k, storage_bytes) meeting
        P_fail <= {0.10, 0.05, 0.01}.

Writes structured JSON to runs_v3/research_round62/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round62"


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


# ---------------------------------------------------------------------------
# Q1: CUSUM reversible candidate branch for adaptive temporal domain creation
# ---------------------------------------------------------------------------
def run_q1_cusum_reversible_branch() -> Dict[str, Any]:
    rng = np.random.default_rng(62100)
    d = 12
    F_true = [np.linalg.qr(rng.normal(size=(d, d)))[0] for _ in range(4)]

    # Stream includes: 4 genuine domains (including short 60-step D2), 2 transient bursts, and revisits
    schedule = [
        ("D0", 200, 0),
        ("burst1", 12, -1),    # random transient burst (should NOT promote!)
        ("D0", 188, 0),
        ("D1", 200, 1),
        ("D2_short", 60, 2),   # genuine short-lived domain
        ("D0", 200, 0),        # revisit D0
        ("burst2", 15, -1),    # random transient burst (should NOT promote!)
        ("D3", 200, 3),
        ("D1", 175, 1),        # revisit D1
        ("D2_short", 150, 2),  # revisit D2_short
    ]
    xs = [rng.normal(size=d)]
    xs[0] = xs[0] / np.linalg.norm(xs[0]) * math.sqrt(d)
    for name, length, dom_id in schedule:
        for _ in range(length):
            if dom_id >= 0:
                nxt = F_true[dom_id] @ xs[-1] + 0.08 * rng.normal(size=d)
            else:
                # Transient random perturbation burst
                nxt = rng.normal(size=d)
            nxt = nxt / np.linalg.norm(nxt) * math.sqrt(d)
            xs.append(nxt)
    X = np.array(xs, dtype=np.float64)
    T = len(X) - 1

    # Seed ONLY D0 from 25 pre-stream transitions
    Xw = [rng.normal(size=d)]
    Xw[0] = Xw[0] / np.linalg.norm(Xw[0]) * math.sqrt(d)
    for _ in range(25):
        nxt = F_true[0] @ Xw[-1] + 0.08 * rng.normal(size=d)
        nxt = nxt / np.linalg.norm(nxt) * math.sqrt(d)
        Xw.append(nxt)
    Xw = np.array(Xw)
    F0_init = (Xw[1:].T @ Xw[:-1]) @ np.linalg.inv(Xw[:-1].T @ Xw[:-1] + 1e-2 * np.eye(d))
    e0_base = float(np.mean(np.sum((Xw[1:] - Xw[:-1] @ F0_init.T) ** 2, axis=1)))

    # 1. Baseline: static_single_F
    F_s, P_s = F0_init.copy(), np.eye(d) * 1.0
    errs_single = []
    for t in range(T):
        errs_single.append(float(np.linalg.norm(X[t + 1] - F_s @ X[t])))
        F_s, P_s = _rls_update(F_s, P_s, X[t], X[t + 1], forget=0.98)

    # 2. Baseline: naive_spawn (no reversible candidate branch, spawns directly on threshold)
    def _run_naive_spawn() -> Dict[str, Any]:
        lam = 0.50
        tau_new = max(6.0 * e0_base, 0.50)
        F_list = [F0_init.copy()]
        P_list = [np.eye(d) * 0.5]
        E_arr = np.array([e0_base], dtype=np.float64)
        novel_x, novel_y = [], []
        cooldown = 0
        errs = []
        spawns = []
        for t in range(T):
            x, y = X[t], X[t + 1]
            best_m = int(np.argmin(E_arr))
            errs.append(float(np.linalg.norm(y - F_list[best_m] @ x)))
            inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_list])
            E_arr = lam * E_arr + (1.0 - lam) * inst
            if cooldown > 0:
                cooldown -= 1
            if float(np.min(E_arr)) > tau_new and cooldown == 0:
                novel_x.append(x); novel_y.append(y)
                if len(novel_x) >= 10:
                    Xb, Yb = np.array(novel_x), np.array(novel_y)
                    Fn = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                    F_list.append(Fn); P_list.append(np.eye(d) * 0.5)
                    E_arr = np.append(E_arr, float(np.mean(np.sum((Yb - Xb @ Fn.T) ** 2, axis=1))))
                    spawns.append(t); novel_x.clear(); novel_y.clear(); cooldown = 15
            else:
                novel_x.clear(); novel_y.clear()
                F_list[best_m], P_list[best_m] = _rls_update(F_list[best_m], P_list[best_m], x, y)
        return {"permanent_domains": len(F_list), "spawns": spawns, "mean_pred_err": float(np.mean(errs))}

    # 3. Proposed: CUSUM S_t + temporary reversible hypothesis branch + independent validation
    def _run_cusum_branch() -> Dict[str, Any]:
        lam, beta = 0.50, 4.0
        kappa = max(3.0 * e0_base, 0.35)
        h_cand = 6.0
        fit_len, eval_len = 16, 16

        F_list = [F0_init.copy()]
        P_list = [np.eye(d) * 0.5]
        E_arr = np.array([e0_base], dtype=np.float64)
        S_t = 0.0

        # Branch state: None | "fitting" | "evaluating"
        br_state = None
        br_fit_x: List[np.ndarray] = []
        br_fit_y: List[np.ndarray] = []
        br_eval_cand_err: List[float] = []
        br_eval_base_err: List[float] = []
        F_cand = None
        P_cand = None
        br_start_t = -1

        errs = []
        events: List[Dict[str, Any]] = []
        promoted = 0
        discarded = 0
        burst_discarded = 0
        burst_ranges = [(200, 212), (860, 875)]

        for t in range(T):
            x, y = X[t], X[t + 1]
            # Predict with best permanent domain (or active candidate if evaluating)
            best_m = int(np.argmin(E_arr))
            y_pred_base = F_list[best_m] @ x
            err_base_sq = float(np.sum((y - y_pred_base) ** 2))
            if br_state == "evaluating" and F_cand is not None:
                y_pred_cand = F_cand @ x
                err_cand_sq = float(np.sum((y - y_pred_cand) ** 2))
                errs.append(float(np.sqrt(min(err_base_sq, err_cand_sq))))
            else:
                errs.append(float(np.sqrt(err_base_sq)))

            inst = np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_list])
            E_arr = lam * E_arr + (1.0 - lam) * inst
            min_E = float(np.min(E_arr))

            # Exact proposed CUSUM novelty accumulator
            S_t = max(0.0, S_t + min_E - kappa)

            if br_state is None:
                if S_t > h_cand:
                    br_state = "fitting"
                    br_start_t = t
                    br_fit_x = [x]; br_fit_y = [y]
                    S_t = 0.0
                elif min_E < kappa:
                    # Stationary update on best permanent domain
                    F_list[best_m], P_list[best_m] = _rls_update(F_list[best_m], P_list[best_m], x, y)
            elif br_state == "fitting":
                br_fit_x.append(x); br_fit_y.append(y)
                if len(br_fit_x) >= fit_len:
                    Xb, Yb = np.array(br_fit_x), np.array(br_fit_y)
                    F_cand = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                    P_cand = np.eye(d) * 0.5
                    br_eval_cand_err = []
                    br_eval_base_err = []
                    br_state = "evaluating"
            elif br_state == "evaluating":
                # Evaluate candidate on INDEPENDENT subsequent observations (no fitting during eval!)
                br_eval_cand_err.append(float(np.sum((y - F_cand @ x) ** 2)))
                br_eval_base_err.append(float(np.min(inst)))
                if len(br_eval_cand_err) >= eval_len:
                    mc = float(np.mean(br_eval_cand_err))
                    mb = float(np.mean(br_eval_base_err))
                    is_burst = any(a <= br_start_t <= b for a, b in burst_ranges)
                    # Promote ONLY if candidate beats best permanent model substantially AND stays low-error
                    if mc < 0.50 * mb and mc < 2.5 * kappa:
                        F_list.append(F_cand)
                        P_list.append(P_cand)
                        E_arr = np.append(E_arr, mc)
                        promoted += 1
                        events.append({"t_start": br_start_t, "t_decide": t, "action": "PROMOTE", "err_cand": mc, "err_base": mb, "is_burst": is_burst})
                    else:
                        discarded += 1
                        if is_burst:
                            burst_discarded += 1
                        events.append({"t_start": br_start_t, "t_decide": t, "action": "DISCARD", "err_cand": mc, "err_base": mb, "is_burst": is_burst})
                    br_state = None
                    F_cand = None
                    P_cand = None
                    S_t = 0.0

        return {
            "permanent_domains": len(F_list),
            "true_domains": 4,
            "branches_opened": promoted + discarded,
            "promoted": promoted,
            "discarded": discarded,
            "burst_branches_discarded": burst_discarded,
            "mean_pred_err": float(np.mean(errs)),
            "err_reduction_vs_single": float(np.mean(errs_single) / max(float(np.mean(errs)), 1e-12)),
            "events": events,
        }

    naive = _run_naive_spawn()
    cusum = _run_cusum_branch()
    print(f"  Q1 static_single_F          | err={np.mean(errs_single):.4f}", flush=True)
    print(f"  Q1 naive_spawn_r61          | perm_doms={naive['permanent_domains']}/4 | err={naive['mean_pred_err']:.4f}", flush=True)
    print(
        f"  Q1 cusum_reversible_branch  | perm_doms={cusum['permanent_domains']}/4 | promoted={cusum['promoted']} discarded={cusum['discarded']} "
        f"(burst_disc={cusum['burst_branches_discarded']}) | err={cusum['mean_pred_err']:.4f} ({cusum['err_reduction_vs_single']:.2f}x ↓)",
        flush=True,
    )
    return {
        "T": T,
        "true_domains": 4,
        "static_single_F_err": float(np.mean(errs_single)),
        "naive_spawn_r61": naive,
        "cusum_reversible_branch": cusum,
    }


# ---------------------------------------------------------------------------
# Q2: Delayed evidence recalibration with incomplete & delayed verification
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


def run_q2_delayed_incomplete_recal() -> Dict[str, Any]:
    rng = np.random.default_rng(62200)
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
    V_ep = V_base.copy()
    stream = []
    for ep, cfg in enumerate(epoch_cfgs):
        old_v = V_ep[cfg["flip_idx"]].copy()
        new_v = -old_v
        V_ep[cfg["flip_idx"]] = new_v
        ep_items = []
        for i in range(n_per_ep):
            kind = ("verified", "stale", "corrupted", "echo")[i % 4]
            ti = cfg["flip_idx"]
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
        rng.shuffle(ep_items)
        stream.extend(ep_items)

    def _run(mode: str, delay: int = 0, p_label: float = 1.0, seed: int = 62210) -> Dict[str, Any]:
        rng_m = np.random.default_rng(seed)
        M = M0.copy()
        pending: List[Tuple[int, np.ndarray, int]] = []  # (avail_step, feat, label)
        buf_X: List[np.ndarray] = []
        buf_y: List[int] = []
        mu = np.zeros(5); sd = np.ones(5); w_lr = np.zeros(5); b_lr = 0.0; thr = 0.0

        ep_scores, ep_labels, ep_preds, ep_ferr = [], [], [], []
        ep_aucs, ep_f1s, ep_ferrs = [], [], []
        for step, it in enumerate(stream):
            ep = it["ep"]
            # Release delayed audit labels whose availability time has arrived
            still_pend = []
            for avail, fx, fy in pending:
                if avail <= step:
                    buf_X.append(fx); buf_y.append(fy)
                    if len(buf_X) > 90:
                        buf_X.pop(0); buf_y.pop(0)
                else:
                    still_pend.append((avail, fx, fy))
            pending = still_pend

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
                    w_lr, b_lr = _fit_logreg(X0s, y0)
                    thr = _best_f1_thresh(X0s @ w_lr + b_lr, y0)
                continue

            xs = (feat - mu) / sd
            if mode == "static_R9_frozen":
                score = float(xs @ w_lr + b_lr); accept = score >= thr
            elif mode == "unsupervised_U_geom_live":
                score = -float(0.25 * xs[0] + 0.30 * xs[2] + 0.25 * xs[3] + 0.20 * xs[4]); accept = score >= 0.25
            else:
                score = float(xs @ w_lr + b_lr); accept = score >= thr

            if accept:
                Ck = C_inv @ it["k"]
                M = M + np.outer(it["y"] - M @ it["k"], Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)

            ep_scores.append(score); ep_labels.append(it["valid"]); ep_preds.append(int(accept))
            Vn = it["V_snap"]
            ep_ferr.append(float(np.mean([np.linalg.norm(M @ K[j] - Vn[j]) for j in range(n_base)])))

            # Enqueue delayed, incomplete audit label
            if rng_m.random() < p_label:
                pending.append((step + delay, feat, it["valid"]))

            if (step + 1) % n_per_ep == 0:
                yl = np.array(ep_labels); pr = np.array(ep_preds); sc = np.array(ep_scores)
                tp = int(np.sum((pr == 1) & (yl == 1)))
                fp = int(np.sum((pr == 1) & (yl == 0)))
                fn = int(np.sum((pr == 0) & (yl == 1)))
                ep_aucs.append(_auroc(yl, sc))
                ep_f1s.append(float(2 * tp / max(2 * tp + fp + fn, 1)))
                ep_ferrs.append(float(np.mean(ep_ferr)))
                ep_scores, ep_labels, ep_preds, ep_ferr = [], [], [], []
                if mode == "dynamic" and len(buf_y) >= 20 and len(set(buf_y)) == 2:
                    Xw = np.array(buf_X); yw = np.array(buf_y, dtype=np.int64)
                    mu = Xw.mean(axis=0); sd = Xw.std(axis=0) + 1e-8
                    Xws = (Xw - mu) / sd
                    w_lr, b_lr = _fit_logreg(Xws, yw)
                    thr = _best_f1_thresh(Xws @ w_lr + b_lr, yw)

        return {
            "mean_auc": float(np.mean(ep_aucs)),
            "ep3_auc": float(ep_aucs[-1]),
            "ep3_f1": float(ep_f1s[-1]),
            "mean_fact_err": float(np.mean(ep_ferrs)),
        }

    baselines = {
        "static_R9_frozen": _run("static_R9_frozen"),
        "unsupervised_U_geom_live": _run("unsupervised_U_geom_live"),
    }
    grid = []
    for delay in (0, 15, 30, 60):
        for p_lbl in (1.00, 0.50, 0.25, 0.10):
            r = _run("dynamic", delay=delay, p_label=p_lbl, seed=62250 + delay * 10 + int(p_lbl * 100))
            grid.append({"delay": delay, "p_label": p_lbl, **r})
            if p_lbl in (1.00, 0.25):
                print(f"  Q2 delay={delay:2d} p_lbl={p_lbl:.2f} | mean_AUC={r['mean_auc']:.3f} ep3_AUC={r['ep3_auc']:.3f} ep3_F1={r['ep3_f1']:.3f} fact_err={r['mean_fact_err']:.3f}", flush=True)
    print(f"  Q2 baselines | static={baselines['static_R9_frozen']['mean_auc']:.3f} | unsup={baselines['unsupervised_U_geom_live']['mean_auc']:.3f} fact_err={baselines['unsupervised_U_geom_live']['mean_fact_err']:.3f}", flush=True)
    return {"baselines": baselines, "delay_coverage_grid": grid}


# ---------------------------------------------------------------------------
# Q3: Correlation-aware reconstruction from repeated observations
# ---------------------------------------------------------------------------
def run_q3_correlation_aware() -> Dict[str, Any]:
    rng = np.random.default_rng(62300)
    d, n_reg, n_per = 32, 8, 4000
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Us = [Q[:, i * 4:(i + 1) * 4].astype(np.float32) for i in range(n_reg)]
    db = np.empty((n_reg, n_per, d), dtype=np.float32)
    for i in range(n_reg):
        X = (rng.normal(size=(n_per, 4)) @ Us[i].T) + 0.10 * rng.normal(size=(n_per, d))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        db[i] = X.astype(np.float32)
    db_flat = db.reshape(n_reg * n_per, d)

    n_q, K, sig = 80, 16, 0.50

    # (a) Homogeneous equicorrelated sweep rho in {0.0, 0.3, 0.6, 0.85, 0.95}
    homog = []
    for rho in (0.0, 0.3, 0.6, 0.85, 0.95):
        n_eff = K / (1.0 + (K - 1) * rho)
        nn_hits = 0; mse_sum = 0.0
        for qi in range(n_q):
            gi, vi = qi % n_reg, (qi * 19) % n_per
            tgt = db[gi, vi]
            z_shared = rng.normal(size=d).astype(np.float32)
            z_indep = rng.normal(size=(K, d)).astype(np.float32)
            noise = sig * (math.sqrt(rho) * z_shared[None, :] + math.sqrt(1.0 - rho) * z_indep)
            obs = tgt[None, :] + noise
            obs /= np.linalg.norm(obs, axis=1, keepdims=True) + 1e-8
            q_avg = obs.mean(axis=0); q_avg /= np.linalg.norm(q_avg) + 1e-8
            idx_nn = int(np.argmax(db_flat @ q_avg))
            nn_hits += int(idx_nn == gi * n_per + vi)
            mse_sum += float(np.sum((db_flat[idx_nn] - tgt) ** 2))
        homog.append({"rho": rho, "n_eff": float(n_eff), "top1_nn_recall": float(nn_hits / n_q), "recon_mse": float(mse_sum / n_q)})
        print(f"  Q3a rho={rho:.2f} (N_eff={n_eff:4.2f}) | top1_nn={nn_hits/n_q:.3f} mse={mse_sum/n_q:.3f}", flush=True)

    # (b) Heterogeneous echo-cluster: 12 correlated copies from 1 biased source + 4 independent observations
    stats_b = {m: {"nn": 0, "mse": 0.0} for m in ("naive_equal_avg", "correlation_deweighted_avg")}
    for qi in range(n_q):
        gi, vi = qi % n_reg, (qi * 23) % n_per
        tgt = db[gi, vi]
        # 12 strongly correlated echo observations sharing a large bias direction
        bias = 0.65 * rng.normal(size=d).astype(np.float32)
        echo_obs = tgt[None, :] + bias[None, :] + 0.12 * rng.normal(size=(12, d)).astype(np.float32)
        # 4 genuinely independent observations
        indep_obs = tgt[None, :] + 0.35 * rng.normal(size=(4, d)).astype(np.float32)
        obs = np.vstack([echo_obs, indep_obs])
        obs /= np.linalg.norm(obs, axis=1, keepdims=True) + 1e-8

        # Naive equal average (dominated by the 12 echoed copies!)
        q_naive = obs.mean(axis=0); q_naive /= np.linalg.norm(q_naive) + 1e-8
        idx_n = int(np.argmax(db_flat @ q_naive))
        stats_b["naive_equal_avg"]["nn"] += int(idx_n == gi * n_per + vi)
        stats_b["naive_equal_avg"]["mse"] += float(np.sum((db_flat[idx_n] - tgt) ** 2))

        # Correlation-aware redundancy deweighting purely from pairwise similarity matrix S
        S = obs @ obs.T
        # Count effective cluster multiplicity of each observation using soft cosine similarity
        redundancy = np.sum(np.exp(12.0 * np.maximum(0.0, S - 0.5)), axis=1)
        w = 1.0 / np.maximum(redundancy, 1e-8)
        w /= w.sum()
        q_corr = (w[:, None] * obs).sum(axis=0); q_corr /= np.linalg.norm(q_corr) + 1e-8
        idx_c = int(np.argmax(db_flat @ q_corr))
        stats_b["correlation_deweighted_avg"]["nn"] += int(idx_c == gi * n_per + vi)
        stats_b["correlation_deweighted_avg"]["mse"] += float(np.sum((db_flat[idx_c] - tgt) ** 2))

    het = {
        m: {"top1_nn_recall": float(v["nn"] / n_q), "recon_mse": float(v["mse"] / n_q)}
        for m, v in stats_b.items()
    }
    print(
        f"  Q3b echo(12+4) | naive: nn={het['naive_equal_avg']['top1_nn_recall']:.3f} mse={het['naive_equal_avg']['recon_mse']:.3f} "
        f"| corr_deweighted: nn={het['correlation_deweighted_avg']['top1_nn_recall']:.3f} mse={het['correlation_deweighted_avg']['recon_mse']:.3f}",
        flush=True,
    )
    return {"K": K, "sigma": sig, "homogeneous_equicorrelated": homog, "heterogeneous_echo_12_plus_4": het}


# ---------------------------------------------------------------------------
# Q4: Migration reliability margins — minimum storage for controlled P_fail
# ---------------------------------------------------------------------------
def run_q4_migration_reliability() -> Dict[str, Any]:
    d = 64
    full_bytes = d * d * 4
    tau_core, tau_rare = 2.0, 0.8
    n_trials = 60
    n_align_grid = [48, 64, 80, 96, 128, 192]
    k_grid = [8, 12, 16, 20, 24, 32, 64]

    rng_m = np.random.default_rng(62400)
    Q, _ = np.linalg.qr(rng_m.normal(size=(d, d)))
    V, _ = np.linalg.qr(rng_m.normal(size=(d, d)))
    M_src = (
        Q[:, :8] @ np.diag(np.linspace(10.0, 5.0, 8)) @ V[:, :8].T
        + Q[:, 8:12] @ np.diag([0.8, 0.7, 0.6, 0.5]) @ V[:, 8:12].T
        + 0.04 * rng_m.normal(size=(d, d))
    )
    k_rare, k_core = V[:, 8:12], V[:, :8]
    U, S, Vt = np.linalg.svd(M_src, full_matrices=False)
    M_ks = {k: (M_src if k == d else (U[:, :k] * S[:k]) @ Vt[:k, :]) for k in k_grid}
    bytes_k = {k: (full_bytes if k == d else k * (2 * d) * 4) for k in k_grid}

    table = []
    min_for_pfail = {"0.10": None, "0.05": None, "0.01": None}

    for n_al in n_align_grid:
        core_errs = {k: [] for k in k_grid}
        rare_errs = {k: [] for k in k_grid}
        fails = {k: 0 for k in k_grid}
        for tr in range(n_trials):
            rng_t = np.random.default_rng(62500 + n_al * 100 + tr)
            Q_mig, _ = np.linalg.qr(rng_t.normal(size=(d, d)))
            X_al = rng_t.normal(size=(n_al, d)); X_al /= np.linalg.norm(X_al, axis=1, keepdims=True)
            Y_al = X_al @ Q_mig.T + 0.02 * rng_t.normal(size=(n_al, d)) / math.sqrt(d)
            Ua, _, Vta = np.linalg.svd(Y_al.T @ X_al)
            Q_hat = Ua @ Vta
            y_core_tgt = (Q_mig @ M_src) @ k_core
            y_rare_tgt = (Q_mig @ M_src) @ k_rare
            for k in k_grid:
                Mk = Q_hat @ M_ks[k]
                ce = float(np.linalg.norm(Mk @ k_core - y_core_tgt, "fro"))
                re = float(np.linalg.norm(Mk @ k_rare - y_rare_tgt, "fro"))
                core_errs[k].append(ce); rare_errs[k].append(re)
                if ce > tau_core or re > tau_rare:
                    fails[k] += 1

        row_k = {}
        for k in k_grid:
            pf = float(fails[k] / n_trials)
            rec = {
                "storage_bytes": bytes_k[k],
                "p_fail": pf,
                "core_p50": float(np.percentile(core_errs[k], 50)),
                "core_p95": float(np.percentile(core_errs[k], 95)),
                "rare_p50": float(np.percentile(rare_errs[k], 50)),
                "rare_p95": float(np.percentile(rare_errs[k], 95)),
            }
            row_k[f"k={k}"] = rec
            for key, cap in (("0.10", 0.10), ("0.05", 0.05), ("0.01", 0.01)):
                if pf <= cap:
                    cand = {"n_align": n_al, "k": k, "storage_bytes": bytes_k[k], "p_fail": pf, "core_p95": rec["core_p95"], "rare_p95": rec["rare_p95"]}
                    cur = min_for_pfail[key]
                    if cur is None or cand["storage_bytes"] < cur["storage_bytes"] or (cand["storage_bytes"] == cur["storage_bytes"] and cand["n_align"] < cur["n_align"]):
                        min_for_pfail[key] = cand
        table.append({"n_align": n_al, "by_k": row_k})
        print(
            f"  Q4 n_align={n_al:3d} | k=12 p_fail={row_k['k=12']['p_fail']:.3f} (c95={row_k['k=12']['core_p95']:.2f}, r95={row_k['k=12']['rare_p95']:.2f}) "
            f"| k=64 p_fail={row_k['k=64']['p_fail']:.3f} (c95={row_k['k=64']['core_p95']:.2f})",
            flush=True,
        )
    print(f"  Q4 min storage by P_fail: {min_for_pfail}", flush=True)
    return {"d": d, "n_trials": n_trials, "tau_core": tau_core, "tau_rare": tau_rare, "table": table, "min_storage_by_p_fail": min_for_pfail}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round62_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_cusum_reversible_branch": run_q1_cusum_reversible_branch(),
        "Q2_delayed_incomplete_recal": run_q2_delayed_incomplete_recal(),
        "Q3_correlation_aware_reconstruction": run_q3_correlation_aware(),
        "Q4_migration_reliability_margins": run_q4_migration_reliability(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
