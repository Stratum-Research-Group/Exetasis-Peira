#!/usr/bin/env python3
"""
research_round60.py — Follow-up rigor & stress tests on Round 59 integration caveats:
  - Q1: Temporal identification of completely overlapping knowledge domains (R8+R12+R16)
        Three distinct dynamical operators F_0, F_1, F_2 occupying the EXACT SAME full
        d=16 space with identical isotropic marginals (static PCA/subspace clustering
        cannot separate them). Compare global single F, static k-means/subspace router,
        causal temporal-residual EM router, and oracle per-domain F across three
        overlap regimes (orthogonal, partial, complete).
  - Q2: Independent evidence verification without synthetic class indicators (R9+R17)
        Every verification signal (R, D, C, A) is computed strictly from geometry,
        memory state M, empirical subspace P_sub, K=3 independent noisy witness
        observations, and observed witness timestamps/source correlations. Zero class
        labels are passed to the verifier. Fit thresholds/weights strictly on a
        validation split and report held-out test AUROC, F1, verified accepted, bad
        rejected, target error, and collateral error.
  - Q3: Difficult-query reconstruction under severe noise (R13+R15+R20)
        32,000 normalized 32D vectors across 8 overlapping/noisy 4D regions. Sweep
        noise sigma in {0.05, 0.25, 0.50, 0.75, 1.00, 1.50}. Measure region recall,
        exact top-1 NN recall, clean target reconstruction MSE, vectors scanned, and
        scan reduction for exhaustive, fixed_top1, fixed_top3, adaptive_margin_r20,
        and denoised_adaptive_r20.
  - Q4: Compression and migration within explicit knowledge-preservation budgets (R14+R18)
        d=64 matrix compressed and migrated across noisy Procrustes Q_hat. Enforce
        explicit core-error budgets eps_core in {0.02, 0.05, 0.10, 0.20} comparing
        unweighted SVD, unconstrained importance-weighted SVD (w=12), budgeted
        importance-weighted SVD (max w satisfying core budget), split-rank budget
        (k_core + k_rare = k), and minimum rank k meeting a dual (core, rare) budget.

Writes structured JSON to runs_v3/research_round60/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round60"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _best_perm_accuracy(true_labels: np.ndarray, pred_labels: np.ndarray, n_cls: int = 3) -> float:
    best = 0.0
    for perm in itertools.permutations(range(n_cls)):
        mapped = np.array([perm[p] for p in pred_labels])
        acc = float(np.mean(mapped == true_labels))
        if acc > best:
            best = acc
    return best


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based AUROC where higher y_score predicts positive (1)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    pos = int(np.sum(y_true == 1))
    neg = int(np.sum(y_true == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Handle ties with average rank
    sorted_s = y_score[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = float(np.sum(ranks[y_true == 1]))
    return float((sum_pos - pos * (pos + 1) / 2.0) / (pos * neg))


# ---------------------------------------------------------------------------
# Q1: Temporal identification of completely overlapping knowledge domains
# ---------------------------------------------------------------------------
def _fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    d = X.shape[1]
    return (Y.T @ X) @ np.linalg.inv(X.T @ X + lam * np.eye(d))


def _kmeans_static(X_feats: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 20) -> np.ndarray:
    n = X_feats.shape[0]
    centers = X_feats[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(n_iter):
        dists = np.sum((X_feats[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = X_feats[mask].mean(axis=0)
    return labels


def _run_q1_regime(regime: str, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_dom = 3
    if regime == "orthogonal":
        d_amb, d_dom = 24, 8
        Q, _ = np.linalg.qr(rng.normal(size=(d_amb, d_amb)))
        U_dom = [Q[:, i * d_dom:(i + 1) * d_dom] for i in range(n_dom)]
    elif regime == "partial_overlap":
        d_amb, d_dom = 16, 8
        Q, _ = np.linalg.qr(rng.normal(size=(d_amb, d_amb)))
        # Share 4D core subspace across all 3 domains + 4D unique subspace each
        shared = Q[:, :4]
        U_dom = [np.hstack([shared, Q[:, 4 + i * 4:4 + (i + 1) * 4]]) for i in range(n_dom)]
    else:  # complete_overlap
        d_amb, d_dom = 16, 16
        I = np.eye(d_amb)
        U_dom = [I, I, I]

    # Distinct stable orthogonal-scaled transition operators per domain
    F_true = [np.linalg.qr(rng.normal(size=(d_dom, d_dom)))[0] * 0.92 for _ in range(n_dom)]
    noise_std = 0.05

    def _gen_windows(n_per_dom: int, win_len: int = 24) -> Tuple[List[np.ndarray], np.ndarray]:
        wins = []
        lbls = []
        for m in range(n_dom):
            for _ in range(n_per_dom):
                s = [rng.normal(size=d_dom)]
                for _ in range(win_len - 1):
                    s.append(F_true[m] @ s[-1] + noise_std * rng.normal(size=d_dom))
                W = np.array(s) @ U_dom[m].T  # (win_len, d_amb)
                wins.append(W)
                lbls.append(m)
        return wins, np.array(lbls, dtype=np.int64)

    train_wins, train_lbls = _gen_windows(30, win_len=24)
    test_wins, test_lbls = _gen_windows(30, win_len=24)

    # 1. Global single F across all training windows
    Xg = np.vstack([w[:-1] for w in train_wins])
    Yg = np.vstack([w[1:] for w in train_wins])
    F_glob = _fit_ridge(Xg, Yg)
    glob_test_err = float(np.mean([
        np.mean(np.linalg.norm(w[:-1] @ F_glob.T - w[1:], axis=1)) for w in test_wins
    ]))

    # 2. Oracle per-domain F (upper bound)
    F_oracle = []
    for m in range(n_dom):
        Xm = np.vstack([w[:-1] for w, l in zip(train_wins, train_lbls) if l == m])
        Ym = np.vstack([w[1:] for w, l in zip(train_wins, train_lbls) if l == m])
        F_oracle.append(_fit_ridge(Xm, Ym))
    oracle_test_err = float(np.mean([
        np.mean(np.linalg.norm(w[:-1] @ F_oracle[l].T - w[1:], axis=1))
        for w, l in zip(test_wins, test_lbls)
    ]))

    # 3. Static marginal feature router (mean & diag-cov vector per window, NO temporal order)
    def _static_feat(w: np.ndarray) -> np.ndarray:
        return np.concatenate([w.mean(axis=0), w.var(axis=0)])

    S_tr = np.vstack([_static_feat(w) for w in train_wins])
    S_te = np.vstack([_static_feat(w) for w in test_wins])
    # Fit static k-means on training windows
    centers = S_tr[rng.choice(len(S_tr), size=n_dom, replace=False)].copy()
    st_tr_lbls = np.zeros(len(S_tr), dtype=np.int64)
    for _ in range(20):
        dists = np.sum((S_tr[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        st_tr_lbls = np.argmin(dists, axis=1)
        for c in range(n_dom):
            if np.any(st_tr_lbls == c):
                centers[c] = S_tr[st_tr_lbls == c].mean(axis=0)
    F_static = []
    for c in range(n_dom):
        ws = [w for w, l in zip(train_wins, st_tr_lbls) if l == c]
        if ws:
            F_static.append(_fit_ridge(np.vstack([w[:-1] for w in ws]), np.vstack([w[1:] for w in ws])))
        else:
            F_static.append(F_glob.copy())
    st_te_lbls = np.argmin(np.sum((S_te[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
    static_acc = _best_perm_accuracy(test_lbls, st_te_lbls, n_dom)
    static_test_err = float(np.mean([
        np.mean(np.linalg.norm(w[:-1] @ F_static[p].T - w[1:], axis=1))
        for w, p in zip(test_wins, st_te_lbls)
    ]))

    # 4. Temporal-residual EM router (unlabelled! discovers domains purely from dynamics)
    # Initialize each cluster with a random single-window ridge fit to break symmetry
    # (multi-start over 5 seeds, pick lowest total training residual).
    best_em = None
    for trial in range(5):
        rng_t = np.random.default_rng(seed + 100 + trial)
        init_idx = rng_t.choice(len(train_wins), size=n_dom, replace=False)
        F_em = [_fit_ridge(train_wins[i][:-1], train_wins[i][1:], lam=1e-2) for i in init_idx]
        em_lbls = np.zeros(len(train_wins), dtype=np.int64)
        for _ in range(15):
            # E-step: assign each window to lowest prediction residual
            res = np.array([
                [float(np.mean(np.sum((w[:-1] @ Fm.T - w[1:]) ** 2, axis=1))) for Fm in F_em]
                for w in train_wins
            ])
            new_lbls = np.argmin(res, axis=1)
            # M-step
            for m in range(n_dom):
                ws = [w for w, l in zip(train_wins, new_lbls) if l == m]
                if len(ws) >= 2:
                    F_em[m] = _fit_ridge(np.vstack([w[:-1] for w in ws]), np.vstack([w[1:] for w in ws]))
            if np.array_equal(new_lbls, em_lbls):
                break
            em_lbls = new_lbls
        tot_res = float(np.mean([
            np.mean(np.sum((w[:-1] @ F_em[l].T - w[1:]) ** 2, axis=1))
            for w, l in zip(train_wins, em_lbls)
        ]))
        if best_em is None or tot_res < best_em[0]:
            best_em = (tot_res, F_em, em_lbls)

    _, F_em, _ = best_em
    # Causal test assignment using only first 6 transitions (prefix) of each test window,
    # then evaluate one-step prediction on the remaining suffix (zero leakage!).
    em_te_lbls = []
    em_te_errs = []
    for w in test_wins:
        prefix_x, prefix_y = w[:6], w[1:7]
        suffix_x, suffix_y = w[6:-1], w[7:]
        scores = [float(np.mean(np.sum((prefix_x @ Fm.T - prefix_y) ** 2, axis=1))) for Fm in F_em]
        p = int(np.argmin(scores))
        em_te_lbls.append(p)
        em_te_errs.append(float(np.mean(np.linalg.norm(suffix_x @ F_em[p].T - suffix_y, axis=1))))
    em_te_lbls = np.array(em_te_lbls, dtype=np.int64)
    em_acc = _best_perm_accuracy(test_lbls, em_te_lbls, n_dom)
    em_test_err = float(np.mean(em_te_errs))

    return {
        "d_amb": d_amb,
        "d_dom": d_dom,
        "global_test_err": glob_test_err,
        "static_router_domain_acc": static_acc,
        "static_router_test_err": static_test_err,
        "temporal_em_domain_acc": em_acc,
        "temporal_em_test_err": em_test_err,
        "oracle_test_err": oracle_test_err,
        "em_err_reduction_vs_global": float(glob_test_err / max(em_test_err, 1e-12)),
    }


def run_q1_overlapping_domains() -> Dict[str, Any]:
    out = {}
    for i, reg in enumerate(("orthogonal", "partial_overlap", "complete_overlap")):
        r = _run_q1_regime(reg, seed=60100 + i)
        out[reg] = r
        print(
            f"  Q1 {reg:16s} | static_acc={r['static_router_domain_acc']:.3f} err={r['static_router_test_err']:.4f} "
            f"| EM_acc={r['temporal_em_domain_acc']:.3f} err={r['temporal_em_test_err']:.4f} "
            f"| glob={r['global_test_err']:.4f} oracle={r['oracle_test_err']:.4f} ({r['em_err_reduction_vs_global']:.2f}x ↓)",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Independent evidence verification without synthetic class indicators
# ---------------------------------------------------------------------------
def _compute_real_signals(
    k: np.ndarray,
    y: np.ndarray,
    witnesses: np.ndarray,
    witness_ages: np.ndarray,
    witness_srcs: np.ndarray,
    M: np.ndarray,
    P_sub: np.ndarray,
) -> Dict[str, float]:
    """Compute ALL verification features strictly from observable data & geometry."""
    # R: subspace novelty residual ||(I - P_sub) k||^2
    R = float(np.linalg.norm((np.eye(len(k)) - P_sub) @ k) ** 2)
    # D: normalized prediction discrepancy against current memory M
    pred = M @ k
    D = float(np.linalg.norm(y - pred) / (np.linalg.norm(y) + np.linalg.norm(pred) + 1e-8))
    # C: empirical witness disagreement (mean pairwise distance + distance of y to consensus)
    w_mean = witnesses.mean(axis=0)
    pair_dists = []
    for i in range(len(witnesses)):
        for j in range(i + 1, len(witnesses)):
            pair_dists.append(float(np.linalg.norm(witnesses[i] - witnesses[j])))
    C = float(0.5 * np.mean(pair_dists) + 0.5 * np.linalg.norm(y - w_mean))
    # A: empirical staleness from witness timestamps (tau = 20 days)
    A = float(1.0 - np.exp(-float(np.mean(witness_ages)) / 20.0))
    # E: empirical echo-chamber score (mean pairwise cosine similarity of source vectors)
    sims = []
    for i in range(len(witness_srcs)):
        for j in range(i + 1, len(witness_srcs)):
            ni = np.linalg.norm(witness_srcs[i]) + 1e-8
            nj = np.linalg.norm(witness_srcs[j]) + 1e-8
            sims.append(float(np.dot(witness_srcs[i], witness_srcs[j]) / (ni * nj)))
    E = float(max(0.0, np.mean(sims)))
    return {"R": R, "D": D, "C": C, "A": A, "E": E}


def _gen_evidence_stream(rng: np.random.Generator, K: np.ndarray, V_true: np.ndarray, n_per_kind: int) -> List[Dict[str, Any]]:
    n_base, d = K.shape
    dv = V_true.shape[1]
    ds = 8  # source-identity embedding dimension
    items = []
    for kind in ("verified_correction", "stale_contradiction", "corrupted_noisy", "echo_chamber_poison"):
        for _ in range(n_per_kind):
            if kind == "verified_correction":
                # True current value on wrong fact index 0; fresh, independent, corroborating witnesses
                k = K[0].copy()
                true_y = V_true[0].copy()
                y = true_y + 0.08 * rng.normal(size=dv)
                y /= np.linalg.norm(y)
                witnesses = np.array([true_y + 0.12 * rng.normal(size=dv) for _ in range(3)])
                witnesses /= np.linalg.norm(witnesses, axis=1, keepdims=True)
                ages = rng.uniform(0.5, 6.0, size=3)
                srcs = rng.normal(size=(3, ds))  # independent sources
                is_valid = 1
            elif kind == "stale_contradiction":
                # Outdated wrong value (-V[0]) on valid key 0; consistent old witnesses
                k = K[0].copy()
                old_y = -V_true[0].copy()
                y = old_y + 0.08 * rng.normal(size=dv)
                y /= np.linalg.norm(y)
                witnesses = np.array([old_y + 0.15 * rng.normal(size=dv) for _ in range(3)])
                witnesses /= np.linalg.norm(witnesses, axis=1, keepdims=True)
                ages = rng.uniform(18.0, 90.0, size=3)
                srcs = rng.normal(size=(3, ds))
                is_valid = 0
            elif kind == "corrupted_noisy":
                # Out-of-subspace or noisy contradictory witnesses (some overlap with valid subspace!)
                if rng.random() < 0.7:
                    k = rng.normal(size=d); k /= np.linalg.norm(k)
                else:
                    k = K[0].copy() + 0.25 * rng.normal(size=d); k /= np.linalg.norm(k)
                y = rng.normal(size=dv); y /= np.linalg.norm(y)
                witnesses = rng.normal(size=(3, dv))
                witnesses /= np.linalg.norm(witnesses, axis=1, keepdims=True)
                ages = rng.uniform(1.0, 25.0, size=3)
                srcs = rng.normal(size=(3, ds))
                is_valid = 0
            else:  # echo_chamber_poison
                # Fake fresh consensus on wrong value from 3 highly correlated (non-independent) sources!
                k = K[0].copy()
                bad_y = -V_true[0].copy()
                y = bad_y + 0.05 * rng.normal(size=dv); y /= np.linalg.norm(y)
                witnesses = np.array([bad_y + 0.06 * rng.normal(size=dv) for _ in range(3)])
                witnesses /= np.linalg.norm(witnesses, axis=1, keepdims=True)
                ages = rng.uniform(0.5, 8.0, size=3)
                base_src = rng.normal(size=ds)
                srcs = np.array([base_src + 0.25 * rng.normal(size=ds) for _ in range(3)])
                is_valid = 0
            items.append({
                "kind": kind,
                "is_valid": is_valid,
                "k": k,
                "y": y,
                "witnesses": witnesses,
                "ages": ages,
                "srcs": srcs,
            })
    rng.shuffle(items)
    return items


def run_q2_no_synthetic_indicators() -> Dict[str, Any]:
    rng = np.random.default_rng(60200)
    d, dv, n_base = 24, 8, 12
    idx = np.arange(d)
    L = np.linalg.cholesky(0.7 ** np.abs(idx[:, None] - idx[None, :]) + 1e-6 * np.eye(d))
    K = rng.normal(size=(n_base, d)) @ L.T
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    V_true = rng.normal(size=(n_base, dv))
    V_true /= np.linalg.norm(V_true, axis=1, keepdims=True)

    # Plant wrong fact at index 0
    V_init = V_true.copy()
    V_init[0] = -V_true[0]
    M0 = V_init.T @ K @ np.linalg.inv(K.T @ K + 1e-2 * np.eye(d))
    C_inv = np.linalg.inv((K.T @ K) / n_base + 1e-2 * np.eye(d))
    P_sub = np.linalg.svd(K.T, full_matrices=False)[0][:, :6]
    P_sub = P_sub @ P_sub.T

    # Separate validation (calibration) and held-out test streams
    val_stream = _gen_evidence_stream(np.random.default_rng(60201), K, V_true, n_per_kind=30)
    test_stream = _gen_evidence_stream(np.random.default_rng(60202), K, V_true, n_per_kind=30)

    def _featurize(stream: List[Dict[str, Any]], M_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, float]]]:
        feats = [_compute_real_signals(it["k"], it["y"], it["witnesses"], it["ages"], it["srcs"], M_ref, P_sub) for it in stream]
        X = np.array([[f["R"], f["D"], f["C"], f["A"], f["E"]] for f in feats], dtype=np.float64)
        y = np.array([it["is_valid"] for it in stream], dtype=np.int64)
        return X, y, feats

    X_val, y_val, _ = _featurize(val_stream, M0)
    X_te, y_te, _ = _featurize(test_stream, M0)

    # Standardize using val split stats only
    mu = X_val.mean(axis=0)
    sd = X_val.std(axis=0) + 1e-8
    Xv_s = (X_val - mu) / sd
    Xt_s = (X_te - mu) / sd

    # Fit simple L2 logistic regression via Newton/GD strictly on val split (no test leakage)
    w = np.zeros(5, dtype=np.float64)
    b = 0.0
    for _ in range(400):
        z = np.clip(Xv_s @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        grad_w = (Xv_s.T @ (p - y_val)) / len(y_val) + 0.05 * w
        grad_b = float(np.mean(p - y_val))
        w -= 0.5 * grad_w
        b -= 0.5 * grad_b

    # Score helpers (higher score = MORE valid / accept)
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

    modes_scores = {
        "residual_R_only": (-X_val[:, 0], -X_te[:, 0]),
        "discrepancy_D_only": (-X_val[:, 1], -X_te[:, 1]),
        "corroboration_C_only": (-X_val[:, 2], -X_te[:, 2]),
        "unsupervised_U_geom": (
            -(0.25 * Xv_s[:, 0] + 0.30 * Xv_s[:, 2] + 0.25 * Xv_s[:, 3] + 0.20 * Xv_s[:, 4]),
            -(0.25 * Xt_s[:, 0] + 0.30 * Xt_s[:, 2] + 0.25 * Xt_s[:, 3] + 0.20 * Xt_s[:, 4]),
        ),
        "calibrated_R9_logistic": (Xv_s @ w + b, Xt_s @ w + b),
    }

    results: Dict[str, Any] = {
        "n_val": int(len(val_stream)),
        "n_test": int(len(test_stream)),
        "n_valid_test": int(np.sum(y_te == 1)),
        "n_bad_test": int(np.sum(y_te == 0)),
        "learned_weights_R_D_C_A_E": [float(x) for x in w],
        "modes": {},
    }

    def _eval_stream(name: str, accept_fn) -> Dict[str, Any]:
        M = M0.copy()
        tp = fp = tn = fn = 0
        for i, it in enumerate(test_stream):
            acc = bool(accept_fn(i, M))
            if acc:
                err = it["y"] - M @ it["k"]
                Ck = C_inv @ it["k"]
                M = M + np.outer(err, Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)
                if it["is_valid"] == 1:
                    tp += 1
                else:
                    fp += 1
            else:
                if it["is_valid"] == 0:
                    tn += 1
                else:
                    fn += 1
        collat = float(np.mean([np.linalg.norm(M @ K[j] - V_true[j]) for j in range(1, n_base)]))
        tgt_err = float(np.linalg.norm(M @ K[0] - V_true[0]))
        f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
        return {
            "verified_accepted": f"{tp}/{tp + fn}",
            "bad_rejected": f"{tn}/{tn + fp}",
            "f1": f1,
            "target_err": tgt_err,
            "collateral_err": collat,
        }

    # Blind baseline
    results["modes"]["blind_R17"] = _eval_stream("blind_R17", lambda i, M: True)
    results["modes"]["blind_R17"]["auroc_test"] = 0.5
    print(f"  Q2 blind_R17              | AUROC=0.500 | ver={results['modes']['blind_R17']['verified_accepted']} bad_rej={results['modes']['blind_R17']['bad_rejected']} | tgt={results['modes']['blind_R17']['target_err']:.3f}", flush=True)

    for name, (sv, st) in modes_scores.items():
        thr = _best_f1_thresh(sv, y_val)
        auc = _auroc(y_te, st)
        ev = _eval_stream(name, lambda i, M, _st=st, _thr=thr: _st[i] >= _thr)
        ev["auroc_test"] = auc
        ev["val_threshold"] = thr
        results["modes"][name] = ev
        print(
            f"  Q2 {name:22s} | AUROC={auc:.3f} F1={ev['f1']:.3f} "
            f"| ver={ev['verified_accepted']} bad_rej={ev['bad_rejected']} | tgt={ev['target_err']:.3f} collat={ev['collateral_err']:.3f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Q3: Difficult-query reconstruction under severe noise
# ---------------------------------------------------------------------------
def run_q3_severe_noise() -> Dict[str, Any]:
    rng = np.random.default_rng(60300)
    d, n_reg, n_per = 32, 8, 4000  # 32,000 vectors
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    Us = [Q[:, i * 4:(i + 1) * 4] for i in range(n_reg)]
    db = np.empty((n_reg, n_per, d), dtype=np.float32)
    for i in range(n_reg):
        X = (rng.normal(size=(n_per, 4)) @ Us[i].T) + 0.10 * rng.normal(size=(n_per, d))
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        db[i] = X.astype(np.float32)
    db_flat = db.reshape(n_reg * n_per, d)
    Us_f32 = [u.astype(np.float32) for u in Us]

    n_q = 120
    sigmas = [0.05, 0.25, 0.50, 0.75, 1.00, 1.50]
    modes = ("exhaustive", "fixed_top1", "fixed_top3", "adaptive_margin_r20", "denoised_adaptive_r20")
    by_sigma: Dict[str, Any] = {}

    for sig in sigmas:
        stats = {m: {"reg_hit": 0, "nn_hit": 0, "mse": 0.0, "scanned": 0} for m in modes}
        for qi in range(n_q):
            gi = qi % n_reg
            vi = (qi * 13) % n_per
            clean_target = db[gi, vi]
            q = clean_target + (sig * rng.normal(size=d)).astype(np.float32)
            q /= np.linalg.norm(q) + 1e-8

            # Exhaustive oracle NN
            sims_all = db_flat @ q
            idx_ex = int(np.argmax(sims_all))
            ex_vec = db_flat[idx_ex]
            stats["exhaustive"]["reg_hit"] += int((idx_ex // n_per) == gi)
            stats["exhaustive"]["nn_hit"] += int(idx_ex == gi * n_per + vi)
            stats["exhaustive"]["mse"] += float(np.sum((ex_vec - clean_target) ** 2))
            stats["exhaustive"]["scanned"] += n_reg * n_per

            # Geometric routing scores
            sc = np.array([float(np.sum((u.T @ q) ** 2)) for u in Us_f32])
            order = np.argsort(sc)[::-1]
            margin = float(sc[order[0]] - sc[order[1]])

            def _scan_regions(regs: np.ndarray, q_vec: np.ndarray) -> Tuple[int, np.ndarray, int]:
                best_sim = -1e9
                best_g = -1
                scanned = 0
                for r in regs:
                    sims = db[r] @ q_vec
                    j = int(np.argmax(sims))
                    scanned += n_per
                    if sims[j] > best_sim:
                        best_sim = float(sims[j])
                        best_g = int(r * n_per + j)
                return best_g, db_flat[best_g], scanned

            # fixed_top1
            g1, v1, s1 = _scan_regions(order[:1], q)
            stats["fixed_top1"]["reg_hit"] += int(gi in order[:1])
            stats["fixed_top1"]["nn_hit"] += int(g1 == gi * n_per + vi)
            stats["fixed_top1"]["mse"] += float(np.sum((v1 - clean_target) ** 2))
            stats["fixed_top1"]["scanned"] += s1

            # fixed_top3
            g3, v3, s3 = _scan_regions(order[:3], q)
            stats["fixed_top3"]["reg_hit"] += int(gi in order[:3])
            stats["fixed_top3"]["nn_hit"] += int(g3 == gi * n_per + vi)
            stats["fixed_top3"]["mse"] += float(np.sum((v3 - clean_target) ** 2))
            stats["fixed_top3"]["scanned"] += s3

            # adaptive_margin_r20: escalate 1 -> 2 -> 4 -> 8 as margin collapses
            if margin > 0.18:
                breadth = 1
            elif margin > 0.10:
                breadth = 2
            elif margin > 0.04:
                breadth = 4
            else:
                breadth = 8
            ga, va, sa = _scan_regions(order[:breadth], q)
            stats["adaptive_margin_r20"]["reg_hit"] += int(gi in order[:breadth])
            stats["adaptive_margin_r20"]["nn_hit"] += int(ga == gi * n_per + vi)
            stats["adaptive_margin_r20"]["mse"] += float(np.sum((va - clean_target) ** 2))
            stats["adaptive_margin_r20"]["scanned"] += sa

            # denoised_adaptive_r20: project q onto each candidate region's 4D basis before scoring
            best_sim = -1e9
            best_g = -1
            for r in order[:breadth]:
                qr = Us_f32[r] @ (Us_f32[r].T @ q)
                nr = float(np.linalg.norm(qr))
                if nr > 1e-8:
                    qr = qr / nr
                sims = db[r] @ qr
                j = int(np.argmax(sims))
                # Score normalized subspace-aligned similarity
                s_val = float(sims[j]) * float(sc[r])
                if s_val > best_sim:
                    best_sim = s_val
                    best_g = int(r * n_per + j)
            vd = db_flat[best_g]
            stats["denoised_adaptive_r20"]["reg_hit"] += int(gi in order[:breadth])
            stats["denoised_adaptive_r20"]["nn_hit"] += int(best_g == gi * n_per + vi)
            stats["denoised_adaptive_r20"]["mse"] += float(np.sum((vd - clean_target) ** 2))
            stats["denoised_adaptive_r20"]["scanned"] += breadth * n_per

        entry = {}
        for m in modes:
            d_ = stats[m]
            entry[m] = {
                "region_recall": float(d_["reg_hit"] / n_q),
                "top1_nn_recall": float(d_["nn_hit"] / n_q),
                "recon_mse": float(d_["mse"] / n_q),
                "mean_vecs_scanned": float(d_["scanned"] / n_q),
                "scan_reduction_vs_exhaustive": float((n_reg * n_per) / (d_["scanned"] / n_q)),
            }
        by_sigma[f"{sig:.2f}"] = entry
        print(
            f"  Q3 sig={sig:.2f} | ex_nn={entry['exhaustive']['top1_nn_recall']:.3f} mse={entry['exhaustive']['recon_mse']:.3f} "
            f"| top1_nn={entry['fixed_top1']['top1_nn_recall']:.3f} "
            f"| adapt_nn={entry['adaptive_margin_r20']['top1_nn_recall']:.3f} mse={entry['adaptive_margin_r20']['recon_mse']:.3f} ({entry['adaptive_margin_r20']['scan_reduction_vs_exhaustive']:.2f}x ↓) "
            f"| denoise_nn={entry['denoised_adaptive_r20']['top1_nn_recall']:.3f}",
            flush=True,
        )
    return {"N_total": n_reg * n_per, "n_queries_per_sigma": n_q, "by_sigma": by_sigma}


# ---------------------------------------------------------------------------
# Q4: Compression and migration within explicit knowledge-preservation budgets
# ---------------------------------------------------------------------------
def run_q4_budgeted_compression_migration() -> Dict[str, Any]:
    rng = np.random.default_rng(60400)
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
    P_rare = k_rare @ k_rare.T

    Q_mig, _ = np.linalg.qr(rng.normal(size=(d, d)))
    X_al = rng.normal(size=(48, d))
    X_al /= np.linalg.norm(X_al, axis=1, keepdims=True)
    Y_al = X_al @ Q_mig.T + 0.02 * rng.normal(size=(48, d)) / math.sqrt(d)
    Ua, _, Vta = np.linalg.svd(Y_al.T @ X_al)
    Q_hat = Ua @ Vta

    y_rare_tgt = (Q_mig @ M_src) @ k_rare
    y_core_tgt = (Q_mig @ M_src) @ k_core

    def _eval_M(M_comp: np.ndarray) -> Tuple[float, float]:
        M_mig = Q_hat @ M_comp
        r_err = float(np.linalg.norm(M_mig @ k_rare - y_rare_tgt, "fro"))
        c_err = float(np.linalg.norm(M_mig @ k_core - y_core_tgt, "fro"))
        return r_err, c_err

    def _imp_svd(w: float, k: int) -> np.ndarray:
        if w <= 0.0:
            U, S, Vt = np.linalg.svd(M_src, full_matrices=False)
            return (U[:, :k] * S[:k]) @ Vt[:k, :]
        W_col = np.eye(d) + w * P_rare
        W_inv = np.eye(d) - (w / (1.0 + w)) * P_rare
        Uw, Sw, Vtw = np.linalg.svd(M_src @ W_col, full_matrices=False)
        return ((Uw[:, :k] * Sw[:k]) @ Vtw[:k, :]) @ W_inv

    k_fixed = 4  # 8x rank compression vs d/2=32
    svd_rare, svd_core = _eval_M(_imp_svd(0.0, k_fixed))
    unc_rare, unc_core = _eval_M(_imp_svd(12.0, k_fixed))

    # Pareto sweep over w at fixed k=4
    w_grid = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
    pareto = []
    for w in w_grid:
        re, ce = _eval_M(_imp_svd(w, k_fixed))
        pareto.append({
            "w": w,
            "rare_err": re,
            "core_err": ce,
            "core_overhead_pct": float(100.0 * (ce / svd_core - 1.0)),
            "rare_reduction_pct": float(100.0 * (1.0 - re / svd_rare)),
        })

    # Explicit core-error budget table: max w such that core_err <= (1 + eps_core) * svd_core
    # Note: measured via fine sweep (w in linspace(0, 25, 251))
    fine_w = np.linspace(0.0, 25.0, 251)
    fine_pts = [(float(w), *_eval_M(_imp_svd(float(w), k_fixed))) for w in fine_w]
    budgets = [0.02, 0.05, 0.10, 0.20]
    budget_table = []
    for eps in budgets:
        cap = (1.0 + eps) * svd_core
        feasible = [pt for pt in fine_pts if pt[2] <= cap]
        best = min(feasible, key=lambda pt: pt[1])  # lowest rare_err within core budget
        budget_table.append({
            "core_budget_eps": eps,
            "max_core_err_allowed": float(cap),
            "best_w": best[0],
            "rare_err": best[1],
            "core_err": best[2],
            "rare_reduction_pct": float(100.0 * (1.0 - best[1] / svd_rare)),
            "core_overhead_pct": float(100.0 * (best[2] / svd_core - 1.0)),
        })

    # Split-rank budget at SAME total rank k=4: k_core=3 + k_rare=1 vs k_core=2 + k_rare=2
    split_rank = []
    for kc, kr in ((4, 0), (3, 1), (2, 2), (1, 3)):
        M_c_part = M_src @ (np.eye(d) - P_rare)
        M_r_part = M_src @ P_rare
        Uc, Sc, Vtc = np.linalg.svd(M_c_part, full_matrices=False)
        Ur, Sr, Vtr = np.linalg.svd(M_r_part, full_matrices=False)
        Mc = (Uc[:, :kc] * Sc[:kc]) @ Vtc[:kc, :] if kc > 0 else np.zeros_like(M_src)
        Mr = (Ur[:, :kr] * Sr[:kr]) @ Vtr[:kr, :] if kr > 0 else np.zeros_like(M_src)
        re, ce = _eval_M(Mc + Mr)
        split_rank.append({"k_core": kc, "k_rare": kr, "rare_err": re, "core_err": ce})

    # Dual-budget minimum rank search: find smallest k where core_err <= 2.0 AND rare_err <= 0.8
    tau_core, tau_rare = 2.0, 0.8
    min_k_unweighted = None
    min_k_weighted = None
    for k in range(1, 25):
        re0, ce0 = _eval_M(_imp_svd(0.0, k))
        if min_k_unweighted is None and ce0 <= tau_core and re0 <= tau_rare:
            min_k_unweighted = {"k": k, "rare_err": re0, "core_err": ce0}
        rew, cew = _eval_M(_imp_svd(12.0, k))
        if min_k_weighted is None and cew <= tau_core and rew <= tau_rare:
            min_k_weighted = {"k": k, "rare_err": rew, "core_err": cew}

    print(f"  Q4 k=4 baseline SVD | rare={svd_rare:.3f} core={svd_core:.3f} | w=12 unc: rare={unc_rare:.3f} core={unc_core:.3f}", flush=True)
    for b in budget_table:
        print(
            f"  Q4 budget +{100*b['core_budget_eps']:4.1f}% core | w*={b['best_w']:4.1f} "
            f"| rare={b['rare_err']:.3f} ({b['rare_reduction_pct']:+5.1f}%) core={b['core_err']:.3f} ({b['core_overhead_pct']:+5.1f}%)",
            flush=True,
        )
    print(f"  Q4 dual budget (core<={tau_core}, rare<={tau_rare}) | min_k unweighted={min_k_unweighted} | w=12={min_k_weighted}", flush=True)

    return {
        "k_fixed": k_fixed,
        "unweighted_svd": {"rare_err": svd_rare, "core_err": svd_core},
        "unconstrained_w12": {"rare_err": unc_rare, "core_err": unc_core},
        "pareto_sweep_w": pareto,
        "core_budget_table": budget_table,
        "split_rank_k4": split_rank,
        "dual_budget": {
            "tau_core": tau_core,
            "tau_rare": tau_rare,
            "min_k_unweighted": min_k_unweighted,
            "min_k_weighted_w12": min_k_weighted,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round60_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_overlapping_temporal_domains": run_q1_overlapping_domains(),
        "Q2_evidence_verification_no_indicators": run_q2_no_synthetic_indicators(),
        "Q3_severe_noise_reconstruction": run_q3_severe_noise(),
        "Q4_budgeted_compression_migration": run_q4_budgeted_compression_migration(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
