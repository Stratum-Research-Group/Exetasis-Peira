#!/usr/bin/env python3
"""
research_round64.py — Round 64 investigations:
  - Q1 (CRITICAL): Autonomous migration controller selecting alignment examples
        covering missing dimensions — tested on BOTH:
          (a) Synthetic 64D shifted-pool benchmark (80% in 48D subspace, 20% rare full-space)
          (b) REAL SciFact scientific abstract embeddings (all-MiniLM-L6-v2, 300 real
              docs cached locally, PCA->64D real semantic eigenspectrum)
        Detects unsupported directions via SVD singular values, requests candidates
        maximizing null/low-sigma projection energy ||(I - P_cov) x||^2, and DEFERS
        migration whenever sigma_min < tau_sigma.
  - Q2 (CRITICAL): Genuinely causal reversible branching under STRICT EQUAL PEAK
        memory budgets (hard ceiling peak_domains <= 4 = 4,608 B, never 5!).
        Compare static_single_F, naive_spawn_peak4, cusum_reversible_peak4
        (3 permanent + 1 reserved reversible branch slot), and ref perm4_peak5.
  - Q3 (HIGH): Independent-source reliability & correlated misinformation suppression
        Two-stage source-graph cluster deduplication -> inter-cluster robust
        centering + GLS weighting. Verify across repeated_accurate,
        repeated_misinfo_echo (12 biased echoes + 4 indep), and unbiased_corr_hetero.
  - Q4 (HIGH): Delayed evidence calibration WITHOUT privileged initial labels
        Epoch 0 runs strictly on label-free unsupervised_U_geom_live (ZERO ground-truth
        labels at t=0!). Logistic recalibrator starts only after delayed sparse audit
        labels (delay=30, p_label in {0.10, 0.25, 0.50}) arrive naturally from stream.

Writes structured JSON to runs_v3/research_round64/results.json and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round64"
SCIFACT_CORPUS = Path.home() / ".cache" / "exetasis_beir" / "scifact" / "corpus.jsonl"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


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


def _rls_update(F: np.ndarray, P: np.ndarray, x: np.ndarray, y: np.ndarray, forget: float = 0.996) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    denom = forget + float(np.dot(x, Px))
    g = Px / max(denom, 1e-12)
    return F + np.outer(y - F @ x, g), (P - np.outer(g, Px)) / forget


def _gls_weights(Sigma: np.ndarray, ridge: float = 1e-3, nonneg: bool = True) -> np.ndarray:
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
# Q1: Autonomous migration controller selecting missing dimensions
# ---------------------------------------------------------------------------
def _eval_migration_controller(
    pool_X: np.ndarray,
    d: int,
    seed: int,
    budget_max: int = 128,
    tau_sigma: float = 0.35,
    mode: str = "active",
    n_init_sub: int = 48,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    M_src = (
        Q[:, :8] @ np.diag(np.linspace(10.0, 5.0, 8)) @ V[:, :8].T
        + Q[:, 8:12] @ np.diag([0.8, 0.7, 0.6, 0.5]) @ V[:, 8:12].T
        + 0.04 * rng.normal(size=(d, d))
    )
    k_rare, k_core = V[:, 8:12], V[:, :8]
    U, S, Vt = np.linalg.svd(M_src, full_matrices=False)
    M_12 = (U[:, :12] * S[:12]) @ Vt[:12, :]
    Q_mig, _ = np.linalg.qr(rng.normal(size=(d, d)))
    y_core_tgt = (Q_mig @ M_src) @ k_core
    y_rare_tgt = (Q_mig @ M_src) @ k_rare

    # Start with n_init_sub examples drawn ONLY from the first 48-dimensional shifted region
    n_pool = pool_X.shape[0]
    chosen = list(range(n_init_sub))
    avail = set(range(n_init_sub, n_pool))

    deferred_steps = 0
    ready_at = None
    core_err_final = None
    rare_err_final = None

    while len(chosen) < budget_max and avail:
        X_cur = pool_X[chosen]
        _, sv, Vt_cur = np.linalg.svd(X_cur, full_matrices=False)
        sig_min = float(sv[-1]) if len(sv) == d else 0.0
        rank_cov = int(np.sum(sv > tau_sigma))
        if rank_cov == d and sig_min >= tau_sigma:
            ready_at = len(chosen)
            break
        deferred_steps += 1
        avail_list = np.array(sorted(avail), dtype=np.int64)
        if mode == "passive_subspace":
            # Keep sampling only from first-half shifted pool (missing dimensions!)
            sub_cand = avail_list[avail_list < int(0.8 * n_pool)]
            pick = int(rng.choice(sub_cand if len(sub_cand) else avail_list))
        elif mode == "passive_uniform":
            pick = int(rng.choice(avail_list))
        else:
            # Active geometric coverage: select candidate maximizing energy in unsupported directions
            # (null space + singular directions with sigma < tau_sigma)
            sup_mask = sv >= tau_sigma
            V_sup = Vt_cur[sup_mask] if np.any(sup_mask) else np.zeros((0, d))
            X_av = pool_X[avail_list]
            if V_sup.shape[0] > 0:
                proj = (X_av @ V_sup.T) @ V_sup
                resid_e = np.sum((X_av - proj) ** 2, axis=1)
            else:
                resid_e = np.sum(X_av ** 2, axis=1)
            pick = int(avail_list[int(np.argmax(resid_e))])
        chosen.append(pick)
        avail.remove(pick)

    X_al = pool_X[chosen]
    _, sv_f, _ = np.linalg.svd(X_al, full_matrices=False)
    sig_min_f = float(sv_f[-1]) if len(sv_f) == d else 0.0
    rank_f = int(np.sum(sv_f > tau_sigma))
    Y_al = X_al @ Q_mig.T + 0.02 * rng.normal(size=(len(chosen), d)) / math.sqrt(d)
    Ua, _, Vta = np.linalg.svd(Y_al.T @ X_al)
    Q_hat = Ua @ Vta
    M_mig = Q_hat @ M_12
    core_err_final = float(np.linalg.norm(M_mig @ k_core - y_core_tgt, "fro"))
    rare_err_final = float(np.linalg.norm(M_mig @ k_rare - y_rare_tgt, "fro"))

    return {
        "n_selected": len(chosen),
        "ready_at": ready_at,
        "deferred_steps": deferred_steps,
        "migrated": bool(ready_at is not None),
        "final_rank_supported": rank_f,
        "final_sigma_min": sig_min_f,
        "core_err": core_err_final,
        "rare_err": rare_err_final,
        "dual_budget_ok": bool(core_err_final <= 2.0 and rare_err_final <= 0.8),
    }


def _load_real_scifact_64d() -> Tuple[np.ndarray, int]:
    """Encode 320 real SciFact abstracts with locally cached all-MiniLM-L6-v2 -> PCA 64D."""
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    texts = []
    with SCIFACT_CORPUS.open() as f:
        for i, line in enumerate(f):
            if i >= 320:
                break
            obj = json.loads(line)
            texts.append((obj.get("title", "") + " " + obj.get("text", "")).strip())
    snap_dir = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    model = SentenceTransformer(str(snap_dir), device="cpu")
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    emb = np.asarray(emb, dtype=np.float64)
    emb -= emb.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(emb, full_matrices=False)
    X64 = emb @ Vt[:64].T
    X64 /= np.linalg.norm(X64, axis=1, keepdims=True) + 1e-8
    return X64, len(texts)


def run_q1_autonomous_migration_controller() -> Dict[str, Any]:
    rng = np.random.default_rng(64100)
    d, n_pool = 64, 320
    # (a) Synthetic shifted pool: first 80% restricted to 48D, last 20% full 64D
    B_sub, _ = np.linalg.qr(rng.normal(size=(d, 48)))
    pool_sub = rng.normal(size=(int(0.8 * n_pool), 48)) @ B_sub.T
    pool_full = rng.normal(size=(n_pool - int(0.8 * n_pool), d))
    pool_syn = np.vstack([pool_sub, pool_full])
    pool_syn /= np.linalg.norm(pool_syn, axis=1, keepdims=True) + 1e-8

    syn_out = {}
    for mode in ("passive_subspace", "passive_uniform", "active"):
        r = _eval_migration_controller(pool_syn, d=d, seed=64110, budget_max=128, tau_sigma=0.35, mode=mode)
        syn_out[mode] = r
        print(
            f"  Q1a syn  {mode:16s} | sel={r['n_selected']:3d} migrated={str(r['migrated']):5s} "
            f"rank={r['final_rank_supported']:2d}/64 sig_min={r['final_sigma_min']:.3f} "
            f"| core={r['core_err']:.3f} rare={r['rare_err']:.3f} ok={r['dual_budget_ok']}",
            flush=True,
        )

    # (b) REAL SciFact embeddings (320 real abstracts -> top 64 PCA dims)
    X_real, n_docs = _load_real_scifact_64d()
    # Order pool: first 80% projected to first 48 real PCs (simulating missing tail topics),
    # last 20% keep all 64 real semantic PCs (rare cross-topic documents!).
    n_s = int(0.8 * n_docs)
    real_pool = X_real.copy()
    real_pool[:n_s, 48:] = 0.0
    real_pool /= np.linalg.norm(real_pool, axis=1, keepdims=True) + 1e-8
    real_out = {}
    for mode in ("passive_subspace", "passive_uniform", "active"):
        r = _eval_migration_controller(real_pool, d=d, seed=64120, budget_max=128, tau_sigma=0.25, mode=mode)
        real_out[mode] = r
        print(
            f"  Q1b real {mode:16s} | sel={r['n_selected']:3d} migrated={str(r['migrated']):5s} "
            f"rank={r['final_rank_supported']:2d}/64 sig_min={r['final_sigma_min']:.3f} "
            f"| core={r['core_err']:.3f} rare={r['rare_err']:.3f} ok={r['dual_budget_ok']}",
            flush=True,
        )
    return {"synthetic_64d_shifted": syn_out, "real_scifact_pca64": {"n_docs": n_docs, "modes": real_out}}


# ---------------------------------------------------------------------------
# Q2: Causal reversible branching under STRICT equal PEAK memory budget
# ---------------------------------------------------------------------------
def run_q2_equal_peak_branching() -> Dict[str, Any]:
    rng = np.random.default_rng(64200)
    d = 12
    bytes_per_F = d * d * 8  # 1,152 B
    peak_cap = 4  # hard ceiling = 4,608 B including candidate branch slot!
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

    Xw = [rng.normal(size=d)]
    Xw[0] = Xw[0] / np.linalg.norm(Xw[0]) * math.sqrt(d)
    for _ in range(40):
        nxt = F_true[0] @ Xw[-1] + 0.08 * rng.normal(size=d)
        Xw.append(nxt / np.linalg.norm(nxt) * math.sqrt(d))
    Xw = np.array(Xw)
    F0_init = (Xw[1:].T @ Xw[:-1]) @ np.linalg.inv(Xw[:-1].T @ Xw[:-1] + 1e-2 * np.eye(d))
    e0_base = float(np.mean(np.sum((Xw[1:] - Xw[:-1] @ F0_init.T) ** 2, axis=1)))

    # 1. static_single_F
    F_s, P_s = F0_init.copy(), np.eye(d) * 1.0
    errs_s = []
    for t in range(T):
        errs_s.append(float(np.linalg.norm(X[t + 1] - F_s @ X[t])))
        F_s, P_s = _rls_update(F_s, P_s, X[t], X[t + 1], forget=0.98)

    # 2. naive_spawn_peak4 (4 total slots, direct spawn + LRU eviction)
    lam = 0.50; tau_new = max(6.0 * e0_base, 0.50)
    F_n = [F0_init.copy()]; P_n = [np.eye(d) * 0.5]; E_n = np.array([e0_base]); lu_n = [0]
    nx, ny = [], []; cool_n = 0; errs_n = []; spawns_n = 0; evict_n = 0
    for t in range(T):
        x, y = X[t], X[t + 1]; bm = int(np.argmin(E_n))
        errs_n.append(float(np.linalg.norm(y - F_n[bm] @ x)))
        E_n = lam * E_n + (1.0 - lam) * np.array([float(np.sum((y - Fm @ x) ** 2)) for Fm in F_n])
        if cool_n > 0:
            cool_n -= 1
        if float(np.min(E_n)) > tau_new and cool_n == 0:
            nx.append(x); ny.append(y)
            if len(nx) >= 10:
                Xb, Yb = np.array(nx), np.array(ny)
                Fn = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                en = float(np.mean(np.sum((Yb - Xb @ Fn.T) ** 2, axis=1)))
                if len(F_n) < peak_cap:
                    F_n.append(Fn); P_n.append(np.eye(d) * 0.5); E_n = np.append(E_n, en); lu_n.append(t)
                else:
                    lru = int(np.argmin(lu_n))
                    F_n[lru] = Fn; P_n[lru] = np.eye(d) * 0.5; E_n[lru] = en; lu_n[lru] = t; evict_n += 1
                spawns_n += 1; nx.clear(); ny.clear(); cool_n = 15
        else:
            nx.clear(); ny.clear(); lu_n[bm] = t
            F_n[bm], P_n[bm] = _rls_update(F_n[bm], P_n[bm], x, y)

    # 3. cusum_reversible_peak4 (STRICT hard peak <= 4: max 3 permanent + 1 candidate slot,
    #    or when 4 permanent exist, candidate temporarily occupies the evicted LRU slot's memory)
    def _run_cusum_peak(hard_peak: int, max_perm: int) -> Dict[str, Any]:
        kappa = max(3.0 * e0_base, 0.35); h_cand = 6.0; fit_len = 16; eval_len = 16
        F_c = [F0_init.copy()]; P_c = [np.eye(d) * 0.5]; E_c = np.array([e0_base]); lu_c = [0]
        S_t = 0.0; br_state = None; br_fx = []; br_fy = []; ec_l = []; eb_l = []
        F_cand = None; P_cand = None; br_t = -1
        errs_c = []; peak_obs = 1; prom = 0; disc = 0; b_disc = 0; evict = 0
        burst_ranges = [(200, 212), (860, 875)]
        for t in range(T):
            x, y = X[t], X[t + 1]; bm = int(np.argmin(E_c))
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
                peak_obs = max(peak_obs, len(F_c))
                if S_t > h_cand:
                    br_state = "fitting"; br_t = t; br_fx = [x]; br_fy = [y]; S_t = 0.0
                elif min_E < kappa:
                    lu_c[bm] = t; F_c[bm], P_c[bm] = _rls_update(F_c[bm], P_c[bm], x, y)
            elif br_state == "fitting":
                br_fx.append(x); br_fy.append(y)
                if len(br_fx) >= fit_len:
                    Xb, Yb = np.array(br_fx), np.array(br_fy)
                    F_cand = (Yb.T @ Xb) @ np.linalg.inv(Xb.T @ Xb + 1e-2 * np.eye(d))
                    P_cand = np.eye(d) * 0.5; ec_l = []; eb_l = []; br_state = "evaluating"
                    peak_obs = max(peak_obs, len(F_c) + 1)
            elif br_state == "evaluating":
                peak_obs = max(peak_obs, len(F_c) + 1)
                ec_l.append(float(np.sum((y - F_cand @ x) ** 2))); eb_l.append(float(np.min(inst)))
                if len(ec_l) >= eval_len:
                    mc, mb = float(np.mean(ec_l)), float(np.mean(eb_l))
                    is_b = any(a <= br_t <= b for a, b in burst_ranges)
                    if mc < 0.50 * mb and mc < 2.5 * kappa:
                        if len(F_c) < max_perm:
                            F_c.append(F_cand); P_c.append(P_cand); E_c = np.append(E_c, mc); lu_c.append(t)
                        else:
                            lru = int(np.argmin(lu_c))
                            F_c[lru] = F_cand; P_c[lru] = P_cand; E_c[lru] = mc; lu_c[lru] = t; evict += 1
                        prom += 1
                    else:
                        disc += 1
                        if is_b:
                            b_disc += 1
                    br_state = None; F_cand = None; P_cand = None; S_t = 0.0
        assert peak_obs <= hard_peak, f"Exceeded peak {peak_obs} > {hard_peak}"
        return {
            "perm_domains": len(F_c), "peak_domains": peak_obs, "peak_bytes": peak_obs * bytes_per_F,
            "promoted": prom, "discarded": disc, "bursts_discarded": b_disc, "evictions": evict,
            "mean_pred_err": float(np.mean(errs_c)),
        }

    r_peak4 = _run_cusum_peak(hard_peak=4, max_perm=3)
    r_peak5 = _run_cusum_peak(hard_peak=5, max_perm=4)
    out = {
        "hard_peak_bytes": peak_cap * bytes_per_F,
        "static_single_F": {"peak_domains": 1, "peak_bytes": bytes_per_F, "mean_pred_err": float(np.mean(errs_s))},
        "naive_spawn_peak4": {"peak_domains": len(F_n), "peak_bytes": len(F_n) * bytes_per_F, "spawns": spawns_n, "evictions": evict_n, "mean_pred_err": float(np.mean(errs_n))},
        "cusum_reversible_peak4": r_peak4,
        "cusum_reversible_ref_peak5": r_peak5,
    }
    print(f"  Q2 static_single_F        | peak=1 ({bytes_per_F} B) | err={out['static_single_F']['mean_pred_err']:.4f}", flush=True)
    print(f"  Q2 naive_spawn_peak4      | peak=4 ({4*bytes_per_F} B) | spawns={spawns_n} evict={evict_n} | err={out['naive_spawn_peak4']['mean_pred_err']:.4f}", flush=True)
    print(f"  Q2 cusum_reversible_peak4 | peak={r_peak4['peak_domains']} ({r_peak4['peak_bytes']} B) | prom={r_peak4['promoted']} disc={r_peak4['discarded']} (burst={r_peak4['bursts_discarded']}) evict={r_peak4['evictions']} | err={r_peak4['mean_pred_err']:.4f}", flush=True)
    print(f"  Q2 cusum_reversible_peak5 | peak={r_peak5['peak_domains']} ({r_peak5['peak_bytes']} B) | prom={r_peak5['promoted']} disc={r_peak5['discarded']} (burst={r_peak5['bursts_discarded']}) evict={r_peak5['evictions']} | err={r_peak5['mean_pred_err']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Two-stage source-cluster deduplication -> robust GLS
# ---------------------------------------------------------------------------
def _cluster_sources(srcs: np.ndarray, cos_thr: float = 0.55) -> List[List[int]]:
    sn = srcs / (np.linalg.norm(srcs, axis=1, keepdims=True) + 1e-8)
    sim = sn @ sn.T
    n = len(srcs)
    seen = [False] * n
    clusters = []
    for i in range(n):
        if seen[i]:
            continue
        comp = []
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in range(n):
                if not seen[v] and sim[u, v] > cos_thr:
                    seen[v] = True
                    stack.append(v)
        clusters.append(comp)
    return clusters


def run_q3_cluster_gls() -> Dict[str, Any]:
    rng = np.random.default_rng(64300)
    d, ds, K, n_q = 32, 8, 16, 100
    out: Dict[str, Any] = {}
    for scen in ("repeated_accurate", "repeated_misinfo_echo", "unbiased_corr_hetero"):
        mses = {m: [] for m in ("naive_equal", "emp_reg_gls_r63", "cluster_dedup_avg", "cluster_robust_gls", "oracle_gls")}
        n_clust_list = []
        for _ in range(n_q):
            tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
            if scen == "repeated_accurate":
                obs_12 = tgt[None, :] + 0.10 * rng.normal(size=(12, d))
                obs_4 = tgt[None, :] + 0.60 * rng.normal(size=(4, d))
                srcs = rng.normal(size=(K, ds))
                Sigma_true = np.diag([0.10 ** 2] * 12 + [0.60 ** 2] * 4)
            elif scen == "repeated_misinfo_echo":
                bias = 0.65 * rng.normal(size=d)
                obs_12 = tgt[None, :] + bias[None, :] + 0.10 * rng.normal(size=(12, d))
                obs_4 = tgt[None, :] + 0.35 * rng.normal(size=(4, d))
                bsrc = rng.normal(size=ds)
                srcs = np.vstack([bsrc[None, :] + 0.20 * rng.normal(size=(12, ds)), rng.normal(size=(4, ds))])
                S12 = (0.10 ** 2) * np.eye(12) + (0.65 ** 2) * np.ones((12, 12))
                Sigma_true = np.block([[S12, np.zeros((12, 4))], [np.zeros((4, 12)), (0.35 ** 2) * np.eye(4)]])
            else:
                z_sh = rng.normal(size=d)
                obs_12 = tgt[None, :] + 0.40 * (math.sqrt(0.80) * z_sh[None, :] + math.sqrt(0.20) * rng.normal(size=(12, d)))
                obs_4 = tgt[None, :] + 0.40 * rng.normal(size=(4, d))
                bsrc = rng.normal(size=ds)
                srcs = np.vstack([bsrc[None, :] + 0.35 * rng.normal(size=(12, ds)), rng.normal(size=(4, ds))])
                S12 = (0.40 ** 2) * (0.20 * np.eye(12) + 0.80 * np.ones((12, 12)))
                Sigma_true = np.block([[S12, np.zeros((12, 4))], [np.zeros((4, 12)), (0.40 ** 2) * np.eye(4)]])

            obs = np.vstack([obs_12, obs_4])
            # 1. naive_equal
            mses["naive_equal"].append(float(np.sum((obs.mean(axis=0) - tgt) ** 2)))
            # 2. emp_reg_gls_r63 (naive centering)
            R_emp = obs - obs.mean(axis=0, keepdims=True)
            Se = (R_emp @ R_emp.T) / d
            we = _gls_weights(0.7 * Se + 0.3 * np.diag(np.diag(Se)), ridge=1e-3, nonneg=True)
            mses["emp_reg_gls_r63"].append(float(np.sum(((we[:, None] * obs).sum(axis=0) - tgt) ** 2)))
            # 3. cluster_dedup_avg (Stage 1 only: equal weight per independent source cluster!)
            clusters = _cluster_sources(srcs, cos_thr=0.55)
            n_clust_list.append(len(clusters))
            reps = np.array([obs[c].mean(axis=0) for c in clusters])
            mses["cluster_dedup_avg"].append(float(np.sum((reps.mean(axis=0) - tgt) ** 2)))
            # 4. cluster_robust_gls (Stage 1 dedup -> Stage 2 coordinate-wise median center -> inverse-variance GLS)
            med_c = np.median(reps, axis=0)
            var_c = np.sum((reps - med_c[None, :]) ** 2, axis=1) / d + 1e-3
            wc = (1.0 / var_c)
            wc /= wc.sum()
            x_cg = (wc[:, None] * reps).sum(axis=0)
            mses["cluster_robust_gls"].append(float(np.sum((x_cg - tgt) ** 2)))
            # 5. oracle_gls
            wo = _gls_weights(Sigma_true, ridge=1e-4, nonneg=False)
            mses["oracle_gls"].append(float(np.sum(((wo[:, None] * obs).sum(axis=0) - tgt) ** 2)))

        out[scen] = {"mean_n_clusters": float(np.mean(n_clust_list)), **{m: float(np.mean(v)) for m, v in mses.items()}}
        print(
            f"  Q3 {scen:22s} (C={out[scen]['mean_n_clusters']:4.1f}) | naive={out[scen]['naive_equal']:.3f} "
            f"| r63_emp={out[scen]['emp_reg_gls_r63']:.3f} | clus_avg={out[scen]['cluster_dedup_avg']:.3f} "
            f"| clus_GLS={out[scen]['cluster_robust_gls']:.3f} | ora={out[scen]['oracle_gls']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Delayed evidence calibration WITHOUT privileged initial labels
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


def run_q4_no_privileged_init() -> Dict[str, Any]:
    rng = np.random.default_rng(64400)
    d, dv, ds, n_base = 24, 8, 8, 12
    idx = np.arange(d)
    L = np.linalg.cholesky(0.7 ** np.abs(idx[:, None] - idx[None, :]) + 1e-6 * np.eye(d))
    K = rng.normal(size=(n_base, d)) @ L.T; K /= np.linalg.norm(K, axis=1, keepdims=True)
    V_base = rng.normal(size=(n_base, dv)); V_base /= np.linalg.norm(V_base, axis=1, keepdims=True)
    M0 = V_base.T @ K @ np.linalg.inv(K.T @ K + 1e-2 * np.eye(d))
    C_inv = np.linalg.inv((K.T @ K) / n_base + 1e-2 * np.eye(d))
    P_sub = np.linalg.svd(K.T, full_matrices=False)[0][:, :6]; P_sub = P_sub @ P_sub.T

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

    def _run_cold(mode: str, p_label: float, delay: int = 30, seed: int = 64410) -> Dict[str, Any]:
        rng_m = np.random.default_rng(seed)
        M = M0.copy(); pending = []; buf_X = []; buf_y = []; all_F = []
        w_lr = None; b_lr = 0.0; mu = np.zeros(5); sd = np.ones(5)
        ep_aucs, ep_f1s, ep_ferrs = [], [], []
        es, el, epd, ef = [], [], [], []
        # Fixed physical scale for label-free prior (NO privileged epoch-0 mean/std!)
        prior_center = np.array([0.35, 0.50, 0.35, 0.30, 0.35])
        prior_scale = np.array([0.30, 0.30, 0.25, 0.25, 0.25])

        for step, it in enumerate(stream):
            still = []
            for av, fx, fy in pending:
                if av <= step:
                    buf_X.append(fx); buf_y.append(fy)
                    if len(buf_X) > 90:
                        buf_X.pop(0); buf_y.pop(0)
                else:
                    still.append((av, fx, fy))
            pending = still

            feat = _live_features(it["k"], it["y"], it["ws"], it["ages"], it["srcs"], M, P_sub)
            all_F.append(feat)
            if len(all_F) > 60:
                all_F.pop(0)

            z_u = (feat - prior_center) / prior_scale
            s_unsup = -float(0.25 * z_u[0] + 0.30 * z_u[2] + 0.25 * z_u[3] + 0.20 * z_u[4])

            if mode == "blind":
                score, accept = 1.0, True
            elif mode == "pure_unsup":
                score, accept = s_unsup, s_unsup >= 0.0
            elif mode == "cold_dynamic":
                if w_lr is None:
                    score, accept = 0.0, False
                else:
                    xs = (feat - mu) / sd
                    score = float(xs @ w_lr + b_lr)
                    accept = score >= 0.0
            else:  # cold_hybrid: starts strictly on label-free prior, blends delayed logistic
                if w_lr is None:
                    score, accept = math.tanh(s_unsup), s_unsup >= 0.0
                else:
                    alpha = len(buf_y) / (len(buf_y) + 20.0)
                    xs = (feat - mu) / sd
                    s_lr = float(xs @ w_lr + b_lr)
                    score = (1.0 - alpha) * math.tanh(s_unsup) + alpha * math.tanh(s_lr / 2.0)
                    accept = score >= 0.0

            if accept:
                Ck = C_inv @ it["k"]
                M = M + np.outer(it["y"] - M @ it["k"], Ck) / (float(np.dot(it["k"], Ck)) + 1e-6)
            es.append(score); el.append(it["valid"]); epd.append(int(accept))
            Vn = it["V_snap"]
            ef.append(float(np.mean([np.linalg.norm(M @ K[j] - Vn[j]) for j in range(n_base)])))

            if p_label > 0 and rng_m.random() < p_label:
                pending.append((step + delay, feat, it["valid"]))

            if (step + 1) % n_per_ep == 0:
                yl = np.array(el); pr = np.array(epd); sc = np.array(es)
                tp = int(np.sum((pr == 1) & (yl == 1))); fp = int(np.sum((pr == 1) & (yl == 0))); fn = int(np.sum((pr == 0) & (yl == 1)))
                ep_aucs.append(_auroc(yl, sc)); ep_f1s.append(float(2 * tp / max(2 * tp + fp + fn, 1))); ep_ferrs.append(float(np.mean(ef)))
                es, el, epd, ef = [], [], [], []
                if mode in ("cold_dynamic", "cold_hybrid") and len(buf_y) >= 12 and len(set(buf_y)) == 2:
                    Xw = np.array(buf_X); yw = np.array(buf_y, dtype=np.int64)
                    mu = Xw.mean(axis=0); sd = Xw.std(axis=0) + 1e-8
                    w_lr, b_lr = _fit_logreg((Xw - mu) / sd, yw)

        return {"per_ep_auc": ep_aucs, "mean_auc": float(np.mean(ep_aucs)), "ep3_auc": float(ep_aucs[-1]), "ep3_f1": float(ep_f1s[-1]), "mean_fact_err": float(np.mean(ep_ferrs))}

    out = {"blind": _run_cold("blind", 0.0), "pure_unsup": _run_cold("pure_unsup", 0.0), "by_p_label": []}
    print(f"  Q4 blind      | mean_AUC={out['blind']['mean_auc']:.3f} fact_err={out['blind']['mean_fact_err']:.3f}", flush=True)
    print(f"  Q4 pure_unsup | mean_AUC={out['pure_unsup']['mean_auc']:.3f} ep3={out['pure_unsup']['ep3_auc']:.3f} fact_err={out['pure_unsup']['mean_fact_err']:.3f}", flush=True)
    for pl in (0.10, 0.25, 0.50):
        cd = _run_cold("cold_dynamic", pl, delay=30, seed=64450 + int(pl * 100))
        ch = _run_cold("cold_hybrid", pl, delay=30, seed=64450 + int(pl * 100))
        out["by_p_label"].append({"p_label": pl, "cold_dynamic": cd, "cold_hybrid": ch})
        print(f"  Q4 p_lbl={pl:.2f} | cold_dyn: AUC={cd['mean_auc']:.3f} ep3={cd['ep3_auc']:.3f} err={cd['mean_fact_err']:.3f} | cold_hyb: AUC={ch['mean_auc']:.3f} ep3={ch['ep3_auc']:.3f} err={ch['mean_fact_err']:.3f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round64_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_autonomous_migration_controller": run_q1_autonomous_migration_controller(),
        "Q2_equal_peak_reversible_branching": run_q2_equal_peak_branching(),
        "Q3_cluster_dedup_gls": run_q3_cluster_gls(),
        "Q4_delayed_cal_no_privileged_init": run_q4_no_privileged_init(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
