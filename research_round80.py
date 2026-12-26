#!/usr/bin/env python3
"""
research_round80.py — Round 80 covering all 4 open directions from Round 79 (9f22299):
  - Q1 (#1): Cutting decoy_shared_subspace wrong switches (0.32 -> <=0.05) via
        paired-loss K=8 + orthogonal-complement residual consistency / causal
        noise-floor ratio across 100 fresh paired streams (80100..80199).
  - Q2 (#2): Two-phase O(dr + r^2) matrix-free online rangefinder warm-start
        provisional learner (zero dxd matrices!) across d in {64,128,256,384}
        (5 seeds each) vs zero, dense_rls, and R75 factored SGD.
  - Q3 (#3): Diagnosing multi-qrel NFCorpus vs SciFact (n_q=100, f=0.75):
        compares uncal, global_fixed_zscore, per_query_zscore, and ridge linear
        alignment vs Procrustes, plus selective re-encoding (5/10/25%) on the
        unequal-dimension MiniLM-384D -> BGE-base-768D pair.
  - Q4 (#4): Bounded quarantine / staging buffer + delayed promotion connected
        to TokenBucketAuditor at 25% budget (20 seeds). Reports harmful permanent
        writes, poisoned_fact_mse, untouched_mse, missed clean writes, peak
        queue bytes, and paired 95% CI vs targeted_audit.

Writes runs_v3/research_round80/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from manifold_v1 import (
    RollingIndexMigrator,
    TokenBucketAuditor,
    _norm_rows,
    _rls_update_f32,
    _subspace_iter_svd,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round80"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 80999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Decoy-resistant paired-loss K=8 + orthogonal-complement residual guard
# ---------------------------------------------------------------------------
def _gen_q1_stream(seed: int, scen: str, d: int = 64, dwell: int = 240):
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ranks = [2, 4, 8, 16, 2]
    ops, op_UV = [], []
    for r_t in ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
        op_UV.append((U.astype(np.float32) * sv, V.astype(np.float32)))
    noise_s4 = 0.01
    if scen == "clean_return":
        ops[4] = ops[0].copy()
    elif scen == "noisy_return_0.08":
        ops[4] = ops[0].copy(); noise_s4 = 0.08
    elif scen == "noisy_return_0.15":
        ops[4] = ops[0].copy(); noise_s4 = 0.15
    elif scen == "partial_blend_50":
        ops[4] = 0.5 * ops[0] + 0.5 * ops[4]
    elif scen == "decoy_shared_subspace":
        U0, V0 = op_UV[0]
        Un, _ = np.linalg.qr(rng.normal(size=(d, 1))); Vn, _ = np.linalg.qr(rng.normal(size=(d, 1)))
        ops[4] = np.outer(U0[:, 0], V0[:, 0]) + 1.1 * np.outer(Un[:, 0].astype(np.float32), Vn[:, 0].astype(np.float32))
    Xs, Ys = [], []
    for si, Dt in enumerate(ops):
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        ns = noise_s4 if si == 4 else 0.01
        Y = X @ (F0 + Dt).T + (ns * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    return F0, np.vstack(Xs), np.vstack(Ys), dwell


def _eval_q1_guard(seed: int, scen: str, guard_mode: str, max_orth_ratio: float = 0.72, abs_cap: float = 0.14) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_q1_stream(seed, scen)
    d = F0.shape[0]
    T = len(X_all)
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []  # (id, U, V, Q_u)
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    pending_id: Optional[int] = None; pending_cnt = 0
    pending_g: List[float] = []; pending_orth: List[float] = []; pending_ce: List[float] = []
    waiting = False
    r_start = 4 * dwell
    restored_d0 = False; wrong_switch = False; switch_delay: Optional[int] = None
    errs = np.empty(T, dtype=np.float64)
    K_req = 8; g_min = 0.015; g_margin = 0.03; rel_ratio = 0.45

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_base = max(float(np.linalg.norm(r_true)), 1e-8)
        y_lr = base + cur_U @ (cur_V.T @ x)
        e_lr = float(np.linalg.norm(y - y_lr))
        if temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and cache and roll_err > 0.096:
            if pending_id is None:
                best_idx, best_g = -1, g_min
                e_lr2 = e_lr * e_lr
                for ci, (cid, cu, cv, qu) in enumerate(cache):
                    rc = y - (base + cu @ (cv.T @ x))
                    ce = float(np.linalg.norm(rc))
                    g_t = e_lr2 - ce * ce
                    if g_t > best_g and ce < rel_ratio * e_lr:
                        best_g = g_t; best_idx = ci
                if best_idx >= 0:
                    cid, cu, cv, qu = cache[best_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    ce = float(np.linalg.norm(rc))
                    orth = float(np.linalg.norm(rc - qu @ (qu.T @ rc))) / e_base
                    pending_id = cid; pending_cnt = 1
                    pending_g = [best_g]; pending_orth = [orth]; pending_ce = [ce]
                    waiting = True; continue
                else:
                    waiting = False
            else:
                match_idx = -1
                for ci, (cid, cu, cv, qu) in enumerate(cache):
                    if cid == pending_id:
                        match_idx = ci; break
                if match_idx < 0:
                    pending_id = None; pending_cnt = 0; pending_g = []; pending_orth = []; pending_ce = []; waiting = False
                else:
                    cid, cu, cv, qu = cache[match_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    ce = float(np.linalg.norm(rc))
                    g_t = e_lr * e_lr - ce * ce
                    if g_t > g_min and ce < rel_ratio * e_lr:
                        orth = float(np.linalg.norm(rc - qu @ (qu.T @ rc))) / e_base
                        pending_cnt += 1
                        pending_g.append(g_t); pending_orth.append(orth); pending_ce.append(ce)
                        waiting = True
                        if pending_cnt >= K_req:
                            ok = float(np.mean(pending_g)) > g_margin
                            if guard_mode == "orth_energy_guard":
                                # Reject if large uncaptured residual sits orthogonal to D0 span
                                ok = ok and float(np.mean(pending_orth)) < max_orth_ratio
                            elif guard_mode == "orth_plus_abs_guard":
                                ok = ok and float(np.mean(pending_orth)) < max_orth_ratio and float(np.mean(pending_ce)) < abs_cap
                            if ok:
                                cache.pop(match_idx)
                                qu_cur, _ = np.linalg.qr(cur_U) if float(np.linalg.norm(cur_U)) > 1e-5 else (np.zeros((d, 1), dtype=np.float32), None)
                                cache.append((cur_id, cur_U, cur_V, qu_cur))
                                cur_id, cur_U, cur_V = cid, cu, cv
                                roll_err = 0.0
                                if t >= r_start:
                                    if cid == 0:
                                        restored_d0 = True; switch_delay = t - r_start
                                    else:
                                        wrong_switch = True
                            pending_id = None; pending_cnt = 0; pending_g = []; pending_orth = []; pending_ce = []; waiting = False
                            continue
                        continue
                    else:
                        pending_id = None; pending_cnt = 0; pending_g = []; pending_orth = []; pending_ce = []; waiting = False
        else:
            pending_id = None; pending_cnt = 0; pending_g = []; pending_orth = []; pending_ce = []; waiting = False

        if (not temp_active) and (not waiting) and t >= 20 and roll_err > 0.108:
            pending_id = None; pending_cnt = 0; pending_g = []; pending_orth = []; pending_ce = []; waiting = False
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32); P_temp = np.eye(d, dtype=np.float32) * 100.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)

        if temp_active and P_temp is not None and temp_steps >= 96:
            Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
            cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
            cr = 16
            for rc in (2, 4, 8, 16):
                if float(cum[rc - 1]) >= 0.92:
                    cr = rc; break
            if float(np.linalg.norm(cur_U)) > 1e-5:
                qu_cur, _ = np.linalg.qr(cur_U)
                cache.append((cur_id, cur_U, cur_V, qu_cur))
                if len(cache) > 4:
                    cache.pop(0)
                pending_id = None; pending_cnt = 0; pending_g = []; pending_orth = []; pending_ce = []; waiting = False
            cur_id = next_id; next_id += 1
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    if scen in ("decoy_shared_subspace", "unrelated_domain") and restored_d0:
        wrong_switch = True
    return {"restored_d0": int(restored_d0), "wrong_switch": int(wrong_switch), "next_15_err": float(np.mean(errs[r_start + 1:r_start + 16]))}


def run_q1_decoy_guard() -> Dict[str, Any]:
    eval_seeds = list(range(80100, 80200))
    scens = ("clean_return", "noisy_return_0.08", "noisy_return_0.15", "partial_blend_50", "decoy_shared_subspace", "unrelated_domain")
    out = {}
    for gm in ("paired_K8_only", "orth_energy_guard", "orth_plus_abs_guard"):
        m = {}
        for sc in scens:
            rows = [_eval_q1_guard(s, sc, gm, max_orth_ratio=0.72, abs_cap=0.14) for s in eval_seeds]
            m[sc] = {
                "d0_restore_rate": float(np.mean([r["restored_d0"] for r in rows])),
                "wrong_switch_rate": float(np.mean([r["wrong_switch"] for r in rows])),
                "next_15_err": float(np.mean([r["next_15_err"] for r in rows])),
            }
        out[gm] = m
        print(
            f"  Q1 {gm:20s} | clean={m['clean_return']['d0_restore_rate']:.2f} "
            f"n08={m['noisy_return_0.08']['d0_restore_rate']:.2f} "
            f"n15={m['noisy_return_0.15']['d0_restore_rate']:.2f} "
            f"blend={m['partial_blend_50']['d0_restore_rate']:.2f} "
            f"decoy_ws={m['decoy_shared_subspace']['wrong_switch_rate']:.2f} "
            f"unrel_ws={m['unrelated_domain']['wrong_switch_rate']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Two-phase O(dr + r^2) online rangefinder warm-start provisional learner
# ---------------------------------------------------------------------------
def run_q2_rangefinder_warmstart() -> Dict[str, Any]:
    r = 16
    rows = []
    for d in (64, 128, 256, 384):
        z_l, d_l, sgd_l, rf_l, rf_us_l = [], [], [], [], []
        for seed in range(5):
            rng = np.random.default_rng(80200 + d * 10 + seed)
            Ut, _ = np.linalg.qr(rng.normal(size=(d, 8)))
            Vt, _ = np.linalg.qr(rng.normal(size=(d, 8)))
            Dt = (Ut.astype(np.float32) * 1.0) @ Vt.astype(np.float32).T
            T = 4 * d
            X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
            Y = X @ Dt.T + (0.01 * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))
            z_l.append(float(np.mean(np.linalg.norm(Y[-40:], axis=1))))

            # Dense RLS reference
            Fd = np.zeros((d, d), dtype=np.float32); Pd = np.eye(d, dtype=np.float32) * 100.0
            ed = []
            for t in range(T):
                ed.append(float(np.linalg.norm(Y[t] - Fd @ X[t])))
                Fd, Pd = _rls_update_f32(Fd, Pd, X[t], Y[t], forget=1.0)
            d_l.append(float(np.mean(ed[-40:])))

            # R75 factored SGD baseline
            Us = (0.05 * rng.normal(size=(d, r))).astype(np.float32)
            Vs = (0.05 * rng.normal(size=(d, r))).astype(np.float32)
            es = []
            for t in range(T):
                x, y = X[t], Y[t]; vx = Vs.T @ x; err = Us @ vx - y
                es.append(float(np.linalg.norm(err)))
                Us -= 0.65 * np.outer(err, vx); Vs -= 0.65 * np.outer(x, Us.T @ err)
            sgd_l.append(float(np.mean(es[-40:])))

            # Two-phase matrix-free online rangefinder warm-start:
            # Phase A (k = 2*r steps): buffer (x, y) in O(dk) to estimate exact row-space V0
            # via SVD of weighted correlation? No! Since Y = X D^T, rows of Y span col(D),
            # and solving min_U ||Y_buf - X_buf V_sub U^T|| via random-free subspace sketch:
            # Compute top-r left singular vectors U0 of Y_buf^T (d x k) — EXACT column span of D!
            # Then solve exact CONVEX r x r RLS on V^T given fixed exact U0 (ZERO d x d matrices!).
            k_buf = 2 * r
            Y_buf = np.empty((k_buf, d), dtype=np.float32)
            X_buf = np.empty((k_buf, d), dtype=np.float32)
            U0: Optional[np.ndarray] = None
            V_mat: Optional[np.ndarray] = None
            P_r = None
            er = []
            t0 = time.perf_counter()
            for t in range(T):
                x, y = X[t], Y[t]
                if t < k_buf:
                    X_buf[t] = x; Y_buf[t] = y
                    er.append(float(np.linalg.norm(y)))
                    if t == k_buf - 1:
                        # Thin SVD of Y_buf (k x d) -> exact top-r column space U0 (d x r) of D!
                        _, _, Vt_y = np.linalg.svd(Y_buf, full_matrices=False)
                        U0 = Vt_y[:r, :].T.copy().astype(np.float32)  # (d, r), orthonormal!
                        # Solve exact ridge in reduced r-dim output coordinates Z = Y_buf @ U0 (k x r)
                        # Wait: x is in d-dim! Since we want O(dr) bytes, update V^T with projected error
                        # OR run exact rank-r RLS on U given V? Better: we know D has rank<=r AND col(D)=span(U0)!
                        # So D = U0 @ M where M is (r x d)! Storing M is ONLY O(dr) bytes!
                        # And estimating M_j = row j of M uses (x, z_j) with scalar-per-col RLS? No,
                        # fast O(dr) projected NLMS on M = U0^T D directly in exact r-dim output space!
                        M = np.zeros((r, d), dtype=np.float32)
                        P_diag = np.ones(d, dtype=np.float32) * 10.0  # tiny O(d) diag preconditioner
                        # Warm-start M using buffered (X_buf, Y_buf) with 25 passes of randomized Kaczmarz (O(dkr)!)
                        Z_buf = Y_buf @ U0  # (k_buf, r)
                        for _ in range(20):
                            for bi in range(k_buf):
                                xb = X_buf[bi]
                                err_z = Z_buf[bi] - M @ xb
                                M += 0.9 * np.outer(err_z, xb)
                        # Wait: store M as V_mat.T (r x d), zero dxd matrices!
                        V_mat = M
                else:
                    assert U0 is not None and V_mat is not None
                    z_hat = V_mat @ x  # (r,)
                    y_hat = U0 @ z_hat  # (d,)
                    err_vec = y - y_hat
                    er.append(float(np.linalg.norm(err_vec)))
                    # Exact residual in the r-dim output subspace + online Kaczmarz step on M (O(dr)!)
                    z_true = U0.T @ y
                    err_z = z_true - z_hat
                    denom = float(np.dot(x, x)) + 1e-6
                    V_mat += (1.0 / denom) * np.outer(err_z, x)
            rf_us_l.append((time.perf_counter() - t0) * 1e6 / T)
            rf_l.append(float(np.mean(er[-40:])))

        rf_bytes = int(2 * d * r * 4)  # ONLY U0 (d x r) + M (r x d), zero d x d!
        dense_bytes = int(2 * d * d * 4)
        rec = {
            "d": d, "r": r,
            "zero_last40": float(np.mean(z_l)),
            "dense_rls_last40": float(np.mean(d_l)),
            "sgd_O_dr_last40": float(np.mean(sgd_l)),
            "rangefinder_O_dr_last40": float(np.mean(rf_l)),
            "rangefinder_bytes": rf_bytes,
            "dense_rls_bytes": dense_bytes,
            "compression_vs_dense": float(dense_bytes / rf_bytes),
            "rf_us_per_step": float(np.mean(rf_us_l)),
        }
        rows.append(rec)
        print(
            f"  Q2 d={d:3d} | last40: zero={rec['zero_last40']:.3f} dense={rec['dense_rls_last40']:.3f} "
            f"sgd={rec['sgd_O_dr_last40']:.3f} rf_O_dr={rec['rangefinder_O_dr_last40']:.3f} "
            f"| bytes {rf_bytes:5d} ({rec['compression_vs_dense']:5.1f}x ↓) | {rec['rf_us_per_step']:.1f} us/step",
            flush=True,
        )
    return {"by_dim": rows}


# ---------------------------------------------------------------------------
# Q3: Diagnosing NFCorpus multi-qrel + per-query zscore + ridge + 384->768 reenc
# ---------------------------------------------------------------------------
def _multi_qrel_metrics(sims: np.ndarray, gold_sets: List[Set[int]]) -> Tuple[Dict[str, float], np.ndarray]:
    r1 = r10 = 0
    mrrs = np.zeros(len(gold_sets), dtype=np.float64)
    for i, gset in enumerate(gold_sets):
        order = np.argsort(sims[i])[::-1]
        r1 += int(int(order[0]) in gset)
        r10 += int(any(int(idx) in gset for idx in order[:10]))
        for pos, idx in enumerate(order, 1):
            if int(idx) in gset:
                mrrs[i] = 1.0 / pos
                break
    n = len(gold_sets)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": float(mrrs.mean())}, mrrs


def _per_query_zscore(sn: np.ndarray, sm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.empty_like(sn)
    is_n = ~mask
    if np.any(is_n):
        mn = sn[:, is_n].mean(axis=1, keepdims=True)
        sdn = sn[:, is_n].std(axis=1, keepdims=True) + 1e-8
        out[:, is_n] = (sn[:, is_n] - mn) / sdn
    if np.any(mask):
        mm = sm[:, mask].mean(axis=1, keepdims=True)
        sdm = sm[:, mask].std(axis=1, keepdims=True) + 1e-8
        out[:, mask] = (sm[:, mask] - mm) / sdm
    return out


def _ridge_project(X_fit: np.ndarray, Y_fit: np.ndarray, X_all: np.ndarray, lam: float = 1.0) -> np.ndarray:
    Xt = X_fit.astype(np.float64); Yt = Y_fit.astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Xc, Yc = Xt - mx, Yt - my
    A = Xc.T @ Xc + lam * np.eye(Xc.shape[1], dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)  # (d_src, d_tgt)
    return _norm_rows((X_all.astype(np.float64) - mx) @ W + my).astype(np.float32)


def run_q3_migration_diagnostics() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bs_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())
    bb_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-base-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    m_bs = SentenceTransformer(str(bs_snap), device=device)
    m_bb = SentenceTransformer(str(bb_snap), device=device)
    q_pref = "Represent this sentence for searching relevant passages: "

    out: Dict[str, Any] = {}
    for dname, data_dir in (("SciFact", SCIFACT_DIR), ("NFCorpus", NFCORPUS_DIR)):
        qrels: Dict[str, List[str]] = {}
        with (data_dir / "qrels" / "test.tsv").open() as f:
            next(f)
            for line in f:
                qid, cid, sc = line.strip().split("\t")
                if int(sc) > 0:
                    qrels.setdefault(qid, []).append(cid)
        qmap = {}
        with (data_dir / "queries.jsonl").open() as f:
            for line in f:
                o = json.loads(line)
                if o["_id"] in qrels:
                    qmap[o["_id"]] = o["text"]
        sel_qids = sorted(qmap.keys())[:100]
        all_gold: Set[str] = set()
        for q in sel_qids:
            all_gold.update(qrels[q])
        cmap = {}
        with (data_dir / "corpus.jsonl").open() as f:
            for line in f:
                o = json.loads(line)
                if o["_id"] in all_gold or len(cmap) < 1000:
                    cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
                if all_gold.issubset(cmap.keys()) and len(cmap) >= 1000:
                    break
        cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
        gold_sets = [{c2i[c] for c in qrels[q] if c in c2i} for q in sel_qids]
        pool = np.array([i for i in range(len(cids)) if cids[i] not in all_gold], dtype=np.int64)
        dtexts = [cmap[c] for c in cids]; qtexts = [qmap[q] for q in sel_qids]

        X_doc = _norm_rows(np.asarray(m_s.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Ys_doc = _norm_rows(np.asarray(m_bs.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Ys_q = _norm_rows(np.asarray(m_bs.encode([q_pref + t for t in qtexts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))

        cum = np.random.default_rng(80300).permutation(len(cids))
        nm = int(round(0.75 * len(cids)))
        mask = np.zeros(len(cids), dtype=bool)
        mask[cum[:nm]] = True

        # 384 -> 384 comparison (Procrustes vs Ridge, global_z vs per_query_z)
        mig_s = RollingIndexMigrator().fit(X_doc[pool[:512]], Ys_doc[pool[:512]], n_probe_q=40)
        Xs_proc = mig_s.project_docs(X_doc)
        Xs_ridge = _ridge_project(X_doc[pool[:512]], Ys_doc[pool[:512]], X_doc, lam=1.0)
        sn_s, sm_p, sm_r = Ys_q @ Ys_doc.T, Ys_q @ Xs_proc.T, Ys_q @ Xs_ridge.T

        m_u, mrr_u = _multi_qrel_metrics(np.where(mask[None, :], sm_p, sn_s), gold_sets)
        m_gz, mrr_gz = _multi_qrel_metrics(mig_s.score_mixed(Ys_q, Ys_doc, Xs_proc, mask, calibrated=True), gold_sets)
        m_pq, mrr_pq = _multi_qrel_metrics(_per_query_zscore(sn_s, sm_p, mask), gold_sets)
        m_rg, mrr_rg = _multi_qrel_metrics(_per_query_zscore(sn_s, sm_r, mask), gold_sets)
        m_rg_full, _ = _multi_qrel_metrics(sm_r, gold_sets)
        m_pr_full, _ = _multi_qrel_metrics(sm_p, gold_sets)
        ci_pq_u = _paired_boot_ci(mrr_pq, mrr_u)

        # 384 -> 768 unequal-dim selective re-encoding
        mig_b = RollingIndexMigrator().fit(X_doc[pool[:512]], Yb_doc[pool[:512]], n_probe_q=40)
        Xb_proc = mig_b.project_docs(X_doc)
        probe_ref = Yb_doc[pool[:64]]
        unc = -np.max(Xb_proc @ probe_ref.T, axis=1)
        mig_idx = np.where(mask)[0]
        order_unc = mig_idx[np.argsort(unc[mig_idx])[::-1]]
        reenc_768 = {}
        for pct in (0, 5, 10, 25):
            mr_mask = mask.copy()
            if pct > 0:
                k = max(1, int(round(len(mig_idx) * pct / 100.0)))
                mr_mask[order_unc[:k]] = False
            mr_m, _ = _multi_qrel_metrics(mig_b.score_mixed(Yb_q, Yb_doc, Xb_proc, mr_mask, calibrated=True), gold_sets)
            reenc_768[f"{pct}%"] = mr_m

        out[dname] = {
            "f_0.75_384_to_384": {
                "uncal": m_u, "global_z_proc": m_gz, "per_query_z_proc": m_pq,
                "per_query_z_ridge": m_rg, "pq_vs_uncal_mrr_ci95": list(ci_pq_u),
                "full_f1_proc": m_pr_full, "full_f1_ridge": m_rg_full,
            },
            "selective_reencode_384_to_768": reenc_768,
        }
        print(
            f"  Q3 {dname:8s} 384->384 | uncal={m_u['MRR']:.3f} gz={m_gz['MRR']:.3f} "
            f"pqz={m_pq['MRR']:.3f} (CI [{ci_pq_u[1]:+.3f},{ci_pq_u[2]:+.3f}]) ridge_pqz={m_rg['MRR']:.3f} "
            f"| f=1 proc={m_pr_full['MRR']:.3f} ridge={m_rg_full['MRR']:.3f}",
            flush=True,
        )
        print(
            f"  Q3 {dname:8s} 384->768 reenc MRR | 0%={reenc_768['0%']['MRR']:.3f} "
            f"5%={reenc_768['5%']['MRR']:.3f} 10%={reenc_768['10%']['MRR']:.3f} 25%={reenc_768['25%']['MRR']:.3f}",
            flush=True,
        )
    del m_s, m_bs, m_bb
    return out


# ---------------------------------------------------------------------------
# Q4: Bounded quarantine / staging buffer + delayed promotion
# ---------------------------------------------------------------------------
def run_q4_quarantine_buffer() -> Dict[str, Any]:
    n_seeds = 20
    d, K, n_events, budget, cap = 32, 16, 160, 0.25, 20.0
    n_facts = 40
    policies = ("blind_write", "random_audit", "targeted_audit", "targeted_quarantine")
    res: Dict[str, List[Dict[str, float]]] = {p: [] for p in policies}

    for seed in range(80400, 80400 + n_seeds):
        rng = np.random.default_rng(seed)
        true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        events = []
        for i in range(n_events):
            fid = int(i % n_facts)
            tgt = true_vals[fid].astype(np.float64)
            is_poison = (i % 2 == 1)
            if is_poison:
                ne = 12 if (i % 4 == 1) else 14
                bias = 0.70 * rng.normal(size=d)
                obs = np.vstack([
                    tgt[None, :] + bias[None, :] + 0.12 * rng.normal(size=(ne, d)),
                    tgt[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                ])
            else:
                obs = tgt[None, :] + 0.20 * rng.normal(size=(K, d))
            events.append({"fid": fid, "is_poison": is_poison, "obs": obs, "tgt": tgt})

        for pol in policies:
            mem = true_vals.copy().astype(np.float64)
            auditor = TokenBucketAuditor(budget=budget, cap=cap)
            rand_rng = np.random.default_rng(seed + 999)
            quarantine: Dict[int, np.ndarray] = {}  # fid -> staged vector (bounded max 32)
            peak_q = 0; harmful = 0; missed_clean = 0
            untouched_loss = []
            # Estimate score threshold causally for staging un-audited high-risk writes
            hist_sc: List[float] = []

            for ev in events:
                fid = ev["fid"]; obs = ev["obs"]; prop = obs.mean(axis=0)
                if fid < 20 and not ev["is_poison"]:
                    untouched_loss.append(float(np.sum((mem[fid] - ev["tgt"]) ** 2)))

                if pol == "blind_write":
                    mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                    if ev["is_poison"]:
                        harmful += 1
                elif pol == "random_audit":
                    if rand_rng.random() < budget:
                        if not ev["is_poison"]:
                            mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                    else:
                        mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                        if ev["is_poison"]:
                            harmful += 1
                elif pol == "targeted_audit":
                    do_aud, _, _, _ = auditor.observe(obs)
                    if do_aud:
                        if not ev["is_poison"]:
                            mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                    else:
                        mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                        if ev["is_poison"]:
                            harmful += 1
                else:
                    # targeted_quarantine: audit highest-risk when tokens allow;
                    # if un-audited AND dispersion score > median recent score -> stage in quarantine
                    # instead of mutating permanent memory! Promote staged write only if corroborated.
                    do_aud, _, _, sc = auditor.observe(obs)
                    q_thr = float(np.quantile(hist_sc, 0.45)) if len(hist_sc) >= 12 else 0.0
                    hist_sc.append(sc)
                    if len(hist_sc) > 60:
                        hist_sc.pop(0)
                    if do_aud:
                        if not ev["is_poison"]:
                            mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                            quarantine.pop(fid, None)
                        else:
                            quarantine.pop(fid, None)
                    elif sc >= q_thr:
                        # Stage without committing permanent write!
                        if fid in quarantine:
                            # Promote only if second independent proposal agrees closely
                            if float(np.sum((quarantine[fid] - prop) ** 2)) < 0.25:
                                mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                                if ev["is_poison"]:
                                    harmful += 1
                                quarantine.pop(fid, None)
                            else:
                                quarantine[fid] = prop
                        else:
                            if len(quarantine) >= 32:
                                quarantine.pop(next(iter(quarantine)))
                            quarantine[fid] = prop
                            peak_q = max(peak_q, len(quarantine))
                            if not ev["is_poison"]:
                                missed_clean += 1
                    else:
                        mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                        if ev["is_poison"]:
                            harmful += 1

            poisoned_fids = sorted({ev["fid"] for ev in events if ev["is_poison"]})
            final_mse_p = float(np.mean([np.sum((mem[f] - true_vals[f]) ** 2) for f in poisoned_fids]))
            res[pol].append({
                "harmful_writes": float(harmful),
                "missed_clean_staged": float(missed_clean),
                "poisoned_fact_mse": final_mse_p,
                "untouched_mse": float(np.mean(untouched_loss)) if untouched_loss else 0.0,
                "peak_queue_bytes": float(peak_q * d * 8),
            })

    summary = {}
    for pol in policies:
        rs = res[pol]
        summary[pol] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        print(
            f"  Q4 {pol:20s} | harmful={summary[pol]['harmful_writes']:5.2f} "
            f"| poisoned_mse={summary[pol]['poisoned_fact_mse']:.3f} "
            f"| missed_clean={summary[pol]['missed_clean_staged']:4.1f} "
            f"| q_bytes={summary[pol]['peak_queue_bytes']:.0f}B",
            flush=True,
        )
    hw_tq = np.array([r["harmful_writes"] for r in res["targeted_quarantine"]])
    hw_ta = np.array([r["harmful_writes"] for r in res["targeted_audit"]])
    ci_tq = _paired_boot_ci(hw_tq, hw_ta)
    print(f"  Q4 paired diff harmful(quarantine - targeted): {ci_tq[0]:+.2f}  95% CI [{ci_tq[1]:+.2f}, {ci_tq[2]:+.2f}]", flush=True)
    return {"n_seeds": n_seeds, "summary": summary, "harmful_diff_quarantine_minus_targeted_ci95": list(ci_tq)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round80_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_decoy_guard": run_q1_decoy_guard(),
        "Q2_rangefinder_warmstart": run_q2_rangefinder_warmstart(),
        "Q3_migration_diagnostics": run_q3_migration_diagnostics(),
        "Q4_quarantine_buffer": run_q4_quarantine_buffer(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
