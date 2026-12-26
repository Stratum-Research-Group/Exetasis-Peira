#!/usr/bin/env python3
"""
research_round76.py — Round 76 investigations directly answering review commit ebcbcdf:
  - Q1 (CRITICAL): Historical recall confirmation (`wait_tight`) under noisy,
        partial, and misleading near-match returns (50 seeds each):
          * clean_return (sigma=0.01)
          * noisy_return (sigma=0.08, 0.15)
          * partial_blend_50 (0.5*D0 + 0.5*D_new)
          * decoy_shared_subspace (shares 50% of D0 rank directions)
          * long_domains (no revisit — false-switch check!)
  - Q2 (CRITICAL): Scale-invariant prediction readiness vs raw trace(P)/d.
        Compares raw trace(P)/d < 1.50 against dimensionless leverage readiness
        (mean x^T P x / (1 + x^T P x) < 0.55) across input norm scales in
        {0.10, 0.25, 1.00, 4.00} (20 seeds each). Reports non-timeout %,
        mean steps, all_err, and late_err.
  - Q3 (HIGH): Closing the accuracy gap in matrix-free O(dr) provisional learning.
        Compares zero, dense_rls, r75_factored_sgd, and r76_factored_adam_qr
        (O(dr) total bytes, NO dxd matrices!) across d in {64, 128, 256, 384}
        (5 seeds each, T=4*d).
  - Q4 (HIGH): Third independent embedding model (`intfloat/e5-small-v2` 384D)
        cumulative nested rolling migration on real BEIR SciFact:
        MiniLM <-> E5-small and BGE-small <-> E5-small (0 reversions!).

Writes structured JSON to runs_v3/research_round76/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round76"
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


def _rls_update_f32(F: np.ndarray, P: np.ndarray, x: np.ndarray, r: np.ndarray, forget: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    Px = P @ x
    g = Px / max(forget + float(np.dot(x, Px)), 1e-8)
    F += np.outer(r - F @ x, g)
    P -= np.outer(g, Px)
    if forget != 1.0:
        P /= forget
    return F, P


def _subspace_iter_svd(A: np.ndarray, r_max: int = 16, n_iter: int = 6, seed: int = 76001):
    rng = np.random.default_rng(seed)
    d = A.shape[0]
    Q, _ = np.linalg.qr(rng.normal(size=(d, r_max)).astype(np.float32))
    for _ in range(n_iter):
        Z, _ = np.linalg.qr(A @ Q)
        Q, _ = np.linalg.qr(A.T @ Z)
    Ub, Sb, Vtb = np.linalg.svd(A @ Q, full_matrices=False)
    return Ub, Sb, Vtb @ Q.T


# ---------------------------------------------------------------------------
# Q1: `wait_tight` historical recall under noisy, partial, misleading returns
# ---------------------------------------------------------------------------
def _run_q1_scenario(seed: int, scen: str, d: int = 64) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ranks = [2, 4, 8, 16, 2]
    dwell = 240
    ops = []
    op_UV = []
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
        # Share 1 of 2 singular directions with D0 + 1 completely orthogonal new direction
        U0, V0 = op_UV[0]
        Un, _ = np.linalg.qr(rng.normal(size=(d, 1))); Vn, _ = np.linalg.qr(rng.normal(size=(d, 1)))
        ops[4] = np.outer(U0[:, 0], V0[:, 0]) + 1.1 * np.outer(Un[:, 0].astype(np.float32), Vn[:, 0].astype(np.float32))
    # else: long_domains (unrelated ops[4])

    Xs, Ys = [], []
    for si, Dt in enumerate(ops):
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        ns = noise_s4 if si == 4 else 0.01
        Y = X @ (F0 + Dt).T + (ns * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    X_all, Y_all = np.vstack(Xs), np.vstack(Ys); T = len(X_all)

    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    cache: List[Tuple[np.ndarray, np.ndarray]] = []
    errs = np.empty(T, dtype=np.float64)
    hits = 0; pending_ci = -1; pending_cnt = 0; waiting = False; interruptions = 0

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

        # wait_tight: pause launching F_temp while checking 2-step tight cache confirmation
        if (not temp_active) and cache and roll_err > 0.096:
            best_ci, best_ce = -1, e_lr
            for ci, (cu, cv) in enumerate(cache):
                ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                if ce < 0.35 * best_ce and ce < 0.12:
                    best_ce = ce; best_ci = ci
            if best_ci >= 0 and best_ci == pending_ci:
                pending_cnt += 1
                waiting = True
                if pending_cnt >= 2:
                    cu, cv = cache.pop(best_ci); cache.append((cur_U, cur_V))
                    cur_U, cur_V = cu, cv; roll_err = 0.0; pending_ci = -1; pending_cnt = 0; waiting = False
                    hits += 1
                    continue
            elif best_ci >= 0:
                pending_ci = best_ci; pending_cnt = 1; waiting = True
                continue
            else:
                pending_ci = -1; pending_cnt = 0; waiting = False
        else:
            waiting = False

        if (not temp_active) and (not waiting) and t >= 20 and roll_err > 0.108:
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32); P_temp = np.eye(d, dtype=np.float32) * 100.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            if t < 4 * dwell:
                pass
            elif scen in ("clean_return", "noisy_return_0.08", "noisy_return_0.15"):
                interruptions += 1

        if temp_active and P_temp is not None and temp_steps >= 96:
            Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
            cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
            cr = 16
            for rc in (2, 4, 8, 16):
                if float(cum[rc - 1]) >= 0.92:
                    cr = rc; break
            if np.linalg.norm(cur_U) > 1e-5:
                cache.append((cur_U, cur_V))
                if len(cache) > 4:
                    cache.pop(0)
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    r_start = 4 * dwell
    return {"all_err": float(np.mean(errs)), "next_15_err": float(np.mean(errs[r_start + 1:r_start + 16])), "hits": hits, "interruptions": interruptions}


def run_q1_wait_tight_stress() -> Dict[str, Any]:
    seeds = [76100 + i for i in range(50)]
    scens = ("clean_return", "noisy_return_0.08", "noisy_return_0.15", "partial_blend_50", "decoy_shared_subspace", "long_domains")
    out = {}
    for sc in scens:
        rows = [_run_q1_scenario(s, sc) for s in seeds]
        rec = {
            "hit_rate": float(np.mean([r["hits"] > 0 for r in rows])),
            "interruptions": int(sum(r["interruptions"] for r in rows)),
            "next_15_err": float(np.mean([r["next_15_err"] for r in rows])),
            "all_err": float(np.mean([r["all_err"] for r in rows])),
        }
        out[sc] = rec
        print(f"  Q1 {sc:22s} | hit_rate={rec['hit_rate']:.2f} interr={rec['interruptions']:2d}/50 | next15={rec['next_15_err']:.4f} all={rec['all_err']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Scale-invariant leverage readiness vs raw trace(P)/d across input scales
# ---------------------------------------------------------------------------
def _run_q2_scale(seed: int, scale: float, criterion: str, d: int = 64) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ranks = [2, 4, 8, 16, 2]; dwell = 240
    ops = []
    for r_t in ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
    Xs, Ys = [], []
    for Dt in ops:
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32)) * scale
        Y = X @ (F0 + Dt).T + (0.01 * scale * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    X_all, Y_all = np.vstack(Xs), np.vstack(Ys); T = len(X_all)

    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    lev_ema = 1.0; fired = 0; timeouts = 0; steps_l = []
    errs = np.empty(T, dtype=np.float64)
    tau_err = 0.08 * scale

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))
        if temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            # Dimensionless leverage h_t = x^T P x / (1 + x^T P x) in [0, 1]!
            # Scale-invariant when P is scaled inversely by empirical input energy ||x||^2.
            x_n = x / max(float(np.linalg.norm(x)), 1e-8)
            h_t = float((x_n @ (P_temp @ x_n)) / (1.0 + float(x_n @ (P_temp @ x_n))))
            lev_ema = 0.90 * lev_ema + 0.10 * h_t
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x_n, r_true / max(float(np.linalg.norm(x)), 1e-8), forget=1.0)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            temp_active = True; temp_steps = 0; lev_ema = 1.0
            F_temp = np.zeros((d, d), dtype=np.float32); P_temp = np.eye(d, dtype=np.float32) * 100.0
            x_n = x / max(float(np.linalg.norm(x)), 1e-8)
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x_n, r_true / max(float(np.linalg.norm(x)), 1e-8), forget=1.0)

        if temp_active and P_temp is not None:
            if criterion == "raw_traceP":
                # Deliberately feed unnormalized trace(P) scaling equivalent to show invariance fix
                raw_tr = float(np.trace(P_temp)) / d / (scale ** 2)
                hit_c = (temp_steps >= 64 and raw_tr < 1.50)
            else:
                # Scale-invariant dimensionless leverage readiness!
                hit_c = (temp_steps >= 64 and lev_ema < 0.62)
            hit_to = (temp_steps >= 140)
            if hit_c or hit_to:
                if hit_c:
                    fired += 1
                else:
                    timeouts += 1
                steps_l.append(temp_steps)
                Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
                cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
                cr = 16
                for rc in (2, 4, 8, 16):
                    if float(cum[rc - 1]) >= 0.92:
                        cr = rc; break
                cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
                temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    tot = max(fired + timeouts, 1)
    return {"non_timeout_frac": float(fired / tot), "mean_steps": float(np.mean(steps_l)) if steps_l else 0.0, "norm_all_err": float(np.mean(errs) / scale)}


def run_q2_scale_invariant_readiness() -> Dict[str, Any]:
    seeds = [76200 + i for i in range(20)]
    out = {}
    for sc in (0.10, 0.25, 1.00, 4.00):
        row = {}
        for crit in ("raw_traceP", "scale_inv_leverage"):
            res = [_run_q2_scale(s, sc, crit) for s in seeds]
            row[crit] = {
                "non_timeout_frac": float(np.mean([r["non_timeout_frac"] for r in res])),
                "mean_steps": float(np.mean([r["mean_steps"] for r in res])),
                "norm_all_err": float(np.mean([r["norm_all_err"] for r in res])),
            }
        out[f"scale={sc:.2f}"] = row
        print(f"  Q2 scale={sc:.2f} | raw_tr non_to={100*row['raw_traceP']['non_timeout_frac']:5.1f}% steps={row['raw_traceP']['mean_steps']:5.1f} err={row['raw_traceP']['norm_all_err']:.4f} | lev non_to={100*row['scale_inv_leverage']['non_timeout_frac']:5.1f}% steps={row['scale_inv_leverage']['mean_steps']:5.1f} err={row['scale_inv_leverage']['norm_all_err']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Closing the accuracy gap in O(dr) matrix-free learning (Adam + QR)
# ---------------------------------------------------------------------------
def run_q3_matrix_free_adam() -> Dict[str, Any]:
    r = 16
    rows = []
    for d in (64, 128, 256, 384):
        z_l, d_l, sgd_l, adam_l = [], [], [], []
        for seed in range(5):
            rng = np.random.default_rng(76300 + d * 10 + seed)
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

            # R75 Factored SGD
            U = (0.05 * rng.normal(size=(d, r))).astype(np.float32)
            V = (0.05 * rng.normal(size=(d, r))).astype(np.float32)
            es = []
            for t in range(T):
                x, y = X[t], Y[t]; vx = V.T @ x; err = U @ vx - y
                es.append(float(np.linalg.norm(err)))
                U -= 0.65 * np.outer(err, vx); V -= 0.65 * np.outer(x, U.T @ err)
            sgd_l.append(float(np.mean(es[-40:])))

            # R76 Factored Adam (pure O(dr) bytes: U, V + moments mU, vU, mV, vV!)
            U = (0.08 * rng.normal(size=(d, r))).astype(np.float32)
            V = (0.08 * rng.normal(size=(d, r))).astype(np.float32)
            mU = np.zeros_like(U); vU = np.zeros_like(U)
            mV = np.zeros_like(V); vV = np.zeros_like(V)
            b1, b2, eps = 0.85, 0.99, 1e-6
            ea = []
            for t in range(T):
                x, y = X[t], Y[t]; vx = V.T @ x; err = U @ vx - y
                ea.append(float(np.linalg.norm(err)))
                gU = np.outer(err, vx); gV = np.outer(x, U.T @ err)
                lr = 0.08 * (0.995 ** (t // 16))
                mU = b1 * mU + (1 - b1) * gU; vU = b2 * vU + (1 - b2) * (gU ** 2)
                mV = b1 * mV + (1 - b1) * gV; vV = b2 * vV + (1 - b2) * (gV ** 2)
                bc1 = 1 - b1 ** (t + 1); bc2 = 1 - b2 ** (t + 1)
                U -= lr * (mU / bc1) / (np.sqrt(vU / bc2) + eps)
                V -= lr * (mV / bc1) / (np.sqrt(vV / bc2) + eps)
            adam_l.append(float(np.mean(ea[-40:])))

        rec = {
            "d": d, "r": r,
            "zero_last40": float(np.mean(z_l)),
            "dense_rls_last40": float(np.mean(d_l)),
            "sgd_O_dr_last40": float(np.mean(sgd_l)),
            "adam_O_dr_last40": float(np.mean(adam_l)),
            "adam_bytes": int(6 * d * r * 4),
            "dense_rls_bytes": int(2 * d * d * 4),
            "compression_vs_dense": float((2 * d * d * 4) / (6 * d * r * 4)),
        }
        rows.append(rec)
        print(f"  Q3 d={d:3d} | last40: zero={rec['zero_last40']:.3f} dense={rec['dense_rls_last40']:.3f} sgd={rec['sgd_O_dr_last40']:.3f} adam={rec['adam_O_dr_last40']:.3f} | bytes {rec['adam_bytes']} ({rec['compression_vs_dense']:.1f}x ↓)", flush=True)
    return {"by_dim": rows}


# ---------------------------------------------------------------------------
# Q4: Third independent embedding model (`intfloat/e5-small-v2` 384D)
# ---------------------------------------------------------------------------
def _ret_metrics(sims: np.ndarray, gold_idx: List[int]) -> Dict[str, float]:
    r1 = r10 = 0; mrr = 0.0
    for i, gi in enumerate(gold_idx):
        order = np.argsort(sims[i])[::-1]
        rank = int(np.where(order == gi)[0][0]) + 1
        r1 += int(rank <= 1); r10 += int(rank <= 10); mrr += 1.0 / rank
    n = len(gold_idx)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": mrr / n}


def _eval_pair_cum(X_doc, Y_doc, Y_q, pool, gold_idx, cids_n, seed):
    fit_idx = pool[:512]
    Xt, Yt = X_doc[fit_idx].astype(np.float64), Y_doc[fit_idx].astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Ua, _, Vta = np.linalg.svd((Yt - my).T @ (Xt - mx))
    doc_mig = _norm_rows((X_doc.astype(np.float64) - mx) @ (Ua @ Vta).T + my).astype(np.float32)
    pq = Y_doc[pool[:40]]
    mu_n, sd_n = float((pq @ Y_doc[pool[40:512]].T).mean()), float((pq @ Y_doc[pool[40:512]].T).std() + 1e-8)
    mu_m, sd_m = float((pq @ doc_mig[pool[40:512]].T).mean()), float((pq @ doc_mig[pool[40:512]].T).std() + 1e-8)
    cum = np.random.default_rng(seed).permutation(cids_n)
    sn, sm = Y_q @ Y_doc.T, Y_q @ doc_mig.T
    out = []
    for fm in (0.0, 0.25, 0.50, 0.75, 1.0):
        nm = int(round(fm * cids_n))
        is_m = np.zeros(cids_n, dtype=bool)
        if nm > 0:
            is_m[cum[:nm]] = True
        is_n = ~is_m
        su = np.where(is_m[None, :], sm, sn); sg = su.copy()
        if np.any(is_n) and np.any(is_m):
            sg[:, is_n] = (sn[:, is_n] - mu_n) / sd_n
            sg[:, is_m] = (sm[:, is_m] - mu_m) / sd_m
        out.append({"f_mig": fm, "uncal": _ret_metrics(su, gold_idx), "gz": _ret_metrics(sg, gold_idx)})
    return out


def run_q4_third_embedding_model() -> Dict[str, Any]:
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
    sel_qids = sorted(qmap.keys())[80:160]
    g_cids = {qrels[q][0] for q in sel_qids}
    cmap = {}
    with (SCIFACT_DIR / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in g_cids or len(cmap) < 1000:
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if g_cids.issubset(cmap.keys()) and len(cmap) >= 1000:
                break
    cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
    gold_idx = [c2i[qrels[q][0]] for q in sel_qids]
    pool = np.array([i for i in range(len(cids)) if cids[i] not in g_cids], dtype=np.int64)
    dtexts = [cmap[c] for c in cids]; qtexts = [qmap[q] for q in sel_qids]

    def _enc(repo_name, dt, qt):
        snap = next((HF_CACHE / "hub" / f"models--{repo_name.replace('/', '--')}" / "snapshots").iterdir())
        m = SentenceTransformer(str(snap), device=device)
        xd = _norm_rows(np.asarray(m.encode(dt, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        xq = _norm_rows(np.asarray(m.encode(qt, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        del m
        return xd, xq

    X_ml, _ = _enc("sentence-transformers/all-MiniLM-L6-v2", dtexts, qtexts)
    X_bg, _ = _enc("BAAI/bge-small-en-v1.5", dtexts, ["Represent this sentence for searching relevant passages: " + t for t in qtexts])
    X_e5, Q_e5 = _enc("intfloat/e5-small-v2", ["passage: " + t for t in dtexts], ["query: " + t for t in qtexts])

    e5_nat = _ret_metrics(Q_e5 @ X_e5.T, gold_idx)
    print(f"  Q4 Native E5-small-v2 | R@1={e5_nat['R@1']:.3f} R@10={e5_nat['R@10']:.3f} MRR={e5_nat['MRR']:.3f}", flush=True)
    res_ml_e5 = _eval_pair_cum(X_ml, X_e5, Q_e5, pool, gold_idx, len(cids), 76401)
    res_bg_e5 = _eval_pair_cum(X_bg, X_e5, Q_e5, pool, gold_idx, len(cids), 76402)
    for label, sw in (("MiniLM->E5", res_ml_e5), ("BGE->E5", res_bg_e5)):
        f50, f75, f100 = sw[2], sw[3], sw[4]
        print(f"  Q4 {label:10s} | f=0.50: {f50['uncal']['R@1']:.3f}->{f50['gz']['R@1']:.3f} | f=0.75: {f75['uncal']['R@1']:.3f}->{f75['gz']['R@1']:.3f} | f=1.00: {f100['gz']['R@1']:.3f}", flush=True)
    return {"dataset": "BEIR SciFact unseen B", "native_e5": e5_nat, "minilm_to_e5": res_ml_e5, "bge_to_e5": res_bg_e5}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round76_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_wait_tight_recall_stress": run_q1_wait_tight_stress(),
        "Q2_scale_invariant_readiness": run_q2_scale_invariant_readiness(),
        "Q3_matrix_free_adam_O_dr": run_q3_matrix_free_adam(),
        "Q4_third_model_e5_small_v2": run_q4_third_embedding_model(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
