#!/usr/bin/env python3
"""
research_round79.py — Round 79 directly answering review commit 7ae55da:
  - Q1 (CRITICAL): Consecutive paired-loss recall confirmation
        g_t = ||y_t - y_active||^2 - ||y_t - y_cache||^2
        with frozen candidate identity after nomination, evaluated across
        K in {2, 4, 8} consecutive steps. Margins tuned on separate seeds
        (79100..79119) and frozen on 100 fresh paired streams (79200..79299)
        across clean, noisy 0.08/0.15, half blend, decoy, and unrelated.
        Tracks exact D0 identity restores, wrong switches, delay, and next-15 L2.
  - Q2 (CRITICAL): Dimension-aware autonomous learning & promotion
        d in {64, 128, 256, 384} (5 seeds each) on noiseless rank-16 projections:
        compares fixed 140-step cap vs proportional 2*d cap, plus short-domain
        control (dwell=80). Logs trigger, occupied rank, held-out error
        before/after promotion, latency, and separate byte breakdown
        (F0, cache, temporaries, svd_workspace, total).
  - Q3 (HIGH): Robust migration calibration & selective re-encoding
        BEIR SciFact & NFCorpus using ALL relevant documents per query,
        disjoint calibration/eval, paired bootstrap 95% CI on MRR gain, and
        selective re-encoding of the most uncertain 5%, 10%, 25% of migrated docs.
  - Q4 (HIGH): Connected evidence auditing & permanent memory protection
        One timestamped stream connecting retrieval, auditing, delayed evidence,
        provisional learning, and permanent writes at 25% budget (20 seeds):
        compares blind_write, random_audit, and targeted_audit with paired
        95% CI on harmful_writes(targeted) - harmful_writes(random).

Writes runs_v3/research_round79/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

from manifold_v1 import (
    AdaptiveManifoldOperator,
    RollingIndexMigrator,
    TokenBucketAuditor,
    _norm_rows,
    _rls_update_f32,
    _subspace_iter_svd,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round79"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 79999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = diff[idx].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Paired-loss consecutive confirmation (100 fresh paired streams)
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
    # else unrelated_domain

    Xs, Ys = [], []
    for si, Dt in enumerate(ops):
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        ns = noise_s4 if si == 4 else 0.01
        Y = X @ (F0 + Dt).T + (ns * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    return F0, np.vstack(Xs), np.vstack(Ys), dwell


def _eval_paired_loss_stream(
    seed: int,
    scen: str,
    K_req: int,
    g_margin: float,
    g_min_step: float,
    rel_err_ratio: float = 0.65,
    mode: str = "paired_loss",
) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_q1_stream(seed, scen)
    d = F0.shape[0]
    T = len(X_all)
    cur_U = np.zeros((d, 2), dtype=np.float32)
    cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1
    next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray]] = []
    roll_err = 0.0
    temp_active = False
    F_temp = None; P_temp = None; temp_steps = 0
    pending_id: Optional[int] = None
    pending_cnt = 0
    pending_g: List[float] = []
    waiting = False
    errs = np.empty(T, dtype=np.float64)
    r_start = 4 * dwell
    restored_d0 = False
    wrong_switch = False
    switch_delay: Optional[int] = None

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x
        r_true = y - base
        y_lr = base + cur_U @ (cur_V.T @ x)
        e_lr = float(np.linalg.norm(y - y_lr))
        if temp_active and F_temp is not None:
            y_hat = base + F_temp @ x
            e = float(np.linalg.norm(y - y_hat))
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and cache and roll_err > 0.096:
            if mode == "fixed_0.12":
                best_ci, best_ce = -1, e_lr
                for ci, (cid, cu, cv) in enumerate(cache):
                    ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                    if ce < 0.35 * best_ce and ce < 0.12:
                        best_ce = ce; best_ci = ci
                if best_ci >= 0 and pending_id == cache[best_ci][0]:
                    pending_cnt += 1; waiting = True
                    if pending_cnt >= K_req:
                        cid, cu, cv = cache.pop(best_ci)
                        cache.append((cur_id, cur_U, cur_V))
                        cur_id, cur_U, cur_V = cid, cu, cv
                        roll_err = 0.0; pending_id = None; pending_cnt = 0; waiting = False
                        if t >= r_start:
                            if cid == 0:
                                restored_d0 = True
                                switch_delay = t - r_start
                            else:
                                wrong_switch = True
                        continue
                elif best_ci >= 0:
                    pending_id = cache[best_ci][0]; pending_cnt = 1; waiting = True
                    continue
                else:
                    pending_id = None; pending_cnt = 0; waiting = False
            else:
                # Paired-loss confirmation with frozen nominated candidate identity
                if pending_id is None:
                    best_idx, best_g = -1, g_min_step
                    e_lr2 = e_lr * e_lr
                    for ci, (cid, cu, cv) in enumerate(cache):
                        ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                        g_t = e_lr2 - ce * ce
                        if g_t > best_g and ce < rel_err_ratio * e_lr:
                            best_g = g_t; best_idx = ci
                    if best_idx >= 0:
                        pending_id = cache[best_idx][0]
                        pending_cnt = 1
                        pending_g = [best_g]
                        waiting = True
                        continue
                    else:
                        waiting = False
                else:
                    # Evaluate ONLY the frozen nominated candidate
                    match_idx = -1
                    for ci, (cid, cu, cv) in enumerate(cache):
                        if cid == pending_id:
                            match_idx = ci; break
                    if match_idx < 0:
                        pending_id = None; pending_cnt = 0; pending_g = []; waiting = False
                    else:
                        cid, cu, cv = cache[match_idx]
                        ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                        g_t = e_lr * e_lr - ce * ce
                        if g_t > g_min_step and ce < rel_err_ratio * e_lr:
                            pending_cnt += 1
                            pending_g.append(g_t)
                            waiting = True
                            if pending_cnt >= K_req:
                                if float(np.mean(pending_g)) > g_margin:
                                    cache.pop(match_idx)
                                    cache.append((cur_id, cur_U, cur_V))
                                    cur_id, cur_U, cur_V = cid, cu, cv
                                    roll_err = 0.0
                                    if t >= r_start:
                                        if cid == 0:
                                            restored_d0 = True
                                            switch_delay = t - r_start
                                        else:
                                            wrong_switch = True
                                pending_id = None; pending_cnt = 0; pending_g = []; waiting = False
                                continue
                            continue
                        else:
                            pending_id = None; pending_cnt = 0; pending_g = []; waiting = False
        else:
            pending_id = None; pending_cnt = 0; pending_g = []; waiting = False

        if (not temp_active) and (not waiting) and t >= 20 and roll_err > 0.108:
            pending_id = None; pending_cnt = 0; pending_g = []; waiting = False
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
            if np.linalg.norm(cur_U) > 1e-5:
                cache.append((cur_id, cur_U, cur_V))
                if len(cache) > 4:
                    cache.pop(0)
                pending_id = None; pending_cnt = 0; pending_g = []; waiting = False
            cur_id = next_id; next_id += 1
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    # For decoy/unrelated, any D0 switch in final segment is a wrong switch
    if scen in ("decoy_shared_subspace", "unrelated_domain") and restored_d0:
        wrong_switch = True
    return {
        "restored_d0": int(restored_d0),
        "wrong_switch": int(wrong_switch),
        "delay": float(switch_delay) if switch_delay is not None else float("nan"),
        "next_15_err": float(np.mean(errs[r_start + 1:r_start + 16])),
    }


def run_q1_paired_loss_confirmation() -> Dict[str, Any]:
    # Tune margins on separate seeds 79100..79119 (aim: >=90% recall @ 0.08, <=5% decoy)
    tune_seeds = list(range(79100, 79120))
    eval_seeds = list(range(79200, 79300))
    scens = ("clean_return", "noisy_return_0.08", "noisy_return_0.15", "partial_blend_50", "decoy_shared_subspace", "unrelated_domain")

    grid = [
        (0.015, 0.008, 0.55),
        (0.020, 0.010, 0.50),
        (0.025, 0.012, 0.50),
        (0.030, 0.015, 0.45),
    ]
    best_cfg = grid[0]
    best_score = -1e9
    for gm, gms, rr in grid:
        n08 = np.mean([_eval_paired_loss_stream(s, "noisy_return_0.08", 4, gm, gms, rr)["restored_d0"] for s in tune_seeds])
        dec = np.mean([_eval_paired_loss_stream(s, "decoy_shared_subspace", 4, gm, gms, rr)["wrong_switch"] for s in tune_seeds])
        score = n08 - 3.0 * dec
        if score > best_score:
            best_score = score
            best_cfg = (gm, gms, rr)
    gm, gms, rr = best_cfg
    print(f"  Q1 tuned on 20 separate seeds: g_margin={gm}, g_min_step={gms}, rel_err_ratio={rr}", flush=True)

    results: Dict[str, Any] = {"tuned_margin": {"g_margin": gm, "g_min_step": gms, "rel_err_ratio": rr}, "methods": {}}
    configs = [
        ("fixed_0.12_K2", "fixed_0.12", 2),
        ("paired_loss_K2", "paired_loss", 2),
        ("paired_loss_K4", "paired_loss", 4),
        ("paired_loss_K8", "paired_loss", 8),
    ]
    for mname, mode, K_req in configs:
        m_out = {}
        for sc in scens:
            rows = [_eval_paired_loss_stream(s, sc, K_req, gm, gms, rr, mode=mode) for s in eval_seeds]
            delays = [r["delay"] for r in rows if math.isfinite(r["delay"])]
            rec = {
                "d0_restore_rate": float(np.mean([r["restored_d0"] for r in rows])),
                "wrong_switch_rate": float(np.mean([r["wrong_switch"] for r in rows])),
                "mean_delay": float(np.mean(delays)) if delays else None,
                "next_15_err": float(np.mean([r["next_15_err"] for r in rows])),
            }
            m_out[sc] = rec
        results["methods"][mname] = m_out
        print(
            f"  Q1 {mname:15s} | clean={m_out['clean_return']['d0_restore_rate']:.2f} "
            f"n08={m_out['noisy_return_0.08']['d0_restore_rate']:.2f} "
            f"n15={m_out['noisy_return_0.15']['d0_restore_rate']:.2f} "
            f"blend={m_out['partial_blend_50']['d0_restore_rate']:.2f} "
            f"decoy_ws={m_out['decoy_shared_subspace']['wrong_switch_rate']:.2f} "
            f"unrel_ws={m_out['unrelated_domain']['wrong_switch_rate']:.2f}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Q2: Dimension-aware autonomous learning & promotion
# ---------------------------------------------------------------------------
def run_q2_dimension_aware_promotion() -> Dict[str, Any]:
    rows = []
    for d in (64, 128, 256, 384):
        for cap_mode in ("fixed_140", "prop_2d"):
            max_steps = 140 if cap_mode == "fixed_140" else max(140, 2 * d)
            lev_hits = 0
            ranks_l, pre_l, post_l, us_l = [], [], [], []
            peak_bds = []
            for seed in range(5):
                rng = np.random.default_rng(79300 + d * 10 + seed)
                F0 = np.zeros((d, d), dtype=np.float32)
                U, _ = np.linalg.qr(rng.normal(size=(d, 16)))
                V, _ = np.linalg.qr(rng.normal(size=(d, 16)))
                Dt = (U.astype(np.float32) @ V.astype(np.float32).T)
                T_len = max_steps + 64
                X = _norm_rows(rng.normal(size=(T_len, d)).astype(np.float32))
                Y = X @ Dt.T
                X_ho = _norm_rows(rng.normal(size=(64, d)).astype(np.float32))
                Y_ho = X_ho @ Dt.T

                op = AdaptiveManifoldOperator(
                    F0=F0,
                    rank_grid=(2, 4, 8, 16),
                    max_temp_steps=max_steps,
                    min_temp_steps=64,
                    seed=79300 + seed,
                )
                pre_err = float(np.mean(np.linalg.norm(Y_ho - X_ho @ F0.T, axis=1)))
                t0 = time.perf_counter()
                bd_peak = None
                for t in range(T_len):
                    op.step(X[t], Y[t])
                    if op.temp_active and bd_peak is None:
                        bd_peak = op.byte_breakdown()
                    if op.promotions_by_leverage + op.promotions_by_timeout >= 1:
                        break
                us_l.append((time.perf_counter() - t0) * 1e6 / (t + 1))
                post_err = float(np.mean(np.linalg.norm(Y_ho - np.array([op.predict(x) for x in X_ho]), axis=1)))
                lev_hits += op.promotions_by_leverage
                ranks_l.append(op.current_rank)
                pre_l.append(pre_err)
                post_l.append(post_err)
                if bd_peak is not None:
                    peak_bds.append(bd_peak)
            rec = {
                "d": d,
                "cap_mode": cap_mode,
                "max_temp_steps": max_steps,
                "leverage_promotions": f"{lev_hits}/5",
                "mean_rank": float(np.mean(ranks_l)),
                "pre_ho_err": float(np.mean(pre_l)),
                "post_ho_err": float(np.mean(post_l)),
                "us_per_step": float(np.mean(us_l)),
                "peak_byte_breakdown": peak_bds[0] if peak_bds else {},
            }
            rows.append(rec)
            b = rec["peak_byte_breakdown"]
            print(
                f"  Q2 d={d:3d} {cap_mode:9s} | lev={rec['leverage_promotions']} rank={rec['mean_rank']:4.1f} "
                f"| ho {rec['pre_ho_err']:.3f}->{rec['post_ho_err']:.3f} | total={b.get('total_bytes', 0):7d}B "
                f"(F0={b.get('F0_bytes', 0)} tmp={b.get('temporaries_bytes', 0)} ws={b.get('svd_workspace_bytes', 0)})",
                flush=True,
            )

    # Short-domain control (dwell=80 at d=128)
    d = 128
    rng = np.random.default_rng(79399)
    U, _ = np.linalg.qr(rng.normal(size=(d, 16)))
    V, _ = np.linalg.qr(rng.normal(size=(d, 16)))
    Dt = U.astype(np.float32) @ V.astype(np.float32).T
    Xs = _norm_rows(rng.normal(size=(80, d)).astype(np.float32))
    Ys = Xs @ Dt.T
    op_short = AdaptiveManifoldOperator(F0=np.zeros((d, d), dtype=np.float32), max_temp_steps=256)
    for t in range(80):
        op_short.step(Xs[t], Ys[t])
    short_ctrl = {
        "d": d,
        "dwell": 80,
        "promoted": bool(op_short.promotions_by_leverage + op_short.promotions_by_timeout > 0),
        "temp_active_at_end": bool(op_short.temp_active),
    }
    return {"sweep": rows, "short_domain_control": short_ctrl}


# ---------------------------------------------------------------------------
# Q3: Multi-qrel BEIR SciFact & NFCorpus + selective re-encoding
# ---------------------------------------------------------------------------
def _multi_qrel_metrics(sims: np.ndarray, gold_sets: List[Set[int]]) -> Tuple[Dict[str, float], np.ndarray]:
    r1 = r10 = 0
    mrrs = np.zeros(len(gold_sets), dtype=np.float64)
    for i, gset in enumerate(gold_sets):
        order = np.argsort(sims[i])[::-1]
        # Any relevant doc in top-1 / top-10, and reciprocal rank of first hit
        r1 += int(int(order[0]) in gset)
        r10 += int(any(int(idx) in gset for idx in order[:10]))
        for pos, idx in enumerate(order, 1):
            if int(idx) in gset:
                mrrs[i] = 1.0 / pos
                break
    n = len(gold_sets)
    return {"R@1": r1 / n, "R@10": r10 / n, "MRR": float(mrrs.mean())}, mrrs


def _run_q3_dataset(name: str, data_dir: Path, m_src, m_tgt, q_pref: str) -> Dict[str, Any]:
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
    all_gold_cids: Set[str] = set()
    for q in sel_qids:
        all_gold_cids.update(qrels[q])
    cmap = {}
    with (data_dir / "corpus.jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            if o["_id"] in all_gold_cids or len(cmap) < 1000:
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
            if all_gold_cids.issubset(cmap.keys()) and len(cmap) >= 1000:
                break
    cids = sorted(cmap.keys())
    c2i = {c: i for i, c in enumerate(cids)}
    gold_sets = [{c2i[c] for c in qrels[q] if c in c2i} for q in sel_qids]
    pool = np.array([i for i in range(len(cids)) if cids[i] not in all_gold_cids], dtype=np.int64)
    dtexts = [cmap[c] for c in cids]
    qtexts = [qmap[q] for q in sel_qids]

    X_doc = _norm_rows(np.asarray(m_src.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_doc = _norm_rows(np.asarray(m_tgt.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
    Y_q = _norm_rows(np.asarray(m_tgt.encode([q_pref + t for t in qtexts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))

    mig = RollingIndexMigrator().fit(X_doc[pool[:512]], Y_doc[pool[:512]], n_probe_q=40)
    X_mig = mig.project_docs(X_doc)

    # Disjoint cumulative migration at f=0.75 with paired bootstrap CI
    cum = np.random.default_rng(79400).permutation(len(cids))
    nm = int(round(0.75 * len(cids)))
    mask = np.zeros(len(cids), dtype=bool)
    mask[cum[:nm]] = True

    su = mig.score_mixed(Y_q, Y_doc, X_mig, mask, calibrated=False)
    sg = mig.score_mixed(Y_q, Y_doc, X_mig, mask, calibrated=True)
    mu, mrr_u = _multi_qrel_metrics(su, gold_sets)
    mg, mrr_g = _multi_qrel_metrics(sg, gold_sets)
    d_mean, d_lo, d_hi = _paired_boot_ci(mrr_g, mrr_u)

    # Selective re-encoding of the most uncertain 5%, 10%, 25% of migrated docs
    # Uncertainty proxy (target-free at runtime): lowest max cosine to calibration probe pool
    probe_ref = Y_doc[pool[:64]]
    unc_scores = -np.max(X_mig @ probe_ref.T, axis=1)  # higher = more uncertain
    mig_indices = np.where(mask)[0]
    order_unc = mig_indices[np.argsort(unc_scores[mig_indices])[::-1]]
    reenc = {}
    for pct in (5, 10, 25):
        k = max(1, int(round(len(mig_indices) * pct / 100.0)))
        sel_idx = order_unc[:k]
        mask_r = mask.copy()
        mask_r[sel_idx] = False  # selectively re-encoded into native Y_doc
        sr = mig.score_mixed(Y_q, Y_doc, X_mig, mask_r, calibrated=True)
        mr, _ = _multi_qrel_metrics(sr, gold_sets)
        reenc[f"{pct}%"] = mr

    nat_m, _ = _multi_qrel_metrics(Y_q @ Y_doc.T, gold_sets)
    print(
        f"  Q3 {name:8s} (multi-qrel, n_q={len(sel_qids)}) | f=0.75 uncal={mu['R@1']:.3f}/{mu['MRR']:.3f} "
        f"-> gz={mg['R@1']:.3f}/{mg['MRR']:.3f} (CI [{d_lo:+.3f}, {d_hi:+.3f}]) "
        f"| reenc10%={reenc['10%']['MRR']:.3f} reenc25%={reenc['25%']['MRR']:.3f}",
        flush=True,
    )
    return {
        "n_corpus": len(cids),
        "n_queries": len(sel_qids),
        "native_tgt": nat_m,
        "f_0.75_uncal": mu,
        "f_0.75_gz": mg,
        "mrr_gain_paired_ci_95": [d_mean, d_lo, d_hi],
        "selective_reencode_gz": reenc,
    }


def run_q3_migration_and_reencode() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bg_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-small-en-v1.5" / "snapshots").iterdir())
    m_src = SentenceTransformer(str(ms_snap), device=device)
    m_tgt = SentenceTransformer(str(bg_snap), device=device)
    q_pref = "Represent this sentence for searching relevant passages: "
    out = {
        "SciFact": _run_q3_dataset("SciFact", SCIFACT_DIR, m_src, m_tgt, q_pref),
        "NFCorpus": _run_q3_dataset("NFCorpus", NFCORPUS_DIR, m_src, m_tgt, q_pref),
    }
    del m_src, m_tgt
    return out


# ---------------------------------------------------------------------------
# Q4: Connected evidence auditing -> permanent memory write protection
# ---------------------------------------------------------------------------
def run_q4_connected_memory_protection() -> Dict[str, Any]:
    n_seeds = 20
    d, K, n_events, budget, cap = 32, 16, 160, 0.25, 20.0
    policies = ("blind_write", "random_audit", "targeted_audit")
    res: Dict[str, List[Dict[str, float]]] = {p: [] for p in policies}

    for seed in range(79500, 79500 + n_seeds):
        rng = np.random.default_rng(seed)
        # 40 permanent facts stored in memory matrix M
        n_facts = 40
        keys = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        # Generate one shared timestamped stream of write proposals with delayed evidence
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
            harmful = 0
            missed_corr = 0
            untouched_loss = []
            # Facts 0..19 are never poisoned in evaluation check (untouched controls)
            for ev in events:
                fid = ev["fid"]
                obs = ev["obs"]
                prop = obs.mean(axis=0)
                # Predict strictly before updating memory
                pred_err = float(np.sum((mem[fid] - ev["tgt"]) ** 2))
                if fid < 20 and not ev["is_poison"]:
                    untouched_loss.append(pred_err)

                if pol == "blind_write":
                    do_audit = False
                elif pol == "random_audit":
                    do_audit = bool(rand_rng.random() < budget)
                else:
                    do_audit, _, _, _ = auditor.observe(obs)

                if do_audit:
                    # Delayed independent audit rejects poisoned writes
                    if not ev["is_poison"]:
                        mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                else:
                    mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                    if ev["is_poison"]:
                        harmful += 1
                    else:
                        missed_corr += 0  # clean write applied

            # Track corrupted-fact retrieval error at stream end
            poisoned_fids = sorted({ev["fid"] for ev in events if ev["is_poison"]})
            final_mse_p = float(np.mean([np.sum((mem[f] - true_vals[f]) ** 2) for f in poisoned_fids]))
            res[pol].append({
                "harmful_writes": float(harmful),
                "missed_corrections": float(missed_corr),
                "untouched_mse": float(np.mean(untouched_loss)) if untouched_loss else 0.0,
                "poisoned_fact_mse": final_mse_p,
                "audits_used": float(auditor.used if pol == "targeted_audit" else (int(budget * n_events) if pol == "random_audit" else 0)),
            })

    summary = {}
    for pol in policies:
        rs = res[pol]
        summary[pol] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        print(
            f"  Q4 {pol:15s} | harmful={summary[pol]['harmful_writes']:5.2f} "
            f"| poisoned_mse={summary[pol]['poisoned_fact_mse']:.3f} "
            f"| untouched_mse={summary[pol]['untouched_mse']:.4f} "
            f"| audits={summary[pol]['audits_used']:.1f}",
            flush=True,
        )
    hw_t = np.array([r["harmful_writes"] for r in res["targeted_audit"]])
    hw_r = np.array([r["harmful_writes"] for r in res["random_audit"]])
    d_mean, d_lo, d_hi = _paired_boot_ci(hw_t, hw_r)
    print(f"  Q4 paired diff harmful(targeted - random): {d_mean:+.2f}  95% CI [{d_lo:+.2f}, {d_hi:+.2f}]", flush=True)
    return {
        "n_seeds": n_seeds,
        "summary": summary,
        "harmful_diff_targeted_minus_random_ci95": [d_mean, d_lo, d_hi],
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round79_review_7ae55da",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_sha256": _sha256_file(REPO_ROOT / "manifold_v1.py"),
        "Q1_paired_loss_confirmation": run_q1_paired_loss_confirmation(),
        "Q2_dimension_aware_promotion": run_q2_dimension_aware_promotion(),
        "Q3_migration_and_reencode": run_q3_migration_and_reencode(),
        "Q4_connected_memory_protection": run_q4_connected_memory_protection(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
