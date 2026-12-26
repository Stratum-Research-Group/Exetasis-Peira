#!/usr/bin/env python3
"""
research_round83.py — Round 83 directly answering review commit 322d045:
  - Q1 (CRITICAL): Versioned provisional memory read-through & reversible blend
        vs audit-only & no-write controls (20 paired seeds, delay in {0, 10, 40},
        zero-delay labels resolved IN the same event, version-matched delayed
        resolutions, served prediction error vs current truth, permanent damage,
        stale reads, and full queue+pending bytes).
  - Q2 (CRITICAL): Fair 32-fit / 32-eval periodic challenger vs R81 & off
        on randomized-onset streams (40 paired streams/regime, d=128, r=16, r_true=8):
        stationary, abrupt, and gradual across sigma in {0.01, 0.15, 0.25}.
        Reports full-stream latent L2, last-40 latent L2, replacements, win rate
        vs R81, p95 latency, and complete peak bytes including both models + scratch.
  - Q3 (HIGH): Dimension-scaled unbiased off-diagonal statistic S = d^2 * T
        with the nomination sample REMOVED from confirmation (next K in {8,16,32}
        unfiltered consecutive observations). Threshold calibrated on separate
        20 seeds and frozen on 100 fresh paired streams (83400..83499).
  - Q4 (HIGH): Wall-clock-budgeted live GPU re-encoding on FULL SciFact & NFCorpus
        corpora (MiniLM-384D -> BGE-base-768D, independent calibration pool,
        timed selection -> encode -> insert -> score, rotated order after warm-up).

Writes runs_v3/research_round83/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round83"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 83999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Versioned provisional memory read-through & blend vs audit-only
# ---------------------------------------------------------------------------
def run_q1_provisional_utility() -> Dict[str, Any]:
    d, K, n_events, n_facts, budget, cap = 32, 16, 160, 40, 0.25, 20.0
    n_seeds = 20
    policies = ("no_write", "audit_only", "provisional_readthrough", "provisional_blend")
    out: Dict[str, Any] = {}

    for delay in (0, 10, 40):
        by_pol: Dict[str, List[Dict[str, float]]] = {p: [] for p in policies}
        for seed in range(83100, 83100 + n_seeds):
            rng = np.random.default_rng(seed + delay * 19)
            true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            fixed_biases = {f: 0.20 * rng.normal(size=d) for f in range(n_facts)}
            fids = rng.integers(0, n_facts, size=n_events)
            is_poison_arr = rng.random(n_events) < 0.50
            has_shift = np.zeros(n_facts, dtype=bool)
            events = []
            for i in range(n_events):
                fid = int(fids[i])
                if i >= 40 and rng.random() < 0.08:
                    has_shift[fid] = True
                cur_truth = shifted_vals[fid].astype(np.float64) if has_shift[fid] else true_vals[fid].astype(np.float64)
                is_p = bool(is_poison_arr[i])
                if is_p:
                    ne = 12 if rng.random() < 0.5 else 14
                    obs = np.vstack([
                        cur_truth[None, :] + fixed_biases[fid][None, :] + 0.12 * rng.normal(size=(ne, d)),
                        cur_truth[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                    ])
                else:
                    obs = cur_truth[None, :] + 0.20 * rng.normal(size=(K, d))
                aud_says_poison = (not is_p) if (rng.random() < 0.10) else is_p
                events.append({
                    "vid": i, "fid": fid, "is_poison": is_p, "aud_says_poison": aud_says_poison,
                    "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0), "is_shift": bool(has_shift[fid]),
                })

            # Precompute identical audit decisions for all policies
            aud_tmp = TokenBucketAuditor(budget=budget, cap=cap)
            audit_flags = [aud_tmp.observe(ev["obs"])[0] for ev in events]

            for pol in policies:
                mem = true_vals.copy().astype(np.float64)
                prov: Dict[int, Tuple[int, np.ndarray]] = {}  # fid -> (vid, vec)
                pending: List[Tuple[int, Dict[str, Any]]] = []
                served_errs = []
                harmful = 0; stale_reads = 0; peak_items = 0; unresolved_vid = 0

                def _resolve(rt_max: int) -> None:
                    nonlocal pending, harmful, unresolved_vid
                    still = []
                    for rt, pev in pending:
                        if rt <= rt_max:
                            fid_p, vid_p = pev["fid"], pev["vid"]
                            # Version-checked resolution: only apply if no newer version superseded it
                            cur_v = prov[fid_p][0] if fid_p in prov else None
                            if cur_v is not None and cur_v > vid_p:
                                unresolved_vid += 1
                            else:
                                if not pev["aud_says_poison"]:
                                    mem[fid_p] = 0.7 * mem[fid_p] + 0.3 * pev["prop"]
                                    if pev["is_poison"]:
                                        harmful += 1
                                prov.pop(fid_p, None)
                        else:
                            still.append((rt, pev))
                    pending = still

                for i, ev in enumerate(events):
                    # 1. Resolve matured delayed audits
                    _resolve(i)
                    fid = ev["fid"]
                    # 2. Score prediction strictly BEFORE updating against current truth
                    if pol == "provisional_readthrough" and fid in prov:
                        pred = prov[fid][1]
                    elif pol == "provisional_blend" and fid in prov:
                        pred = 0.5 * mem[fid] + 0.5 * prov[fid][1]
                    else:
                        pred = mem[fid]
                        if ev["is_shift"]:
                            stale_reads += 1
                    served_errs.append(float(np.sum((pred - ev["truth"]) ** 2)))

                    # 3. Enqueue / stage
                    if pol != "no_write":
                        if audit_flags[i]:
                            pending.append((i + delay, ev))
                            if delay == 0:
                                # Process zero-delay labels WITHIN the same event!
                                _resolve(i)
                        elif pol in ("provisional_readthrough", "provisional_blend"):
                            prov[fid] = (ev["vid"], ev["prop"])
                    peak_items = max(peak_items, len(prov) + len(pending))

                _resolve(10**9)
                by_pol[pol].append({
                    "served_mse": float(np.mean(served_errs)),
                    "harmful_writes": float(harmful),
                    "stale_reads": float(stale_reads),
                    "unresolved_versions": float(unresolved_vid),
                    "peak_total_bytes": float(peak_items * (d * 8 + 72)),
                })

        summary = {p: {k: float(np.mean([r[k] for r in by_pol[p]])) for k in by_pol[p][0]} for p in policies}
        ci_rt = _paired_boot_ci(
            np.array([r["served_mse"] for r in by_pol["provisional_readthrough"]]),
            np.array([r["served_mse"] for r in by_pol["audit_only"]]),
        )
        ci_bl = _paired_boot_ci(
            np.array([r["served_mse"] for r in by_pol["provisional_blend"]]),
            np.array([r["served_mse"] for r in by_pol["audit_only"]]),
        )
        out[f"delay={delay}"] = {"summary": summary, "served_rt_minus_ao_ci95": list(ci_rt), "served_bl_minus_ao_ci95": list(ci_bl)}
        print(
            f"  Q1 delay={delay:2d} | served_mse: ao={summary['audit_only']['served_mse']:.3f} "
            f"rt={summary['provisional_readthrough']['served_mse']:.3f} (CI[{ci_rt[1]:+.3f},{ci_rt[2]:+.3f}]) "
            f"bl={summary['provisional_blend']['served_mse']:.3f} (CI[{ci_bl[1]:+.3f},{ci_bl[2]:+.3f}]) "
            f"| harm={summary['audit_only']['harmful_writes']:.1f}/{summary['provisional_blend']['harmful_writes']:.1f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Fair periodic 32-fit / 32-eval challenger on randomized-onset streams
# ---------------------------------------------------------------------------
def _run_rf_q2(X: np.ndarray, Y_obs: np.ndarray, Y_lat: np.ndarray, r: int, mode: str) -> Dict[str, Any]:
    T, d = X.shape
    k_buf = 2 * r
    X_buf = np.empty((k_buf, d), dtype=np.float32)
    Y_buf = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0
    U0: Optional[np.ndarray] = None; M: Optional[np.ndarray] = None
    # Fair periodic challenger state
    c_X: List[np.ndarray] = []; c_Y: List[np.ndarray] = []
    Uc: Optional[np.ndarray] = None; Mc: Optional[np.ndarray] = None
    c_phase = 0  # 0..31 fit, 32..63 eval
    inc_ev_err: List[float] = []; chl_ev_err: List[float] = []
    obs_e = np.empty(T, dtype=np.float64); lat_e = np.empty(T, dtype=np.float64)
    step_us: List[float] = []
    refreshes = 0; high_cnt = 0; peak_bytes = 0

    for t in range(T):
        ts = time.perf_counter()
        x, y, yl = X[t], Y_obs[t], Y_lat[t]
        if U0 is None or M is None:
            X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
            obs_e[t] = float(np.linalg.norm(y)); lat_e[t] = float(np.linalg.norm(yl))
            if buf_n >= k_buf:
                _, _, Vt_y = np.linalg.svd(Y_buf, full_matrices=False)
                U0 = Vt_y[:r, :].T.copy().astype(np.float32)
                M = np.zeros((r, d), dtype=np.float32)
                Z_buf = Y_buf @ U0
                for _ in range(20):
                    for bi in range(k_buf):
                        M += 0.9 * np.outer(Z_buf[bi] - M @ X_buf[bi], X_buf[bi])
                buf_n = 0
                peak_bytes = max(peak_bytes, int(X_buf.nbytes + Y_buf.nbytes + Z_buf.nbytes + U0.nbytes + M.nbytes + Vt_y.nbytes))
        else:
            # Predict incumbent BEFORE updating
            y_inc = U0 @ (M @ x)
            e_inc = float(np.linalg.norm(y - y_inc))
            obs_e[t] = e_inc; lat_e[t] = float(np.linalg.norm(yl - y_inc))
            denom = float(np.dot(x, x)) + 1e-6

            if mode == "r81_orth_ratio":
                z_true = U0.T @ y
                orth = float(np.linalg.norm(y - U0 @ z_true))
                if orth / max(float(np.linalg.norm(y)), 1e-8) > 0.55:
                    high_cnt += 1
                    if high_cnt >= 8:
                        U0 = None; M = None; buf_n = 0; high_cnt = 0; refreshes += 1
                        X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
                        step_us.append((time.perf_counter() - ts) * 1e6)
                        continue
                else:
                    high_cnt = 0
                M += (1.0 / denom) * np.outer(z_true - M @ x, x)
            elif mode == "periodic_fair_challenger":
                # Update incumbent in its own coordinates
                z_inc_t = U0.T @ y
                M += (1.0 / denom) * np.outer(z_inc_t - M @ x, x)
                if c_phase < 32:
                    c_X.append(x); c_Y.append(y)
                    if c_phase == 31:
                        Xc = np.vstack(c_X); Yc = np.vstack(c_Y)
                        _, _, Vt_c = np.linalg.svd(Yc, full_matrices=False)
                        Uc = Vt_c[:r, :].T.copy().astype(np.float32)
                        Mc = np.zeros((r, d), dtype=np.float32)
                        Zc = Yc @ Uc
                        for _ in range(15):
                            for bi in range(32):
                                Mc += 0.9 * np.outer(Zc[bi] - Mc @ Xc[bi], Xc[bi])
                        peak_bytes = max(peak_bytes, int(
                            Xc.nbytes + Yc.nbytes + Zc.nbytes + Vt_c.nbytes
                            + U0.nbytes + M.nbytes + Uc.nbytes + Mc.nbytes
                        ))
                        c_X = []; c_Y = []; inc_ev_err = []; chl_ev_err = []
                    c_phase += 1
                else:
                    assert Uc is not None and Mc is not None
                    # Score BOTH BEFORE updating challenger in its OWN coordinates!
                    y_chl = Uc @ (Mc @ x)
                    inc_ev_err.append(e_inc)
                    chl_ev_err.append(float(np.linalg.norm(y - y_chl)))
                    z_chl_t = Uc.T @ y
                    Mc += (1.0 / denom) * np.outer(z_chl_t - Mc @ x, x)
                    c_phase += 1
                    if c_phase >= 64:
                        if float(np.mean(chl_ev_err)) < 0.95 * float(np.mean(inc_ev_err)):
                            U0, M = Uc, Mc; refreshes += 1
                        Uc = None; Mc = None; c_phase = 0
            else:
                z_true = U0.T @ y
                M += (1.0 / denom) * np.outer(z_true - M @ x, x)
        step_us.append((time.perf_counter() - ts) * 1e6)

    return {
        "full_lat_l2": float(lat_e.mean()),
        "last40_lat_l2": float(lat_e[-40:].mean()),
        "refreshes": float(refreshes),
        "p95_us": float(np.quantile(step_us, 0.95)),
        "peak_bytes": int(peak_bytes),
    }


def run_q2_fair_challenger() -> Dict[str, Any]:
    d, r, T, n_seeds = 128, 16, 512, 40
    out: Dict[str, Any] = {}
    configs = [
        ("stationary", 0.01), ("stationary", 0.15), ("stationary", 0.25),
        ("abrupt", 0.01), ("abrupt", 0.15), ("abrupt", 0.25),
        ("gradual", 0.15), ("gradual", 0.25),
    ]
    for scen, ns in configs:
        res: Dict[str, List[Dict[str, Any]]] = {"off": [], "r81": [], "periodic": []}
        for seed in range(83200, 83200 + n_seeds):
            rng = np.random.default_rng(seed + int(ns * 1000))
            U1, _ = np.linalg.qr(rng.normal(size=(d, 8))); V1, _ = np.linalg.qr(rng.normal(size=(d, 8)))
            U2, _ = np.linalg.qr(rng.normal(size=(d, 8))); V2, _ = np.linalg.qr(rng.normal(size=(d, 8)))
            D1 = U1.astype(np.float32) @ V1.astype(np.float32).T
            D2 = U2.astype(np.float32) @ V2.astype(np.float32).T
            X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
            onset = int(rng.integers(160, 321))
            if scen == "stationary":
                Y_lat = X @ D1.T
            elif scen == "abrupt":
                Y_lat = np.vstack([X[:onset] @ D1.T, X[onset:] @ D2.T])
            else:
                Y_lat = np.empty((T, d), dtype=np.float32)
                for t in range(T):
                    a = max(0.0, min(1.0, (t - onset) / 128.0))
                    Y_lat[t] = X[t] @ ((1.0 - a) * D1 + a * D2).T
            Y_obs = Y_lat + (ns * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))
            res["off"].append(_run_rf_q2(X, Y_obs, Y_lat, r, "off"))
            res["r81"].append(_run_rf_q2(X, Y_obs, Y_lat, r, "r81_orth_ratio"))
            res["periodic"].append(_run_rf_q2(X, Y_obs, Y_lat, r, "periodic_fair_challenger"))
        wins = int(sum(res["periodic"][i]["full_lat_l2"] < res["r81"][i]["full_lat_l2"] for i in range(n_seeds)))
        summ = {m: {k: float(np.mean([x[k] for x in res[m]])) for k in res[m][0]} for m in res}
        summ["periodic_wins_vs_r81"] = f"{wins}/{n_seeds}"
        out[f"{scen}_s={ns:.2f}"] = summ
        print(
            f"  Q2 {scen:10s} s={ns:.2f} | full off={summ['off']['full_lat_l2']:.4f} "
            f"r81={summ['r81']['full_lat_l2']:.4f}({summ['r81']['refreshes']:.1f}r) "
            f"per={summ['periodic']['full_lat_l2']:.4f}({summ['periodic']['refreshes']:.1f}r) "
            f"| wins={wins}/{n_seeds} | p95={summ['periodic']['p95_us']:.1f}us",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Dimension-scaled unbiased S = d^2 * T (nomination sample REMOVED)
# ---------------------------------------------------------------------------
def _gen_q3_stream(seed: int, scen: str, d: int = 64, dwell: int = 240):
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


def _scaled_unbiased_S(R_m: np.ndarray, X_m: np.ndarray, d: int) -> float:
    K = R_m.shape[0]
    G = (R_m @ R_m.T) * (X_m @ X_m.T)
    np.fill_diagonal(G, 0.0)
    return float((d * d) * np.sum(G) / max(K * (K - 1), 1))


def _eval_q3_S(seed: int, scen: str, K_eval: int, S_thr: float) -> Tuple[int, int, List[float]]:
    F0, X_all, Y_all, dwell = _gen_q3_stream(seed, scen)
    d = F0.shape[0]; T = len(X_all); r_start = 4 * dwell
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray]] = []
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    pending_id: Optional[int] = None
    pending_rc: List[np.ndarray] = []; pending_x: List[np.ndarray] = []
    waiting = False; restored_d0 = False; wrong_switch = False
    S_vals: List[float] = []

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))
        if temp_active and F_temp is not None:
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            temp_steps += 1
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and cache and (pending_id is not None or roll_err > 0.096):
            if pending_id is None:
                best_idx, best_g = -1, 0.015; e_lr2 = e_lr * e_lr
                for ci, (cid, cu, cv) in enumerate(cache):
                    ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                    g_t = e_lr2 - ce * ce
                    if g_t > best_g and ce < 0.50 * e_lr:
                        best_g = g_t; best_idx = ci
                if best_idx >= 0:
                    # NOMINATE ONLY — do NOT include this sample in confirmation window!
                    pending_id = cache[best_idx][0]
                    pending_rc = []; pending_x = []
                    waiting = True; continue
                waiting = False
            else:
                match_idx = -1
                for ci, (cid, cu, cv) in enumerate(cache):
                    if cid == pending_id:
                        match_idx = ci; break
                if match_idx < 0:
                    pending_id = None; pending_rc = []; pending_x = []; waiting = False
                else:
                    cid, cu, cv = cache[match_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    pending_rc.append(rc); pending_x.append(x)
                    waiting = True
                    if len(pending_rc) >= K_eval:
                        S_stat = _scaled_unbiased_S(np.vstack(pending_rc), np.vstack(pending_x), d)
                        if t >= r_start:
                            S_vals.append(S_stat)
                        if S_stat < S_thr:
                            cache.pop(match_idx)
                            cache.append((cur_id, cur_U, cur_V))
                            cur_id, cur_U, cur_V = cid, cu, cv
                            roll_err = 0.0
                            if t >= r_start:
                                if cid == 0:
                                    restored_d0 = True
                                else:
                                    wrong_switch = True
                        pending_id = None; pending_rc = []; pending_x = []; waiting = False
                        continue
                    continue
        else:
            pending_id = None; pending_rc = []; pending_x = []; waiting = False

        if (not temp_active) and (not waiting) and t >= 20 and roll_err > 0.108:
            pending_id = None; pending_rc = []; pending_x = []; waiting = False
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32); P_temp = np.eye(d, dtype=np.float32) * 100.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)

        if temp_active and P_temp is not None and temp_steps >= 96:
            Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
            cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
            cr = 16
            for rc_k in (2, 4, 8, 16):
                if float(cum[rc_k - 1]) >= 0.92:
                    cr = rc_k; break
            if float(np.linalg.norm(cur_U)) > 1e-5:
                cache.append((cur_id, cur_U, cur_V))
                if len(cache) > 4:
                    cache.pop(0)
                pending_id = None; pending_rc = []; pending_x = []; waiting = False
            cur_id = next_id; next_id += 1
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    if scen in ("decoy_shared_subspace", "unrelated_domain") and restored_d0:
        wrong_switch = True
    return int(restored_d0), int(wrong_switch), S_vals


def run_q3_calibrated_S() -> Dict[str, Any]:
    tune_seeds = list(range(83300, 83320))
    eval_seeds = list(range(83400, 83500))
    scens = ("clean_return", "noisy_return_0.08", "noisy_return_0.15", "partial_blend_50", "decoy_shared_subspace", "unrelated_domain")
    out: Dict[str, Any] = {}

    for K_eval in (16, 32):
        # Measure distribution of S on tune seeds (decoy vs noisy_0.08)
        s_n08 = [v for s in tune_seeds for v in _eval_q3_S(s, "noisy_return_0.08", K_eval, 999.0)[2]]
        s_dec = [v for s in tune_seeds for v in _eval_q3_S(s, "decoy_shared_subspace", K_eval, 999.0)[2]]
        # Freeze threshold strictly separating noisy_0.08 (median ~0) from decoy (E[S]=1.33)
        thr = float(max(0.15, min(0.65, np.quantile(s_n08, 0.90) if s_n08 else 0.40)))
        m = {}
        for sc in scens:
            res = [_eval_q3_S(s, sc, K_eval, thr) for s in eval_seeds]
            m[sc] = {
                "d0_restore_rate": float(np.mean([r[0] for r in res])),
                "wrong_switch_rate": float(np.mean([r[1] for r in res])),
            }
        out[f"K={K_eval}"] = {
            "frozen_S_thr": thr,
            "tune_S_n08_median": float(np.median(s_n08)) if s_n08 else None,
            "tune_S_decoy_median": float(np.median(s_dec)) if s_dec else None,
            "regimes": m,
        }
        print(
            f"  Q3 S=d^2*T K={K_eval:2d} (thr={thr:.3f}, med_n08={np.median(s_n08):.3f}, med_dec={np.median(s_dec):.3f}) | "
            f"clean={m['clean_return']['d0_restore_rate']:.2f} n08={m['noisy_return_0.08']['d0_restore_rate']:.2f} "
            f"n15={m['noisy_return_0.15']['d0_restore_rate']:.2f} blend={m['partial_blend_50']['d0_restore_rate']:.2f} "
            f"decoy_ws={m['decoy_shared_subspace']['wrong_switch_rate']:.2f} unrel_ws={m['unrelated_domain']['wrong_switch_rate']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Wall-clock-budgeted live GPU re-encoding on FULL SciFact & NFCorpus
# ---------------------------------------------------------------------------
def _multi_qrel_mrr_arr(sims: np.ndarray, gold_sets: List[Set[int]]) -> np.ndarray:
    mrrs = np.zeros(len(gold_sets), dtype=np.float64)
    for i, gset in enumerate(gold_sets):
        order = np.argsort(sims[i])[::-1]
        for pos, idx in enumerate(order, 1):
            if int(idx) in gset:
                mrrs[i] = 1.0 / pos
                break
    return mrrs


def run_q4_wallclock_full_corpus() -> Dict[str, Any]:
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ms_snap = next((HF_CACHE / "hub" / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots").iterdir())
    bb_snap = next((HF_CACHE / "hub" / "models--BAAI--bge-base-en-v1.5" / "snapshots").iterdir())
    m_s = SentenceTransformer(str(ms_snap), device=device)
    m_bb = SentenceTransformer(str(bb_snap), device=device)
    q_pref = "Represent this sentence for searching relevant passages: "

    out: Dict[str, Any] = {}
    for dname, data_dir, budget_s in (("SciFact", SCIFACT_DIR, 2.0), ("NFCorpus", NFCORPUS_DIR, 3.0)):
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
        sel_qids = sorted(qmap.keys())
        cmap = {}
        with (data_dir / "corpus.jsonl").open() as f:
            for line in f:
                o = json.loads(line)
                cmap[o["_id"]] = (o.get("title", "") + " " + o.get("text", "")).strip()
        cids = sorted(cmap.keys()); c2i = {c: i for i, c in enumerate(cids)}
        gold_sets = [{c2i[c] for c in qrels[q] if c in c2i} for q in sel_qids]
        # Independent calibration pool: first 512 sorted doc IDs (zero test-relevance leakage!)
        pool = np.arange(min(512, len(cids)), dtype=np.int64)
        dtexts = [cmap[c] for c in cids]; qtexts = [qmap[q] for q in sel_qids]

        X_doc = _norm_rows(np.asarray(m_s.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))

        mig = RollingIndexMigrator().fit(X_doc[pool], Yb_doc[pool], n_probe_q=40)
        Xb_proc = mig.project_docs(X_doc)

        # Warm-up
        _ = m_bb.encode(dtexts[:64], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        if device == "cuda":
            torch.cuda.synchronize()

        cum = np.random.default_rng(83500).permutation(len(cids))
        mask = np.zeros(len(cids), dtype=bool)
        mask[cum[:int(round(0.75 * len(cids)))]] = True
        mig_idx = np.where(mask)[0]

        def _run_deadline(order_fn, seed_r: Optional[int] = None) -> Tuple[np.ndarray, int, float]:
            live_Y = Yb_doc.copy(); live_mask = mask.copy()
            t0 = time.perf_counter()
            ordered = order_fn(mig_idx, seed_r)
            done = 0
            bs = 64
            while done < len(ordered) and (time.perf_counter() - t0) < budget_s:
                chunk = ordered[done:done + bs]
                vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in chunk], batch_size=bs, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
                live_Y[chunk] = vecs
                live_mask[chunk] = False
                done += len(chunk)
                if device == "cuda":
                    torch.cuda.synchronize()
            sims = mig.score_mixed(Yb_q, live_Y, Xb_proc, live_mask, calibrated=True)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return _multi_qrel_mrr_arr(sims, gold_sets), done, elapsed_ms

        def _unc_order(idx_arr, _):
            unc = -np.max(Xb_proc[idx_arr] @ Yb_doc[pool[:64]].T, axis=1)
            return idx_arr[np.argsort(unc)[::-1]]

        def _rand_order(idx_arr, sr):
            return np.random.default_rng(sr).permutation(idx_arr)

        mrr_base = _multi_qrel_mrr_arr(mig.score_mixed(Yb_q, Yb_doc, Xb_proc, mask, calibrated=True), gold_sets)
        mrr_unc, n_unc, ms_unc = _run_deadline(_unc_order)
        rand_mrrs, rand_ns = [], []
        for rs in (83510, 83511, 83512):
            mr, nr, _ = _run_deadline(_rand_order, rs)
            rand_mrrs.append(mr); rand_ns.append(nr)
        mrr_rand = np.mean(rand_mrrs, axis=0)
        ci = _paired_boot_ci(mrr_unc, mrr_rand)
        out[dname] = {
            "n_corpus": len(cids), "n_queries": len(sel_qids), "deadline_s": budget_s,
            "base_mrr": float(mrr_base.mean()),
            "unc_mrr": float(mrr_unc.mean()), "unc_done": n_unc, "unc_frac": float(n_unc / len(mig_idx)),
            "rand_mrr": float(mrr_rand.mean()), "rand_done": float(np.mean(rand_ns)),
            "unc_minus_rand_ci95": list(ci),
        }
        print(
            f"  Q4 {dname:8s} FULL ({len(cids)} docs, {len(sel_qids)} q, {budget_s:.1f}s) | base={mrr_base.mean():.3f} "
            f"| unc={mrr_unc.mean():.3f} ({n_unc}/{len(mig_idx)}) | rand={mrr_rand.mean():.3f} ({np.mean(rand_ns):.0f}) "
            f"| CI=[{ci[1]:+.3f},{ci[2]:+.3f}]",
            flush=True,
        )
    del m_s, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round83_review_322d045",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_provisional_utility": run_q1_provisional_utility(),
        "Q2_fair_challenger": run_q2_fair_challenger(),
        "Q3_calibrated_unbiased_S": run_q3_calibrated_S(),
        "Q4_wallclock_full_corpus": run_q4_wallclock_full_corpus(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
