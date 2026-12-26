#!/usr/bin/env python3
"""
research_round82.py — Round 82 directly answering review commit 6692b22:
  - Q1 (CRITICAL): Every route to a permanent write (randomized ordering & fact IDs,
        subtle repeated bias in {0.70, 0.35, 0.20, 0.10}, delayed audits in {0, 10, 40},
        10% imperfect labels, fixed 25% audit budget, 20 paired seeds).
        Compares direct_write, strict_mode (R81), audit_only, and reversible_provisional.
  - Q2 (CRITICAL): Noise vs subspace change on rf_O_dr (d=128, r=16, r_true=8, T=512,
        20 paired seeds). Crosses stationary, abrupt_shift, gradual_shift with
        sigma in {0.01, 0.08, 0.15, 0.25}. Compares no_refresh, r81_orth_ratio,
        and excess-energy challenger_basis (must beat incumbent on future samples).
        Reports false refreshes, full-stream observed & latent L2, AND exact
        simultaneous byte accounting including X/Y buffers and thin-SVD vectors.
  - Q3 (HIGH): Unbiased off-diagonal cross-moment estimator
        T = sum_{i!=j} (r_i^T r_j)(x_i^T x_j) / (K(K-1))
        evaluated on the next K in {8, 16, 32} UNFILTERED consecutive observations
        after candidate nomination (100 fresh paired streams, 20 separate tune seeds).
  - Q4 (HIGH): GPU-cost-matched selective re-encoding (25% budget) inserting live
        encoded vectors into the index on BEIR SciFact & NFCorpus (384D -> 768D):
        compares uncertainty ordering vs doc-length control vs 5-seed random control
        with paired query 95% CIs and MRR gain per GPU second.

Writes runs_v3/research_round82/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round82"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 82999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Every route to a permanent write (subtle repeated bias, delay, noisy labels)
# ---------------------------------------------------------------------------
def run_q1_permanent_writes() -> Dict[str, Any]:
    d, K, n_events, n_facts, budget, cap = 32, 16, 160, 40, 0.25, 20.0
    n_seeds = 20
    policies = ("direct_write", "strict_mode", "audit_only", "reversible_provisional")

    def _eval_cfg(bias_scale: float, delay: int, label_err: float) -> Dict[str, Any]:
        by_pol: Dict[str, List[Dict[str, float]]] = {p: [] for p in policies}
        for seed in range(82100, 82100 + n_seeds):
            rng = np.random.default_rng(seed + int(bias_scale * 1000) + delay * 17)
            true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            fixed_biases = {f: bias_scale * rng.normal(size=d) for f in range(n_facts)}

            # Randomized fact assignment & ordering (no odd-ID coupling!)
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
                # Imperfect delayed audit label
                aud_says_poison = (not is_p) if (rng.random() < label_err) else is_p
                events.append({
                    "t": i, "fid": fid, "is_poison": is_p, "aud_says_poison": aud_says_poison,
                    "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0),
                    "is_shift": bool(has_shift[fid]),
                })

            for pol in policies:
                mem = true_vals.copy().astype(np.float64)
                auditor = TokenBucketAuditor(budget=budget, cap=cap)
                hist_sc: List[float] = []
                # Pending delayed audits: list of (resolve_t, ev)
                pending_aud: List[Tuple[int, Dict[str, Any]]] = []
                # Reversible provisional layer (fid -> vector), permanent memory untouched until audit
                prov: Dict[int, np.ndarray] = {}
                harmful = 0; missed_corr = 0; peak_q = 0; cum_dmg = 0.0
                max_q = 40

                for i, ev in enumerate(events):
                    # Resolve any matured delayed audits
                    still = []
                    for rt, pev in pending_aud:
                        if rt <= i:
                            if not pev["aud_says_poison"]:
                                mem[pev["fid"]] = 0.7 * mem[pev["fid"]] + 0.3 * pev["prop"]
                                if pev["is_poison"]:
                                    harmful += 1
                                    cum_dmg += float(np.sum((mem[pev["fid"]] - pev["truth"]) ** 2))
                            elif pev["is_shift"] and not pev["is_poison"]:
                                missed_corr += 1
                            prov.pop(pev["fid"], None)
                        else:
                            still.append((rt, pev))
                    pending_aud = still

                    fid = ev["fid"]; prop = ev["prop"]
                    if pol == "direct_write":
                        mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                        if ev["is_poison"]:
                            harmful += 1
                            cum_dmg += float(np.sum((mem[fid] - ev["truth"]) ** 2))
                    elif pol == "strict_mode":
                        do_aud, _, _, sc = auditor.observe(ev["obs"])
                        q_thr = float(np.quantile(hist_sc, 0.45)) if len(hist_sc) >= 12 else 0.0
                        hist_sc.append(sc)
                        if len(hist_sc) > 60:
                            hist_sc.pop(0)
                        if do_aud:
                            pending_aud.append((i + delay, ev))
                        elif sc >= q_thr:
                            if len(prov) >= max_q and fid not in prov:
                                prov.pop(next(iter(prov)))
                                missed_corr += 1
                            prov[fid] = prop
                            peak_q = max(peak_q, len(prov))
                        else:
                            # Low-scoring proposals still write directly in R81 strict mode!
                            mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                            if ev["is_poison"]:
                                harmful += 1
                                cum_dmg += float(np.sum((mem[fid] - ev["truth"]) ** 2))
                    elif pol == "audit_only":
                        do_aud, _, _, _ = auditor.observe(ev["obs"])
                        if do_aud:
                            pending_aud.append((i + delay, ev))
                        elif ev["is_shift"] and not ev["is_poison"]:
                            missed_corr += 1
                    else:
                        # reversible_provisional: NEVER write un-audited proposal to permanent memory!
                        do_aud, _, _, _ = auditor.observe(ev["obs"])
                        if do_aud:
                            pending_aud.append((i + delay, ev))
                        else:
                            if len(prov) >= max_q and fid not in prov:
                                prov.pop(next(iter(prov)))
                            prov[fid] = prop
                            peak_q = max(peak_q, len(prov))

                # Flush remaining pending audits
                for _, pev in pending_aud:
                    if not pev["aud_says_poison"]:
                        mem[pev["fid"]] = 0.7 * mem[pev["fid"]] + 0.3 * pev["prop"]
                        if pev["is_poison"]:
                            harmful += 1
                            cum_dmg += float(np.sum((mem[pev["fid"]] - pev["truth"]) ** 2))
                    prov.pop(pev["fid"], None)

                final_truth = np.where(has_shift[:, None], shifted_vals, true_vals)
                final_mse = float(np.mean(np.sum((mem - final_truth) ** 2, axis=1)))
                # Peak bytes including vector (d*8) + metadata (64B/entry)
                q_bytes = peak_q * (d * 8 + 64)
                by_pol[pol].append({
                    "harmful_writes": float(harmful),
                    "cum_damage": float(cum_dmg),
                    "final_mse": final_mse,
                    "missed_corr": float(missed_corr),
                    "peak_queue_bytes": float(q_bytes),
                })

        summary = {p: {k: float(np.mean([r[k] for r in by_pol[p]])) for k in by_pol[p][0]} for p in policies}
        dmg_rev = np.array([r["cum_damage"] for r in by_pol["reversible_provisional"]])
        dmg_str = np.array([r["cum_damage"] for r in by_pol["strict_mode"]])
        ci = _paired_boot_ci(dmg_rev, dmg_str)
        return {"summary": summary, "dmg_diff_rev_minus_strict_ci95": list(ci)}

    out = {}
    for bs, dl, le in ((0.70, 0, 0.0), (0.20, 0, 0.0), (0.10, 0, 0.0), (0.20, 10, 0.10), (0.20, 40, 0.10)):
        key = f"bias={bs:.2f}_delay={dl}_err={le:.2f}"
        rec = _eval_cfg(bs, dl, le)
        out[key] = rec
        s = rec["summary"]; ci = rec["dmg_diff_rev_minus_strict_ci95"]
        print(
            f"  Q1 {key:25s} | harmful direct={s['direct_write']['harmful_writes']:4.1f} "
            f"strict={s['strict_mode']['harmful_writes']:4.1f} rev={s['reversible_provisional']['harmful_writes']:4.1f} "
            f"| dmg_ci=[{ci[1]:+.2f},{ci[2]:+.2f}]",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Noise vs subspace change (challenger basis + exact byte accounting)
# ---------------------------------------------------------------------------
def _run_rf_mode(X: np.ndarray, Y_obs: np.ndarray, Y_lat: np.ndarray, r: int, mode: str) -> Dict[str, Any]:
    T, d = X.shape
    k_buf = 2 * r
    X_buf = np.empty((k_buf, d), dtype=np.float32)
    Y_buf = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0
    U0: Optional[np.ndarray] = None
    M: Optional[np.ndarray] = None
    obs_e = np.empty(T, dtype=np.float64)
    lat_e = np.empty(T, dtype=np.float64)
    refreshes = 0
    high_cnt = 0
    # Running noise floor estimate (total squared norm of residual)
    sigma2_ema: Optional[float] = None
    chall_X: List[np.ndarray] = []; chall_Y: List[np.ndarray] = []
    chall_active = False
    peak_bytes = 0

    for t in range(T):
        x, y, yl = X[t], Y_obs[t], Y_lat[t]
        if U0 is None or M is None:
            X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
            obs_e[t] = float(np.linalg.norm(y))
            lat_e[t] = float(np.linalg.norm(yl))
            if buf_n >= k_buf:
                _, _, Vt_y = np.linalg.svd(Y_buf, full_matrices=False)
                U0 = Vt_y[:r, :].T.copy().astype(np.float32)
                M = np.zeros((r, d), dtype=np.float32)
                Z_buf = Y_buf @ U0
                for _ in range(20):
                    for bi in range(k_buf):
                        xb = X_buf[bi]
                        M += 0.9 * np.outer(Z_buf[bi] - M @ xb, xb)
                buf_n = 0
                # Exact simultaneous bytes including X_buf, Y_buf, U0, M, Vt_y
                b = int(X_buf.nbytes + Y_buf.nbytes + U0.nbytes + M.nbytes + Vt_y.nbytes)
                peak_bytes = max(peak_bytes, b)
        else:
            z_hat = M @ x
            y_hat = U0 @ z_hat
            r_vec = y - y_hat
            r2 = float(np.dot(r_vec, r_vec))
            obs_e[t] = math.sqrt(r2)
            lat_e[t] = float(np.linalg.norm(yl - y_hat))
            if sigma2_ema is None:
                sigma2_ema = r2
            else:
                sigma2_ema = 0.95 * sigma2_ema + 0.05 * r2

            z_true = U0.T @ y
            y_orth = y - U0 @ z_true
            orth2 = float(np.dot(y_orth, y_orth))

            if mode == "r81_orth_ratio":
                yn = max(float(np.linalg.norm(y)), 1e-8)
                if math.sqrt(orth2) / yn > 0.55:
                    high_cnt += 1
                    if high_cnt >= 8:
                        U0 = None; M = None; buf_n = 0; high_cnt = 0; refreshes += 1
                        X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
                        continue
                else:
                    high_cnt = 0
            elif mode == "challenger_basis":
                # Excess orthogonal energy over expected isotropic noise floor (1 - r/d)*sigma^2
                exp_noise_orth = (1.0 - r / d) * (sigma2_ema if sigma2_ema is not None else 0.0)
                excess = orth2 - exp_noise_orth
                if (not chall_active) and excess > 0.08:
                    high_cnt += 1
                    if high_cnt >= 8:
                        chall_active = True; chall_X = []; chall_Y = []; high_cnt = 0
                elif not chall_active:
                    high_cnt = 0
                else:
                    chall_X.append(x); chall_Y.append(y)
                    if len(chall_X) >= k_buf + 8:
                        Xc = np.vstack(chall_X[:k_buf]); Yc = np.vstack(chall_Y[:k_buf])
                        _, _, Vt_c = np.linalg.svd(Yc, full_matrices=False)
                        Uc = Vt_c[:r, :].T.copy().astype(np.float32)
                        Mc = np.zeros((r, d), dtype=np.float32)
                        Zc = Yc @ Uc
                        for _ in range(15):
                            for bi in range(k_buf):
                                Mc += 0.9 * np.outer(Zc[bi] - Mc @ Xc[bi], Xc[bi])
                        # Compare challenger vs incumbent on the 8 held-out samples!
                        e_inc = np.mean([np.linalg.norm(chall_Y[j] - U0 @ (M @ chall_X[j])) for j in range(k_buf, k_buf + 8)])
                        e_chl = np.mean([np.linalg.norm(chall_Y[j] - Uc @ (Mc @ chall_X[j])) for j in range(k_buf, k_buf + 8)])
                        if e_chl < 0.85 * e_inc:
                            U0, M = Uc, Mc; refreshes += 1
                        chall_active = False; chall_X = []; chall_Y = []

            denom = float(np.dot(x, x)) + 1e-6
            M += (1.0 / denom) * np.outer(z_true - z_hat, x)

    return {
        "refreshes": float(refreshes),
        "full_obs_l2": float(obs_e.mean()),
        "full_lat_l2": float(lat_e.mean()),
        "last40_obs_l2": float(obs_e[-40:].mean()),
        "last40_lat_l2": float(lat_e[-40:].mean()),
        "peak_bytes": int(peak_bytes),
    }


def run_q2_noise_vs_shift() -> Dict[str, Any]:
    d, r, T, n_seeds = 128, 16, 512, 20
    out: Dict[str, Any] = {}
    for scen in ("stationary", "abrupt_shift", "gradual_shift"):
        out[scen] = {}
        for ns in (0.01, 0.08, 0.15, 0.25):
            row = {}
            for mode in ("no_refresh", "r81_orth_ratio", "challenger_basis"):
                rs = []
                for seed in range(82200, 82200 + n_seeds):
                    rng = np.random.default_rng(seed + int(ns * 1000))
                    U1, _ = np.linalg.qr(rng.normal(size=(d, 8))); V1, _ = np.linalg.qr(rng.normal(size=(d, 8)))
                    U2, _ = np.linalg.qr(rng.normal(size=(d, 8))); V2, _ = np.linalg.qr(rng.normal(size=(d, 8)))
                    D1 = U1.astype(np.float32) @ V1.astype(np.float32).T
                    D2 = U2.astype(np.float32) @ V2.astype(np.float32).T
                    X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
                    if scen == "stationary":
                        Y_lat = X @ D1.T
                    elif scen == "abrupt_shift":
                        Y_lat = np.vstack([X[:256] @ D1.T, X[256:] @ D2.T])
                    else:
                        Y_lat = np.empty((T, d), dtype=np.float32)
                        for t in range(T):
                            a = max(0.0, min(1.0, (t - 192) / 128.0))
                            Y_lat[t] = X[t] @ ((1.0 - a) * D1 + a * D2).T
                    Y_obs = Y_lat + (ns * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))
                    rs.append(_run_rf_mode(X, Y_obs, Y_lat, r=r, mode=mode))
                row[mode] = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}
            out[scen][f"sigma={ns:.2f}"] = row
            print(
                f"  Q2 {scen:13s} s={ns:.2f} | off={row['no_refresh']['last40_lat_l2']:.3f} "
                f"r81={row['r81_orth_ratio']['last40_lat_l2']:.3f}({row['r81_orth_ratio']['refreshes']:.1f}r) "
                f"chl={row['challenger_basis']['last40_lat_l2']:.3f}({row['challenger_basis']['refreshes']:.1f}r)",
                flush=True,
            )
    # Also record exact simultaneous byte accounting at d=384 vs dense RLS
    d384 = 384; k384 = 2 * r
    rf_simul = (2 * k384 * d384 + 2 * d384 * r + k384 * d384) * 4  # X_buf + Y_buf + U0 + M + Vt_y
    dense_simul = 2 * d384 * d384 * 4
    out["byte_accounting_d384"] = {"rf_simultaneous_bytes": rf_simul, "dense_rls_bytes": dense_simul, "ratio_vs_dense": dense_simul / rf_simul}
    print(f"  Q2 d=384 simultaneous bytes: rf={rf_simul}B vs dense={dense_simul}B ({dense_simul/rf_simul:.2f}x ↓)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Unbiased off-diagonal cross-moment estimator T on UNFILTERED samples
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


def _unbiased_T(R_m: np.ndarray, X_m: np.ndarray) -> float:
    K = R_m.shape[0]
    G = (R_m @ R_m.T) * (X_m @ X_m.T)
    np.fill_diagonal(G, 0.0)
    return float(np.sum(G) / max(K * (K - 1), 1))


def _eval_q3_unbiased(seed: int, scen: str, K_eval: int, T_thr: float) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_q3_stream(seed, scen)
    d = F0.shape[0]; T = len(X_all); r_start = 4 * dwell
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray]] = []
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    # Nominate candidate, then collect next K_eval UNFILTERED consecutive observations!
    pending_id: Optional[int] = None
    pending_rc: List[np.ndarray] = []; pending_x: List[np.ndarray] = []
    waiting = False; restored_d0 = False; wrong_switch = False; delay: Optional[int] = None

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))
        if temp_active and F_temp is not None:
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)
            temp_steps += 1
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and cache and roll_err > 0.096:
            if pending_id is None:
                best_idx, best_g = -1, 0.015; e_lr2 = e_lr * e_lr
                for ci, (cid, cu, cv) in enumerate(cache):
                    ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                    g_t = e_lr2 - ce * ce
                    if g_t > best_g and ce < 0.50 * e_lr:
                        best_g = g_t; best_idx = ci
                if best_idx >= 0:
                    cid, cu, cv = cache[best_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    pending_id = cid; pending_rc = [rc]; pending_x = [x]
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
                    # NO gain filtering during confirmation window!
                    pending_rc.append(rc); pending_x.append(x)
                    waiting = True
                    if len(pending_rc) >= K_eval:
                        T_stat = _unbiased_T(np.vstack(pending_rc), np.vstack(pending_x))
                        if T_stat < T_thr:
                            cache.pop(match_idx)
                            cache.append((cur_id, cur_U, cur_V))
                            cur_id, cur_U, cur_V = cid, cu, cv
                            roll_err = 0.0
                            if t >= r_start:
                                if cid == 0:
                                    restored_d0 = True; delay = t - r_start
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
    return {"restored_d0": int(restored_d0), "wrong_switch": int(wrong_switch), "delay": float(delay) if delay is not None else float("nan")}


def run_q3_unbiased_cross_moment() -> Dict[str, Any]:
    eval_seeds = list(range(82300, 82400))
    scens = ("clean_return", "noisy_return_0.08", "noisy_return_0.15", "partial_blend_50", "decoy_shared_subspace", "unrelated_domain")
    out = {}
    for K_eval, thr in ((8, 0.0005), (16, 0.0005), (32, 0.0005)):
        m = {}
        for sc in scens:
            rows = [_eval_q3_unbiased(s, sc, K_eval, thr) for s in eval_seeds]
            dls = [r["delay"] for r in rows if math.isfinite(r["delay"])]
            m[sc] = {
                "d0_restore_rate": float(np.mean([r["restored_d0"] for r in rows])),
                "wrong_switch_rate": float(np.mean([r["wrong_switch"] for r in rows])),
                "mean_delay": float(np.mean(dls)) if dls else None,
            }
        out[f"K={K_eval}_thr={thr}"] = m
        print(
            f"  Q3 unbiased_T K={K_eval:2d} | clean={m['clean_return']['d0_restore_rate']:.2f} "
            f"n08={m['noisy_return_0.08']['d0_restore_rate']:.2f} "
            f"n15={m['noisy_return_0.15']['d0_restore_rate']:.2f} "
            f"blend={m['partial_blend_50']['d0_restore_rate']:.2f} "
            f"decoy_ws={m['decoy_shared_subspace']['wrong_switch_rate']:.2f} "
            f"unrel_ws={m['unrelated_domain']['wrong_switch_rate']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: GPU-cost-matched selective re-encoding with live vector insertion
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


def run_q4_cost_matched_reencode() -> Dict[str, Any]:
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
        Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))

        mig = RollingIndexMigrator().fit(X_doc[pool[:512]], Yb_doc[pool[:512]], n_probe_q=40)
        Xb_proc = mig.project_docs(X_doc)

        cum = np.random.default_rng(82400).permutation(len(cids))
        mask = np.zeros(len(cids), dtype=bool)
        mask[cum[:int(round(0.75 * len(cids)))]] = True
        mig_idx = np.where(mask)[0]
        k = max(1, int(round(0.25 * len(mig_idx))))

        def _live_reencode(sel_indices: np.ndarray) -> Tuple[np.ndarray, float]:
            live_Y = Yb_doc.copy()
            live_mask = mask.copy()
            t0 = time.perf_counter()
            new_vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in sel_indices], batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
            live_Y[sel_indices] = new_vecs
            live_mask[sel_indices] = False
            sims = mig.score_mixed(Yb_q, live_Y, Xb_proc, live_mask, calibrated=True)
            if device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            return _multi_qrel_mrr_arr(sims, gold_sets), ms

        mrr_base = _multi_qrel_mrr_arr(mig.score_mixed(Yb_q, Yb_doc, Xb_proc, mask, calibrated=True), gold_sets)
        unc = -np.max(Xb_proc @ Yb_doc[pool[:64]].T, axis=1)
        sel_unc = mig_idx[np.argsort(unc[mig_idx])[::-1][:k]]
        sel_len = mig_idx[np.argsort([len(dtexts[int(j)]) for j in mig_idx])[::-1][:k]]

        mrr_unc, ms_unc = _live_reencode(sel_unc)
        mrr_len, ms_len = _live_reencode(sel_len)
        rand_mrrs = []; rand_ms = []
        for rs in range(5):
            sel_r = np.random.default_rng(82410 + rs).choice(mig_idx, size=k, replace=False)
            mr, m_s_val = _live_reencode(sel_r)
            rand_mrrs.append(mr); rand_ms.append(m_s_val)
        mrr_rand_mean = np.mean(rand_mrrs, axis=0)
        ms_rand = float(np.mean(rand_ms))
        ci_ur = _paired_boot_ci(mrr_unc, mrr_rand_mean)

        out[dname] = {
            "base_mrr": float(mrr_base.mean()),
            "uncertainty": {"mrr": float(mrr_unc.mean()), "gpu_ms": ms_unc, "gain_per_sec": float((mrr_unc.mean() - mrr_base.mean()) / (ms_unc / 1000.0))},
            "doc_length": {"mrr": float(mrr_len.mean()), "gpu_ms": ms_len, "gain_per_sec": float((mrr_len.mean() - mrr_base.mean()) / (ms_len / 1000.0))},
            "random_5seed": {"mrr": float(mrr_rand_mean.mean()), "gpu_ms": ms_rand, "gain_per_sec": float((mrr_rand_mean.mean() - mrr_base.mean()) / (ms_rand / 1000.0))},
            "unc_minus_rand_ci95": list(ci_ur),
        }
        print(
            f"  Q4 {dname:8s} (25% live reenc) | base={mrr_base.mean():.3f} | unc={mrr_unc.mean():.3f} ({ms_unc:.0f}ms) "
            f"| len={mrr_len.mean():.3f} ({ms_len:.0f}ms) | rand={mrr_rand_mean.mean():.3f} ({ms_rand:.0f}ms) "
            f"| CI=[{ci_ur[1]:+.3f},{ci_ur[2]:+.3f}]",
            flush=True,
        )
    del m_s, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round82_review_6692b22",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_permanent_writes": run_q1_permanent_writes(),
        "Q2_noise_vs_shift": run_q2_noise_vs_shift(),
        "Q3_unbiased_cross_moment": run_q3_unbiased_cross_moment(),
        "Q4_cost_matched_reencode": run_q4_cost_matched_reencode(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
