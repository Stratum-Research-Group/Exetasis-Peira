#!/usr/bin/env python3
"""
research_round86.py — Round 86 directly answering review commit 18c652a:
  - Q1 (CRITICAL): Detecting new directions OUTSIDE the cached subspace across
        100 fresh paired streams (86300..86399, K in {32, 64}):
          * r85_matrix_check
          * r86_sv1_energy (sigma_1^2/||R||_F^2 > 0.18 AND sigma_1/sqrt(K) > 0.009)
          * r86_split_predict (estimate lead dir on first half, freeze, test disjoint half)
        Tests clean, n08, n15, coupling_0.10, and ext_both_0.30 at sigma in {0.01,0.08,0.15}
        plus ext_both_0.10 at sigma=0.01.
  - Q2 (CRITICAL): Score the read that was ACTUALLY served! Saves exact pre-update
        (perm, prov, vid) and candidate predictions at read time; scores them ONLY
        when an independent correction for that version arrives (40 paired streams,
        randomized regime order: stationary / drift / high-bias).
  - Q3 (HIGH): Interruptible challenger schedule where surprise is monitored on
        EVERY observation (can interrupt a mid-cycle candidate and restart from a
        recent buffer!). Compares periodic_64, early_only, and interruptible_combined.
        Profiles dense FP32 RLS under the SAME tracemalloc profiler AND measures
        untraced p99/max latency separately.
  - Q4 (MEDIUM): Multi-mask (5 masks) immutable-snapshot GPU deadline benchmark
        on FULL SciFact & NFCorpus with explicit setup time, rotated order,
        p95/p99 response times, and missed-deadline counts.

Writes runs_v3/research_round86/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
import tracemalloc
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round86"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 86999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: External-direction detection (r85 vs sv1_energy vs split_predict)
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
        op_UV.append((U.astype(np.float32), sv, V.astype(np.float32)))
    noise_s4 = 0.01
    if scen == "clean":
        ops[4] = ops[0].copy()
    elif scen == "n08":
        ops[4] = ops[0].copy(); noise_s4 = 0.08
    elif scen == "n15":
        ops[4] = ops[0].copy(); noise_s4 = 0.15
    elif scen == "coupling_0.10":
        U0, _, V0 = op_UV[0]
        ops[4] = ops[0] + 0.10 * np.outer(U0[:, 0], V0[:, 1])
    elif scen.startswith("ext_both_"):
        parts = scen.split("_")
        strength = float(parts[2])
        noise_s4 = float(parts[3])
        U0, _, V0 = op_UV[0]
        # Orthogonal rank-1 term strictly outside BOTH cached spans U0 and V0
        ru = rng.normal(size=d).astype(np.float32)
        ru -= U0 @ (U0.T @ ru); ru /= (np.linalg.norm(ru) + 1e-8)
        rv = rng.normal(size=d).astype(np.float32)
        rv -= V0 @ (V0.T @ rv); rv /= (np.linalg.norm(rv) + 1e-8)
        ops[4] = ops[0] + strength * np.outer(ru, rv)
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


def _gate_q1(U_s, sv, V_s, R_m, X_m, mode: str) -> bool:
    for k in range(len(sv)):
        z = X_m @ V_s[:, k]; e = R_m @ U_s[:, k]
        zz = float(np.dot(z, z))
        if zz < 0.05 or abs(float(np.dot(z, e))) >= 0.5 * float(sv[k]) * zz:
            return False
    Z = X_m @ V_s; E = R_m @ U_s
    if np.linalg.cond(Z) > 100.0:
        return False
    B_hat, _, _, _ = np.linalg.lstsq(Z, E, rcond=None)
    if float(np.linalg.norm(B_hat, 2)) >= 0.175:
        return False
    if mode == "r85_matrix":
        return True
    if mode == "r86_sv1_energy":
        K = R_m.shape[0]
        sv_r = np.linalg.svd(R_m, compute_uv=False)
        e_tot = float(np.sum(sv_r ** 2)) + 1e-12
        lead_frac = float((sv_r[0] ** 2) / e_tot)
        lead_rms = float(sv_r[0] / math.sqrt(K))
        if lead_frac > 0.18 and lead_rms > 0.009:
            return False
        return True
    if mode == "r86_split_predict":
        # Estimate lead residual direction (u1, v1) on first half, freeze, test disjoint second half!
        h = R_m.shape[0] // 2
        R1, X1 = R_m[:h], X_m[:h]
        R2, X2 = R_m[h:], X_m[h:]
        U1, _, _ = np.linalg.svd(R1, full_matrices=False)
        # Estimate cross-moment top pair on block 1: C1 = R1^T X1 / h
        C1 = (R1.T @ X1) / max(h, 1)
        uc, sc, vtc = np.linalg.svd(C1, full_matrices=False)
        u1, v1 = uc[:, 0], vtc[0, :]
        # Test prediction correlation on strictly disjoint block 2
        z2 = X2 @ v1; e2 = R2 @ u1
        denom = math.sqrt(float(np.dot(z2, z2)) * float(np.dot(e2, e2))) + 1e-12
        corr = abs(float(np.dot(z2, e2))) / denom
        # Reject if frozen direction predicts significant residual correlation on held-out half
        # (under null, corr ~ 1/sqrt(h) ~ 0.18 at h=32; reject > 0.45)
        return corr < (0.50 if h <= 16 else 0.38)
    return True


def _eval_q1(seed: int, scen: str, mode: str, K_eval: int) -> Tuple[int, int]:
    F0, X_all, Y_all, dwell = _gen_q1_stream(seed, scen)
    d = F0.shape[0]; T = len(X_all); r_start = 4 * dwell
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    pending_id: Optional[int] = None; pending_rc: List[np.ndarray] = []; pending_x: List[np.ndarray] = []
    waiting = False; restored_d0 = False; wrong_switch = False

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
                for ci, (cid, cu, cv, _, _, _) in enumerate(cache):
                    ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                    g_t = e_lr2 - ce * ce
                    if g_t > best_g and ce < 0.50 * e_lr:
                        best_g = g_t; best_idx = ci
                if best_idx >= 0:
                    pending_id = cache[best_idx][0]; pending_rc = []; pending_x = []; waiting = True; continue
                waiting = False
            else:
                match_idx = -1
                for ci, (cid, *_) in enumerate(cache):
                    if cid == pending_id:
                        match_idx = ci; break
                if match_idx < 0:
                    pending_id = None; pending_rc = []; pending_x = []; waiting = False
                else:
                    cid, cu, cv, uu, sv, vu = cache[match_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    pending_rc.append(rc); pending_x.append(x); waiting = True
                    if len(pending_rc) >= K_eval:
                        R_m = np.vstack(pending_rc); X_m = np.vstack(pending_x)
                        if _scaled_unbiased_S(R_m, X_m, d) < 0.15 and _gate_q1(uu, sv, vu, R_m, X_m, mode):
                            cache.pop(match_idx)
                            if float(np.linalg.norm(cur_U)) > 1e-5:
                                uu_c, sv_c, vt_c = np.linalg.svd(cur_U @ cur_V.T, full_matrices=False)
                                cr_c = cur_U.shape[1]
                                cache.append((cur_id, cur_U, cur_V, uu_c[:, :cr_c], sv_c[:cr_c], vt_c[:cr_c, :].T))
                            cur_id, cur_U, cur_V = cid, cu, cv; roll_err = 0.0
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
                uu_c, sv_c, vt_c = np.linalg.svd(cur_U @ cur_V.T, full_matrices=False)
                cr_c = cur_U.shape[1]
                cache.append((cur_id, cur_U, cur_V, uu_c[:, :cr_c], sv_c[:cr_c], vt_c[:cr_c, :].T))
                if len(cache) > 4:
                    cache.pop(0)
                pending_id = None; pending_rc = []; pending_x = []; waiting = False
            cur_id = next_id; next_id += 1
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    is_changed = scen not in ("clean", "n08", "n15")
    if is_changed and restored_d0:
        wrong_switch = True
    return int(restored_d0), int(wrong_switch)


def run_q1_external_dirs() -> Dict[str, Any]:
    seeds = list(range(86300, 86400))
    scens = ("clean", "n08", "n15", "coupling_0.10", "ext_both_0.30_0.01", "ext_both_0.10_0.01", "ext_both_0.30_0.08", "ext_both_0.30_0.15")
    out = {}
    for label, mode, K_ev in (
        ("r85_matrix_K32", "r85_matrix", 32),
        ("sv1_energy_K32", "r86_sv1_energy", 32),
        ("split_pred_K32", "r86_split_predict", 32),
        ("split_pred_K64", "r86_split_predict", 64),
    ):
        m = {}
        for sc in scens:
            rs = [_eval_q1(s, sc, mode, K_ev) for s in seeds]
            m[sc] = {"restores_pct": float(100.0 * np.mean([r[0] for r in rs])), "wrong_pct": float(100.0 * np.mean([r[1] for r in rs]))}
        out[label] = m
        print(
            f"  Q1 {label:15s} | ret={m['clean']['restores_pct']:.0f}/{m['n08']['restores_pct']:.0f}/{m['n15']['restores_pct']:.0f} "
            f"| coup.1={m['coupling_0.10']['wrong_pct']:.0f}% | ext.3/.01={m['ext_both_0.30_0.01']['wrong_pct']:.0f}% "
            f"ext.1/.01={m['ext_both_0.10_0.01']['wrong_pct']:.0f}% ext.3/.08={m['ext_both_0.30_0.08']['wrong_pct']:.0f}% "
            f"ext.3/.15={m['ext_both_0.30_0.15']['wrong_pct']:.0f}%",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Score the read that was ACTUALLY served (saved pre-update predictions)
# ---------------------------------------------------------------------------
def run_q2_actual_served_blend() -> Dict[str, Any]:
    d, K, n_events, n_facts, budget, cap, delay = 32, 16, 360, 40, 0.25, 20.0, 10
    n_seeds = 40
    grid_w = [0.00, 0.10, 0.25, 0.50]
    policies = ("w=0.00", "w=0.10", "w=0.25", "w=0.50", "hedge_served_actual")
    res: Dict[str, List[float]] = {p: [] for p in policies}

    for seed in range(86400, 86400 + n_seeds):
        rng = np.random.default_rng(seed)
        true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        # Randomize regime order per seed!
        order_reg = rng.permutation(["stat", "drift", "highbias"])
        has_shift = np.zeros(n_facts, dtype=bool)
        events = []
        for i in range(n_events):
            reg = order_reg[i // 120]
            shift_p, bias_s = (0.00, 0.20) if reg == "stat" else ((0.12, 0.20) if reg == "drift" else (0.00, 0.35))
            fid = int(rng.integers(0, n_facts))
            if rng.random() < shift_p:
                has_shift[fid] = True
            cur_truth = shifted_vals[fid].astype(np.float64) if has_shift[fid] else true_vals[fid].astype(np.float64)
            is_p = bool(rng.random() < 0.50)
            if is_p:
                ne = 12 if rng.random() < 0.5 else 14
                bias = bias_s * rng.normal(size=d)
                obs = np.vstack([
                    cur_truth[None, :] + bias[None, :] + 0.12 * rng.normal(size=(ne, d)),
                    cur_truth[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                ])
            else:
                obs = cur_truth[None, :] + 0.20 * rng.normal(size=(K, d))
            aud_says_poison = (not is_p) if (rng.random() < 0.10) else is_p
            events.append({"vid": i, "fid": fid, "is_poison": is_p, "aud_says_poison": aud_says_poison, "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0)})

        aud_tmp = TokenBucketAuditor(budget=budget, cap=cap)
        audit_flags = [aud_tmp.observe(ev["obs"])[0] for ev in events]

        for pol in policies:
            mem = true_vals.copy().astype(np.float64)
            prov: Dict[int, Tuple[int, np.ndarray]] = {}
            pending: List[Tuple[int, Dict[str, Any], Optional[np.ndarray]]] = []
            log_w = np.zeros(len(grid_w), dtype=np.float64)
            served_errs = []

            def _resolve(rt_max: int) -> None:
                nonlocal pending, log_w
                still = []
                for rt, pev, saved_preds in pending:
                    if rt <= rt_max:
                        fid_p, vid_p = pev["fid"], pev["vid"]
                        cur_v = prov[fid_p][0] if fid_p in prov else None
                        if not (cur_v is not None and cur_v > vid_p):
                            # Score the ACTUAL SAVED pre-update candidate predictions against independent correction!
                            if saved_preds is not None and not pev["aud_says_poison"]:
                                y_indep = pev["prop"]
                                losses = np.sum((saved_preds - y_indep[None, :]) ** 2, axis=1)
                                log_w = 0.92 * log_w - 2.0 * losses
                                log_w -= np.max(log_w)
                            if not pev["aud_says_poison"]:
                                mem[fid_p] = 0.7 * mem[fid_p] + 0.3 * pev["prop"]
                            prov.pop(fid_p, None)
                    else:
                        still.append((rt, pev, saved_preds))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                saved_preds: Optional[np.ndarray] = None
                if fid in prov:
                    m_vec = mem[fid]; p_vec = prov[fid][1]
                    saved_preds = np.vstack([(1.0 - gw) * m_vec + gw * p_vec for gw in grid_w])
                    if pol == "hedge_served_actual":
                        probs = np.exp(log_w); probs /= np.sum(probs)
                        w_use = float(np.dot(probs, grid_w))
                    else:
                        w_use = float(pol.split("=")[1])
                    pred = (1.0 - w_use) * m_vec + w_use * p_vec
                else:
                    pred = mem[fid]
                served_errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if audit_flags[i]:
                    pending.append((i + delay, ev, saved_preds))
                else:
                    prov[fid] = (ev["vid"], ev["prop"])
            _resolve(10**9)
            res[pol].append(float(np.mean(served_errs)))

    summary = {p: float(np.mean(v)) for p, v in res.items()}
    ci_10 = _paired_boot_ci(np.array(res["hedge_served_actual"]), np.array(res["w=0.10"]))
    ci_50 = _paired_boot_ci(np.array(res["hedge_served_actual"]), np.array(res["w=0.50"]))
    print(
        f"  Q2 served-actual (40s) | w0={summary['w=0.00']:.4f} w.10={summary['w=0.10']:.4f} "
        f"w.25={summary['w=0.25']:.4f} w.50={summary['w=0.50']:.4f} | hedge_actual={summary['hedge_served_actual']:.4f} "
        f"(vs .10 CI=[{ci_10[1]:+.4f},{ci_10[2]:+.4f}], vs .50 CI=[{ci_50[1]:+.4f},{ci_50[2]:+.4f}])",
        flush=True,
    )
    return {"served_mse": summary, "hedge_minus_w010_ci95": list(ci_10), "hedge_minus_w050_ci95": list(ci_50)}


# ---------------------------------------------------------------------------
# Q3: Interruptible challenger + dense RLS tracemalloc parity + untraced latency
# ---------------------------------------------------------------------------
def _run_rf_q3(X, Y_obs, Y_lat, r: int, mode: str, trace: bool = False) -> Dict[str, Any]:
    T, d = X.shape; k_buf = 2 * r
    if trace:
        tracemalloc.start()
    X_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    Y_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0; U0: Optional[np.ndarray] = None; M: Optional[np.ndarray] = None
    c_X: List[np.ndarray] = []; c_Y: List[np.ndarray] = []
    Uc: Optional[np.ndarray] = None; Mc: Optional[np.ndarray] = None
    inc_ev: List[float] = []; chl_ev: List[float] = []
    rec_X: List[np.ndarray] = []; rec_Y: List[np.ndarray] = []
    lat_e = np.empty(T, dtype=np.float64); step_us = []
    fits = 0; refreshes = 0; early_flags = 0; displaced = 0
    err_ema = 0.0; jump_cnt = 0; active = (mode == "periodic_64" or mode == "interruptible")

    for t in range(T):
        ts = time.perf_counter()
        x, y, yl = X[t], Y_obs[t], Y_lat[t]
        if U0 is None or M is None:
            assert X_buf is not None and Y_buf is not None
            X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
            lat_e[t] = float(np.linalg.norm(yl))
            if buf_n >= k_buf:
                _, _, Vt_y = np.linalg.svd(Y_buf, full_matrices=False)
                U0 = Vt_y[:r, :].T.copy().astype(np.float32)
                M = np.zeros((r, d), dtype=np.float32)
                Z_buf = Y_buf @ U0
                for _ in range(20):
                    for bi in range(k_buf):
                        M += 0.9 * np.outer(Z_buf[bi] - M @ X_buf[bi], X_buf[bi])
                X_buf = None; Y_buf = None; Z_buf = None; Vt_y = None
                err_ema = float(np.linalg.norm(y))
        else:
            rec_X.append(x); rec_Y.append(y)
            if len(rec_X) > 32:
                rec_X.pop(0); rec_Y.pop(0)
            y_inc = U0 @ (M @ x)
            e_inc = float(np.linalg.norm(y - y_inc))
            lat_e[t] = float(np.linalg.norm(yl - y_inc))
            denom = float(np.dot(x, x)) + 1e-6

            # Monitor surprise on EVERY observation!
            if mode in ("early_only", "interruptible") and t >= 64:
                if e_inc > 1.5 * max(err_ema, 0.04):
                    jump_cnt += 1
                    if jump_cnt >= 3:
                        early_flags += 1; jump_cnt = 0
                        if active and (Uc is not None or len(c_X) > 0):
                            displaced += 1
                        # Restart fresh candidate fit from bounded recent buffer
                        active = True; c_X = list(rec_X[-16:]); c_Y = list(rec_Y[-16:])
                        Uc = None; Mc = None; inc_ev = []; chl_ev = []
                else:
                    jump_cnt = 0
            err_ema = 0.95 * err_ema + 0.05 * e_inc
            M += (1.0 / denom) * np.outer(U0.T @ y - M @ x, x)

            if active:
                if Uc is None or Mc is None:
                    c_X.append(x); c_Y.append(y)
                    if len(c_X) >= 32:
                        Xc = np.vstack(c_X[-32:]); Yc = np.vstack(c_Y[-32:])
                        _, _, Vt_c = np.linalg.svd(Yc, full_matrices=False)
                        Uc = Vt_c[:r, :].T.copy().astype(np.float32)
                        Mc = np.zeros((r, d), dtype=np.float32)
                        Zc = Yc @ Uc
                        for _ in range(15):
                            for bi in range(32):
                                Mc += 0.9 * np.outer(Zc[bi] - Mc @ Xc[bi], Xc[bi])
                        fits += 1; c_X = []; c_Y = []; inc_ev = []; chl_ev = []
                        del Xc, Yc, Zc, Vt_c
                else:
                    inc_ev.append(e_inc)
                    chl_ev.append(float(np.linalg.norm(y - Uc @ (Mc @ x))))
                    Mc += (1.0 / denom) * np.outer(Uc.T @ y - Mc @ x, x)
                    if len(inc_ev) >= 32:
                        if float(np.mean(chl_ev)) < 0.95 * float(np.mean(inc_ev)):
                            U0, M = Uc, Mc; refreshes += 1
                        Uc = None; Mc = None; inc_ev = []; chl_ev = []
                        if mode == "early_only":
                            active = False
        step_us.append((time.perf_counter() - ts) * 1e6)

    tm_peak = 0
    if trace:
        _, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return {
        "full_lat_l2": float(lat_e.mean()), "fits": float(fits), "refreshes": float(refreshes),
        "early_flags": float(early_flags), "displaced": float(displaced),
        "p99_us": float(np.quantile(step_us, 0.99)), "max_us": float(np.max(step_us)),
        "tm_peak_bytes": int(tm_peak),
    }


def _profile_dense_rls(X, Y_obs) -> int:
    d = X.shape[1]
    tracemalloc.start()
    F = np.zeros((d, d), dtype=np.float32); P = np.eye(d, dtype=np.float32) * 100.0
    for t in range(len(X)):
        F, P = _rls_update_f32(F, P, X[t], Y_obs[t], forget=1.0)
    _, pk = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return int(pk)


def run_q3_interruptible_challenger() -> Dict[str, Any]:
    d, r, T, n_seeds = 128, 16, 512, 20
    out = {}
    for scen, ns in (("stationary", 0.15), ("abrupt", 0.01), ("abrupt", 0.15), ("gradual", 0.15)):
        row = {}
        for mode in ("periodic_64", "early_only", "interruptible"):
            rs = []
            for seed in range(86500, 86500 + n_seeds):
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
                # Untraced latency measurement
                rs.append(_run_rf_q3(X, Y_obs, Y_lat, r, mode, trace=False))
            row[mode] = {
                "full_lat_l2": float(np.mean([x["full_lat_l2"] for x in rs])),
                "fits": float(np.mean([x["fits"] for x in rs])),
                "refreshes": float(np.mean([x["refreshes"] for x in rs])),
                "early_flags": float(np.mean([x["early_flags"] for x in rs])),
                "displaced": float(np.mean([x["displaced"] for x in rs])),
                "p99_us_untraced": float(np.mean([x["p99_us"] for x in rs])),
                "max_us_untraced": float(np.max([x["max_us"] for x in rs])),
            }
        out[f"{scen}_s={ns:.2f}"] = row
        p, i_m = row["periodic_64"], row["interruptible"]
        print(
            f"  Q3 {scen:10s} s={ns:.2f} | per={p['full_lat_l2']:.4f} intr={i_m['full_lat_l2']:.4f} "
            f"(flags={i_m['early_flags']:.1f}, disp={i_m['displaced']:.1f}, repl={i_m['refreshes']:.1f}) "
            f"| untraced p99={i_m['p99_us_untraced']:.0f}us max={i_m['max_us_untraced']:.0f}us",
            flush=True,
        )

    # Same-profiler tracemalloc comparison: interruptible vs dense FP32 RLS at d=128
    rng = np.random.default_rng(86599)
    X_p = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
    Y_p = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
    tm_intr = _run_rf_q3(X_p, Y_p, Y_p, r, "interruptible", trace=True)["tm_peak_bytes"]
    tm_dense = _profile_dense_rls(X_p, Y_p)
    out["tracemalloc_parity_d128"] = {"interruptible_peak_bytes": tm_intr, "dense_rls_peak_bytes": tm_dense}
    print(f"  Q3 tracemalloc d=128 | interruptible={tm_intr}B vs dense_rls={tm_dense}B", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: 5-mask immutable-snapshot GPU deadline benchmark (random vs uncertainty)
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


def run_q4_5mask_deadline() -> Dict[str, Any]:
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
    for dname, data_dir, deadline_s in (("SciFact", SCIFACT_DIR, 2.0), ("NFCorpus", NFCORPUS_DIR, 3.0)):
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
        pool = np.arange(min(512, len(cids)), dtype=np.int64)
        dtexts = [cmap[c] for c in cids]; qtexts = [qmap[q] for q in sel_qids]

        t_setup = time.perf_counter()
        X_doc = _norm_rows(np.asarray(m_s.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        mig = RollingIndexMigrator().fit(X_doc[pool], Yb_doc[pool], n_probe_q=40)
        Xb_proc = mig.project_docs(X_doc)
        setup_ms = (time.perf_counter() - t_setup) * 1000.0

        _ = m_bb.encode(dtexts[:64], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        if device == "cuda":
            torch.cuda.synchronize()

        mu_l, mr_l = [], []; resp_u, resp_r = [], []; ov_u = ov_r = 0
        for mi in range(5):
            cum = np.random.default_rng(86700 + mi).permutation(len(cids))
            mask = np.zeros(len(cids), dtype=bool)
            mask[cum[:int(round(0.75 * len(cids)))]] = True
            mig_idx = np.where(mask)[0]

            def _run_imm(order_fn, sr=None):
                cY, cM = Yb_doc.copy(), mask.copy()
                t0 = time.perf_counter()
                ordered = order_fn(mig_idx, sr)
                c_mrr = _multi_qrel_mrr_arr(mig.score_mixed(Yb_q, cY, Xb_proc, cM, calibrated=True), gold_sets)
                done = 0; ov = 0
                while done < len(ordered):
                    rem = deadline_s - (time.perf_counter() - t0)
                    if rem <= 0.35:
                        break
                    bs = 64 if rem > 1.0 else (32 if rem > 0.6 else 16)
                    chunk = ordered[done:done + bs]
                    vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in chunk], batch_size=bs, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    candY, candM = cY.copy(), cM.copy()
                    candY[chunk] = vecs; candM[chunk] = False
                    sims = mig.score_mixed(Yb_q, candY, Xb_proc, candM, calibrated=True)
                    if (time.perf_counter() - t0) <= deadline_s:
                        cY, cM = candY, candM; c_mrr = _multi_qrel_mrr_arr(sims, gold_sets); done += len(chunk)
                    else:
                        ov += 1; break
                return c_mrr, (time.perf_counter() - t0) * 1000.0, ov

            order_pair = [("unc", lambda ia, _: ia[np.argsort(-np.max(Xb_proc[ia] @ Yb_doc[pool[:64]].T, axis=1))[::-1]], None),
                          ("rand", lambda ia, sr: np.random.default_rng(sr).permutation(ia), 86800 + mi)]
            if mi % 2 == 1:
                order_pair.reverse()
            for pname, fn, sr in order_pair:
                marr, tms, ov = _run_imm(fn, sr)
                if pname == "unc":
                    mu_l.append(marr); resp_u.append(tms); ov_u += ov
                else:
                    mr_l.append(marr); resp_r.append(tms); ov_r += ov

        mu, mr = np.mean(mu_l, axis=0), np.mean(mr_l, axis=0)
        ci = _paired_boot_ci(mu, mr)
        out[dname] = {
            "setup_ms": setup_ms, "deadline_s": deadline_s,
            "unc": {"mrr": float(mu.mean()), "p95_ms": float(np.quantile(resp_u, 0.95)), "max_ms": float(np.max(resp_u)), "overruns": ov_u},
            "rand": {"mrr": float(mr.mean()), "p95_ms": float(np.quantile(resp_r, 0.95)), "max_ms": float(np.max(resp_r)), "overruns": ov_r},
            "unc_minus_rand_ci95": list(ci),
        }
        print(
            f"  Q4 {dname:8s} (5 masks, setup={setup_ms:.0f}ms) | unc={mu.mean():.3f} (max={np.max(resp_u):.0f}ms, ov={ov_u}) "
            f"| rand={mr.mean():.3f} (max={np.max(resp_r):.0f}ms, ov={ov_r}) | CI=[{ci[1]:+.3f},{ci[2]:+.3f}]",
            flush=True,
        )
    del m_s, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round86_review_18c652a",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_external_dirs": run_q1_external_dirs(),
        "Q2_actual_served_blend": run_q2_actual_served_blend(),
        "Q3_interruptible_challenger": run_q3_interruptible_challenger(),
        "Q4_5mask_deadline": run_q4_5mask_deadline(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
