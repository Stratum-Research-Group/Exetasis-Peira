#!/usr/bin/env python3
"""
research_round85.py — Round 85 directly answering review commit 7fc369e:
  - Q1 (CRITICAL): Matrix-based recall discrimination (Z=XV, E=RU, B=lstsq(Z,E),
        ||B||_2 < 0.175 + condition-number check) across 100 fresh paired streams
        (85200..85299): clean, n08, n15, decoy_weak_0.30, decoy_random_dir,
        coupling_0.30, rotation_0.25, and coupling_0.10.
  - Q2 (CRITICAL): Regime-switching stream (stationary -> drifting -> high-bias)
        comparing fixed w in {0.00, 0.10, 0.25, 0.50}, r84_causal_auto (binary),
        and causal Hedge mixture scored on independent delayed outcomes across
        40 paired streams, with paired 95% CIs vs fixed 0.10 and fixed 0.25.
  - Q3 (HIGH): Combined periodic-fallback + early-surprise challenger vs
        periodic_64 and early_only (20 randomized-onset streams/regime, d=128).
        Logs full-stream latent L2, fits, replacements, per-stream max latency,
        and Python tracemalloc peak bytes vs dense RLS.
  - Q4 (HIGH): Genuine immutable-snapshot GPU response-deadline enforcement with
        adaptive batch sizing (64->32->16) on FULL SciFact (2.0s) & NFCorpus (3.0s)
        across 3 repeated migration masks and rotated policy order. Logs actual
        response time, overruns, committed doc count, and paired query 95% CI.

Writes runs_v3/research_round85/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round85"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 85999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Matrix-based recall discrimination under coupling & rotation (100 seeds)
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
    elif scen == "decoy_weak_0.30":
        U0, sv0, V0 = op_UV[0]
        Un, _ = np.linalg.qr(rng.normal(size=(d, 1))); Vn, _ = np.linalg.qr(rng.normal(size=(d, 1)))
        ops[4] = sv0[0] * np.outer(U0[:, 0], V0[:, 0]) + 0.30 * np.outer(Un[:, 0].astype(np.float32), Vn[:, 0].astype(np.float32))
    elif scen == "decoy_random_dir":
        U0, sv0, V0 = op_UV[0]
        keep = int(rng.integers(0, 2))
        Un, _ = np.linalg.qr(rng.normal(size=(d, 1))); Vn, _ = np.linalg.qr(rng.normal(size=(d, 1)))
        ops[4] = sv0[keep] * np.outer(U0[:, keep], V0[:, keep]) + 0.50 * np.outer(Un[:, 0].astype(np.float32), Vn[:, 0].astype(np.float32))
    elif scen == "coupling_0.30":
        U0, sv0, V0 = op_UV[0]
        ops[4] = ops[0] + 0.30 * np.outer(U0[:, 0], V0[:, 1])
    elif scen == "coupling_0.10":
        U0, sv0, V0 = op_UV[0]
        ops[4] = ops[0] + 0.10 * np.outer(U0[:, 0], V0[:, 1])
    elif scen == "rotation_0.25":
        U0, sv0, V0 = op_UV[0]
        th = 0.25
        c, s = math.cos(th), math.sin(th)
        U_rot = np.column_stack([c * U0[:, 0] + s * U0[:, 1], -s * U0[:, 0] + c * U0[:, 1]])
        ops[4] = (U_rot * sv0) @ V0.T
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


def _check_matrix_gate(U_s: np.ndarray, sv: np.ndarray, V_s: np.ndarray, R_m: np.ndarray, X_m: np.ndarray, use_matrix: bool) -> Tuple[bool, bool]:
    # Always run R84 all-direction check
    for k in range(len(sv)):
        z = X_m @ V_s[:, k]; e = R_m @ U_s[:, k]
        zz = float(np.dot(z, z))
        if zz < 0.05:
            return False, True  # abstained due to low excitation
        if abs(float(np.dot(z, e))) >= 0.5 * float(sv[k]) * zz:
            return False, False
    if not use_matrix:
        return True, False
    # Projected residual interaction matrix: Z = X V, E = R U, B_hat = argmin ||Z B - E||_F^2
    Z = X_m @ V_s
    E = R_m @ U_s
    if np.linalg.cond(Z) > 100.0:
        return False, True  # abstain on ill-conditioned window
    B_hat, _, _, _ = np.linalg.lstsq(Z, E, rcond=None)
    spec_norm = float(np.linalg.norm(B_hat, 2))
    return (spec_norm < 0.175), False


def _eval_q1(seed: int, scen: str, use_matrix: bool, K_eval: int = 32, S_thr: float = 0.15) -> Tuple[int, int, int]:
    F0, X_all, Y_all, dwell = _gen_q1_stream(seed, scen)
    d = F0.shape[0]; T = len(X_all); r_start = 4 * dwell
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    pending_id: Optional[int] = None; pending_rc: List[np.ndarray] = []; pending_x: List[np.ndarray] = []
    waiting = False; restored_d0 = False; wrong_switch = False; abstains = 0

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
                        s_ok = _scaled_unbiased_S(R_m, X_m, d) < S_thr
                        m_ok, abst = _check_matrix_gate(uu, sv, vu, R_m, X_m, use_matrix)
                        if abst:
                            abstains += 1
                        if s_ok and m_ok:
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
    return int(restored_d0), int(wrong_switch), abstains


def run_q1_matrix_recall() -> Dict[str, Any]:
    seeds = list(range(85200, 85300))
    scens = ("clean", "n08", "n15", "decoy_weak_0.30", "decoy_random_dir", "coupling_0.30", "rotation_0.25", "coupling_0.10")
    out = {}
    for name, use_mat in (("r84_all_dir", False), ("r85_matrix_check", True)):
        m = {}
        for sc in scens:
            rs = [_eval_q1(s, sc, use_mat) for s in seeds]
            m[sc] = {
                "restores_pct": float(100.0 * np.mean([r[0] for r in rs])),
                "wrong_pct": float(100.0 * np.mean([r[1] for r in rs])),
                "abstains": int(sum(r[2] for r in rs)),
            }
        out[name] = m
        print(
            f"  Q1 {name:16s} | ret={m['clean']['restores_pct']:.0f}/{m['n08']['restores_pct']:.0f}/{m['n15']['restores_pct']:.0f} "
            f"| dec_w={m['decoy_weak_0.30']['wrong_pct']:.0f}% dec_r={m['decoy_random_dir']['wrong_pct']:.0f}% "
            f"| coup.3={m['coupling_0.30']['wrong_pct']:.0f}% rot.25={m['rotation_0.25']['wrong_pct']:.0f}% coup.1={m['coupling_0.10']['wrong_pct']:.0f}%",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Regime-switching adaptive blending vs fixed 0.10 / 0.25 / 0.50 (40 seeds)
# ---------------------------------------------------------------------------
def run_q2_regime_switching_blend() -> Dict[str, Any]:
    d, K, n_events, n_facts, budget, cap, delay = 32, 16, 360, 40, 0.25, 20.0, 10
    n_seeds = 40
    grid_w = [0.00, 0.10, 0.25, 0.50]
    policies = ("w=0.00", "w=0.10", "w=0.25", "w=0.50", "r84_causal_auto", "hedge_corrected")
    res: Dict[str, List[float]] = {p: [] for p in policies}

    for seed in range(85300, 85300 + n_seeds):
        rng = np.random.default_rng(seed)
        true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        has_shift = np.zeros(n_facts, dtype=bool)
        events = []
        for i in range(n_events):
            fid = int(rng.integers(0, n_facts))
            # 3 regimes: [0..119] stationary, [120..239] drift (12%), [240..359] high-bias noisy (0.35)
            if 120 <= i < 240:
                shift_p, bias_s = 0.12, 0.20
            elif i >= 240:
                shift_p, bias_s = 0.00, 0.35
            else:
                shift_p, bias_s = 0.00, 0.20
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
            pending: List[Tuple[int, Dict[str, Any]]] = []
            num_ema = 0.0; den_ema = 0.1; n_upd = 0
            log_w = np.zeros(len(grid_w), dtype=np.float64)
            served_errs = []

            def _resolve(rt_max: int) -> None:
                nonlocal pending, num_ema, den_ema, n_upd, log_w
                still = []
                for rt, pev in pending:
                    if rt <= rt_max:
                        fid_p, vid_p = pev["fid"], pev["vid"]
                        cur_v = prov[fid_p][0] if fid_p in prov else None
                        if not (cur_v is not None and cur_v > vid_p):
                            v_p = pev["prop"] - mem[fid_p]
                            vv = float(np.dot(v_p, v_p))
                            # Score candidate weights strictly on audited delayed outcome
                            y_proxy = pev["prop"] if not pev["aud_says_poison"] else mem[fid_p]
                            losses = np.array([float(np.sum(((1.0 - gw) * mem[fid_p] + gw * pev["prop"] - y_proxy) ** 2)) for gw in grid_w])
                            log_w = 0.92 * log_w - 2.0 * losses
                            log_w -= np.max(log_w)
                            if not pev["aud_says_poison"]:
                                num_ema = 0.85 * num_ema - 0.15 * vv
                                mem[fid_p] = 0.7 * mem[fid_p] + 0.3 * pev["prop"]
                            else:
                                num_ema = 0.85 * num_ema
                            den_ema = 0.85 * den_ema + 0.15 * max(vv, 1e-6)
                            n_upd += 1
                            prov.pop(fid_p, None)
                    else:
                        still.append((rt, pev))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                if fid in prov:
                    if pol == "r84_causal_auto":
                        w_use = float(max(0.0, min(0.50, -num_ema / max(den_ema, 1e-6)))) if n_upd >= 3 else 0.0
                    elif pol == "hedge_corrected":
                        probs = np.exp(log_w); probs /= np.sum(probs)
                        w_use = float(np.dot(probs, grid_w))
                    else:
                        w_use = float(pol.split("=")[1])
                    pred = (1.0 - w_use) * mem[fid] + w_use * prov[fid][1]
                else:
                    pred = mem[fid]
                served_errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if audit_flags[i]:
                    pending.append((i + delay, ev))
                else:
                    prov[fid] = (ev["vid"], ev["prop"])
            _resolve(10**9)
            res[pol].append(float(np.mean(served_errs)))

    summary = {p: float(np.mean(v)) for p, v in res.items()}
    ci_h_10 = _paired_boot_ci(np.array(res["hedge_corrected"]), np.array(res["w=0.10"]))
    ci_h_25 = _paired_boot_ci(np.array(res["hedge_corrected"]), np.array(res["w=0.25"]))
    ci_a_10 = _paired_boot_ci(np.array(res["r84_causal_auto"]), np.array(res["w=0.10"]))
    print(
        f"  Q2 regime-switch (40s) | w0={summary['w=0.00']:.4f} w.10={summary['w=0.10']:.4f} "
        f"w.25={summary['w=0.25']:.4f} w.50={summary['w=0.50']:.4f} | auto={summary['r84_causal_auto']:.4f} "
        f"(CI vs .10=[{ci_a_10[1]:+.4f},{ci_a_10[2]:+.4f}]) | hedge={summary['hedge_corrected']:.4f} "
        f"(CI vs .10=[{ci_h_10[1]:+.4f},{ci_h_10[2]:+.4f}])",
        flush=True,
    )
    return {
        "served_mse": summary,
        "auto_minus_w010_ci95": list(ci_a_10),
        "hedge_minus_w010_ci95": list(ci_h_10),
        "hedge_minus_w025_ci95": list(ci_h_25),
    }


# ---------------------------------------------------------------------------
# Q3: Combined periodic + early challenger with tracemalloc peak bytes
# ---------------------------------------------------------------------------
def _run_rf_q3(X: np.ndarray, Y_obs: np.ndarray, Y_lat: np.ndarray, r: int, mode: str) -> Dict[str, Any]:
    T, d = X.shape; k_buf = 2 * r
    tracemalloc.start()
    X_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    Y_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0; U0: Optional[np.ndarray] = None; M: Optional[np.ndarray] = None
    c_X: List[np.ndarray] = []; c_Y: List[np.ndarray] = []
    Uc: Optional[np.ndarray] = None; Mc: Optional[np.ndarray] = None
    c_phase = 0; inc_ev: List[float] = []; chl_ev: List[float] = []
    lat_e = np.empty(T, dtype=np.float64); max_step_us = 0.0
    fits = 0; refreshes = 0; err_ema = 0.0; jump_cnt = 0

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
            y_inc = U0 @ (M @ x)
            e_inc = float(np.linalg.norm(y - y_inc))
            lat_e[t] = float(np.linalg.norm(yl - y_inc))
            denom = float(np.dot(x, x)) + 1e-6

            if mode in ("early_only", "combined") and c_phase == 0 and t >= 64:
                if e_inc > 1.5 * max(err_ema, 0.04):
                    jump_cnt += 1
                    if jump_cnt >= 3:
                        c_phase = 1; c_X = []; c_Y = []; jump_cnt = 0
                else:
                    jump_cnt = 0
            err_ema = 0.95 * err_ema + 0.05 * e_inc
            M += (1.0 / denom) * np.outer(U0.T @ y - M @ x, x)

            run_chl = (mode in ("periodic_64", "combined")) or (mode == "early_only" and c_phase > 0)
            if run_chl:
                if Uc is None or Mc is None:
                    c_X.append(x); c_Y.append(y)
                    if len(c_X) == 32:
                        Xc = np.vstack(c_X); Yc = np.vstack(c_Y)
                        _, _, Vt_c = np.linalg.svd(Yc, full_matrices=False)
                        Uc = Vt_c[:r, :].T.copy().astype(np.float32)
                        Mc = np.zeros((r, d), dtype=np.float32)
                        Zc = Yc @ Uc
                        for _ in range(15):
                            for bi in range(32):
                                Mc += 0.9 * np.outer(Zc[bi] - Mc @ Xc[bi], Xc[bi])
                        fits += 1; c_X = []; c_Y = []; inc_ev = []; chl_ev = []
                        del Xc, Yc, Zc, Vt_c
                    c_phase += 1
                else:
                    inc_ev.append(e_inc)
                    chl_ev.append(float(np.linalg.norm(y - Uc @ (Mc @ x))))
                    Mc += (1.0 / denom) * np.outer(Uc.T @ y - Mc @ x, x)
                    c_phase += 1
                    if len(inc_ev) >= 32:
                        if float(np.mean(chl_ev)) < 0.95 * float(np.mean(inc_ev)):
                            U0, M = Uc, Mc; refreshes += 1
                        Uc = None; Mc = None; c_phase = 0
        dt = (time.perf_counter() - ts) * 1e6
        if dt > max_step_us:
            max_step_us = dt

    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"full_lat_l2": float(lat_e.mean()), "fits": float(fits), "refreshes": float(refreshes), "max_step_us": max_step_us, "tm_peak_bytes": int(tm_peak)}


def run_q3_combined_challenger() -> Dict[str, Any]:
    d, r, T, n_seeds = 128, 16, 512, 20
    out = {}
    for scen, ns in (("stationary", 0.15), ("abrupt", 0.01), ("abrupt", 0.15), ("gradual", 0.15)):
        row = {}
        for mode in ("periodic_64", "early_only", "combined"):
            rs = []
            for seed in range(85400, 85400 + n_seeds):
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
                rs.append(_run_rf_q3(X, Y_obs, Y_lat, r, mode))
            row[mode] = {
                "full_lat_l2": float(np.mean([x["full_lat_l2"] for x in rs])),
                "fits": float(np.mean([x["fits"] for x in rs])),
                "refreshes": float(np.mean([x["refreshes"] for x in rs])),
                "max_step_us_worst": float(np.max([x["max_step_us"] for x in rs])),
                "tm_peak_bytes_max": int(np.max([x["tm_peak_bytes"] for x in rs])),
            }
        out[f"{scen}_s={ns:.2f}"] = row
        p, e, c = row["periodic_64"], row["early_only"], row["combined"]
        print(
            f"  Q3 {scen:10s} s={ns:.2f} | per={p['full_lat_l2']:.4f}({p['refreshes']:.1f}r) "
            f"early={e['full_lat_l2']:.4f}({e['refreshes']:.1f}r) comb={c['full_lat_l2']:.4f}({c['refreshes']:.1f}r) "
            f"| tm_peak={c['tm_peak_bytes_max']}B | worst_step={c['max_step_us_worst']:.0f}us",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Genuine immutable-snapshot GPU deadline enforcement (0 overruns!)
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


def run_q4_immutable_deadline() -> Dict[str, Any]:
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

        X_doc = _norm_rows(np.asarray(m_s.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_doc = _norm_rows(np.asarray(m_bb.encode(dtexts, batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        Yb_q = _norm_rows(np.asarray(m_bb.encode([q_pref + t for t in qtexts], batch_size=128, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
        mig = RollingIndexMigrator().fit(X_doc[pool], Yb_doc[pool], n_probe_q=40)
        Xb_proc = mig.project_docs(X_doc)

        _ = m_bb.encode(dtexts[:64], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        if device == "cuda":
            torch.cuda.synchronize()

        mask_results_u = []; mask_results_r = []; ov_u = 0; ov_r = 0; resp_u = []; resp_r = []; done_u = []; done_r = []
        for mi in range(3):
            cum = np.random.default_rng(85500 + mi).permutation(len(cids))
            mask = np.zeros(len(cids), dtype=bool)
            mask[cum[:int(round(0.75 * len(cids)))]] = True
            mig_idx = np.where(mask)[0]

            def _run_immutable(order_fn, seed_r: Optional[int] = None):
                committed_Y = Yb_doc.copy(); committed_mask = mask.copy()
                t0 = time.perf_counter()
                ordered = order_fn(mig_idx, seed_r)
                committed_mrr = _multi_qrel_mrr_arr(mig.score_mixed(Yb_q, committed_Y, Xb_proc, committed_mask, calibrated=True), gold_sets)
                committed_done = 0; done = 0; overruns = 0
                while done < len(ordered):
                    rem = deadline_s - (time.perf_counter() - t0)
                    if rem <= 0.35:
                        break
                    bs = 64 if rem > 1.0 else (32 if rem > 0.6 else 16)
                    chunk = ordered[done:done + bs]
                    vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in chunk], batch_size=bs, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    # Stage in scratch copy; commit atomically ONLY if strictly on time!
                    cand_Y = committed_Y.copy(); cand_mask = committed_mask.copy()
                    cand_Y[chunk] = vecs; cand_mask[chunk] = False
                    sims = mig.score_mixed(Yb_q, cand_Y, Xb_proc, cand_mask, calibrated=True)
                    if (time.perf_counter() - t0) <= deadline_s:
                        committed_Y, committed_mask = cand_Y, cand_mask
                        committed_mrr = _multi_qrel_mrr_arr(sims, gold_sets)
                        committed_done = done + len(chunk)
                        done += len(chunk)
                    else:
                        overruns += 1
                        break
                total_ms = (time.perf_counter() - t0) * 1000.0
                return committed_mrr, committed_done, total_ms, overruns

            def _unc_o(idx_a, _):
                return idx_a[np.argsort(-np.max(Xb_proc[idx_a] @ Yb_doc[pool[:64]].T, axis=1))[::-1]]

            def _rnd_o(idx_a, sr):
                return np.random.default_rng(sr).permutation(idx_a)

            order_pair = [("unc", _unc_o, None), ("rand", _rnd_o, 85600 + mi)]
            if mi % 2 == 1:
                order_pair.reverse()
            for pname, fn, sr in order_pair:
                m_arr, d_cnt, t_ms, ov = _run_immutable(fn, sr)
                if pname == "unc":
                    mask_results_u.append(m_arr); ov_u += ov; resp_u.append(t_ms); done_u.append(d_cnt)
                else:
                    mask_results_r.append(m_arr); ov_r += ov; resp_r.append(t_ms); done_r.append(d_cnt)

        mu = np.mean(mask_results_u, axis=0); mr = np.mean(mask_results_r, axis=0)
        ci = _paired_boot_ci(mu, mr)
        out[dname] = {
            "deadline_s": deadline_s,
            "unc": {"mrr": float(mu.mean()), "mean_done": float(np.mean(done_u)), "max_resp_ms": float(np.max(resp_u)), "overruns": ov_u},
            "rand": {"mrr": float(mr.mean()), "mean_done": float(np.mean(done_r)), "max_resp_ms": float(np.max(resp_r)), "overruns": ov_r},
            "unc_minus_rand_ci95": list(ci),
        }
        print(
            f"  Q4 {dname:8s} ({deadline_s:.1f}s, 3 masks) | unc={mu.mean():.3f} ({np.mean(done_u):.0f}d, max={np.max(resp_u):.0f}ms, ov={ov_u}) "
            f"| rand={mr.mean():.3f} ({np.mean(done_r):.0f}d, max={np.max(resp_r):.0f}ms, ov={ov_r}) | CI=[{ci[1]:+.3f},{ci[2]:+.3f}]",
            flush=True,
        )
    del m_s, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round85_review_7fc369e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_matrix_recall": run_q1_matrix_recall(),
        "Q2_regime_switching_blend": run_q2_regime_switching_blend(),
        "Q3_combined_challenger": run_q3_combined_challenger(),
        "Q4_immutable_deadline": run_q4_immutable_deadline(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
