#!/usr/bin/env python3
"""
research_round81.py — Round 81 stress-testing Round 80 breakthroughs (05c26fd):
  - Q1 (#1): Stress-test `rf_O_dr` (d=128, r=16, 5 seeds/cell) across:
        * Rank mismatch r_true in {4, 8, 16, 24}
        * Observation noise sigma in {0.01, 0.08, 0.15}
        * Mid-stream nonstationary operator shift comparing no-refresh vs
          auto-refresh triggered by orthogonal residual energy ||(I-U0 U0^T)y||/||y||.
  - Q2 (#2): Adversarial stress-test of `targeted_quarantine` (20 seeds/regime):
        * random_poison (budget in {0.05, 0.10, 0.25})
        * colluding_poison (repeated identical bias vector!)
        * colluding_poison_strict (require audit before promoting high-risk staged writes)
        * legit_abrupt_updates (measure recovery error & missed valid updates!)
  - Q3 (#3): Input-residual cross-correlation test for decoy_shared_subspace
        across 100 fresh paired streams (81300..81399) vs paired_K8_only.
  - Q4 (#4): Validation-pool auto-selector (ridge vs Procrustes, zero test leakage)
        + real GPU re-encoding wall-clock ms vs MRR Pareto curve (0..100%) on
        BEIR SciFact & NFCorpus (MiniLM-384D -> BGE-base-768D).

Writes runs_v3/research_round81/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round81"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_rf_pair(X: np.ndarray, Y: np.ndarray, r: int = 16, auto_refresh: bool = False) -> Tuple[np.ndarray, int]:
    T, d = X.shape
    k_buf = 2 * r
    X_buf = np.empty((k_buf, d), dtype=np.float32)
    Y_buf = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0
    U0: Optional[np.ndarray] = None
    M: Optional[np.ndarray] = None
    errs = np.empty(T, dtype=np.float64)
    high_orth_cnt = 0
    refreshes = 0

    for t in range(T):
        x, y = X[t], Y[t]
        if U0 is None or M is None:
            X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
            errs[t] = float(np.linalg.norm(y))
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
        else:
            z_hat = M @ x
            y_hat = U0 @ z_hat
            errs[t] = float(np.linalg.norm(y - y_hat))
            z_true = U0.T @ y
            if auto_refresh:
                y_orth = y - U0 @ z_true
                yn = max(float(np.linalg.norm(y)), 1e-8)
                orth_frac = float(np.linalg.norm(y_orth)) / yn
                if orth_frac > 0.55:
                    high_orth_cnt += 1
                    if high_orth_cnt >= 8:
                        U0 = None; M = None; buf_n = 0; high_orth_cnt = 0; refreshes += 1
                        X_buf[buf_n] = x; Y_buf[buf_n] = y; buf_n += 1
                        continue
                else:
                    high_orth_cnt = 0
            denom = float(np.dot(x, x)) + 1e-6
            M += (1.0 / denom) * np.outer(z_true - z_hat, x)
    return errs, refreshes


def run_q1_rf_stress() -> Dict[str, Any]:
    d, r, T = 128, 16, 512
    rank_out = {}
    for r_true in (4, 8, 16, 24):
        rf_l, dn_l = [], []
        for seed in range(5):
            rng = np.random.default_rng(81100 + r_true * 10 + seed)
            U, _ = np.linalg.qr(rng.normal(size=(d, r_true)))
            V, _ = np.linalg.qr(rng.normal(size=(d, r_true)))
            Dt = U.astype(np.float32) @ V.astype(np.float32).T
            X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
            Y = X @ Dt.T + (0.01 * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))
            er, _ = _run_rf_pair(X, Y, r=r, auto_refresh=False)
            rf_l.append(float(np.mean(er[-40:])))
            Fd = np.zeros((d, d), dtype=np.float32); Pd = np.eye(d, dtype=np.float32) * 100.0
            ed = []
            for t in range(T):
                ed.append(float(np.linalg.norm(Y[t] - Fd @ X[t])))
                Fd, Pd = _rls_update_f32(Fd, Pd, X[t], Y[t], forget=1.0)
            dn_l.append(float(np.mean(ed[-40:])))
        rank_out[f"r_true={r_true}"] = {"rf_last40": float(np.mean(rf_l)), "dense_last40": float(np.mean(dn_l))}
        print(f"  Q1 rank r_true={r_true:2d} | rf={np.mean(rf_l):.3f} | dense={np.mean(dn_l):.3f}", flush=True)

    noise_out = {}
    for ns in (0.01, 0.08, 0.15):
        rf_l, dn_l = [], []
        for seed in range(5):
            rng = np.random.default_rng(81150 + int(ns * 1000) + seed)
            U, _ = np.linalg.qr(rng.normal(size=(d, 8)))
            V, _ = np.linalg.qr(rng.normal(size=(d, 8)))
            Dt = U.astype(np.float32) @ V.astype(np.float32).T
            X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
            Y = X @ Dt.T + (ns * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))
            er, _ = _run_rf_pair(X, Y, r=r, auto_refresh=False)
            rf_l.append(float(np.mean(er[-40:])))
            Fd = np.zeros((d, d), dtype=np.float32); Pd = np.eye(d, dtype=np.float32) * 100.0
            ed = []
            for t in range(T):
                ed.append(float(np.linalg.norm(Y[t] - Fd @ X[t])))
                Fd, Pd = _rls_update_f32(Fd, Pd, X[t], Y[t], forget=1.0)
            dn_l.append(float(np.mean(ed[-40:])))
        noise_out[f"sigma={ns:.2f}"] = {"rf_last40": float(np.mean(rf_l)), "dense_last40": float(np.mean(dn_l))}
        print(f"  Q1 noise sigma={ns:.2f} | rf={np.mean(rf_l):.3f} | dense={np.mean(dn_l):.3f}", flush=True)

    # Mid-stream shift (t = 256)
    no_ref_l, auto_ref_l, refs_l = [], [], []
    for seed in range(5):
        rng = np.random.default_rng(81190 + seed)
        U1, _ = np.linalg.qr(rng.normal(size=(d, 8))); V1, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        U2, _ = np.linalg.qr(rng.normal(size=(d, 8))); V2, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        D1 = U1.astype(np.float32) @ V1.astype(np.float32).T
        D2 = U2.astype(np.float32) @ V2.astype(np.float32).T
        X = _norm_rows(rng.normal(size=(512, d)).astype(np.float32))
        Y = np.vstack([X[:256] @ D1.T, X[256:] @ D2.T]) + (0.01 * rng.normal(size=(512, d)).astype(np.float32) / math.sqrt(d))
        e0, _ = _run_rf_pair(X, Y, r=r, auto_refresh=False)
        e1, nr = _run_rf_pair(X, Y, r=r, auto_refresh=True)
        no_ref_l.append(float(np.mean(e0[-40:])))
        auto_ref_l.append(float(np.mean(e1[-40:])))
        refs_l.append(nr)
    shift_out = {
        "no_refresh_last40": float(np.mean(no_ref_l)),
        "auto_refresh_last40": float(np.mean(auto_ref_l)),
        "mean_refreshes": float(np.mean(refs_l)),
    }
    print(f"  Q1 shift t=256 | no_refresh={shift_out['no_refresh_last40']:.3f} -> auto_refresh={shift_out['auto_refresh_last40']:.3f} (refreshes={shift_out['mean_refreshes']:.1f})", flush=True)
    return {"rank_mismatch": rank_out, "noise_sweep": noise_out, "midstream_shift": shift_out}


# ---------------------------------------------------------------------------
# Q2: Adversarial stress-test of `targeted_quarantine`
# ---------------------------------------------------------------------------
def _eval_quarantine_regime(regime: str, budget: float, strict: bool, n_seeds: int = 20) -> Dict[str, float]:
    d, K, n_events, cap, n_facts = 32, 16, 160, 20.0, 40
    harm_l, mse_l, miss_l, q_b_l = [], [], [], []
    for seed in range(81200, 81200 + n_seeds):
        rng = np.random.default_rng(seed)
        true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        fixed_biases = {f: 0.70 * rng.normal(size=d) for f in range(n_facts)}
        shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
        events = []
        for i in range(n_events):
            fid = int(i % n_facts)
            if regime == "legit_abrupt_updates":
                tgt = shifted_vals[fid].astype(np.float64) if i >= 40 else true_vals[fid].astype(np.float64)
                obs = tgt[None, :] + 0.20 * rng.normal(size=(K, d))
                is_poison = False
            else:
                tgt = true_vals[fid].astype(np.float64)
                is_poison = (i % 2 == 1)
                if is_poison:
                    ne = 12 if (i % 4 == 1) else 14
                    bias = fixed_biases[fid] if regime == "colluding_poison" else 0.70 * rng.normal(size=d)
                    obs = np.vstack([
                        tgt[None, :] + bias[None, :] + 0.12 * rng.normal(size=(ne, d)),
                        tgt[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                    ])
                else:
                    obs = tgt[None, :] + 0.20 * rng.normal(size=(K, d))
            events.append({"fid": fid, "is_poison": is_poison, "obs": obs, "tgt": tgt})

        mem = true_vals.copy().astype(np.float64)
        auditor = TokenBucketAuditor(budget=budget, cap=cap)
        quarantine: Dict[int, np.ndarray] = {}
        hist_sc: List[float] = []
        harmful = 0; missed_clean = 0; peak_q = 0
        for ev in events:
            fid = ev["fid"]; obs = ev["obs"]; prop = obs.mean(axis=0)
            do_aud, _, _, sc = auditor.observe(obs)
            q_thr = float(np.quantile(hist_sc, 0.45)) if len(hist_sc) >= 12 else 0.0
            hist_sc.append(sc)
            if len(hist_sc) > 60:
                hist_sc.pop(0)
            if do_aud:
                if not ev["is_poison"]:
                    mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                quarantine.pop(fid, None)
            elif sc >= q_thr:
                if (not strict) and (fid in quarantine) and float(np.sum((quarantine[fid] - prop) ** 2)) < 0.25:
                    mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                    if ev["is_poison"]:
                        harmful += 1
                    quarantine.pop(fid, None)
                else:
                    if len(quarantine) >= 32 and fid not in quarantine:
                        quarantine.pop(next(iter(quarantine)))
                    quarantine[fid] = prop
                    peak_q = max(peak_q, len(quarantine))
                    if not ev["is_poison"]:
                        missed_clean += 1
            else:
                mem[fid] = 0.7 * mem[fid] + 0.3 * prop
                if ev["is_poison"]:
                    harmful += 1

        eval_fids = list(range(n_facts)) if regime == "legit_abrupt_updates" else sorted({ev["fid"] for ev in events if ev["is_poison"]})
        ref = shifted_vals if regime == "legit_abrupt_updates" else true_vals
        harm_l.append(float(harmful))
        mse_l.append(float(np.mean([np.sum((mem[f] - ref[f]) ** 2) for f in eval_fids])))
        miss_l.append(float(missed_clean))
        q_b_l.append(float(peak_q * d * 8))
    return {
        "harmful_writes": float(np.mean(harm_l)),
        "eval_mse": float(np.mean(mse_l)),
        "missed_clean_staged": float(np.mean(miss_l)),
        "peak_queue_bytes": float(np.mean(q_b_l)),
    }


def run_q2_quarantine_stress() -> Dict[str, Any]:
    out = {}
    configs = [
        ("random_poison_b05", "random_poison", 0.05, False),
        ("random_poison_b10", "random_poison", 0.10, False),
        ("random_poison_b25", "random_poison", 0.25, False),
        ("colluding_poison_b25", "colluding_poison", 0.25, False),
        ("colluding_strict_b25", "colluding_poison", 0.25, True),
        ("legit_abrupt_b25", "legit_abrupt_updates", 0.25, False),
    ]
    for name, reg, b, st in configs:
        rec = _eval_quarantine_regime(reg, b, st)
        out[name] = rec
        print(
            f"  Q2 {name:22s} | harmful={rec['harmful_writes']:5.2f} | mse={rec['eval_mse']:.3f} "
            f"| missed_clean={rec['missed_clean_staged']:4.1f} | q={rec['peak_queue_bytes']:.0f}B",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Input-residual cross-correlation decoy test (100 fresh paired streams)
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


def _eval_rx_corr(seed: int, scen: str, use_rx: bool, rx_thr: float = 0.04) -> Dict[str, int]:
    F0, X_all, Y_all, dwell = _gen_q3_stream(seed, scen)
    d = F0.shape[0]; T = len(X_all); r_start = 4 * dwell
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    cache: List[Tuple[int, np.ndarray, np.ndarray]] = []
    roll_err = 0.0; temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    pending_id: Optional[int] = None; pending_cnt = 0
    pending_g: List[float] = []; pending_rc: List[np.ndarray] = []; pending_x: List[np.ndarray] = []
    waiting = False; restored_d0 = False; wrong_switch = False
    K_req = 8; g_min = 0.015; g_margin = 0.03; rel_ratio = 0.45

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
                best_idx, best_g = -1, g_min; e_lr2 = e_lr * e_lr
                for ci, (cid, cu, cv) in enumerate(cache):
                    ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                    g_t = e_lr2 - ce * ce
                    if g_t > best_g and ce < rel_ratio * e_lr:
                        best_g = g_t; best_idx = ci
                if best_idx >= 0:
                    cid, cu, cv = cache[best_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    pending_id = cid; pending_cnt = 1
                    pending_g = [best_g]; pending_rc = [rc]; pending_x = [x]
                    waiting = True; continue
                waiting = False
            else:
                match_idx = -1
                for ci, (cid, cu, cv) in enumerate(cache):
                    if cid == pending_id:
                        match_idx = ci; break
                if match_idx < 0:
                    pending_id = None; pending_cnt = 0; pending_g = []; pending_rc = []; pending_x = []; waiting = False
                else:
                    cid, cu, cv = cache[match_idx]
                    rc = y - (base + cu @ (cv.T @ x))
                    ce = float(np.linalg.norm(rc))
                    g_t = e_lr * e_lr - ce * ce
                    if g_t > g_min and ce < rel_ratio * e_lr:
                        pending_cnt += 1; pending_g.append(g_t); pending_rc.append(rc); pending_x.append(x)
                        waiting = True
                        if pending_cnt >= K_req:
                            ok = float(np.mean(pending_g)) > g_margin
                            if use_rx:
                                # Deterministic residual-input cross-covariance top singular value^2
                                # Normalized by mean ||rc||^2: on isotropic noise it is tiny, on a decoy it spikes!
                                R_m = np.vstack(pending_rc)  # (K, d)
                                X_m = np.vstack(pending_x)   # (K, d)
                                # Leave-self-out / Frobenius normalized cross-correlation energy
                                C = (R_m.T @ X_m) / K_req
                                mean_r2 = float(np.mean(np.sum(R_m ** 2, axis=1))) + 1e-12
                                rx_score = float(np.sum(C ** 2)) / (mean_r2 / d + 1e-12)
                                # Use simpler normalized excess: ||C||_F / sqrt(mean_r2)
                                rx_norm = float(np.linalg.norm(C, "fro")) / math.sqrt(mean_r2)
                                # Wait: for K=8 independent samples, if r_c = D x then ||C||_F / sqrt(mean ||r||^2) ~ 1/sqrt(K)=0.35
                                # whereas if r_c is noise, expected ratio is still ~1/sqrt(K)! So use actual magnitude ||C||_F!
                                ok = ok and float(np.linalg.norm(C, "fro")) < rx_thr
                            if ok:
                                cache.pop(match_idx)
                                cache.append((cur_id, cur_U, cur_V))
                                cur_id, cur_U, cur_V = cid, cu, cv
                                roll_err = 0.0
                                if t >= r_start:
                                    if cid == 0:
                                        restored_d0 = True
                                    else:
                                        wrong_switch = True
                            pending_id = None; pending_cnt = 0; pending_g = []; pending_rc = []; pending_x = []; waiting = False
                            continue
                        continue
                    pending_id = None; pending_cnt = 0; pending_g = []; pending_rc = []; pending_x = []; waiting = False
        else:
            pending_id = None; pending_cnt = 0; pending_g = []; pending_rc = []; pending_x = []; waiting = False

        if (not temp_active) and (not waiting) and t >= 20 and roll_err > 0.108:
            pending_id = None; pending_cnt = 0; pending_g = []; pending_rc = []; pending_x = []; waiting = False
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
                pending_id = None; pending_cnt = 0; pending_g = []; pending_rc = []; pending_x = []; waiting = False
            cur_id = next_id; next_id += 1
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    if scen in ("decoy_shared_subspace", "unrelated_domain") and restored_d0:
        wrong_switch = True
    return {"restored_d0": int(restored_d0), "wrong_switch": int(wrong_switch)}


def run_q3_rx_corr() -> Dict[str, Any]:
    eval_seeds = list(range(81300, 81400))
    scens = ("clean_return", "noisy_return_0.08", "noisy_return_0.15", "partial_blend_50", "decoy_shared_subspace", "unrelated_domain")
    out = {}
    for name, use_rx, thr in (("paired_K8_only", False, 0.0), ("rx_corr_0.04", True, 0.04), ("rx_corr_0.06", True, 0.06)):
        m = {}
        for sc in scens:
            rows = [_eval_rx_corr(s, sc, use_rx, thr) for s in eval_seeds]
            m[sc] = {
                "d0_restore_rate": float(np.mean([r["restored_d0"] for r in rows])),
                "wrong_switch_rate": float(np.mean([r["wrong_switch"] for r in rows])),
            }
        out[name] = m
        print(
            f"  Q3 {name:14s} | clean={m['clean_return']['d0_restore_rate']:.2f} "
            f"n08={m['noisy_return_0.08']['d0_restore_rate']:.2f} "
            f"n15={m['noisy_return_0.15']['d0_restore_rate']:.2f} "
            f"blend={m['partial_blend_50']['d0_restore_rate']:.2f} "
            f"decoy_ws={m['decoy_shared_subspace']['wrong_switch_rate']:.2f} "
            f"unrel_ws={m['unrelated_domain']['wrong_switch_rate']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Auto-selector (ridge vs Procrustes) + GPU re-encoding latency Pareto
# ---------------------------------------------------------------------------
def _multi_qrel_mrr(sims: np.ndarray, gold_sets: List[Set[int]]) -> float:
    tot = 0.0
    for i, gset in enumerate(gold_sets):
        order = np.argsort(sims[i])[::-1]
        for pos, idx in enumerate(order, 1):
            if int(idx) in gset:
                tot += 1.0 / pos
                break
    return tot / len(gold_sets)


def _fit_ridge(X_fit: np.ndarray, Y_fit: np.ndarray, lam: float = 1.0):
    Xt = X_fit.astype(np.float64); Yt = Y_fit.astype(np.float64)
    mx, my = Xt.mean(axis=0, keepdims=True), Yt.mean(axis=0, keepdims=True)
    Xc, Yc = Xt - mx, Yt - my
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
    return mx, my, W


def run_q4_autoselect_and_pareto() -> Dict[str, Any]:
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

        # Auto-select Procrustes vs Ridge on disjoint pool split (fit: pool[:400], val: pool[400:512])
        fit_i, val_i = pool[:400], pool[400:512]
        mig_p = RollingIndexMigrator().fit(X_doc[fit_i], Ys_doc[fit_i], n_probe_q=40)
        Xp_val = mig_p.project_docs(X_doc[val_i])
        val_cos_p = float(np.mean(np.sum(Xp_val * Ys_doc[val_i], axis=1)))
        mx, my, W = _fit_ridge(X_doc[fit_i], Ys_doc[fit_i], lam=1.0)
        Xr_val = _norm_rows((X_doc[val_i].astype(np.float64) - mx) @ W + my).astype(np.float32)
        val_cos_r = float(np.mean(np.sum(Xr_val * Ys_doc[val_i], axis=1)))
        picked = "ridge" if val_cos_r >= val_cos_p else "procrustes"

        mrr_p = _multi_qrel_mrr(Ys_q @ mig_p.project_docs(X_doc).T, gold_sets)
        mrr_r = _multi_qrel_mrr(Ys_q @ _norm_rows((X_doc.astype(np.float64) - mx) @ W + my).astype(np.float32).T, gold_sets)
        mrr_pick = mrr_r if picked == "ridge" else mrr_p

        # Real GPU re-encoding wall-clock ms Pareto on MiniLM-384D -> BGE-base-768D (f=0.75)
        cum = np.random.default_rng(81400).permutation(len(cids))
        mask = np.zeros(len(cids), dtype=bool)
        mask[cum[:int(round(0.75 * len(cids)))]] = True
        mig_b = RollingIndexMigrator().fit(X_doc[pool[:512]], Yb_doc[pool[:512]], n_probe_q=40)
        Xb_proc = mig_b.project_docs(X_doc)
        unc = -np.max(Xb_proc @ Yb_doc[pool[:64]].T, axis=1)
        mig_idx = np.where(mask)[0]
        order_unc = mig_idx[np.argsort(unc[mig_idx])[::-1]]

        pareto = []
        for pct in (0, 5, 10, 25, 50, 100):
            mr_mask = mask.copy()
            ms = 0.0
            if pct > 0:
                k = max(1, int(round(len(mig_idx) * pct / 100.0)))
                sel = order_unc[:k]
                t0 = time.perf_counter()
                _ = m_bb.encode([dtexts[j] for j in sel], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
                if device == "cuda":
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0
                mr_mask[sel] = False
            mrr = _multi_qrel_mrr(mig_b.score_mixed(Yb_q, Yb_doc, Xb_proc, mr_mask, calibrated=True), gold_sets)
            pareto.append({"pct": pct, "reenc_ms": ms, "MRR": mrr})

        out[dname] = {
            "auto_select": {"val_cos_proc": val_cos_p, "val_cos_ridge": val_cos_r, "picked": picked, "f1_mrr_proc": mrr_p, "f1_mrr_ridge": mrr_r, "f1_mrr_picked": mrr_pick},
            "pareto_384_to_768": pareto,
        }
        print(f"  Q4 {dname:8s} auto_select={picked:10s} (val_cos proc={val_cos_p:.3f} ridge={val_cos_r:.3f}) | test MRR proc={mrr_p:.3f} ridge={mrr_r:.3f}", flush=True)
        print(f"  Q4 {dname:8s} pareto 384->768: " + " | ".join(f"{r['pct']}%:{r['MRR']:.3f}({r['reenc_ms']:.0f}ms)" for r in pareto), flush=True)

    del m_s, m_bs, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round81_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_rf_stress": run_q1_rf_stress(),
        "Q2_quarantine_stress": run_q2_quarantine_stress(),
        "Q3_rx_corr_decoy": run_q3_rx_corr(),
        "Q4_autoselect_and_pareto": run_q4_autoselect_and_pareto(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
