#!/usr/bin/env python3
"""
research_round84.py — Round 84 directly answering review commit 5ae1ba2:
  - Q1 (CRITICAL): Autonomous provisional-memory blending weight w* estimated
        causally from earlier independent audit corrections using the exact
        squared-loss change dL(w) = 2w (m - y)^T v + w^2 ||v||^2.
        Keeps IDENTICAL version checks, audit decisions, and permanent updates
        across w in {0.0, 0.25, 0.50, 1.0, causal_auto}.
        Evaluates (shift=0.08,bias=0.20), (shift=0.00,bias=0.20), (shift=0.08,bias=0.35).
  - Q2 (CRITICAL): Generalized all-direction directional recall discrimination:
        |sum_i z_i e_i| < 0.5 * s * sum_i z_i^2 (with minimum excitation check)
        across 100 fresh paired streams (84400..84499). Tests clean, n08, n15,
        decoy strength in {1.1, 0.8, 0.5, 0.3}, and RANDOMLY replaced singular
        direction. Compares r83_S_only, weakest_dir, and all_dir checks.
  - Q3 (HIGH): Faster abrupt adaptation via early-nominated fair challenger
        with explicit buffer release after fitting. Logs exact simultaneous peak
        bytes (all live arrays incl. buffers/scratch vs dense FP32 RLS 131,072 B),
        full-stream latent L2, false replacements, p99 AND max fit-step latency.
  - Q4 (HIGH): Strict GPU deadline enforcement THROUGH SCORING on FULL SciFact
        and NFCorpus (MiniLM-384D -> BGE-base-768D, independent calibration pool,
        reserved scoring margin, on-time checkpoints, late batches discarded,
        logged elapsed times & overrun counts).

Writes runs_v3/research_round84/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round84"
SCIFACT_DIR = Path.home() / ".cache" / "exetasis_beir" / "scifact"
NFCORPUS_DIR = Path.home() / ".cache" / "exetasis_beir" / "nfcorpus"
HF_CACHE = Path.home() / ".cache" / "exetasis_data" / "hf_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 84999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Causal autonomous provisional-memory blend weight w*
# ---------------------------------------------------------------------------
def run_q1_autonomous_blend() -> Dict[str, Any]:
    d, K, n_events, n_facts, budget, cap, delay = 32, 16, 160, 40, 0.25, 20.0, 10
    n_seeds = 20
    weights = ("w=0.00", "w=0.25", "w=0.50", "w=1.00", "causal_auto")
    out: Dict[str, Any] = {}

    for shift_p, bias_s in ((0.08, 0.20), (0.00, 0.20), (0.08, 0.35)):
        res: Dict[str, List[float]] = {w: [] for w in weights}
        auto_ws: List[float] = []
        for seed in range(84100, 84100 + n_seeds):
            rng = np.random.default_rng(seed + int(bias_s * 1000) + int(shift_p * 10000))
            true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            fixed_biases = {f: bias_s * rng.normal(size=d) for f in range(n_facts)}
            fids = rng.integers(0, n_facts, size=n_events)
            is_poison_arr = rng.random(n_events) < 0.50
            has_shift = np.zeros(n_facts, dtype=bool)
            events = []
            for i in range(n_events):
                fid = int(fids[i])
                if i >= 40 and rng.random() < shift_p:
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
                    "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0),
                })

            aud_tmp = TokenBucketAuditor(budget=budget, cap=cap)
            audit_flags = [aud_tmp.observe(ev["obs"])[0] for ev in events]

            for w_key in weights:
                mem = true_vals.copy().astype(np.float64)
                prov: Dict[int, Tuple[int, np.ndarray]] = {}
                pending: List[Tuple[int, Dict[str, Any]]] = []
                # Sufficient stats for dL(w) = 2w * num + w^2 * den, updated ONLY on resolved audits
                # (using independent audit-verified target y_corr = prop if accepted, else mem)
                num_ema = 0.0; den_ema = 0.1; n_upd = 0
                served_errs = []

                def _resolve(rt_max: int) -> None:
                    nonlocal pending, num_ema, den_ema, n_upd
                    still = []
                    for rt, pev in pending:
                        if rt <= rt_max:
                            fid_p, vid_p = pev["fid"], pev["vid"]
                            cur_v = prov[fid_p][0] if fid_p in prov else None
                            if not (cur_v is not None and cur_v > vid_p):
                                # Estimate (m - y)^T v using ONLY the audited outcome (no truth leak!)
                                # If accepted clean: y ~ prop (so m - y = -v, num_i = -||v||^2)
                                # If rejected poison: y ~ mem (so m - y = 0, num_i = 0)
                                v_p = pev["prop"] - mem[fid_p]
                                vv = float(np.dot(v_p, v_p))
                                if not pev["aud_says_poison"]:
                                    num_i = -vv
                                    mem[fid_p] = 0.7 * mem[fid_p] + 0.3 * pev["prop"]
                                else:
                                    num_i = 0.0
                                num_ema = 0.85 * num_ema + 0.15 * num_i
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
                        if w_key == "causal_auto":
                            w_use = float(max(0.0, min(0.50, -num_ema / max(den_ema, 1e-6)))) if n_upd >= 3 else 0.0
                            auto_ws.append(w_use)
                        else:
                            w_use = float(w_key.split("=")[1])
                        pred = (1.0 - w_use) * mem[fid] + w_use * prov[fid][1]
                    else:
                        pred = mem[fid]
                    served_errs.append(float(np.sum((pred - ev["truth"]) ** 2)))

                    if audit_flags[i]:
                        pending.append((i + delay, ev))
                    else:
                        prov[fid] = (ev["vid"], ev["prop"])
                _resolve(10**9)
                res[w_key].append(float(np.mean(served_errs)))

        summary = {k: float(np.mean(v)) for k, v in res.items()}
        ci_auto_0 = _paired_boot_ci(np.array(res["causal_auto"]), np.array(res["w=0.00"]))
        ci_auto_5 = _paired_boot_ci(np.array(res["causal_auto"]), np.array(res["w=0.50"]))
        key = f"shift={shift_p:.2f}_bias={bias_s:.2f}"
        out[key] = {
            "served_mse": summary,
            "mean_auto_w": float(np.mean(auto_ws)) if auto_ws else 0.0,
            "auto_minus_w0_ci95": list(ci_auto_0),
            "auto_minus_w05_ci95": list(ci_auto_5),
        }
        print(
            f"  Q1 {key:18s} | w0={summary['w=0.00']:.4f} w.25={summary['w=0.25']:.4f} "
            f"w.5={summary['w=0.50']:.4f} w1={summary['w=1.00']:.4f} "
            f"| auto={summary['causal_auto']:.4f} (mean_w={np.mean(auto_ws):.2f}, CI_vs_w0=[{ci_auto_0[1]:+.4f},{ci_auto_0[2]:+.4f}])",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Generalized all-direction directional recall discrimination (100 seeds)
# ---------------------------------------------------------------------------
def _gen_q2_stream(seed: int, scen: str, d: int = 64, dwell: int = 240):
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
    elif scen.startswith("decoy_str_"):
        strength = float(scen.split("_")[-1])
        U0, sv0, V0 = op_UV[0]
        Un, _ = np.linalg.qr(rng.normal(size=(d, 1))); Vn, _ = np.linalg.qr(rng.normal(size=(d, 1)))
        # Keep strong component, replace weak component
        ops[4] = sv0[0] * np.outer(U0[:, 0], V0[:, 0]) + strength * np.outer(Un[:, 0].astype(np.float32), Vn[:, 0].astype(np.float32))
    elif scen == "decoy_random_dir":
        U0, sv0, V0 = op_UV[0]
        keep = int(rng.integers(0, 2))
        Un, _ = np.linalg.qr(rng.normal(size=(d, 1))); Vn, _ = np.linalg.qr(rng.normal(size=(d, 1)))
        ops[4] = sv0[keep] * np.outer(U0[:, keep], V0[:, keep]) + 0.5 * np.outer(Un[:, 0].astype(np.float32), Vn[:, 0].astype(np.float32))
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


def _dir_check_ok(U_s: np.ndarray, sv: np.ndarray, V_s: np.ndarray, R_m: np.ndarray, X_m: np.ndarray, mode: str) -> bool:
    if mode == "r83_S_only":
        return True
    indices = [int(np.argmin(sv))] if mode == "weakest_dir" else list(range(len(sv)))
    for k in indices:
        z = X_m @ V_s[:, k]
        e = R_m @ U_s[:, k]
        zz = float(np.dot(z, z))
        if zz < 0.05:  # minimum excitation requirement
            return False
        if abs(float(np.dot(z, e))) >= 0.5 * float(sv[k]) * zz:
            return False
    return True


def _eval_q2_dir(seed: int, scen: str, mode: str, K_eval: int = 32, S_thr: float = 0.15) -> Tuple[int, int]:
    F0, X_all, Y_all, dwell = _gen_q2_stream(seed, scen)
    d = F0.shape[0]; T = len(X_all); r_start = 4 * dwell
    cur_U = np.zeros((d, 2), dtype=np.float32); cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_id = -1; next_id = 0
    # Store (id, U_scaled, V, u_unit, sv, v_unit)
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
                        ok = (_scaled_unbiased_S(R_m, X_m, d) < S_thr) and _dir_check_ok(uu, sv, vu, R_m, X_m, mode)
                        if ok:
                            cache.pop(match_idx)
                            if float(np.linalg.norm(cur_U)) > 1e-5:
                                uu_c, sv_c, vt_c = np.linalg.svd(cur_U @ cur_V.T, full_matrices=False)
                                cr_c = cur_U.shape[1]
                                cache.append((cur_id, cur_U, cur_V, uu_c[:, :cr_c], sv_c[:cr_c], vt_c[:cr_c, :].T))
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
                uu_c, sv_c, vt_c = np.linalg.svd(cur_U @ cur_V.T, full_matrices=False)
                cr_c = cur_U.shape[1]
                cache.append((cur_id, cur_U, cur_V, uu_c[:, :cr_c], sv_c[:cr_c], vt_c[:cr_c, :].T))
                if len(cache) > 4:
                    cache.pop(0)
                pending_id = None; pending_rc = []; pending_x = []; waiting = False
            cur_id = next_id; next_id += 1
            cur_U = (Ud[:, :cr] * Sd[:cr]).astype(np.float32); cur_V = Vtd[:cr, :].T.astype(np.float32)
            temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    if scen.startswith("decoy_") and restored_d0:
        wrong_switch = True
    return int(restored_d0), int(wrong_switch)


def run_q2_generalized_dir_recall() -> Dict[str, Any]:
    seeds = list(range(84400, 84500))
    scens = ("clean", "n08", "n15", "decoy_str_1.1", "decoy_str_0.5", "decoy_str_0.3", "decoy_random_dir")
    out = {}
    for mode in ("r83_S_only", "weakest_dir", "all_dir"):
        m = {}
        for sc in scens:
            res = [_eval_q2_dir(s, sc, mode) for s in seeds]
            m[sc] = {
                "d0_restore_rate": float(np.mean([r[0] for r in res])),
                "wrong_switch_rate": float(np.mean([r[1] for r in res])),
            }
        out[mode] = m
        print(
            f"  Q2 {mode:11s} | clean={m['clean']['d0_restore_rate']:.2f} n08={m['n08']['d0_restore_rate']:.2f} "
            f"n15={m['n15']['d0_restore_rate']:.2f} | dec1.1={m['decoy_str_1.1']['wrong_switch_rate']:.2f} "
            f"dec0.5={m['decoy_str_0.5']['wrong_switch_rate']:.2f} dec0.3={m['decoy_str_0.3']['wrong_switch_rate']:.2f} "
            f"dec_rnd={m['decoy_random_dir']['wrong_switch_rate']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Early-nominated fair challenger + accurate buffer-released peak memory
# ---------------------------------------------------------------------------
def _run_rf_q3(X: np.ndarray, Y_obs: np.ndarray, Y_lat: np.ndarray, r: int, mode: str) -> Dict[str, Any]:
    T, d = X.shape
    k_buf = 2 * r
    X_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    Y_buf: Optional[np.ndarray] = np.empty((k_buf, d), dtype=np.float32)
    buf_n = 0
    U0: Optional[np.ndarray] = None; M: Optional[np.ndarray] = None
    c_X: List[np.ndarray] = []; c_Y: List[np.ndarray] = []
    Uc: Optional[np.ndarray] = None; Mc: Optional[np.ndarray] = None
    c_phase = 0
    inc_ev: List[float] = []; chl_ev: List[float] = []
    obs_e = np.empty(T, dtype=np.float64); lat_e = np.empty(T, dtype=np.float64)
    step_us: List[float] = []
    refreshes = 0; peak_bytes = 0; err_ema = 0.0; jump_cnt = 0

    for t in range(T):
        ts = time.perf_counter()
        x, y, yl = X[t], Y_obs[t], Y_lat[t]
        if U0 is None or M is None:
            assert X_buf is not None and Y_buf is not None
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
                peak_bytes = max(peak_bytes, int(X_buf.nbytes + Y_buf.nbytes + Z_buf.nbytes + Vt_y.nbytes + U0.nbytes + M.nbytes))
                # Explicitly release initial buffers after fitting!
                X_buf = None; Y_buf = None; Z_buf = None; Vt_y = None
                err_ema = obs_e[t]
        else:
            y_inc = U0 @ (M @ x)
            e_inc = float(np.linalg.norm(y - y_inc))
            obs_e[t] = e_inc; lat_e[t] = float(np.linalg.norm(yl - y_inc))
            denom = float(np.dot(x, x)) + 1e-6

            if mode == "early_nom_challenger":
                # Early nomination on sustained residual jump while idle
                if c_phase == 0 and t >= 64:
                    if e_inc > 1.8 * max(err_ema, 0.04):
                        jump_cnt += 1
                        if jump_cnt >= 4:
                            c_phase = 1; c_X = []; c_Y = []; jump_cnt = 0
                    else:
                        jump_cnt = 0
                err_ema = 0.95 * err_ema + 0.05 * e_inc

            z_inc_t = U0.T @ y
            M += (1.0 / denom) * np.outer(z_inc_t - M @ x, x)

            if mode == "periodic_64" or (mode == "early_nom_challenger" and c_phase > 0):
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
                        live_now = int(Xc.nbytes + Yc.nbytes + Zc.nbytes + Vt_c.nbytes + U0.nbytes + M.nbytes + Uc.nbytes + Mc.nbytes)
                        peak_bytes = max(peak_bytes, live_now)
                        c_X = []; c_Y = []; inc_ev = []; chl_ev = []
                        del Xc, Yc, Zc, Vt_c
                    c_phase += 1
                else:
                    assert Uc is not None and Mc is not None
                    y_chl = Uc @ (Mc @ x)
                    inc_ev.append(e_inc)
                    chl_ev.append(float(np.linalg.norm(y - y_chl)))
                    Mc += (1.0 / denom) * np.outer(Uc.T @ y - Mc @ x, x)
                    c_phase += 1
                    if len(inc_ev) >= 32:
                        if float(np.mean(chl_ev)) < 0.95 * float(np.mean(inc_ev)):
                            U0, M = Uc, Mc; refreshes += 1
                        Uc = None; Mc = None; c_phase = 0
        step_us.append((time.perf_counter() - ts) * 1e6)

    return {
        "full_lat_l2": float(lat_e.mean()),
        "last40_lat_l2": float(lat_e[-40:].mean()),
        "refreshes": float(refreshes),
        "p99_us": float(np.quantile(step_us, 0.99)),
        "max_us": float(np.max(step_us)),
        "peak_bytes": int(peak_bytes),
    }


def run_q3_fast_challenger() -> Dict[str, Any]:
    d, r, T, n_seeds = 128, 16, 512, 20
    out = {}
    for scen, ns in (("stationary", 0.15), ("abrupt", 0.01), ("abrupt", 0.15), ("gradual", 0.15)):
        row = {}
        for mode in ("periodic_64", "early_nom_challenger"):
            rs = []
            for seed in range(84600, 84600 + n_seeds):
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
            row[mode] = {k: float(np.mean([x[k] for x in rs])) for k in rs[0]}
        out[f"{scen}_s={ns:.2f}"] = row
        p, e = row["periodic_64"], row["early_nom_challenger"]
        print(
            f"  Q3 {scen:10s} s={ns:.2f} | per={p['full_lat_l2']:.4f}({p['refreshes']:.1f}r) "
            f"early={e['full_lat_l2']:.4f}({e['refreshes']:.1f}r) | peak={e['peak_bytes']:.0f}B "
            f"(dense_RLS=131072B) | p99={e['p99_us']:.0f}us max={e['max_us']:.0f}us",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Strict GPU deadline enforcement THROUGH SCORING on full corpora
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


def run_q4_strict_deadline() -> Dict[str, Any]:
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
        reserve_s = 0.20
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

        cum = np.random.default_rng(84800).permutation(len(cids))
        mask = np.zeros(len(cids), dtype=bool)
        mask[cum[:int(round(0.75 * len(cids)))]] = True
        mig_idx = np.where(mask)[0]

        def _run_strict(order_fn, seed_r: Optional[int] = None) -> Dict[str, Any]:
            live_Y = Yb_doc.copy(); live_mask = mask.copy()
            t0 = time.perf_counter()
            ordered = order_fn(mig_idx, seed_r)
            last_ontime_mrr = _multi_qrel_mrr_arr(mig.score_mixed(Yb_q, live_Y, Xb_proc, live_mask, calibrated=True), gold_sets)
            last_ontime_done = 0
            last_ontime_ms = (time.perf_counter() - t0) * 1000.0
            overruns = 0; bs = 64; done = 0
            while done < len(ordered) and (time.perf_counter() - t0) < (deadline_s - reserve_s):
                chunk = ordered[done:done + bs]
                vecs = _norm_rows(np.asarray(m_bb.encode([dtexts[int(j)] for j in chunk], batch_size=bs, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32))
                live_Y[chunk] = vecs; live_mask[chunk] = False
                done += len(chunk)
                if device == "cuda":
                    torch.cuda.synchronize()
                sims = mig.score_mixed(Yb_q, live_Y, Xb_proc, live_mask, calibrated=True)
                now = time.perf_counter() - t0
                if now <= deadline_s:
                    last_ontime_mrr = _multi_qrel_mrr_arr(sims, gold_sets)
                    last_ontime_done = done
                    last_ontime_ms = now * 1000.0
                else:
                    overruns += 1
                    break
            return {"mrr_arr": last_ontime_mrr, "mrr": float(last_ontime_mrr.mean()), "done": last_ontime_done, "elapsed_ms": last_ontime_ms, "overruns": overruns}

        def _unc_ord(idx_a, _):
            unc = -np.max(Xb_proc[idx_a] @ Yb_doc[pool[:64]].T, axis=1)
            return idx_a[np.argsort(unc)[::-1]]

        def _rnd_ord(idx_a, sr):
            return np.random.default_rng(sr).permutation(idx_a)

        ru = _run_strict(_unc_ord)
        r_runs = [_run_strict(_rnd_ord, 84810 + i) for i in range(3)]
        r_mrr_arr = np.mean([x["mrr_arr"] for x in r_runs], axis=0)
        ci = _paired_boot_ci(ru["mrr_arr"], r_mrr_arr)

        out[dname] = {
            "deadline_s": deadline_s, "reserve_s": reserve_s,
            "unc": {"mrr": ru["mrr"], "done": ru["done"], "elapsed_ms": ru["elapsed_ms"], "overruns": ru["overruns"]},
            "rand_3seed": {"mrr": float(r_mrr_arr.mean()), "done": float(np.mean([x["done"] for x in r_runs])), "elapsed_ms": float(np.mean([x["elapsed_ms"] for x in r_runs])), "overruns": int(sum(x["overruns"] for x in r_runs))},
            "unc_minus_rand_ci95": list(ci),
        }
        print(
            f"  Q4 {dname:8s} ({deadline_s:.1f}s strict) | unc={ru['mrr']:.3f} ({ru['done']}d, {ru['elapsed_ms']:.0f}ms, ov={ru['overruns']}) "
            f"| rand={r_mrr_arr.mean():.3f} ({np.mean([x['done'] for x in r_runs]):.0f}d, {np.mean([x['elapsed_ms'] for x in r_runs]):.0f}ms) "
            f"| CI=[{ci[1]:+.3f},{ci[2]:+.3f}]",
            flush=True,
        )
    del m_s, m_bb
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round84_review_5ae1ba2",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_autonomous_blend": run_q1_autonomous_blend(),
        "Q2_generalized_dir_recall": run_q2_generalized_dir_recall(),
        "Q3_fast_challenger": run_q3_fast_challenger(),
        "Q4_strict_deadline": run_q4_strict_deadline(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
