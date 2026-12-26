#!/usr/bin/env python3
"""
research_round74.py — Round 74 investigations testing directions #1, #2, #3, #5:
  - Q1 (#1): Adaptive surprise-driven forgetting for autonomous trace(P) RLS:
        forget_t = clip(1.0 - eta * max(0, e_t - tau), 0.90, 1.0)
        Tests whether adaptive forgetting matches lossless forget=1.0 on
        long_domains / short_domains / historical_recall while slashing error
        on gradual_drift (20 seeds).
  - Q2 (#3): True historical recall LRU cache of retired low-rank (U_m, V_m)
        factors (only 4-8 KB each!). Checks whether instant matching on revisit
        slashes segment-4 revisit error without re-learning from scratch (20 seeds).
  - Q3 (#2): Scaling provisional learning beyond O(d^2) dense P_temp:
        Compares dense RLS (F_temp + P_temp) vs diagonal-P NLMS/RLS (only d floats
        for uncertainty!) across d in {64, 128, 256, 384} on exact bytes, speed,
        and transition error.
  - Q4 (#5): Strictly causal online token-bucket auditing queue (NO offline
        batch ranking!). Triggers audits in real time using rolling causal
        quantiles of comb = 0.65*pol + 0.35*disp under budget b=0.25 across
        clean_sigma in {0.25, 0.60}. Compares random, online_token_bucket, and
        offline_top_k oracle.

Writes structured JSON to runs_v3/research_round74/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round74"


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


def _subspace_iter_svd(A: np.ndarray, r_max: int = 16, n_iter: int = 6, seed: int = 74001):
    rng = np.random.default_rng(seed)
    d = A.shape[0]
    Q, _ = np.linalg.qr(rng.normal(size=(d, r_max)).astype(np.float32))
    for _ in range(n_iter):
        Z, _ = np.linalg.qr(A @ Q)
        Q, _ = np.linalg.qr(A.T @ Z)
    B = A @ Q
    Ub, Sb, Vtb = np.linalg.svd(B, full_matrices=False)
    return Ub, Sb, Vtb @ Q.T


def _gen_regime(seed: int, regime: str, d: int = 64):
    rng = np.random.default_rng(seed)
    F0 = np.linalg.qr(rng.normal(size=(d, d)))[0].astype(np.float32)
    ranks = [2, 4, 8, 16, 2]
    dwell = 120 if regime == "short_domains" else (240 if regime in ("long_domains", "historical_recall") else 200)
    ops = []
    for r_t in ranks:
        U, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        V, _ = np.linalg.qr(rng.normal(size=(d, r_t)))
        sv = np.linspace(1.2, 0.35, r_t).astype(np.float32)
        ops.append((U.astype(np.float32) * sv) @ V.astype(np.float32).T)
    if regime == "historical_recall":
        ops[-1] = ops[0].copy()
    Xs, Ys = [], []
    for si, Dt in enumerate(ops):
        X = _norm_rows(rng.normal(size=(dwell, d)).astype(np.float32))
        if regime == "gradual_drift" and si > 0:
            D_prev = ops[si - 1]
            Y = np.empty_like(X)
            for k in range(dwell):
                a = min(1.0, (k + 1) / 100.0)
                Y[k] = X[k] @ (F0 + (1.0 - a) * D_prev + a * Dt).T
        else:
            Y = X @ (F0 + Dt).T
        Y += (0.01 * rng.normal(size=(dwell, d)).astype(np.float32) / math.sqrt(d))
        Xs.append(X); Ys.append(Y)
    return F0, np.vstack(Xs), np.vstack(Ys), dwell


# ---------------------------------------------------------------------------
# Q1 & Q2: Adaptive surprise forgetting + LRU historical recall cache
# ---------------------------------------------------------------------------
def _run_q12(seed: int, regime: str, adaptive_fg: bool, use_lru_cache: bool, d: int = 64) -> Dict[str, Any]:
    F0, X_all, Y_all, dwell = _gen_regime(seed, regime, d=d)
    T = len(X_all); rank_grid = (2, 4, 8, 16); tau_err = 0.08
    cur_U = np.zeros((d, 2), dtype=np.float32)
    cur_V = np.zeros((d, 2), dtype=np.float32)
    cur_r = 2; roll_err = 0.0
    temp_active = False; F_temp = None; P_temp = None; temp_steps = 0
    cache: List[Tuple[np.ndarray, np.ndarray]] = []  # LRU cache of retired (U, V) factors (max 4)
    cache_hits = 0
    errs = np.empty(T, dtype=np.float64)

    for t in range(T):
        x, y = X_all[t], Y_all[t]
        base = F0 @ x; r_true = y - base
        e_lr = float(np.linalg.norm(y - (base + cur_U @ (cur_V.T @ x))))

        if temp_active and F_temp is not None:
            e = float(np.linalg.norm(y - (base + F_temp @ x)))
            fg = float(np.clip(1.0 - 0.15 * max(0.0, e - tau_err), 0.90, 1.0)) if adaptive_fg else 1.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=fg)
            temp_steps += 1
        else:
            e = e_lr
        errs[t] = e
        roll_err = 0.8 * roll_err + 0.2 * e_lr

        if (not temp_active) and t >= 20 and roll_err > 1.35 * tau_err:
            # First check LRU historical recall cache for an instant match!
            hit_idx = -1
            if use_lru_cache and cache:
                best_ce = e_lr
                for ci, (cu, cv) in enumerate(cache):
                    ce = float(np.linalg.norm(y - (base + cu @ (cv.T @ x))))
                    if ce < 0.35 * best_ce and ce < 1.5 * tau_err:
                        best_ce = ce; hit_idx = ci
            if hit_idx >= 0:
                cu, cv = cache.pop(hit_idx)
                cache.append((cur_U, cur_V))
                cur_U, cur_V = cu, cv; cur_r = cur_U.shape[1]
                roll_err = 0.0; cache_hits += 1
                errs[t] = best_ce
                continue
            temp_active = True; temp_steps = 0
            F_temp = np.zeros((d, d), dtype=np.float32)
            P_temp = np.eye(d, dtype=np.float32) * 100.0
            F_temp, P_temp = _rls_update_f32(F_temp, P_temp, x, r_true, forget=1.0)

        if temp_active and P_temp is not None:
            mean_var = float(np.trace(P_temp)) / d
            if (temp_steps >= 68 and mean_var < 0.35) or (temp_steps >= 112):
                Ud, Sd, Vtd = _subspace_iter_svd(F_temp, r_max=16, n_iter=6, seed=seed + t)
                cum = np.cumsum(Sd ** 2) / (float(np.sum(Sd ** 2)) + 1e-12)
                chosen_r = rank_grid[-1]
                for rc in rank_grid:
                    if float(cum[rc - 1]) >= 0.92:
                        chosen_r = rc; break
                if use_lru_cache and np.linalg.norm(cur_U) > 1e-5:
                    cache.append((cur_U, cur_V))
                    if len(cache) > 4:
                        cache.pop(0)
                cur_r = chosen_r
                cur_U = (Ud[:, :cur_r] * Sd[:cur_r]).astype(np.float32)
                cur_V = Vtd[:cur_r, :].T.astype(np.float32)
                temp_active = False; F_temp = None; P_temp = None; temp_steps = 0; roll_err = 0.0

    seg4_err = float(np.mean(errs[4 * dwell:5 * dwell]))
    return {"all_err": float(np.mean(errs)), "seg4_err": seg4_err, "cache_hits": cache_hits}


def run_q12_forgetting_and_cache() -> Dict[str, Any]:
    seeds = [74100 + i for i in range(20)]
    out: Dict[str, Any] = {}
    for reg in ("short_domains", "long_domains", "gradual_drift", "historical_recall"):
        base = [_run_q12(s, reg, False, False) for s in seeds]
        adap = [_run_q12(s, reg, True, False) for s in seeds]
        lru = [_run_q12(s, reg, True, True) for s in seeds]
        out[reg] = {
            "fixed_fg1": {"all_err": float(np.mean([r["all_err"] for r in base])), "seg4_err": float(np.mean([r["seg4_err"] for r in base]))},
            "adaptive_fg": {"all_err": float(np.mean([r["all_err"] for r in adap])), "seg4_err": float(np.mean([r["seg4_err"] for r in adap]))},
            "adaptive_fg_plus_lru": {"all_err": float(np.mean([r["all_err"] for r in lru])), "seg4_err": float(np.mean([r["seg4_err"] for r in lru])), "mean_hits": float(np.mean([r["cache_hits"] for r in lru]))},
        }
        r = out[reg]
        print(
            f"  Q12 {reg:17s} | fg1={r['fixed_fg1']['all_err']:.4f} | adap={r['adaptive_fg']['all_err']:.4f} "
            f"| adap+LRU={r['adaptive_fg_plus_lru']['all_err']:.4f} (seg4={r['adaptive_fg_plus_lru']['seg4_err']:.4f} vs {r['fixed_fg1']['seg4_err']:.4f}, hits={r['adaptive_fg_plus_lru']['mean_hits']:.1f})",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3 (#2): Scaling beyond O(d^2) dense P_temp (diagonal-P / NLMS provisional)
# ---------------------------------------------------------------------------
def run_q3_scaling_provisional() -> Dict[str, Any]:
    rows = []
    for d in (64, 128, 256, 384):
        rng = np.random.default_rng(74300 + d)
        U, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        V, _ = np.linalg.qr(rng.normal(size=(d, 8)))
        Dt = (U.astype(np.float32) * 1.0) @ V.astype(np.float32).T
        T = 160
        X = _norm_rows(rng.normal(size=(T, d)).astype(np.float32))
        Y = X @ Dt.T + (0.01 * rng.normal(size=(T, d)).astype(np.float32) / math.sqrt(d))

        # 1. Dense RLS (F_temp + P_temp: 2 * d^2 * 4 bytes)
        Fd = np.zeros((d, d), dtype=np.float32)
        Pd = np.eye(d, dtype=np.float32) * 100.0
        dense_bytes = int(Fd.nbytes + Pd.nbytes)
        t0 = time.perf_counter(); ed = []
        for t in range(T):
            ed.append(float(np.linalg.norm(Y[t] - Fd @ X[t])))
            Fd, Pd = _rls_update_f32(Fd, Pd, X[t], Y[t], forget=1.0)
        el_d = (time.perf_counter() - t0) * 1e6 / T

        # 2. Diagonal-P NLMS/RLS (F_temp + p_diag: (d^2 + d) * 4 bytes — cuts P_temp from O(d^2) to O(d)!)
        Fn = np.zeros((d, d), dtype=np.float32)
        pn = np.ones(d, dtype=np.float32) * 10.0
        diag_bytes = int(Fn.nbytes + pn.nbytes)
        t1 = time.perf_counter(); en = []
        for t in range(T):
            x, y = X[t], Y[t]
            en.append(float(np.linalg.norm(y - Fn @ x)))
            # Fast NLMS step (scalar step size along unit x, diagonal p scaling)
            px = pn * x
            g = px / max(1.0 + float(np.dot(x, px)), 1e-8)
            Fn += np.outer(y - Fn @ x, g)
            pn -= g * px * 0.1
            pn = np.maximum(pn, 0.5)
        el_n = (time.perf_counter() - t1) * 1e6 / T

        rec = {
            "d": d,
            "dense_bytes": dense_bytes, "diag_bytes": diag_bytes,
            "bytes_ratio_dense_over_diag": float(dense_bytes / diag_bytes),
            "dense_err": float(np.mean(ed)), "diag_err": float(np.mean(en)),
            "dense_us_per_step": float(el_d), "diag_us_per_step": float(el_n),
            "speedup_diag_vs_dense": float(el_d / max(el_n, 1e-9)),
        }
        rows.append(rec)
        print(
            f"  Q3 d={d:3d} | bytes {dense_bytes:7d} -> {diag_bytes:6d} ({rec['bytes_ratio_dense_over_diag']:.2f}x ↓) "
            f"| err dense={rec['dense_err']:.3f} vs diag={rec['diag_err']:.3f} "
            f"| us/step {el_d:6.1f} -> {el_n:5.1f} ({rec['speedup_diag_vs_dense']:.2f}x faster)",
            flush=True,
        )
    return {"by_dim": rows}


# ---------------------------------------------------------------------------
# Q4 (#5): Strictly causal online token-bucket auditing queue
# ---------------------------------------------------------------------------
def _two_means_scores(obs: np.ndarray):
    K = obs.shape[0]
    D2 = np.sum((obs[:, None, :] - obs[None, :, :]) ** 2, axis=2)
    i0, i1 = np.unravel_index(int(np.argmax(D2)), D2.shape)
    c0, c1 = obs[i0].copy(), obs[i1].copy()
    lbl = np.zeros(K, dtype=np.int64)
    for _ in range(10):
        d0 = np.sum((obs - c0[None, :]) ** 2, axis=1)
        d1 = np.sum((obs - c1[None, :]) ** 2, axis=1)
        lbl = (d1 < d0).astype(np.int64)
        if np.any(lbl == 0):
            c0 = obs[lbl == 0].mean(axis=0)
        if np.any(lbl == 1):
            c1 = obs[lbl == 1].mean(axis=0)
    sep2 = float(np.sum((c0 - c1) ** 2))
    within = float(np.mean([np.sum((obs[i] - (c0 if lbl[i] == 0 else c1)) ** 2) for i in range(K)]))
    return c0, c1, sep2 / max(within, 1e-8), float(np.mean(D2[~np.eye(K, dtype=bool)]))


def run_q4_causal_online_audit() -> Dict[str, Any]:
    rng = np.random.default_rng(74400)
    d, K, n_q, budget = 32, 16, 200, 0.25
    out = {}
    for sig_clean in (0.25, 0.60):
        items = []
        for i in range(n_q):
            tgt = rng.normal(size=d); tgt /= np.linalg.norm(tgt)
            is_bad = (i % 2 == 1)
            if is_bad:
                ne = 12 if (i % 4 == 1) else 14
                se = 0.08 if rng.random() < 0.5 else 0.60
                bias = 0.65 * rng.normal(size=d)
                obs = np.vstack([tgt[None, :] + bias[None, :] + se * rng.normal(size=(ne, d)), tgt[None, :] + 0.30 * rng.normal(size=(K - ne, d))])
            else:
                obs = tgt[None, :] + sig_clean * rng.normal(size=(K, d))
            c0, c1, psc, dsc = _two_means_scores(obs)
            aud = tgt + 0.20 * rng.normal(size=d)
            est_no = obs.mean(axis=0)
            est_au = (0.5 * c0 + 0.5 * aud) if float(np.sum((c0 - aud) ** 2)) < float(np.sum((c1 - aud) ** 2)) else (0.5 * c1 + 0.5 * aud)
            # Composite real-time anomaly score (no future queries needed!)
            score = 0.65 * psc + 0.08 * dsc
            items.append({"is_bad": is_bad, "score": score, "no": float(np.sum((est_no - tgt) ** 2)), "au": float(np.sum((est_au - tgt) ** 2))})

        # Offline top-k oracle
        ka = int(round(budget * n_q))
        off_sel = set(int(x) for x in np.argsort([it["score"] for it in items])[::-1][:ka])
        off_mse = float(np.mean([it["au"] if i in off_sel else it["no"] for i, it in enumerate(items)]))
        off_bad = int(sum(1 for i in off_sel if items[i]["is_bad"]))

        # Strictly causal online token-bucket queue (rolling 40-item quantile threshold)
        tokens = 0.0; hist = []; on_errs = []; on_used = 0; on_bad = 0
        for t, it in enumerate(items):
            tokens = min(tokens + budget, 5.0)
            thr = float(np.quantile(hist, 1.0 - budget)) if len(hist) >= 12 else 0.0
            hist.append(it["score"])
            if len(hist) > 40:
                hist.pop(0)
            if tokens >= 1.0 and it["score"] >= thr:
                tokens -= 1.0; on_used += 1; on_errs.append(it["au"])
                on_bad += int(it["is_bad"])
            else:
                on_errs.append(it["no"])

        rand_mse = float(np.mean([(1.0 - budget) * it["no"] + budget * it["au"] for it in items]))
        out[f"clean_sigma={sig_clean:.2f}"] = {
            "random_mse": rand_mse,
            "online_token_bucket_mse": float(np.mean(on_errs)),
            "online_used": on_used,
            "online_bad_caught": f"{on_bad}/{on_used}",
            "offline_oracle_mse": off_mse,
            "offline_bad_caught": f"{off_bad}/{ka}",
        }
        r = out[f"clean_sigma={sig_clean:.2f}"]
        print(f"  Q4 clean={sig_clean:.2f} b={budget:.2f} | rand={rand_mse:.3f} | online={r['online_token_bucket_mse']:.3f} ({r['online_bad_caught']}) | offline={off_mse:.3f} ({r['offline_bad_caught']})", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round74_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q12_adaptive_forgetting_and_lru_cache": run_q12_forgetting_and_cache(),
        "Q3_scaling_provisional_d64_to_384": run_q3_scaling_provisional(),
        "Q4_causal_online_audit_queue": run_q4_causal_online_audit(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
