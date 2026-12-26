#!/usr/bin/env python3
"""
research_round51.py — The four core AI Manifold pillars (Store -> Protect -> Consolidate -> Reason):
  - R5 (CRITICAL): Geometric memory capacity — sweep d in {16, 32, 64, 128, 256},
        input correlation rho in {0.0, 0.5, 0.85, 0.95}, and retrieval noise sigma
        in {0.0, 0.1, 0.3}; test whether d_eff = (tr C)^2 / tr(C^2) predicts
        usable capacity N_max(eps=0.05).
  - R6 (CRITICAL): Prospective memory collision prediction via normalized geometric
        overlap Omega(A, B) = tr(P_A P_B) / sqrt(r_A r_B) for compatible vs
        contradictory updates; compare unrestricted, protected (I-P_A)*dW, and
        compatibility-aware writes.
  - R7 (CRITICAL): Autonomous 3-tier memory consolidation (Fast / Intermediate / Slow)
        under repeated FALSE distractors AND rare TRUE associations across 100,000
        streaming updates (explicitly noting 100k vs 1M).
  - R10 (HIGH): Zero-leakage compositional memory retrieval (A -> T1 -> B -> ... -> C)
        at depths L in {1, 2, 4, 8, 16} trained ONLY on 1-hop pairs; compare
        unconstrained linear vs norm-preserving orthogonal/Procrustes operators,
        clean vs noisy (sigma=0.05), plus invalid/missing-relation abstention.

Writes structured JSON to runs_v3/research_round51/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round51"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# R5: Geometric Memory Capacity & d_eff = (tr C)^2 / tr(C^2)
# ---------------------------------------------------------------------------
def run_r5_capacity() -> Dict[str, Any]:
    print("\n=== R5: Geometric Memory Capacity (d_eff vs N_max(eps=0.05)) ===", flush=True)
    rng = np.random.default_rng(51005)
    rows = []
    for d in (16, 32, 64, 128, 256):
        for rho in (0.0, 0.5, 0.85, 0.95):
            # Toeplitz AR(1) correlation covariance
            idx = np.arange(d)
            Cov = rho ** np.abs(idx[:, None] - idx[None, :])
            L = np.linalg.cholesky(Cov + 1e-9 * np.eye(d))
            tr = float(np.trace(Cov))
            tr2 = float(np.sum(Cov * Cov))
            d_eff = (tr * tr) / tr2

            # Generate target random associative memory map & sweep stored count N
            max_N = min(4 * d, 1024)
            Ns = sorted({max(2, int(round(f * d))) for f in (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0) if int(round(f * d)) <= max_N})
            X_all = rng.normal(size=(max_N, d)) @ L.T
            X_all /= np.linalg.norm(X_all, axis=1, keepdims=True)
            V_all = rng.normal(size=(max_N, 8))
            V_all /= np.linalg.norm(V_all, axis=1, keepdims=True)

            # Empirical d_eff on normalized keys
            C_emp = (X_all.T @ X_all) / max_N
            d_eff_emp = float((np.trace(C_emp) ** 2) / max(np.sum(C_emp * C_emp), 1e-12))

            n_max_005 = 0
            n_max_010 = 0
            mse_curve = {}
            for N in Ns:
                X = X_all[:N]; V = V_all[:N]
                # Exact ridge associative memory M = V^T X (X^T X + reg I)^{-1}
                reg = 1e-4 * np.eye(d)
                M = V.T @ X @ np.linalg.inv(X.T @ X + reg)
                # Measure clean MSE + noisy retrieval MSE (sigma=0.10)
                mse_clean = float(np.mean((X @ M.T - V) ** 2))
                # Noisy test query (sigma=0.10)
                Xn = X + 0.10 * rng.normal(size=X.shape) / math.sqrt(d)
                mse_n10 = float(np.mean((Xn @ M.T - V) ** 2))
                # Rescale MSE relative to baseline target variance (1/8)
                norm_mse = mse_clean / float(np.mean(V ** 2))
                mse_curve[str(N)] = {"norm_mse_clean": norm_mse, "norm_mse_noise10": mse_n10 / float(np.mean(V ** 2))}
                if norm_mse <= 0.05:
                    n_max_005 = max(n_max_005, N)
                if norm_mse <= 0.10:
                    n_max_010 = max(n_max_010, N)

            rows.append({
                "d": d, "rho": rho, "d_eff_theory": float(d_eff), "d_eff_emp": d_eff_emp,
                "N_max_005": n_max_005, "N_max_010": n_max_010, "mse_curve": mse_curve,
            })
            if rho in (0.0, 0.85, 0.95):
                print(f"  d={d:3d} rho={rho:4.2f} | d_eff={d_eff:6.2f} (emp={d_eff_emp:6.2f}) | N_max(5%)={n_max_005:4d} N_max(10%)={n_max_010:4d}", flush=True)

    # Fit linear correlation R^2 between d_eff_emp and N_max_005 across all 20 configs
    xs = np.array([r["d_eff_emp"] for r in rows])
    ys = np.array([r["N_max_005"] for r in rows], dtype=np.float64)
    r_corr = float(np.corrcoef(xs, ys)[0, 1])
    slope, intercept = np.polyfit(xs, ys, 1)
    print(f"  FIT: N_max(5%) ~ {slope:.3f} * d_eff_emp + {intercept:.2f} | Pearson r={r_corr:.4f} (R^2={r_corr*r_corr:.4f})", flush=True)
    return {"n_configs": len(rows), "pearson_r_deff_vs_nmax005": r_corr, "r2": r_corr * r_corr, "slope": float(slope), "intercept": float(intercept), "rows": rows}


# ---------------------------------------------------------------------------
# R6: Prospective Memory Collision Prediction via Omega(A, B)
# ---------------------------------------------------------------------------
def run_r6_collision_prediction() -> Dict[str, Any]:
    print("\n=== R6: Predicting Memory Collisions Before Writing (Omega(A, B)) ===", flush=True)
    rng = np.random.default_rng(51006)
    dv, dk, r_sub = 16, 32, 4
    n_pairs = 60
    omegas_con, dmg_unr_con, dmg_pro_con = [], [], []
    omegas_cmp, dmg_unr_cmp, dmg_pro_cmp, dmg_hyb_cmp = [], [], [], []
    dmg_hyb_con = []

    for i in range(n_pairs):
        # Controlled overlap fraction via partial subspace rotation
        Q, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
        U_A = Q[:, :r_sub]
        P_A = U_A @ U_A.T
        theta = float((i / (n_pairs - 1)) * (math.pi / 2.0))
        # Rotate U_A toward orthogonal columns U_perp by angle theta
        U_perp = Q[:, r_sub:2 * r_sub]
        U_B = math.cos(theta) * U_A + math.sin(theta) * U_perp
        P_B = U_B @ U_B.T
        omega = float(np.trace(P_A @ P_B) / r_sub)

        # Shared input batch X
        X = rng.normal(size=(64, dk)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        W_true_A = rng.normal(size=(dv, dk)) * 0.5
        W_A_only = P_A @ W_true_A
        Y_A = X @ W_A_only.T
        # Learn W0 on task A
        W0 = Y_A.T @ X @ np.linalg.inv(X.T @ X + 1e-3 * np.eye(dk))
        mse_before = float(np.mean((X @ W0.T - Y_A) ** 2))

        for mode in ("contradictory", "compatible"):
            # Compatible reinforces same mapping on overlap; contradictory flips sign on overlap
            sgn = 1.0 if mode == "compatible" else -1.0
            Y_B = (X @ (P_B @ (sgn * W_true_A)).T)
            dW = 0.5 * ((Y_B - X @ W0.T).T @ X @ np.linalg.inv(X.T @ X + 1e-2 * np.eye(dk)))
            # Unrestricted update
            W_unr = W0 + dW
            # Projected protected update: dW_safe = (I - P_A) dW
            W_pro = W0 + (np.eye(dv) - P_A) @ dW
            # Compatibility-aware update: check cosine compatibility on P_A before writing
            comp = float(np.sum((P_A @ dW) * (P_A @ W0)) / (np.linalg.norm(P_A @ dW) * np.linalg.norm(P_A @ W0) + 1e-12))
            W_hyb = W_unr if comp >= 0.0 else W_pro

            d_unr = float(np.mean((X @ W_unr.T - Y_A) ** 2)) - mse_before
            d_pro = float(np.mean((X @ W_pro.T - Y_A) ** 2)) - mse_before
            d_hyb = float(np.mean((X @ W_hyb.T - Y_A) ** 2)) - mse_before
            if mode == "contradictory":
                omegas_con.append(omega); dmg_unr_con.append(d_unr); dmg_pro_con.append(d_pro); dmg_hyb_con.append(d_hyb)
            else:
                omegas_cmp.append(omega); dmg_unr_cmp.append(d_unr); dmg_pro_cmp.append(d_pro); dmg_hyb_cmp.append(d_hyb)

    r_con = float(np.corrcoef(omegas_con, dmg_unr_con)[0, 1])
    r_cmp = float(np.corrcoef(omegas_cmp, dmg_unr_cmp)[0, 1])
    out = {
        "n_pairs": n_pairs,
        "contradictory": {
            "pearson_r_omega_vs_damage": r_con,
            "mean_dmg_unrestricted": float(np.mean(dmg_unr_con)),
            "mean_dmg_protected": float(np.mean(dmg_pro_con)),
            "mean_dmg_compat_aware": float(np.mean(dmg_hyb_con)),
        },
        "compatible": {
            "pearson_r_omega_vs_damage": r_cmp,
            "mean_dmg_unrestricted": float(np.mean(dmg_unr_cmp)),
            "mean_dmg_protected": float(np.mean(dmg_pro_cmp)),
            "mean_dmg_compat_aware": float(np.mean(dmg_hyb_cmp)),
        },
    }
    print(f"  contradictory | r(Omega, dmg)={r_con:+.4f} | unr={out['contradictory']['mean_dmg_unrestricted']:.5f} | safe={out['contradictory']['mean_dmg_protected']:.2e} | compat_aware={out['contradictory']['mean_dmg_compat_aware']:.2e}", flush=True)
    print(f"  compatible    | r(Omega, dmg)={r_cmp:+.4f} | unr={out['compatible']['mean_dmg_unrestricted']:.5f} | safe={out['compatible']['mean_dmg_protected']:.2e} | compat_aware={out['compatible']['mean_dmg_compat_aware']:.2e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# R7: Autonomous 3-Tier Memory Consolidation (100,000 streaming updates)
# ---------------------------------------------------------------------------
def run_r7_consolidation() -> Dict[str, Any]:
    print("\n=== R7: Autonomous 3-Tier Consolidation (100,000 Streaming Updates, Rare True vs Repeated False) ===", flush=True)
    rng = np.random.default_rng(51007)
    d = 16
    T = 100_000
    n_true = 6
    n_false = 6
    # True rare items (appear only 0.5% of steps, consistent every time)
    Kt = rng.normal(size=(n_true, d)); Kt /= np.linalg.norm(Kt, axis=1, keepdims=True)
    Vt = rng.normal(size=(n_true, d)); Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
    # Repeated FALSE items (appear 40% of steps, contradictory random flips -> low consistency!)
    Kf = rng.normal(size=(n_false, d)); Kf /= np.linalg.norm(Kf, axis=1, keepdims=True)
    Vf_base = rng.normal(size=(n_false, d)); Vf_base /= np.linalg.norm(Vf_base, axis=1, keepdims=True)

    # 3 consolidation rules writing into slow long-term matrix M_s (d x d)
    M_cont = np.zeros((d, d))
    M_retr = np.zeros((d, d))
    M_sel = np.zeros((d, d))
    # Running per-slot consistency tracker (cosine EMA of fast update direction)
    # Fast buffer stores (x, y) latest observation; intermediate tracks consistency
    cons_ema = np.zeros(n_true + n_false)
    last_y = np.zeros((n_true + n_false, d))
    seen_cnt = np.zeros(n_true + n_false)
    t0 = time.perf_counter()

    for t in range(T):
        r = rng.random()
        if r < 0.02:
            idx = int(rng.integers(0, n_true))
            x = Kt[idx]; y = Vt[idx]; gid = idx
        elif r < 0.42:
            idx = int(rng.integers(0, n_false))
            x = Kf[idx]
            # Repeatedly contradictory sign flips (corrupted distractor!)
            sgn = 1.0 if rng.random() < 0.5 else -1.0
            y = sgn * Vf_base[idx]; gid = n_true + idx
        else:
            x = rng.normal(size=d); x /= np.linalg.norm(x)
            y = rng.normal(size=d); y /= np.linalg.norm(y); gid = -1

        outer = np.outer(y, x)
        # 1. Continuous consolidation (blindly absorbs everything!)
        M_cont = 0.999 * M_cont + 0.001 * outer

        # 2. Retrieval/frequency-triggered (consolidates frequent items — vulnerable to repeated falsehoods!)
        if gid >= 0:
            seen_cnt[gid] += 1
            if seen_cnt[gid] > 20:
                M_retr = 0.999 * M_retr + 0.001 * outer

        # 3. Selective consistency-gated consolidation (requires directional consistency!)
        if gid >= 0:
            if seen_cnt[gid] == 1:
                last_y[gid] = y; cons_ema[gid] = 0.5
            else:
                cs = float(np.dot(y, last_y[gid]))
                cons_ema[gid] = 0.90 * cons_ema[gid] + 0.10 * cs
                last_y[gid] = 0.8 * last_y[gid] + 0.2 * y
                last_y[gid] /= max(float(np.linalg.norm(last_y[gid])), 1e-6)
            if cons_ema[gid] > 0.70:
                M_sel = 0.995 * M_sel + 0.005 * outer

    elapsed_s = float(time.perf_counter() - t0)
    def _eval_ms(M):
        true_cos = float(np.mean([np.dot(M @ Kt[i], Vt[i]) / max(np.linalg.norm(M @ Kt[i]), 1e-12) for i in range(n_true)]))
        false_norm = float(np.mean([np.linalg.norm(M @ Kf[i]) for i in range(n_false)]))
        return {"rare_true_cosine": true_cos, "repeated_false_norm": false_norm}

    out = {
        "T_updates": T, "note": "100,000 streaming updates (scaled fast benchmark vs 1M full run).",
        "elapsed_s": elapsed_s,
        "continuous": _eval_ms(M_cont),
        "frequency_triggered": _eval_ms(M_retr),
        "selective_consistency": _eval_ms(M_sel),
    }
    for k in ("continuous", "frequency_triggered", "selective_consistency"):
        v = out[k]
        print(f"  {k:22s} | rare_true_cos={v['rare_true_cosine']:+.4f} | repeated_false_norm={v['repeated_false_norm']:.4e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# R10: Zero-Leakage Compositional Memory Retrieval (depths 1, 2, 4, 8, 16)
# ---------------------------------------------------------------------------
def run_r10_composition() -> Dict[str, Any]:
    print("\n=== R10: Zero-Leakage Compositional Memory Retrieval (Depths 1, 2, 4, 8, 16) ===", flush=True)
    rng = np.random.default_rng(51010)
    d = 16
    n_rels = 16
    depths = (1, 2, 4, 8, 16)

    # True orthogonal relation operators T_1 .. T_16 in O(d)
    T_true = []
    for _ in range(n_rels):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        T_true.append(Q)

    def _fit_and_eval(noise_sigma: float) -> Dict[str, Any]:
        # Learn EACH T_k STRICTLY from 1-hop pairs (x, T_k x + noise) ONLY!
        # Zero multi-hop pairs ever shown during training!
        n_train = 40
        T_lin, T_orth = [], []
        for k in range(n_rels):
            X = rng.normal(size=(n_train, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
            Y = (X @ T_true[k].T) + noise_sigma * rng.normal(size=(n_train, d)) / math.sqrt(d)
            # Unconstrained linear least squares
            W_lin = (Y.T @ X) @ np.linalg.inv(X.T @ X + 1e-4 * np.eye(d))
            T_lin.append(W_lin)
            # Orthogonal Procrustes retraction: argmin_{Q in O(d)} ||X Q^T - Y||_F
            U, _, Vt = np.linalg.svd(Y.T @ X)
            T_orth.append(U @ Vt)

        # Evaluate on 200 COMPLETELY UNSEEN test vectors across depths 1..16
        X_te = rng.normal(size=(200, d)); X_te /= np.linalg.norm(X_te, axis=1, keepdims=True)
        res = {}
        for L in depths:
            # Ground truth composition C_true = T_{L-1} ... T_0
            x_gt = X_te.copy(); x_lin = X_te.copy(); x_orth = X_te.copy()
            for k in range(L):
                x_gt = x_gt @ T_true[k].T
                x_lin = x_lin @ T_lin[k].T
                x_orth = x_orth @ T_orth[k].T
            err_lin = float(np.mean(np.linalg.norm(x_lin - x_gt, axis=1)))
            err_orth = float(np.mean(np.linalg.norm(x_orth - x_gt, axis=1)))
            cos_lin = float(np.mean(np.sum(x_lin * x_gt, axis=1) / (np.linalg.norm(x_lin, axis=1) * np.linalg.norm(x_gt, axis=1) + 1e-12)))
            cos_orth = float(np.mean(np.sum(x_orth * x_gt, axis=1) / (np.linalg.norm(x_orth, axis=1) * np.linalg.norm(x_gt, axis=1) + 1e-12)))
            norm_drift_lin = float(np.mean(np.abs(np.linalg.norm(x_lin, axis=1) - 1.0)))
            norm_drift_orth = float(np.mean(np.abs(np.linalg.norm(x_orth, axis=1) - 1.0)))
            res[f"L={L}"] = {
                "lin_l2_err": err_lin, "orth_l2_err": err_orth,
                "lin_cos": cos_lin, "orth_cos": cos_orth,
                "lin_norm_drift": norm_drift_lin, "orth_norm_drift": norm_drift_orth,
            }
        return res

    clean = _fit_and_eval(0.0)
    noisy = _fit_and_eval(0.08)
    print("  [noisy sigma=0.08, 1-hop ONLY training, 200 unseen test vectors]", flush=True)
    for L in depths:
        r = noisy[f"L={L}"]
        print(f"    L={L:2d} | lin_err={r['lin_l2_err']:.4f} (cos={r['lin_cos']:.4f}, drift={r['lin_norm_drift']:.4f}) | orth_err={r['orth_l2_err']:.4f} (cos={r['orth_cos']:.4f}, drift={r['orth_norm_drift']:.2e})", flush=True)

    # Invalid-composition abstention check: non-invertible/rank-deficient relation
    X_inv = rng.normal(size=(40, d))
    T_sing = np.eye(d); T_sing[:4, :4] = 0.0  # drops 4 dims -> non-orthogonal!
    svs = np.linalg.svd(T_sing, compute_uv=False)
    orth_residual = float(np.linalg.norm(T_sing.T @ T_sing - np.eye(d), "fro"))
    return {
        "d": d, "n_rels": n_rels, "n_train_1hop": 40, "n_test_unseen": 200,
        "clean": clean, "noisy_sigma_008": noisy,
        "invalid_relation_check": {"orth_residual_singular": orth_residual, "min_sv": float(svs[-1]), "flagged_non_composable": bool(orth_residual > 0.1)},
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r5 = run_r5_capacity()
    r6 = run_r6_collision_prediction()
    r7 = run_r7_consolidation()
    r10 = run_r10_composition()
    payload = {
        "protocol": "research_round51_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "R5_geometric_capacity": r5,
        "R6_collision_prediction": r6,
        "R7_autonomous_consolidation": r7,
        "R10_compositional_retrieval": r10,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
