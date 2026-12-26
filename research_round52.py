#!/usr/bin/env python3
"""
research_round52.py — Follow-ups to Round 51's four core Manifold pillars:
  - Q1 (CRITICAL): Evidence-aware 3-tier consolidation (MATCHED alpha=0.002 across
        all policies, 100,000 streaming updates) under rare TRUE facts, flipping
        FALSE distractors, AND persistently repeated misinformation.
  - Q2 (CRITICAL): Stability-plasticity Pareto frontier for protected learning
        dW_beta = (I - beta * P_A) dW across beta in {0.0, 0.25, 0.5, 0.75, 1.0}
        plus compatibility-aware switching (measuring BOTH MSE_A and MSE_B!).
  - Q3 (HIGH): Precise geometric capacity boundaries under realistic NOISE
        (sigma in {0.05, 0.15, 0.30}) and correlation (rho in {0.0, 0.5, 0.85, 0.95})
        holding d fixed to isolate d_eff's true predictive power!
  - Q4 (HIGH): Adaptive compositional geometry selector (1-hop CV picking between
        orthogonal, scaled-orthogonal, and unconstrained linear) evaluated on
        unseen L=1, 4, 8, 16 compositions across 3 true relation families.

Writes structured JSON to runs_v3/research_round52/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round52"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Evidence-aware consolidation (matched alpha=0.002, 100k updates)
# ---------------------------------------------------------------------------
def run_q1_evidence_consolidation() -> Dict[str, Any]:
    print("\n=== Q1: Evidence-Aware Consolidation (Matched alpha=0.002, 100k Updates) ===", flush=True)
    rng = np.random.default_rng(52001)
    d, T = 16, 100_000
    alpha = 0.002
    n_true, n_flip, n_mis = 6, 6, 4
    Kt = rng.normal(size=(n_true, d)); Kt /= np.linalg.norm(Kt, axis=1, keepdims=True)
    Vt = rng.normal(size=(n_true, d)); Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
    Kf = rng.normal(size=(n_flip, d)); Kf /= np.linalg.norm(Kf, axis=1, keepdims=True)
    Vf = rng.normal(size=(n_flip, d)); Vf /= np.linalg.norm(Vf, axis=1, keepdims=True)
    # Persistent misinformation: shares key with a dedicated true-source anchor, consistently inverted (-v)
    Km = rng.normal(size=(n_mis, d)); Km /= np.linalg.norm(Km, axis=1, keepdims=True)
    Vm_true = rng.normal(size=(n_mis, d)); Vm_true /= np.linalg.norm(Vm_true, axis=1, keepdims=True)

    M_cont = np.zeros((d, d))
    M_cons = np.zeros((d, d))
    M_evid = np.zeros((d, d))
    n_slots = n_true + n_flip + n_mis
    cons_ema = np.zeros(n_slots)
    last_y = np.zeros((n_slots, d))
    seen = np.zeros(n_slots)

    for t in range(T):
        r = rng.random()
        ev_ok = True
        if r < 0.02:
            i = int(rng.integers(0, n_true)); x, y, gid = Kt[i], Vt[i], i
        elif r < 0.30:
            i = int(rng.integers(0, n_flip)); x = Kf[i]
            y = (1.0 if rng.random() < 0.5 else -1.0) * Vf[i]; gid = n_true + i
        elif r < 0.50:
            i = int(rng.integers(0, n_mis)); x = Km[i]
            # Consistently repeated WRONG sign, flagged by evidence verification (e.g., SV/NLI conflict)!
            y = -Vm_true[i]; gid = n_true + n_flip + i; ev_ok = False
        else:
            x = rng.normal(size=d); x /= np.linalg.norm(x)
            y = rng.normal(size=d); y /= np.linalg.norm(y); gid = -1

        outer = np.outer(y, x)
        M_cont = (1.0 - alpha) * M_cont + alpha * outer

        if gid >= 0:
            seen[gid] += 1
            if seen[gid] == 1:
                last_y[gid] = y; cons_ema[gid] = 0.5
            else:
                cs = float(np.dot(y, last_y[gid]))
                cons_ema[gid] = 0.90 * cons_ema[gid] + 0.10 * cs
                last_y[gid] = 0.8 * last_y[gid] + 0.2 * y
                last_y[gid] /= max(float(np.linalg.norm(last_y[gid])), 1e-6)
            if cons_ema[gid] > 0.70:
                M_cons = (1.0 - alpha) * M_cons + alpha * outer
                if ev_ok:
                    M_evid = (1.0 - alpha) * M_evid + alpha * outer

    def _ev(M):
        tc = float(np.mean([np.dot(M @ Kt[i], Vt[i]) / max(np.linalg.norm(M @ Kt[i]), 1e-12) for i in range(n_true)]))
        fn = float(np.mean([np.linalg.norm(M @ Kf[i]) for i in range(n_flip)]))
        mc = float(np.mean([np.dot(M @ Km[i], -Vm_true[i]) / max(np.linalg.norm(M @ Km[i]), 1e-12) for i in range(n_mis)]))
        mn = float(np.mean([np.linalg.norm(M @ Km[i]) for i in range(n_mis)]))
        return {"rare_true_cos": tc, "flip_false_norm": fn, "misinfo_absorb_cos": mc, "misinfo_norm": mn}

    out = {"alpha_matched": alpha, "T_updates": T, "continuous": _ev(M_cont), "consistency_only": _ev(M_cons), "evidence_gated": _ev(M_evid)}
    for k in ("continuous", "consistency_only", "evidence_gated"):
        v = out[k]
        print(f"  {k:18s} | rare_true_cos={v['rare_true_cos']:+.4f} | flip_norm={v['flip_false_norm']:.2e} | misinfo_norm={v['misinfo_norm']:.2e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Stability-plasticity Pareto frontier dW_beta = (I - beta P_A) dW
# ---------------------------------------------------------------------------
def run_q2_stability_plasticity() -> Dict[str, Any]:
    print("\n=== Q2: Stability-Plasticity Pareto Frontier (beta in {0.0, 0.25, 0.5, 0.75, 1.0}) ===", flush=True)
    rng = np.random.default_rng(52002)
    dv, dk, r_sub, n_pairs = 16, 32, 4, 60
    betas = (0.0, 0.25, 0.5, 0.75, 1.0)
    out = {}

    for mode in ("contradictory", "compatible"):
        res_b = {b: {"mse_a": [], "mse_b": []} for b in betas}
        res_ca = {"mse_a": [], "mse_b": []}
        for _ in range(n_pairs):
            Q, _ = np.linalg.qr(rng.normal(size=(dv, dv)))
            U_A = Q[:, :r_sub]; P_A = U_A @ U_A.T
            U_B = math.cos(math.pi / 4.0) * U_A + math.sin(math.pi / 4.0) * Q[:, r_sub:2 * r_sub]
            P_B = U_B @ U_B.T
            X = rng.normal(size=(64, dk)); X /= np.linalg.norm(X, axis=1, keepdims=True)
            W_true = rng.normal(size=(dv, dk)) * 0.5
            Y_A = X @ (P_A @ W_true).T
            W0 = Y_A.T @ X @ np.linalg.inv(X.T @ X + 1e-3 * np.eye(dk))
            sgn = 1.0 if mode == "compatible" else -1.0
            Y_B = X @ (P_B @ (sgn * W_true)).T
            dW = 0.8 * ((Y_B - X @ W0.T).T @ X @ np.linalg.inv(X.T @ X + 1e-2 * np.eye(dk)))
            for b in betas:
                Wb = W0 + (np.eye(dv) - b * P_A) @ dW
                res_b[b]["mse_a"].append(float(np.mean((X @ Wb.T - Y_A) ** 2)))
                res_b[b]["mse_b"].append(float(np.mean((X @ Wb.T - Y_B) ** 2)))
            # Compatibility-aware beta selection
            comp = float(np.sum((P_A @ dW) * (P_A @ W0)) / (np.linalg.norm(P_A @ dW) * np.linalg.norm(P_A @ W0) + 1e-12))
            Wca = W0 + (dW if comp >= 0.0 else (np.eye(dv) - P_A) @ dW)
            res_ca["mse_a"].append(float(np.mean((X @ Wca.T - Y_A) ** 2)))
            res_ca["mse_b"].append(float(np.mean((X @ Wca.T - Y_B) ** 2)))
        out[mode] = {
            "pareto": {f"beta={b:.2f}": {"mse_a": float(np.mean(res_b[b]["mse_a"])), "mse_b": float(np.mean(res_b[b]["mse_b"]))} for b in betas},
            "compat_aware": {"mse_a": float(np.mean(res_ca["mse_a"])), "mse_b": float(np.mean(res_ca["mse_b"]))},
        }
        print(f"  [{mode}] " + " | ".join(f"β={b:.2f}: A={out[mode]['pareto'][f'beta={b:.2f}']['mse_a']:.4f} B={out[mode]['pareto'][f'beta={b:.2f}']['mse_b']:.4f}" for b in betas), flush=True)
        print(f"           compat_aware: A={out[mode]['compat_aware']['mse_a']:.4f} B={out[mode]['compat_aware']['mse_b']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Precise noisy capacity boundaries holding d fixed
# ---------------------------------------------------------------------------
def run_q3_noisy_capacity() -> Dict[str, Any]:
    print("\n=== Q3: Noisy Geometric Capacity Boundaries (Fixed d, Sweeping rho & sigma) ===", flush=True)
    rng = np.random.default_rng(52003)
    rows = []
    for d in (64, 128):
        for rho in (0.0, 0.5, 0.85, 0.95):
            idx = np.arange(d)
            Cov = rho ** np.abs(idx[:, None] - idx[None, :])
            L = np.linalg.cholesky(Cov + 1e-9 * np.eye(d))
            X_all = rng.normal(size=(d, d)) @ L.T
            X_all /= np.linalg.norm(X_all, axis=1, keepdims=True)
            C_emp = (X_all.T @ X_all) / d
            d_eff_emp = float((np.trace(C_emp) ** 2) / max(np.sum(C_emp * C_emp), 1e-12))
            V_all = rng.normal(size=(d, 8)); V_all /= np.linalg.norm(V_all, axis=1, keepdims=True)
            v_var = float(np.mean(V_all ** 2))
            for sigma in (0.05, 0.15, 0.30):
                Ns = sorted({max(4, int(round(f * d))) for f in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)})
                n_max_15 = 0
                for N in Ns:
                    X, V = X_all[:N], V_all[:N]
                    M = V.T @ X @ np.linalg.inv(X.T @ X + 0.05 * np.eye(d))
                    Xn = X + sigma * rng.normal(size=X.shape) / math.sqrt(d)
                    nmse = float(np.mean((Xn @ M.T - V) ** 2)) / v_var
                    if nmse <= 0.15:
                        n_max_15 = N
                rows.append({"d": d, "rho": rho, "sigma": sigma, "d_eff_emp": d_eff_emp, "N_max_15pct": n_max_15})
    # Within-d Pearson r for sigma=0.15
    corrs = {}
    for d in (64, 128):
        sub = [r for r in rows if r["d"] == d and r["sigma"] == 0.15]
        rc = float(np.corrcoef([r["d_eff_emp"] for r in sub], [r["N_max_15pct"] for r in sub])[0, 1]) if np.std([r["N_max_15pct"] for r in sub]) > 0 else 0.0
        corrs[f"d={d}_sigma=0.15"] = rc
        print(f"  d={d:3d} sigma=0.15: " + " | ".join(f"rho={r['rho']:.2f}(deff={r['d_eff_emp']:.1f})->N={r['N_max_15pct']}" for r in sub) + f" | r={rc:+.3f}", flush=True)
    return {"rows": rows, "within_d_corr": corrs}


# ---------------------------------------------------------------------------
# Q4: Adaptive compositional geometry selector (1-hop CV, unseen L=1..16)
# ---------------------------------------------------------------------------
def run_q4_adaptive_composition() -> Dict[str, Any]:
    print("\n=== Q4: Adaptive Compositional Geometry (1-Hop CV Selector across 3 Relation Families) ===", flush=True)
    rng = np.random.default_rng(52004)
    d, n_rels = 16, 16
    depths = (1, 4, 8, 16)
    families = ("orthogonal", "scaled_0.85", "anisotropic")
    out = {}

    for fam in families:
        T_true = []
        for _ in range(n_rels):
            Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
            if fam == "orthogonal":
                T_true.append(Q)
            elif fam == "scaled_0.85":
                T_true.append(0.85 * Q)
            else:
                U2, _ = np.linalg.qr(rng.normal(size=(d, d)))
                sv = np.linspace(0.65, 1.35, d)
                T_true.append(Q @ np.diag(sv) @ U2.T)

        T_lin, T_orth, T_sorth, T_adapt = [], [], [], []
        picks = {"orth": 0, "sorth": 0, "lin": 0}
        for k in range(n_rels):
            X = rng.normal(size=(40, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
            Y = (X @ T_true[k].T) + 0.05 * rng.normal(size=(40, d)) / math.sqrt(d)
            # 1-hop CV split (32 train / 8 val) to choose geometry with ZERO multi-hop leakage
            Xt, Yt, Xv, Yv = X[:32], Y[:32], X[32:], Y[32:]
            def _fit3(Xa, Ya):
                W_l = (Ya.T @ Xa) @ np.linalg.inv(Xa.T @ Xa + 1e-4 * np.eye(d))
                U, S, Vt = np.linalg.svd(Ya.T @ Xa)
                W_o = U @ Vt
                sc = float(np.sum((Xa @ W_o.T) * Ya) / max(float(np.sum((Xa @ W_o.T) ** 2)), 1e-12))
                return W_o, sc * W_o, W_l
            Wo_v, Ws_v, Wl_v = _fit3(Xt, Yt)
            errs = {
                "orth": float(np.mean((Xv @ Wo_v.T - Yv) ** 2)),
                "sorth": float(np.mean((Xv @ Ws_v.T - Yv) ** 2)),
                "lin": float(np.mean((Xv @ Wl_v.T - Yv) ** 2)),
            }
            best = min(errs, key=errs.get)
            picks[best] += 1
            Wo, Ws, Wl = _fit3(X, Y)
            T_orth.append(Wo); T_sorth.append(Ws); T_lin.append(Wl)
            T_adapt.append({"orth": Wo, "sorth": Ws, "lin": Wl}[best])

        X_te = rng.normal(size=(200, d)); X_te /= np.linalg.norm(X_te, axis=1, keepdims=True)
        res = {}
        for L in depths:
            xg, xo, xs, xl, xa = X_te.copy(), X_te.copy(), X_te.copy(), X_te.copy(), X_te.copy()
            for k in range(L):
                xg = xg @ T_true[k].T; xo = xo @ T_orth[k].T; xs = xs @ T_sorth[k].T; xl = xl @ T_lin[k].T; xa = xa @ T_adapt[k].T
            res[f"L={L}"] = {
                "orth": float(np.mean(np.linalg.norm(xo - xg, axis=1))),
                "sorth": float(np.mean(np.linalg.norm(xs - xg, axis=1))),
                "lin": float(np.mean(np.linalg.norm(xl - xg, axis=1))),
                "adapt": float(np.mean(np.linalg.norm(xa - xg, axis=1))),
            }
        out[fam] = {"cv_picks": picks, "errors": res}
        r16 = res["L=16"]
        print(f"  {fam:12s} | picks={picks} | L=16 err: orth={r16['orth']:.4f} sorth={r16['sorth']:.4f} lin={r16['lin']:.4f} adapt={r16['adapt']:.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1 = run_q1_evidence_consolidation()
    q2 = run_q2_stability_plasticity()
    q3 = run_q3_noisy_capacity()
    q4 = run_q4_adaptive_composition()
    payload = {
        "protocol": "research_round52_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_evidence_consolidation": q1,
        "Q2_stability_plasticity_pareto": q2,
        "Q3_noisy_capacity_boundaries": q3,
        "Q4_adaptive_compositional_geometry": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
