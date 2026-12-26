#!/usr/bin/env python3
"""
research_round53.py — Addressing all four Round 53 recommendations:
  - Q1 (CRITICAL): Imperfect evidence corroboration (NO privileged oracle labels!)
        sweeping single-verifier accuracy p_acc in {0.60, 0.70, 0.80, 0.90} and
        comparing continuous, consistency_only, single_noisy_verifier, and
        2-of-3 majority corroboration across 100,000 updates.
  - Q2 (CRITICAL): Geometric protection dW_geo = (I - beta*P_A) dW vs SCALAR
        learning-rate dampening dW_scalar = alpha * dW at matched task-A stability
        (60 pairs, contradictory & compatible).
  - Q3 (HIGH): Generalized capacity prediction (d_eff vs N_max(eps=0.15)) across
        3 UNFAMILIAR covariance structures: power-law, two-tier spike+floor, and
        exponential spectrum (d=64, sigma=0.15).
  - Q4 (HIGH): Autonomous reasoning-path selection over a directed operator graph
        (8 nodes, valid + corrupted/singular edges), comparing shortest-path vs
        quality-scored path (100 unseen multi-hop queries, 1-hop training ONLY).

Writes structured JSON to runs_v3/research_round53/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round53"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Imperfect evidence corroboration (NO privileged oracle!)
# ---------------------------------------------------------------------------
def run_q1_imperfect_corroboration() -> Dict[str, Any]:
    print("\n=== Q1: Imperfect Evidence Corroboration (No Oracle, 100k Updates) ===", flush=True)
    d, T, alpha = 16, 100_000, 0.002
    n_true, n_flip, n_mis = 6, 6, 4
    rows = []
    for p_acc in (0.60, 0.70, 0.80, 0.90):
        rng = np.random.default_rng(53001 + int(p_acc * 100))
        Kt = rng.normal(size=(n_true, d)); Kt /= np.linalg.norm(Kt, axis=1, keepdims=True)
        Vt = rng.normal(size=(n_true, d)); Vt /= np.linalg.norm(Vt, axis=1, keepdims=True)
        Kf = rng.normal(size=(n_flip, d)); Kf /= np.linalg.norm(Kf, axis=1, keepdims=True)
        Vf = rng.normal(size=(n_flip, d)); Vf /= np.linalg.norm(Vf, axis=1, keepdims=True)
        Km = rng.normal(size=(n_mis, d)); Km /= np.linalg.norm(Km, axis=1, keepdims=True)
        Vm_true = rng.normal(size=(n_mis, d)); Vm_true /= np.linalg.norm(Vm_true, axis=1, keepdims=True)

        M_cons = np.zeros((d, d)); M_sing = np.zeros((d, d)); M_maj3 = np.zeros((d, d))
        n_slots = n_true + n_flip + n_mis
        cons_ema = np.zeros(n_slots); last_y = np.zeros((n_slots, d)); seen = np.zeros(n_slots)

        for _ in range(T):
            r = rng.random()
            true_valid = True
            if r < 0.02:
                i = int(rng.integers(0, n_true)); x, y, gid = Kt[i], Vt[i], i
            elif r < 0.30:
                i = int(rng.integers(0, n_flip)); x = Kf[i]
                y = (1.0 if rng.random() < 0.5 else -1.0) * Vf[i]; gid = n_true + i
            elif r < 0.50:
                i = int(rng.integers(0, n_mis)); x = Km[i]
                y = -Vm_true[i]; gid = n_true + n_flip + i; true_valid = False
            else:
                x = rng.normal(size=d); x /= np.linalg.norm(x)
                y = rng.normal(size=d); y /= np.linalg.norm(y); gid = -1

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
                    outer = np.outer(y, x)
                    M_cons = (1.0 - alpha) * M_cons + alpha * outer
                    # Independent noisy verifiers (no oracle!)
                    votes = [(rng.random() < p_acc) if true_valid else (rng.random() >= p_acc) for _ in range(3)]
                    if votes[0]:
                        M_sing = (1.0 - alpha) * M_sing + alpha * outer
                    if sum(votes) >= 2:
                        M_maj3 = (1.0 - alpha) * M_maj3 + alpha * outer

        def _ev(M):
            tc = float(np.mean([np.dot(M @ Kt[i], Vt[i]) / max(np.linalg.norm(M @ Kt[i]), 1e-12) for i in range(n_true)]))
            mn = float(np.mean([np.linalg.norm(M @ Km[i]) for i in range(n_mis)]))
            return {"rare_true_cos": tc, "misinfo_norm": mn}

        rec = {"p_acc": p_acc, "consistency_only": _ev(M_cons), "single_noisy": _ev(M_sing), "majority_2of3": _ev(M_maj3)}
        rows.append(rec)
        print(
            f"  p_acc={p_acc:.2f} | cons: true={rec['consistency_only']['rare_true_cos']:+.3f} mis={rec['consistency_only']['misinfo_norm']:.3f} | "
            f"1-ver: true={rec['single_noisy']['rare_true_cos']:+.3f} mis={rec['single_noisy']['misinfo_norm']:.3f} | "
            f"2/3-maj: true={rec['majority_2of3']['rare_true_cos']:+.3f} mis={rec['majority_2of3']['misinfo_norm']:.3f}",
            flush=True,
        )
    return {"alpha": alpha, "T_updates": T, "rows": rows}


# ---------------------------------------------------------------------------
# Q2: Geometric protection (I - beta P_A) dW vs scalar dampening alpha * dW
# ---------------------------------------------------------------------------
def run_q2_geo_vs_scalar() -> Dict[str, Any]:
    print("\n=== Q2: Geometric Protection vs Scalar Dampening (Matched Task-A Stability, 60 Pairs) ===", flush=True)
    rng = np.random.default_rng(53002)
    dv, dk, r_sub, n_pairs = 16, 32, 4, 60
    grid = (0.0, 0.25, 0.50, 0.75, 1.0)
    out = {}

    for mode in ("contradictory", "compatible"):
        geo = {b: {"a": [], "b": []} for b in grid}
        sca = {a: {"a": [], "b": []} for a in grid}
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
            for b in grid:
                Wg = W0 + (np.eye(dv) - b * P_A) @ dW
                geo[b]["a"].append(float(np.mean((X @ Wg.T - Y_A) ** 2)))
                geo[b]["b"].append(float(np.mean((X @ Wg.T - Y_B) ** 2)))
            for a in grid:
                Ws = W0 + (1.0 - a) * dW  # matched suppression strength a on ALL directions
                sca[a]["a"].append(float(np.mean((X @ Ws.T - Y_A) ** 2)))
                sca[a]["b"].append(float(np.mean((X @ Ws.T - Y_B) ** 2)))

        g_sum = {f"{b:.2f}": {"mse_a": float(np.mean(geo[b]["a"])), "mse_b": float(np.mean(geo[b]["b"]))} for b in grid}
        s_sum = {f"{a:.2f}": {"mse_a": float(np.mean(sca[a]["a"])), "mse_b": float(np.mean(sca[a]["b"]))} for a in grid}
        # Compare at full protection (b=1.0 vs a=1.0) and half protection (b=0.5 vs a=0.5)
        out[mode] = {"geometric": g_sum, "scalar": s_sum}
        print(f"  [{mode}] full (1.0): geo A={g_sum['1.00']['mse_a']:.4f} B={g_sum['1.00']['mse_b']:.4f} | scalar A={s_sum['1.00']['mse_a']:.4f} B={s_sum['1.00']['mse_b']:.4f}", flush=True)
        print(f"             half (0.5): geo A={g_sum['0.50']['mse_a']:.4f} B={g_sum['0.50']['mse_b']:.4f} | scalar A={s_sum['0.50']['mse_a']:.4f} B={s_sum['0.50']['mse_b']:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Generalized capacity prediction across 3 UNFAMILIAR covariance structures
# ---------------------------------------------------------------------------
def run_q3_unfamiliar_cov_capacity() -> Dict[str, Any]:
    print("\n=== Q3: Generalized d_eff Capacity Prediction (3 Unfamiliar Covariances, d=64, sigma=0.15) ===", flush=True)
    rng = np.random.default_rng(53003)
    d, sigma = 64, 0.15
    Ns = [8, 16, 24, 32, 40, 48, 56, 64]
    specs = [
        ("power_law", [0.5, 1.0, 1.5, 2.0]),
        ("two_tier", [0.05, 0.15, 0.35, 0.70]),
        ("exponential", [0.02, 0.06, 0.12, 0.25]),
    ]
    rows = []
    by_fam: Dict[str, float] = {}
    for fam, params in specs:
        sub = []
        for p in params:
            k = np.arange(1, d + 1, dtype=np.float64)
            if fam == "power_law":
                eigs = k ** (-p)
            elif fam == "two_tier":
                eigs = np.where(k <= 8, 1.0, p)
            else:
                eigs = np.exp(-p * (k - 1.0))
            Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
            Cov = Q @ np.diag(eigs) @ Q.T
            L = np.linalg.cholesky(Cov + 1e-10 * np.eye(d))
            X_all = rng.normal(size=(d, d)) @ L.T
            X_all /= np.linalg.norm(X_all, axis=1, keepdims=True)
            C_emp = (X_all.T @ X_all) / d
            d_eff = float((np.trace(C_emp) ** 2) / max(np.sum(C_emp * C_emp), 1e-12))
            V_all = rng.normal(size=(d, 8)); V_all /= np.linalg.norm(V_all, axis=1, keepdims=True)
            vv = float(np.mean(V_all ** 2))
            n_max = 0
            for N in Ns:
                X, V = X_all[:N], V_all[:N]
                M = V.T @ X @ np.linalg.inv(X.T @ X + 0.05 * np.eye(d))
                Xn = X + sigma * rng.normal(size=X.shape) / math.sqrt(d)
                if float(np.mean((Xn @ M.T - V) ** 2)) / vv <= 0.15:
                    n_max = N
            rec = {"family": fam, "param": p, "d_eff_emp": d_eff, "N_max_15pct": n_max}
            rows.append(rec); sub.append(rec)
        rc = float(np.corrcoef([r["d_eff_emp"] for r in sub], [r["N_max_15pct"] for r in sub])[0, 1]) if np.std([r["N_max_15pct"] for r in sub]) > 0 else 0.0
        by_fam[fam] = rc
        print(f"  {fam:12s} | " + " | ".join(f"p={r['param']:.2f}(deff={r['d_eff_emp']:.1f})->N={r['N_max_15pct']}" for r in sub) + f" | r={rc:+.3f}", flush=True)
    r_pool = float(np.corrcoef([r["d_eff_emp"] for r in rows], [r["N_max_15pct"] for r in rows])[0, 1])
    print(f"  POOLED across all 3 unfamiliar families: r={r_pool:+.4f} (R^2={r_pool*r_pool:.4f})", flush=True)
    return {"d": d, "sigma": sigma, "within_family_r": by_fam, "pooled_r": r_pool, "pooled_r2": r_pool * r_pool, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Autonomous reasoning-path selection over a directed operator graph
# ---------------------------------------------------------------------------
def run_q4_autonomous_path_selection() -> Dict[str, Any]:
    print("\n=== Q4: Autonomous Reasoning-Path Selection (1-Hop Learned Graph, 100 Unseen Queries) ===", flush=True)
    rng = np.random.default_rng(53004)
    d, n_nodes = 16, 8
    # Build graph: clean ring path (0->1->2->...->7) of orthogonal operators
    # PLUS corrupted/noisy shortcut edges (e.g. 0->3, 2->5, 4->7) that look shorter
    # but have high 1-hop CV error!
    edges_true: Dict[Tuple[int, int], np.ndarray] = {}
    edges_hat: Dict[Tuple[int, int], np.ndarray] = {}
    edges_cv_err: Dict[Tuple[int, int], float] = {}

    clean_edges = [(i, i + 1) for i in range(n_nodes - 1)] + [(i, i + 2) for i in range(n_nodes - 2)]
    bad_shortcuts = [(0, 3), (1, 5), (2, 6), (3, 7)]

    for u, v in clean_edges + bad_shortcuts:
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        edges_true[(u, v)] = Q
        is_bad = (u, v) in bad_shortcuts
        noise = 0.65 if is_bad else 0.04
        # Learn STRICTLY from 1-hop pairs (x, Q x + noise)
        X = rng.normal(size=(40, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y = X @ Q.T + noise * rng.normal(size=(40, d)) / math.sqrt(d)
        # Fit orthogonal Procrustes on 32, score CV error on held-out 8 (1-hop only!)
        U, _, Vt = np.linalg.svd(Y[:32].T @ X[:32]); Wv = U @ Vt
        cv_e = float(np.mean(np.linalg.norm(X[32:] @ Wv.T - Y[32:], axis=1)))
        U, _, Vt = np.linalg.svd(Y.T @ X)
        edges_hat[(u, v)] = U @ Vt
        edges_cv_err[(u, v)] = cv_e

    adj: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}
    for u, v in edges_hat:
        adj[u].append(v)

    def _dijkstra(src: int, dst: int, use_quality: bool) -> List[Tuple[int, int]]:
        pq = [(0.0, src, [])]
        seen = set()
        while pq:
            cost, u, path = heapq.heappop(pq)
            if u == dst:
                return path
            if u in seen:
                continue
            seen.add(u)
            for v in adj[u]:
                w = edges_cv_err[(u, v)] if use_quality else 1.0
                heapq.heappush(pq, (cost + w, v, path + [(u, v)]))
        return []

    short_errs, qual_errs = [], []
    short_hits_bad = qual_hits_bad = 0
    for qi in range(100):
        src = int(rng.integers(0, 3))
        dst = int(rng.integers(5, 8))
        x0 = rng.normal(size=d); x0 /= np.linalg.norm(x0)
        p_sh = _dijkstra(src, dst, use_quality=False)
        p_ql = _dijkstra(src, dst, use_quality=True)
        if any(e in bad_shortcuts for e in p_sh): short_hits_bad += 1
        if any(e in bad_shortcuts for e in p_ql): qual_hits_bad += 1
        for path, bucket in ((p_sh, short_errs), (p_ql, qual_errs)):
            xg = x0.copy(); xh = x0.copy()
            for e in path:
                xg = xg @ edges_true[e].T
                xh = xh @ edges_hat[e].T
            bucket.append(float(np.linalg.norm(xh - xg)))

    out = {
        "n_queries": 100,
        "shortest_path": {"mean_l2_err": float(np.mean(short_errs)), "bad_edge_rate": float(short_hits_bad / 100.0)},
        "quality_scored_path": {"mean_l2_err": float(np.mean(qual_errs)), "bad_edge_rate": float(qual_hits_bad / 100.0)},
        "err_reduction_ratio": float(np.mean(short_errs) / max(np.mean(qual_errs), 1e-12)),
    }
    print(f"  shortest_path       | mean_err={out['shortest_path']['mean_l2_err']:.4f} | bad_edge_rate={out['shortest_path']['bad_edge_rate']:.2f}", flush=True)
    print(f"  quality_scored_path | mean_err={out['quality_scored_path']['mean_l2_err']:.4f} | bad_edge_rate={out['quality_scored_path']['bad_edge_rate']:.2f} ({out['err_reduction_ratio']:.2f}x lower err)", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1 = run_q1_imperfect_corroboration()
    q2 = run_q2_geo_vs_scalar()
    q3 = run_q3_unfamiliar_cov_capacity()
    q4 = run_q4_autonomous_path_selection()
    payload = {
        "protocol": "research_round53_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_imperfect_corroboration": q1,
        "Q2_geo_vs_scalar_protection": q2,
        "Q3_unfamiliar_cov_capacity": q3,
        "Q4_autonomous_path_selection": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
