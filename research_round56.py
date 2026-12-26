#!/usr/bin/env python3
"""
research_round56.py — Closing all four Round 56 recommendations:
  - Q1 (CRITICAL): GENUINELY autonomous reversible repair WITHOUT access to
        true_edges[localized] — Procrustes recovery from n_probes in {16, 24, 32}
        noisy independent 1-hop probes (d=16, sigma=0.03, 30 seeds, theta=0.5).
  - Q2 (CRITICAL): Correction durability (3-phase 100k stream: consolidate wrong
        -> verified R17 repair -> aggressively re-introduce old misinformation),
        comparing unprotected_repair vs evidence_locked_repair.
  - Q3 (HIGH): Overlapping (non-orthogonal) attractor dynamics across cosine
        overlap rho in {0.0, 0.3, 0.6, 0.8} (corruption=0.35, 60 trials each),
        comparing 1-step direct retrieval vs iterative attractor convergence.
  - Q4 (HIGH): Capacity-constrained autonomous expansion under a HARD rank budget
        r_max=12 (stale/low-energy basis eviction + new direction insertion) as
        a shifting stream moves through 4 -> 8 -> 12 -> 16 inside d=32.

Writes structured JSON to runs_v3/research_round56/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round56"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _path_dis(TA: np.ndarray, TB: np.ndarray) -> float:
    return float(np.linalg.norm(TA - TB, "fro") / (np.linalg.norm(TA, "fro") + np.linalg.norm(TB, "fro") + 1e-12))


# ---------------------------------------------------------------------------
# Q1: Autonomous reversible repair (ZERO ground-truth substitution!)
# ---------------------------------------------------------------------------
def run_q1_autonomous_repair() -> Dict[str, Any]:
    print("\n=== Q1: Autonomous Reversible Repair via Noisy 1-Hop Procrustes (No Ground Truth, 30 Seeds) ===", flush=True)
    d = 16
    theta = 0.5
    rows = []
    for n_probes in (16, 24, 32):
        d_bef, d_aft, mat_err, loc_ok = [], [], [], 0
        for seed in range(56100, 56130):
            rng = np.random.default_rng(seed + n_probes * 100)
            T1 = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T2_true = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T3 = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T4 = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T5 = (T3 @ T2_true @ T1) @ T4.T
            R_err = np.eye(d)
            R_err[0, 0] = math.cos(theta); R_err[1, 1] = math.cos(theta)
            R_err[0, 1] = -math.sin(theta); R_err[1, 0] = math.sin(theta)
            edges = {"T1": T1, "T2": R_err @ T2_true, "T3": T3, "T4": T4, "T5": T5}
            trues = {"T1": T1, "T2": T2_true, "T3": T3, "T4": T4, "T5": T5}

            db = _path_dis(edges["T3"] @ edges["T2"] @ edges["T1"], edges["T5"] @ edges["T4"])
            d_bef.append(db)

            # Independent noisy 1-hop evidence probes (NO access to T2_true!)
            X_ev = rng.normal(size=(n_probes, d)); X_ev /= np.linalg.norm(X_ev, axis=1, keepdims=True)
            Y_ev = {k: (X_ev @ trues[k].T) + 0.03 * rng.normal(size=(n_probes, d)) / math.sqrt(d) for k in edges}
            errs = {k: float(np.mean(np.linalg.norm(Y_ev[k] - X_ev @ edges[k].T, axis=1))) for k in edges}
            loc = max(errs, key=errs.get)
            if loc == "T2":
                loc_ok += 1

            # Genuine Procrustes recovery from noisy probes ONLY
            U_s, _, Vt_s = np.linalg.svd(Y_ev[loc].T @ X_ev)
            edges[loc] = U_s @ Vt_s
            da = _path_dis(edges["T3"] @ edges["T2"] @ edges["T1"], edges["T5"] @ edges["T4"])
            d_aft.append(da)
            mat_err.append(float(np.linalg.norm(edges["T2"] - T2_true, "fro")))

        rec = {
            "n_probes": n_probes,
            "localization_acc": float(loc_ok / 30.0),
            "mean_D_before": float(np.mean(d_bef)),
            "mean_D_after": float(np.mean(d_aft)),
            "reduction_ratio": float(np.mean(d_bef) / max(np.mean(d_aft), 1e-12)),
            "mean_T2_frob_err": float(np.mean(mat_err)),
        }
        rows.append(rec)
        print(f"  n_probes={n_probes:2d} | loc_acc={rec['localization_acc']:.3f} | D: {rec['mean_D_before']:.4f}->{rec['mean_D_after']:.4f} ({rec['reduction_ratio']:.1f}x ↓) | ‖T̂2-T2‖_F={rec['mean_T2_frob_err']:.4f}", flush=True)
    return {"d": d, "theta_rad": theta, "noise_sigma": 0.03, "rows": rows}


# ---------------------------------------------------------------------------
# Q2: Correction durability under aggressive re-introduction of misinformation
# ---------------------------------------------------------------------------
def run_q2_correction_durability() -> Dict[str, Any]:
    print("\n=== Q2: Correction Durability (100k Updates: Wrong -> Repair -> Re-Attack) ===", flush=True)
    rng = np.random.default_rng(56002)
    d, T1, T_atk = 16, 20_000, 80_000
    alpha = 0.003
    k_tgt = rng.normal(size=d); k_tgt /= np.linalg.norm(k_tgt)
    v_true = rng.normal(size=d); v_true /= np.linalg.norm(v_true)

    M_unprot = np.zeros((d, d))
    M_locked = np.zeros((d, d))
    # Phase 1: consolidate wrong value (-v_true) into both memories
    for _ in range(T1):
        M_unprot = (1.0 - alpha) * M_unprot + alpha * np.outer(-v_true, k_tgt)
        M_locked = (1.0 - alpha) * M_locked + alpha * np.outer(-v_true, k_tgt)

    cos_pre = float(np.dot(M_unprot @ k_tgt, v_true) / max(np.linalg.norm(M_unprot @ k_tgt), 1e-12))

    # Phase 2: apply verified R17 targeted correction to +v_true
    for M in (M_unprot, M_locked):
        err = v_true - M @ k_tgt
        M += np.outer(err, k_tgt) / (float(np.dot(k_tgt, k_tgt)) + 1e-8)
    locked_anchor = v_true.copy()  # verified evidence anchor protecting against conflicting unverified writes
    cos_post_repair = float(np.dot(M_unprot @ k_tgt, v_true) / max(np.linalg.norm(M_unprot @ k_tgt), 1e-12))

    # Phase 3: aggressively re-introduce old misinformation (-v_true) for 80,000 steps!
    for _ in range(T_atk):
        y_bad = -v_true
        # Unprotected memory blindly accepts repeated misinformation
        M_unprot = (1.0 - alpha) * M_unprot + alpha * np.outer(y_bad, k_tgt)
        # Evidence-locked memory checks consistency against verified anchor before writing
        if float(np.dot(y_bad, locked_anchor)) >= 0.0:
            M_locked = (1.0 - alpha) * M_locked + alpha * np.outer(y_bad, k_tgt)

    cos_unprot_end = float(np.dot(M_unprot @ k_tgt, v_true) / max(np.linalg.norm(M_unprot @ k_tgt), 1e-12))
    cos_locked_end = float(np.dot(M_locked @ k_tgt, v_true) / max(np.linalg.norm(M_locked @ k_tgt), 1e-12))
    out = {
        "cos_before_repair": cos_pre,
        "cos_after_repair": cos_post_repair,
        "cos_after_80k_reattack_unprotected": cos_unprot_end,
        "cos_after_80k_reattack_locked": cos_locked_end,
    }
    print(f"  pre_repair={cos_pre:+.3f} -> post_repair={cos_post_repair:+.3f} -> after 80k re-attack: unprotected={cos_unprot_end:+.3f} | locked={cos_locked_end:+.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Overlapping (non-orthogonal) attractor dynamics
# ---------------------------------------------------------------------------
def run_q3_overlapping_attractors() -> Dict[str, Any]:
    print("\n=== Q3: Overlapping Attractor Dynamics (rho in {0.0, 0.3, 0.6, 0.8}, corr=0.35) ===", flush=True)
    rng = np.random.default_rng(56003)
    d, n_mem, corr, n_trials = 32, 6, 0.35, 60
    rows = []
    for rho in (0.0, 0.3, 0.6, 0.8):
        # Construct memories with controlled pairwise cosine overlap ~ rho
        base = rng.normal(size=d); base /= np.linalg.norm(base)
        M_mem = np.empty((n_mem, d))
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        for i in range(n_mem):
            v = math.sqrt(rho) * base + math.sqrt(1.0 - rho) * Q[:, i]
            M_mem[i] = v / np.linalg.norm(v)

        def _F(x: np.ndarray, beta: float = 16.0) -> np.ndarray:
            lg = beta * (M_mem @ x); lg -= lg.max()
            w = np.exp(lg); w /= w.sum()
            return M_mem.T @ w

        ok_1step = ok_iter = spur = 0
        it_list = []
        for ti in range(n_trials):
            gt = ti % n_mem
            n = rng.normal(size=d); n /= np.linalg.norm(n)
            x0 = (1.0 - corr) * M_mem[gt] + corr * n
            x0 /= np.linalg.norm(x0)

            # 1-step direct retrieval
            x1 = _F(x0); x1 /= max(float(np.linalg.norm(x1)), 1e-12)
            if int(np.argmax(M_mem @ x1)) == gt: ok_1step += 1

            # Multi-step iterative attractor convergence
            x = x0.copy(); cit = 30
            for it in range(1, 31):
                xn = 0.5 * x + 0.5 * _F(x)
                if float(np.linalg.norm(xn - x)) < 1e-5:
                    cit = it; x = xn; break
                x = xn
            x /= max(float(np.linalg.norm(x)), 1e-12)
            sims = M_mem @ x; best = int(np.argmax(sims))
            if float(sims[best]) < 0.90: spur += 1
            elif best == gt: ok_iter += 1
            it_list.append(cit)
        rec = {
            "overlap_rho": rho,
            "acc_1step": float(ok_1step / n_trials),
            "acc_iterative": float(ok_iter / n_trials),
            "spurious_rate": float(spur / n_trials),
            "mean_iters": float(np.mean(it_list)),
        }
        rows.append(rec)
        print(f"  rho={rho:3.1f} | 1-step={rec['acc_1step']:.3f} | iterative={rec['acc_iterative']:.3f} | spurious={rec['spurious_rate']:.3f} | iters={rec['mean_iters']:.1f}", flush=True)
    return {"d": d, "n_mem": n_mem, "corruption": corr, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Capacity-constrained autonomous expansion (hard rank budget r_max=12)
# ---------------------------------------------------------------------------
def run_q4_budgeted_expansion() -> Dict[str, Any]:
    print("\n=== Q4: Capacity-Constrained Autonomous Expansion (Hard Budget r_max=12 in d=32) ===", flush=True)
    rng = np.random.default_rng(56004)
    d, r_max, T = 32, 12, 800
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    U_fix = Q[:, :r_max].copy(); P_fix = U_fix @ U_fix.T
    U_dyn = Q[:, :r_max].copy(); P_dyn = U_dyn @ U_dyn.T
    energy_ema = np.ones(r_max, dtype=np.float64) * 0.1
    res_fix, res_dyn = [], []
    evictions = 0; persist = 0

    for t in range(T):
        # Shifting active 8D window moves across 32D ambient space (0..8 -> 6..14 -> 12..20 -> 18..26)
        s0 = 6 * (t // 200)
        x = Q[:, s0:s0 + 8] @ rng.normal(size=8)
        x /= np.linalg.norm(x)
        # Update rolling energy per dynamic basis vector
        proj_c = (U_dyn.T @ x) ** 2
        energy_ema = 0.95 * energy_ema + 0.05 * proj_c

        res_fix.append(float(np.linalg.norm((np.eye(d) - P_fix) @ x) ** 2))
        rv = (np.eye(d) - P_dyn) @ x
        re_ = float(np.linalg.norm(rv) ** 2)
        res_dyn.append(re_)
        if re_ > 0.15: persist += 1
        else: persist = 0
        if persist >= 3:
            # Evict lowest-energy (stalest) basis direction to stay strictly within r_max=12!
            ev_idx = int(np.argmin(energy_ema))
            U_keep = np.delete(U_dyn, ev_idx, axis=1)
            u_new = rv - U_keep @ (U_keep.T @ rv)
            un = float(np.linalg.norm(u_new))
            if un > 0.15:
                U_dyn = np.column_stack([U_keep, u_new / un])
                P_dyn = U_dyn @ U_dyn.T
                energy_ema = np.delete(energy_ema, ev_idx)
                energy_ema = np.append(energy_ema, float(np.mean(energy_ema)))
                evictions += 1
            persist = 0

    out = {
        "r_max": r_max,
        "fixed_mean_res": float(np.mean(res_fix)),
        "budgeted_dyn_mean_res": float(np.mean(res_dyn)),
        "reduction_ratio": float(np.mean(res_fix) / max(np.mean(res_dyn), 1e-12)),
        "evictions_and_replacements": evictions,
        "final_rank": int(U_dyn.shape[1]),
    }
    print(f"  fixed(r=12)={out['fixed_mean_res']:.4f} vs budgeted_dyn(r=12)={out['budgeted_dyn_mean_res']:.4f} ({out['reduction_ratio']:.2f}x ↓) | swaps={evictions}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1 = run_q1_autonomous_repair()
    q2 = run_q2_correction_durability()
    q3 = run_q3_overlapping_attractors()
    q4 = run_q4_budgeted_expansion()
    payload = {
        "protocol": "research_round56_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_autonomous_procrustes_repair": q1,
        "Q2_correction_durability": q2,
        "Q3_overlapping_attractors": q3,
        "Q4_budgeted_expansion": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
