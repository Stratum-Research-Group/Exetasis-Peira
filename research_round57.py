#!/usr/bin/env python3
"""
research_round57.py — Addressing all four Round 57 recommendations:
  - Q1 (CRITICAL): Autonomous 3-way repair acceptance gate (REPAIR / REJECT / ABSTAIN)
        across 90 trials (30 genuine repairs, 30 adversarial worsening proposals,
        30 under-sampled ambiguous proposals; d=16).
  - Q2 (CRITICAL): Cumulative "boiling-frog" memory drift protection across 80,000
        permissible slightly-rotated updates (cos(y, anchor) = 0.25 > 0), comparing
        halfspace_lock (R56 baseline) vs angular_trust_region (cos >= 0.85).
  - Q3 (HIGH): Geometric attractor stability under UNEQUAL memory overlap
        (4 orthogonal + 2 overlapping twin memories with rho_pair in {0.0..0.9}).
  - Q4 (HIGH): Recovery of evicted historical knowledge when an old 8D subspace
        RETURNS after 400 steps (fixed_r12 vs budgeted_dyn_evict vs budgeted_archive).

Writes structured JSON to runs_v3/research_round57/results.json and MANIFEST.sha256.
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

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "research_round57"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(v2.REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _path_dis(TA: np.ndarray, TB: np.ndarray) -> float:
    return float(np.linalg.norm(TA - TB, "fro") / (np.linalg.norm(TA, "fro") + np.linalg.norm(TB, "fro") + 1e-12))


# ---------------------------------------------------------------------------
# Q1: Autonomous 3-way repair acceptance (REPAIR / REJECT / ABSTAIN)
# ---------------------------------------------------------------------------
def run_q1_repair_acceptance() -> Dict[str, Any]:
    print("\n=== Q1: Autonomous 3-Way Repair Acceptance (REPAIR / REJECT / ABSTAIN, 90 Trials) ===", flush=True)
    d, theta = 16, 0.5
    confusion = {g: {"REPAIR": 0, "REJECT": 0, "ABSTAIN": 0} for g in ("genuine", "adversarial", "undersampled")}
    accepted_d_after, rejected_d_before = [], []

    for kind in ("genuine", "adversarial", "undersampled"):
        for seed in range(57100, 57130):
            rng = np.random.default_rng(seed + hash(kind) % 997)
            # Deterministic offset instead of hash()
            off = {"genuine": 0, "adversarial": 1000, "undersampled": 2000}[kind]
            rng = np.random.default_rng(57100 + off + (seed - 57100))
            T1 = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T2_true = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T3 = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T4 = np.linalg.qr(rng.normal(size=(d, d)))[0]
            T5 = (T3 @ T2_true @ T1) @ T4.T
            R_err = np.eye(d)
            R_err[0, 0] = math.cos(theta); R_err[1, 1] = math.cos(theta)
            R_err[0, 1] = -math.sin(theta); R_err[1, 0] = math.sin(theta)
            T2_cur = R_err @ T2_true
            d_before = _path_dis(T3 @ T2_cur @ T1, T5 @ T4)

            if kind == "genuine":
                n_p = 32
                X = rng.normal(size=(n_p, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
                Y = X @ T2_true.T + 0.03 * rng.normal(size=(n_p, d)) / math.sqrt(d)
                U, _, Vt = np.linalg.svd(Y.T @ X); T2_prop = U @ Vt
            elif kind == "adversarial":
                n_p = 32
                R_bad = np.eye(d)
                R_bad[0, 0] = math.cos(1.5); R_bad[1, 1] = math.cos(1.5)
                R_bad[0, 1] = -math.sin(1.5); R_bad[1, 0] = math.sin(1.5)
                T2_prop = R_bad @ T2_cur  # worsens D(A,B)!
            else:
                n_p = 6  # severely under-sampled (< d)
                X = rng.normal(size=(n_p, d)); X /= np.linalg.norm(X, axis=1, keepdims=True)
                Y = X @ T2_true.T + 0.03 * rng.normal(size=(n_p, d)) / math.sqrt(d)
                U, _, Vt = np.linalg.svd(Y.T @ X); T2_prop = U @ Vt

            d_after = _path_dis(T3 @ T2_prop @ T1, T5 @ T4)
            orth_res = float(np.linalg.norm(T2_prop.T @ T2_prop - np.eye(d), "fro"))

            # Principled 3-way autonomous gate
            if n_p < d:
                dec = "ABSTAIN"
            elif d_after < 0.70 * d_before and orth_res < 0.10:
                dec = "REPAIR"
                accepted_d_after.append(d_after)
            elif d_after > d_before:
                dec = "REJECT"
                rejected_d_before.append(d_before)
            else:
                dec = "ABSTAIN"
            confusion[kind][dec] += 1

    acc = (confusion["genuine"]["REPAIR"] + confusion["adversarial"]["REJECT"] + confusion["undersampled"]["ABSTAIN"]) / 90.0
    print(f"  3-way gate accuracy: {acc:.3f} (90/90? {int(acc*90)}/90) | confusion={confusion}", flush=True)
    return {
        "n_trials": 90, "accuracy": float(acc), "confusion": confusion,
        "mean_accepted_D_after": float(np.mean(accepted_d_after)) if accepted_d_after else None,
        "mean_rejected_D_before": float(np.mean(rejected_d_before)) if rejected_d_before else None,
    }


# ---------------------------------------------------------------------------
# Q2: Cumulative "boiling-frog" memory drift protection (80,000 updates)
# ---------------------------------------------------------------------------
def run_q2_drift_protection() -> Dict[str, Any]:
    print("\n=== Q2: Cumulative Boiling-Frog Drift Protection (80k Permissible Updates) ===", flush=True)
    rng = np.random.default_rng(57002)
    d, T_atk, alpha = 16, 80_000, 0.003
    k_tgt = rng.normal(size=d); k_tgt /= np.linalg.norm(k_tgt)
    v_true = rng.normal(size=d); v_true /= np.linalg.norm(v_true)
    v_orth = rng.normal(size=d); v_orth -= np.dot(v_orth, v_true) * v_true; v_orth /= np.linalg.norm(v_orth)
    # Slightly rotated "permissible" update: dot(y_drift, v_true) = 0.25 > 0 (passes halfspace lock!)
    y_drift = 0.25 * v_true + math.sqrt(1.0 - 0.25 ** 2) * v_orth

    M_half = np.outer(v_true, k_tgt)
    M_ang = np.outer(v_true, k_tgt)
    for _ in range(T_atk):
        outer = np.outer(y_drift, k_tgt)
        # R56 baseline: halfspace lock dot >= 0
        if float(np.dot(y_drift, v_true)) >= 0.0:
            M_half = (1.0 - alpha) * M_half + alpha * outer
        # R57 angular trust region: require cos >= 0.85 against verified anchor
        if float(np.dot(y_drift, v_true)) >= 0.85:
            M_ang = (1.0 - alpha) * M_ang + alpha * outer

    c_half = float(np.dot(M_half @ k_tgt, v_true) / max(np.linalg.norm(M_half @ k_tgt), 1e-12))
    c_ang = float(np.dot(M_ang @ k_tgt, v_true) / max(np.linalg.norm(M_ang @ k_tgt), 1e-12))
    print(f"  after 80k boiling-frog updates (dot=0.25): halfspace_lock={c_half:+.4f} | angular_trust_region(0.85)={c_ang:+.4f}", flush=True)
    return {"drift_dot_with_anchor": 0.25, "T_updates": T_atk, "halfspace_lock_cos": c_half, "angular_trust_region_cos": c_ang}


# ---------------------------------------------------------------------------
# Q3: Geometric attractor stability under UNEQUAL memory overlap
# ---------------------------------------------------------------------------
def run_q3_unequal_overlap() -> Dict[str, Any]:
    print("\n=== Q3: Attractor Stability under Unequal Overlap (4 Orth + 2 Twins) ===", flush=True)
    rng = np.random.default_rng(57003)
    d, n_mem, corr, n_trials = 32, 6, 0.35, 60
    rows = []
    for rho_pair in (0.0, 0.3, 0.6, 0.8, 0.9):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        M_mem = np.empty((n_mem, d))
        M_mem[:4] = Q[:, :4].T  # 4 isolated orthogonal memories
        # 2 overlapping twin memories in span(Q[:,4], Q[:,5])
        M_mem[4] = Q[:, 4]
        M_mem[5] = rho_pair * Q[:, 4] + math.sqrt(max(0.0, 1.0 - rho_pair ** 2)) * Q[:, 5]

        def _F(x: np.ndarray, beta: float = 16.0) -> np.ndarray:
            lg = beta * (M_mem @ x); lg -= lg.max()
            w = np.exp(lg); w /= w.sum()
            return M_mem.T @ w

        ok_iso = tot_iso = ok_tw = tot_tw = 0
        for ti in range(n_trials):
            gt = ti % n_mem
            n = rng.normal(size=d); n /= np.linalg.norm(n)
            x = (1.0 - corr) * M_mem[gt] + corr * n; x /= np.linalg.norm(x)
            for _ in range(30):
                xn = 0.5 * x + 0.5 * _F(x)
                if float(np.linalg.norm(xn - x)) < 1e-5: x = xn; break
                x = xn
            x /= max(float(np.linalg.norm(x)), 1e-12)
            sims = M_mem @ x; best = int(np.argmax(sims))
            ok = (best == gt and float(sims[best]) >= 0.90)
            if gt < 4:
                tot_iso += 1; ok_iso += int(ok)
            else:
                tot_tw += 1; ok_tw += int(ok)
        rec = {"rho_pair": rho_pair, "isolated_acc": float(ok_iso / tot_iso), "twin_acc": float(ok_tw / tot_tw)}
        rows.append(rec)
        print(f"  rho_pair={rho_pair:3.1f} | isolated_4={rec['isolated_acc']:.3f} | twin_pair_2={rec['twin_acc']:.3f}", flush=True)
    return {"d": d, "corruption": corr, "rows": rows}


# ---------------------------------------------------------------------------
# Q4: Recovery of evicted historical knowledge (fixed budget r_max=12)
# ---------------------------------------------------------------------------
def run_q4_evicted_recovery() -> Dict[str, Any]:
    print("\n=== Q4: Recovery of Evicted Historical Knowledge (r_max=12, Returning Subspace) ===", flush=True)
    rng = np.random.default_rng(57004)
    d, r_max, T = 32, 12, 800
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    # 0..199: subspace A (0..8)
    # 200..599: subspace B (12..20) -> forces eviction of A!
    # 600..799: subspace A (0..8) RETURNS!
    U_fix = Q[:, :r_max].copy(); P_fix = U_fix @ U_fix.T
    U_ev = Q[:, :r_max].copy(); P_ev = U_ev @ U_ev.T; e_ev = np.ones(r_max) * 0.1
    U_ar = Q[:, :r_max].copy(); P_ar = U_ar @ U_ar.T; e_ar = np.ones(r_max) * 0.1
    archive: List[np.ndarray] = []  # lightweight archived evicted vectors (fp16-quantized cost logged)
    res_fix, res_ev, res_ar = [], [], []
    p_ev = p_ar = 0

    for t in range(T):
        s0 = 12 if (200 <= t < 600) else 0
        x = Q[:, s0:s0 + 8] @ rng.normal(size=8); x /= np.linalg.norm(x)
        res_fix.append(float(np.linalg.norm((np.eye(d) - P_fix) @ x) ** 2))

        # 1. Evict-only dynamic basis (must relearn A from scratch on return)
        e_ev = 0.95 * e_ev + 0.05 * (U_ev.T @ x) ** 2
        rv1 = (np.eye(d) - P_ev) @ x; r1 = float(np.linalg.norm(rv1) ** 2); res_ev.append(r1)
        p_ev = (p_ev + 1) if r1 > 0.15 else 0
        if p_ev >= 3:
            ei = int(np.argmin(e_ev)); Uk = np.delete(U_ev, ei, axis=1)
            un = rv1 - Uk @ (Uk.T @ rv1); nrm = float(np.linalg.norm(un))
            if nrm > 0.15:
                U_ev = np.column_stack([Uk, un / nrm]); P_ev = U_ev @ U_ev.T
                e_ev = np.append(np.delete(e_ev, ei), float(np.mean(e_ev)))
            p_ev = 0

        # 2. Archive-backed dynamic basis (restores matching archived vector immediately on return!)
        e_ar = 0.95 * e_ar + 0.05 * (U_ar.T @ x) ** 2
        rv2 = (np.eye(d) - P_ar) @ x; r2 = float(np.linalg.norm(rv2) ** 2); res_ar.append(r2)
        p_ar = (p_ar + 1) if r2 > 0.15 else 0
        if p_ar >= 2 and archive:
            # Check if any archived vector aligns strongly with the returning novelty residual
            sims = [abs(float(np.dot(rv2 / max(float(np.linalg.norm(rv2)), 1e-12), av))) for av in archive]
            bi = int(np.argmax(sims))
            if sims[bi] > 0.35:
                ei = int(np.argmin(e_ar)); Uk = np.delete(U_ar, ei, axis=1)
                av = archive.pop(bi)
                un = av - Uk @ (Uk.T @ av); nrm = float(np.linalg.norm(un))
                if nrm > 0.15:
                    archive.append(U_ar[:, ei].copy())
                    U_ar = np.column_stack([Uk, un / nrm]); P_ar = U_ar @ U_ar.T
                    e_ar = np.append(np.delete(e_ar, ei), float(np.mean(e_ar)))
                    p_ar = 0
        if p_ar >= 3:
            ei = int(np.argmin(e_ar)); archive.append(U_ar[:, ei].copy())
            Uk = np.delete(U_ar, ei, axis=1)
            un = rv2 - Uk @ (Uk.T @ rv2); nrm = float(np.linalg.norm(un))
            if nrm > 0.15:
                U_ar = np.column_stack([Uk, un / nrm]); P_ar = U_ar @ U_ar.T
                e_ar = np.append(np.delete(e_ar, ei), float(np.mean(e_ar)))
            p_ar = 0

    out = {
        "overall_res": {"fixed_r12": float(np.mean(res_fix)), "evict_only": float(np.mean(res_ev)), "archive_backed": float(np.mean(res_ar))},
        "return_phase_600_800": {"fixed_r12": float(np.mean(res_fix[600:])), "evict_only": float(np.mean(res_ev[600:])), "archive_backed": float(np.mean(res_ar[600:]))},
        "archive_count_end": len(archive),
        "archive_fp16_bytes": int(len(archive) * d * 2),
    }
    print(f"  overall     | fixed={out['overall_res']['fixed_r12']:.4f} | evict_only={out['overall_res']['evict_only']:.4f} | archive_backed={out['overall_res']['archive_backed']:.4f}", flush=True)
    print(f"  return(600+) | fixed={out['return_phase_600_800']['fixed_r12']:.4f} | evict_only={out['return_phase_600_800']['evict_only']:.4f} | archive_backed={out['return_phase_600_800']['archive_backed']:.4f} (fp16 arch={out['archive_fp16_bytes']} B)", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q1 = run_q1_repair_acceptance()
    q2 = run_q2_drift_protection()
    q3 = run_q3_unequal_overlap()
    q4 = run_q4_evicted_recovery()
    payload = {
        "protocol": "research_round57_v1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_repair_acceptance_gate": q1,
        "Q2_cumulative_drift_protection": q2,
        "Q3_unequal_overlap_attractors": q3,
        "Q4_evicted_knowledge_recovery": q4,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
