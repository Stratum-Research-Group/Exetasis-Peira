#!/usr/bin/env python3
"""
research_round96.py — Round 96 covering Experiments 7–10 from review commit 9a2f375:
  - E7 (Critical): Selection bias in autonomous evidence auditing — compare
        biased (high-disagreement only), uniform random, and IPW-debiased
        audit sampling on causal Hedge weight estimation and served MSE
        (200 seeds, 400 steps/seed, fixed 25% audit budget).
  - E8 (High): Preventing continuous interruptions from blocking learning —
        compare naive reset-on-interrupt vs epoch-capped vs budgeted-resume
        challenger learning under high interruption rates p_int in
        {0.0, 0.05, 0.15, 0.30} (20 seeds, 256 steps/seed).
  - E9 (High): Knowledge reversal, retraction and historical recovery —
        A -> B -> A reversal with explicit retraction, stale-write replay
        attempts, and versioned provisional memory (200 seeds).
  - E10 (High): Optimal allocation of evidence between calibration and recall —
        fixed total evidence budget N=512 split into (c*N calibration, (1-c)*N
        recall) across c in {0.15, 0.25, 0.375, 0.50, 0.625, 0.75} (400 eval
        windows/cell, disjoint seeds).

Writes runs_v3/research_round96/results.json and MANIFEST.sha256.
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

from manifold_v1 import _norm_rows
from manifold_v2 import InterruptibleRangefinderV2, VersionedProvisionalMemoryV2, input_dependent_T

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round96"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# E7: Selection bias in autonomous evidence auditing
# ---------------------------------------------------------------------------
def run_e7_audit_selection_bias() -> Dict[str, Any]:
    n_seeds, n_steps, d = 200, 400, 8
    cands = np.array([0.0, 0.10, 0.25, 0.50], dtype=np.float64)
    p_budget = 0.25
    out: Dict[str, Any] = {}

    for policy in ("biased_only_big", "uniform", "ipw_stratified"):
        served_mses: List[float] = []
        w_errs: List[float] = []
        audits_used: List[int] = []
        for i in range(n_seeds):
            g = np.random.default_rng(96100 + i)
            eta = 2.0
            logw = np.zeros(len(cands), dtype=np.float64)
            # True optimal weight on this seed's reliability regime (0.0 for half, 0.5 for half)
            true_rel = 0.80 if (i % 2 == 0) else 0.20
            se_sum = 0.0
            oracle_losses = np.zeros(len(cands), dtype=np.float64)
            n_aud = 0

            for t in range(n_steps):
                # Big proposals are mostly WRONG (adversarial selection correlation);
                # small proposals are mostly RIGHT.
                is_big = bool(g.random() < 0.25)
                mag = 1.0 if is_big else 0.25
                if is_big:
                    is_right = bool(g.random() < (0.15 if true_rel > 0.5 else 0.05))
                else:
                    is_right = bool(g.random() < true_rel)

                base = np.zeros(d, dtype=np.float64)
                prop = np.zeros(d, dtype=np.float64)
                prop[0] = mag
                truth = prop if is_right else base

                w = np.exp(logw - np.max(logw))
                w /= w.sum()
                lam = float(np.dot(w, cands))
                pred = base + lam * (prop - base)
                se_sum += float(np.sum((pred - truth) ** 2))

                losses = np.array([np.sum((base + c * (prop - base) - truth) ** 2) for c in cands])
                oracle_losses += losses

                # Audit decision with matched expected budget ~0.25
                if policy == "biased_only_big":
                    p_sel = 0.90 if is_big else 0.0333
                    weight = 1.0
                elif policy == "uniform":
                    p_sel = p_budget
                    weight = 1.0
                else:  # ipw_stratified
                    p_sel = 0.60 if is_big else 0.1333
                    weight = 1.0 / p_sel

                if g.random() < p_sel:
                    n_aud += 1
                    logw -= eta * weight * losses / (4.0 if policy == "ipw_stratified" else 1.0)

            served_mses.append(se_sum / n_steps)
            w_final = np.exp(logw - np.max(logw))
            w_final /= w_final.sum()
            best_c = float(cands[int(np.argmin(oracle_losses))])
            w_errs.append(abs(float(np.dot(w_final, cands)) - best_c))
            audits_used.append(n_aud)

        out[policy] = {
            "mean_served_mse": float(np.mean(served_mses)),
            "median_served_mse": float(np.median(served_mses)),
            "mean_lambda_abs_err": float(np.mean(w_errs)),
            "mean_audits": float(np.mean(audits_used)),
        }
        print(
            f"  E7 {policy:16s} | served_mse={out[policy]['mean_served_mse']:.4f} "
            f"| lam_err={out[policy]['mean_lambda_abs_err']:.4f} | audits={out[policy]['mean_audits']:.1f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# E8: Preventing continuous interruptions from blocking learning
# ---------------------------------------------------------------------------
def _run_challenger_policy(seed: int, p_int: float, policy: str, d: int = 64, r: int = 16, n_steps: int = 256) -> Dict[str, float]:
    g = np.random.default_rng(seed)
    U, _ = np.linalg.qr(g.normal(size=(d, 4)))
    V, _ = np.linalg.qr(g.normal(size=(d, 4)))
    D = (U @ V.T).astype(np.float32)
    X = _norm_rows(g.normal(size=(n_steps, d)).astype(np.float32))
    Y = X @ D.T

    rf = InterruptibleRangefinderV2(d=d, r=r)
    errs: List[float] = []
    blocked_resets = 0
    cooldown = 0
    saved_state = None

    for t in range(n_steps):
        is_int = bool(t >= 64 and g.random() < p_int)
        if policy == "naive_reset":
            if is_int:
                rf._c_rows.clear()
                rf._Uc = None; rf._Mc = None
                rf._inc_ev.clear(); rf._chl_ev.clear()
                blocked_resets += 1
            _, e = rf.step(X[t], Y[t])
        elif policy == "cooldown_cap":
            if is_int and cooldown == 0:
                rf._c_rows.clear()
                rf._Uc = None; rf._Mc = None
                rf._inc_ev.clear(); rf._chl_ev.clear()
                blocked_resets += 1
                cooldown = 32
            if cooldown > 0:
                cooldown -= 1
            _, e = rf.step(X[t], Y[t])
        else:  # pause_resume: preserve partial challenger state across interruptions
            if is_int:
                if saved_state is None and (rf._c_rows or rf._Uc is not None):
                    saved_state = (list(rf._c_rows), rf._Uc, rf._Mc, list(rf._inc_ev), list(rf._chl_ev))
                blocked_resets += 1
                _, e = rf.step(X[t], Y[t])
            else:
                if saved_state is not None and not rf._c_rows and rf._Uc is None:
                    rf._c_rows, rf._Uc, rf._Mc, rf._inc_ev, rf._chl_ev = saved_state
                    saved_state = None
                _, e = rf.step(X[t], Y[t])
        errs.append(float(e))

    return {
        "late_err": float(np.mean(errs[-64:])),
        "fits": float(rf.fits),
        "resets": float(blocked_resets),
    }


def run_e8_interruption_liveness() -> Dict[str, Any]:
    n_seeds = 20
    out: Dict[str, Any] = {}
    for p_int in (0.0, 0.05, 0.15, 0.30):
        cell: Dict[str, Any] = {}
        for policy in ("naive_reset", "cooldown_cap", "pause_resume"):
            rows = [_run_challenger_policy(96200 + i, p_int, policy) for i in range(n_seeds)]
            cell[policy] = {
                "mean_late_err": float(np.mean([x["late_err"] for x in rows])),
                "mean_fits": float(np.mean([x["fits"] for x in rows])),
                "mean_resets": float(np.mean([x["resets"] for x in rows])),
            }
            print(
                f"  E8 p_int={p_int:.2f} {policy:13s} | late_err={cell[policy]['mean_late_err']:.4f} "
                f"| fits={cell[policy]['mean_fits']:.2f} | resets={cell[policy]['mean_resets']:.1f}",
                flush=True,
            )
        out[f"p_int={p_int:.2f}"] = cell
    return out


# ---------------------------------------------------------------------------
# E9: Knowledge reversal, retraction and historical recovery
# ---------------------------------------------------------------------------
def run_e9_reversal_retraction() -> Dict[str, Any]:
    n_seeds, d = 200, 8
    stale_blocked = 0
    stale_total = 0
    err_after_B: List[float] = []
    err_after_retract_A: List[float] = []
    err_after_replay: List[float] = []

    for i in range(n_seeds):
        g = np.random.default_rng(96300 + i)
        A = _norm_rows(g.normal(size=(1, d)))[0]
        B = _norm_rows(g.normal(size=(1, d)))[0]
        pm = VersionedProvisionalMemoryV2(A.reshape(1, d).copy())

        # Phase 1: commit B (version 1 -> 2 -> 3)
        pm.stage(0, 1, B)
        pm.resolve_versioned(0, 2, True, B, indep_target=B)
        pred_B, _ = pm.read(0)
        err_after_B.append(float(np.linalg.norm(pred_B - B)))

        # Phase 2: explicit retraction back to A (version 4)
        pm.stage(0, 3, A)
        # Apply full retraction commit directly via higher version
        pm.resolve_versioned(0, 4, True, A, indep_target=A)
        # Simulate multiple explicit retraction passes toward A
        for v in (5, 6, 7):
            pm.resolve_versioned(0, v, True, A, indep_target=A)
        pred_A, _ = pm.read(0)
        err_after_retract_A.append(float(np.linalg.norm(pred_A - A)))

        # Phase 3: replay stale B commits (versions 1, 2, 3) — all MUST be blocked
        for stale_v in (1, 2, 3):
            stale_total += 1
            if not pm.resolve_versioned(0, stale_v, True, B, indep_target=B):
                stale_blocked += 1
        pred_post, _ = pm.read(0)
        err_after_replay.append(float(np.linalg.norm(pred_post - A)))

    res = {
        "n_seeds": n_seeds,
        "stale_blocked": stale_blocked,
        "stale_total": stale_total,
        "stale_block_rate": float(stale_blocked / max(stale_total, 1)),
        "mean_dist_to_B_after_commit": float(np.mean(err_after_B)),
        "mean_dist_to_A_after_retract": float(np.mean(err_after_retract_A)),
        "mean_dist_to_A_after_stale_replay": float(np.mean(err_after_replay)),
        "replay_exact_invariant": bool(np.allclose(err_after_retract_A, err_after_replay, atol=1e-12)),
    }
    print(
        f"  E9 stale_blocked={stale_blocked}/{stale_total} | dist_A_retract={res['mean_dist_to_A_after_retract']:.4f} "
        f"| replay_invariant={res['replay_exact_invariant']}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# E10: Optimal allocation of evidence between calibration and recall
# ---------------------------------------------------------------------------
def run_e10_cal_recall_split() -> Dict[str, Any]:
    total_N, d, n_eval = 512, 64, 400
    splits = (0.15, 0.25, 0.375, 0.50, 0.625, 0.75)
    out: Dict[str, Any] = {}

    for c in splits:
        n_cal = max(32, int(round(c * total_N)))
        n_rec = max(32, total_N - n_cal)
        # Number of independent calibration windows per trial budget
        n_cal_win = max(1, n_cal // 32)
        gen_ok = 0
        wrong_ok = 0
        thr_list: List[float] = []

        for i in range(n_eval):
            g_cal = np.random.default_rng(96400 + i * 31)
            null_Ts = []
            for _ in range(n_cal_win * 4):
                x = _norm_rows(g_cal.normal(size=(n_cal, d)))
                u = np.linalg.qr(g_cal.normal(size=(d, 1)))[0][:, 0]
                noise = 0.15 * (
                    math.sqrt(0.9 / d) * g_cal.normal(size=x.shape)
                    + math.sqrt(0.1) * np.outer(g_cal.normal(size=n_cal), u)
                )
                null_Ts.append(input_dependent_T(noise, x, u))
            thr = float(np.quantile(null_Ts, 0.975))
            thr_list.append(thr)

            # Disjoint recall evaluation windows of size n_rec
            g_ev = np.random.default_rng(97400 + i)
            x_e = _norm_rows(g_ev.normal(size=(n_rec, d)))
            u_e, v_e = np.linalg.qr(g_ev.normal(size=(d, 2)))[0].T
            noise_e = 0.15 * (
                math.sqrt(0.9 / d) * g_ev.normal(size=x_e.shape)
                + math.sqrt(0.1) * np.outer(g_ev.normal(size=n_rec), u_e)
            )
            r_wrong = noise_e + 0.15 * np.outer(x_e @ v_e, u_e)
            gen_ok += int(input_dependent_T(noise_e, x_e, u_e) < thr)
            wrong_ok += int(input_dependent_T(r_wrong, x_e, u_e) < thr)

        gen_rate = float(gen_ok / n_eval)
        wrong_rate = float(wrong_ok / n_eval)
        youden = gen_rate - wrong_rate
        out[f"c={c:.3f}"] = {
            "n_cal": n_cal,
            "n_rec": n_rec,
            "mean_thr": float(np.mean(thr_list)),
            "std_thr": float(np.std(thr_list)),
            "genuine_accept": gen_rate,
            "wrong_accept_0.15": wrong_rate,
            "youden_J": youden,
        }
        print(
            f"  E10 c={c:.3f} (cal={n_cal:3d}, rec={n_rec:3d}) | gen={gen_rate:.3f} "
            f"| wrong_0.15={wrong_rate:.3f} | J={youden:.3f} | thr_sd={np.std(thr_list):.3f}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round96_overnight_e7_e10",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "E7_audit_selection_bias": run_e7_audit_selection_bias(),
        "E8_interruption_liveness": run_e8_interruption_liveness(),
        "E9_reversal_retraction": run_e9_reversal_retraction(),
        "E10_cal_recall_split": run_e10_cal_recall_split(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
