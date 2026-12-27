#!/usr/bin/env python3
"""
research_round104.py — Round 104 addressing review commit a581ed4:
  - Q1 (Critical): Partial-coverage bias bound (Cauchy-Schwarz 2*L*||d||*||r||)
        across epsilon in {0.0001, 0.0009, 0.005, 0.05} vs unpenalized tolerance
        (reproduces & eliminates the a581ed4 +4.131e-7 vs -7.29e-8 sign error).
  - Q2 (Critical): Automatic DOF-matched t_{0.95, nu} calibration at the exact
        zero-gain boundary across nu in {1, 4, 16, 48} (4,000 Gaussian trials
        per cell) + uniform rescaling invariance check (1e-12 to 1e+12).
  - Q3 (High): Fresh-seed 20/20 retrieval confirmation comparing unconditional,
        fixed t=1.746 directional, and DOF-matched t_{0.95, 4}=2.132 directional
        across isotropic and rotated 80%-anisotropic noise.
  - Q4 (High): Reversal delayed-audit benchmark with explicit constant-0.5p
        baseline (0.2500 hot / 0.2500 rare) vs global, count_weighted,
        adaptive_pred_time, and local.

Writes runs_v3/research_round104/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import VersionedProvisionalMemoryV2, _t_crit_95, verify_write_with_coverage

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round104"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Partial-coverage bias bound vs unpenalized tolerance
# ---------------------------------------------------------------------------
def run_q1_partial_coverage() -> Dict[str, Any]:
    I16 = np.eye(16, dtype=np.float64)
    Xv = np.vstack([I16[:15], I16[:15]])
    Yv = Xv.copy()
    rows = {}
    for eps in (1e-4, 9e-4, 5e-3, 5e-2):
        x = math.sqrt(1.0 - eps * eps) * I16[0] + eps * I16[15]
        delta = -0.3 * eps * I16[15]
        true_gain = float(np.sum((x - x) ** 2) - np.sum((x + delta - x) ** 2))
        ok_tol, r_tol, g_tol, _ = verify_write_with_coverage(x, x, delta, Xv, Yv, max_unobserved_frac=1e-3)
        ok_cs, r_cs, _, _ = verify_write_with_coverage(x, x, delta, Xv, Yv, operator_norm_bound=1.0)
        rows[f"eps={eps}"] = {
            "true_gain": true_gain,
            "est_gain": g_tol,
            "tol_accept": bool(ok_tol),
            "tol_reason": r_tol,
            "cs_bound_accept": bool(ok_cs),
            "cs_bound_reason": r_cs,
        }
        print(f"  Q1 eps={eps:.4f} | tol_ok={ok_tol} ({r_tol}) | cs_ok={ok_cs} ({r_cs}) | g_hat={g_tol:+.2e} true={true_gain:+.2e}", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Q2: Zero-gain boundary calibration across DOF nu in {1, 4, 16, 48} + scaling
# ---------------------------------------------------------------------------
def run_q2_dof_calibration() -> Dict[str, Any]:
    d, n_trials = 16, 4000
    out: Dict[str, Any] = {"by_nu": {}, "rescale_check": {}}
    for nu in (1, 4, 16, 48):
        n_rows = d + nu
        g = np.random.default_rng(104200 + nu)
        Xv = _norm_rows(g.normal(size=(n_rows, d)))
        x = _norm_rows(g.normal(size=(1, d)))[0]
        m = np.zeros(d, dtype=np.float64)
        delta = np.zeros(d, dtype=np.float64); delta[0] = 0.3
        # True mean target y such that TRUE gain G = 2*delta^T(y - m) - ||delta||^2 == 0
        y_true = np.zeros(d, dtype=np.float64); y_true[0] = 0.15
        Y_base = np.outer(Xv[:, 0], y_true / max(float(Xv[0, 0]), 1e-12))
        # Exact linear map D with D x = y_true
        D = np.outer(y_true, x)
        Y_mean = Xv @ D.T

        acc_fixed = 0; acc_auto = 0
        for _ in range(n_trials):
            Yv = Y_mean + 0.05 * g.normal(size=(n_rows, d)) / math.sqrt(d)
            ok_f, _, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, t_margin=1.745884, mode="directional")
            ok_a, _, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, t_margin=None, mode="directional")
            acc_fixed += int(ok_f); acc_auto += int(ok_a)
        out["by_nu"][f"nu={nu}"] = {
            "t_crit_95": _t_crit_95(nu),
            "fixed_1746_accept": acc_fixed / n_trials,
            "auto_dof_accept": acc_auto / n_trials,
        }
        print(f"  Q2 nu={nu:2d} (t={_t_crit_95(nu):.4f}) | fixed_1746={acc_fixed/n_trials:.4f} | auto_dof={acc_auto/n_trials:.4f}", flush=True)

    I16 = np.eye(16, dtype=np.float64)
    for sc in (1e-12, 1.0, 1e12):
        ok, r, _, _ = verify_write_with_coverage(I16[0], np.zeros(16), 0.3 * I16[0], sc * I16, sc * I16)
        out["rescale_check"][f"scale={sc:.0e}"] = {"accept": bool(ok), "reason": r}
    print(f"  Q2 rescale_check: {out['rescale_check']}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Fresh-seed 20/20 confirmation with auto DOF t_{0.95, 4} vs fixed 1.746
# ---------------------------------------------------------------------------
def run_q3_fresh_20_20() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, n_chg, d, total_sig = 30, 24, 20, 5, 16, 0.05
    out: Dict[str, Any] = {}
    for noise_kind in ("isotropic", "aniso_rotated_80pct"):
        k_res: Dict[str, Any] = {}
        for mode in ("uncond_20", "dir_fixed_1746", "dir_auto_dof4"):
            harm = useful = 0; mses, ranks = [], []
            for i in range(n_seeds):
                g = np.random.default_rng(104300 + i)
                QA, _ = np.linalg.qr(g.normal(size=(d, d)))
                QB, _ = np.linalg.qr(g.normal(size=(d, d)))
                R_rot, _ = np.linalg.qr(g.normal(size=(d, d)))
                doc_X = _norm_rows(g.normal(size=(n_docs, d)))
                mem = (doc_X @ QA.T).astype(np.float64)
                stds = np.full(d, total_sig / math.sqrt(d)) if noise_kind == "isotropic" else np.array(
                    [math.sqrt(0.80 * total_sig ** 2)] + [math.sqrt(0.20 * total_sig ** 2 / (d - 1))] * (d - 1)
                )
                for t in range(n_steps):
                    D_true = QB if (6 <= t < 16) else QA
                    X_all = _norm_rows(g.normal(size=(40, d)))
                    raw_n = g.normal(size=(40, d)) * stds[None, :]
                    if noise_kind == "aniso_rotated_80pct":
                        raw_n = raw_n @ R_rot.T
                    Y_all = X_all @ D_true.T + raw_n
                    D_fit = np.linalg.lstsq(X_all[:20], Y_all[:20], rcond=None)[0].T
                    Xv, Yv = X_all[20:], Y_all[20:]
                    truths = doc_X[:n_chg] @ D_true.T
                    q_all = _norm_rows(truths + 0.25 * g.normal(size=truths.shape) / math.sqrt(d))
                    for fid in range(n_chg):
                        m = mem[fid]
                        delta = 0.3 * (doc_X[fid] @ D_fit.T - m)
                        if mode == "uncond_20":
                            acc = True
                        elif mode == "dir_fixed_1746":
                            acc, _, _, _ = verify_write_with_coverage(doc_X[fid], m, delta, Xv, Yv, t_margin=1.745884, mode="directional")
                        else:
                            acc, _, _, _ = verify_write_with_coverage(doc_X[fid], m, delta, Xv, Yv, t_margin=None, mode="directional")
                        if acc:
                            old_d = float(np.sum((m - truths[fid]) ** 2))
                            new_d = float(np.sum((m + delta - truths[fid]) ** 2))
                            mem[fid] = m + delta
                            if new_d > old_d + 1e-12: harm += 1
                            elif new_d < old_d - 1e-12: useful += 1
                        mses.append(float(np.sum((mem[fid] - truths[fid]) ** 2)))
                        sc = mem @ q_all[fid]
                        ranks.append(float(int(np.sum(sc > sc[fid])) + 1))
            k_res[mode] = {"mean_mse": float(np.mean(mses)), "mean_rank": float(np.mean(ranks)), "useful": useful, "harmful": harm}
            print(f"  Q3 {noise_kind:20s} {mode:15s} | mse={np.mean(mses):.5f} rank={np.mean(ranks):.4f} | u/h={useful}/{harm}", flush=True)
        out[noise_kind] = k_res
    return out


# ---------------------------------------------------------------------------
# Q4: Reversal delayed audits vs explicit constant 0.5p baseline
# ---------------------------------------------------------------------------
def run_q4_constant_baseline_reversal() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare, delay = 20, 1500, 50, 50, 100
    n_facts = n_hot + n_rare
    p_vec = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    c8 = np.vstack([w * p_vec for w in (0.0, 0.10, 0.25, 0.50)])
    rel0 = np.zeros(n_facts, dtype=bool)
    rel0[: n_hot // 2] = True
    rel0[n_hot : n_hot + n_rare // 2] = True

    out: Dict[str, Any] = {}
    for mode in ("const_0.5", "global", "count_weighted", "adaptive_pred_time", "local"):
        eh, er = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(104400 + s)
            glob = VersionedProvisionalMemoryV2(np.zeros((n_facts, 8), dtype=np.float64))
            locs = [VersionedProvisionalMemoryV2(np.zeros((1, 8), dtype=np.float64)) for _ in range(n_facts)]
            arrived = np.zeros(n_facts, dtype=np.int64)
            alphas = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            log_a = np.zeros((n_facts, 3), dtype=np.float64)
            pending: deque[Tuple[int, int, int, np.ndarray, float, float]] = deque()
            hot_e, rare_e = [], []
            for t in range(n_steps):
                rel_now = ~rel0 if t >= 750 else rel0
                while pending and pending[0][0] <= t:
                    _, p_fid, p_vid, p_tgt, wg_p, wl_p = pending.popleft()
                    losses_a = np.array([float(np.sum((((1.0 - a) * wg_p + a * wl_p) * p_vec - p_tgt) ** 2)) for a in alphas])
                    log_a[p_fid] = 0.95 * log_a[p_fid] - 2.0 * losses_a
                    log_a[p_fid] -= np.max(log_a[p_fid])
                    glob.resolve_versioned(p_fid, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                    locs[p_fid].resolve_versioned(0, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                    arrived[p_fid] += 1
                is_rare = bool(g.random() < 0.10)
                fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                truth = p_vec if rel_now[fid] else np.zeros(8, dtype=np.float64)
                wg = glob.current_weight(); wl = locs[fid].current_weight()
                if mode == "const_0.5": w = 0.5
                elif mode == "global": w = wg
                elif mode == "local": w = wl
                elif mode == "count_weighted":
                    a = arrived[fid] / (arrived[fid] + 5.0)
                    w = (1.0 - a) * wg + a * wl
                else:
                    pa = np.exp(log_a[fid]); pa /= np.sum(pa)
                    a = float(np.dot(pa, alphas))
                    w = (1.0 - a) * wg + a * wl
                (rare_e if is_rare else hot_e).append(float(np.sum((w * p_vec - truth) ** 2)))
                if g.random() < 0.25:
                    pending.append((t + delay, fid, t, truth, wg, wl))
            eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
        out[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
        print(f"  Q4 {mode:18s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round104_review_a581ed4",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_partial_coverage": run_q1_partial_coverage(),
        "Q2_dof_calibration": run_q2_dof_calibration(),
        "Q3_fresh_20_20": run_q3_fresh_20_20(),
        "Q4_constant_baseline_reversal": run_q4_constant_baseline_reversal(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
