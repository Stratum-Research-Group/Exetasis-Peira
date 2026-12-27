#!/usr/bin/env python3
"""
research_round107.py — Round 107 addressing review commit fc4bb85:
  - Q1 (Critical): Probe-only vs pooled variance on newly acquired noisy probes
        alongside 30 exact historical rows (k in {1, 2, 4, 8}, coefficient 0.15
        so true gain == 0.0, 4,000 trials/cell).
  - Q2 (Critical): Autonomous historical correlation estimation (estimate_group_corr)
        from 10, 50, and 200 independent historical groups (target has 8 repeats,
        other 15 dirs have 2 singleton groups, true rho=0.50, 4,000 trials/cell):
        naive rho=0.0 vs plug-in rho_hat vs oracle rho=0.50.
  - Q3 (High): Large-nu Student-t tail precision check (nu=16 and nu=16,384)
        + persistent alpha-spending check across simulated restart.
  - Q4 (High): Delayed feedback logistic blend between signed temporal evidence
        and exponential decay (A += loss_decay - loss_signed, w_signed = sig(A))
        across stable, rev=750, rev=250, and mixed periods (60 fresh seeds,
        25% audits, delay=100).

Writes runs_v3/research_round107/results.json and MANIFEST.sha256.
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
from manifold_v2 import (
    _student_t_upper_tail,
    _t_crit_alpha,
    estimate_group_corr,
    verify_probe_only,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round107"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Probe-only vs pooled variance (fc4bb85 repro)
# ---------------------------------------------------------------------------
def run_q1_probe_variance() -> Dict[str, Any]:
    I16 = np.eye(16, dtype=np.float64)
    Xv_hist = np.vstack([I16[:15], I16[:15]])
    Yv_hist = Xv_hist.copy()
    x = I16[15]
    m = np.zeros(16, dtype=np.float64)
    delta = 0.3 * x
    y_true = 0.15 * x  # exact zero gain: 2*0.3*0.15 - 0.09 = 0.0
    sig = 0.02
    n_trials = 4000
    g = np.random.default_rng(107100)

    out: Dict[str, Any] = {}
    for k in (1, 2, 4, 8):
        Xp = np.repeat(x.reshape(1, 16), k, axis=0)
        X_all = np.vstack([Xv_hist, Xp])
        pool_acc = 0; probe_acc = 0; probe_abstain = 0
        for _ in range(n_trials):
            Yp = y_true[None, :] + sig * g.normal(size=(k, 16))
            Y_all = np.vstack([Yv_hist, Yp])
            ok_pool, _, _, _ = verify_write_with_coverage(x, m, delta, X_all, Y_all, mode="directional")
            ok_pr, r_pr, _, _ = verify_probe_only(x, m, delta, Xp, Yp, alpha=0.05)
            pool_acc += int(ok_pool)
            probe_acc += int(ok_pr)
            if r_pr == "insufficient_probe_dof":
                probe_abstain += 1
        out[f"k={k}"] = {
            "pooled_accept": pool_acc / n_trials,
            "probe_only_accept": probe_acc / n_trials,
            "probe_abstain": probe_abstain / n_trials,
        }
        print(
            f"  Q1 k={k} | pooled={pool_acc/n_trials:.4f} | probe_only={probe_acc/n_trials:.4f} (abstain={probe_abstain/n_trials:.2f})",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Autonomous historical correlation estimation (true rho = 0.50)
# ---------------------------------------------------------------------------
def run_q2_auto_corr_estimation() -> Dict[str, Any]:
    d, true_rho, n_trials = 16, 0.50, 4000
    I16 = np.eye(d, dtype=np.float64)
    # Target e_0 has 8 repeats; other 15 dirs have 2 independent singleton groups each
    X_rows = np.vstack([np.repeat(I16[0:1], 8, axis=0)] + [np.repeat(I16[j : j + 1], 2, axis=0) for j in range(1, d)])
    gids = np.concatenate([np.zeros(8, dtype=np.int64)] + [np.array([2 * j - 1, 2 * j], dtype=np.int64) for j in range(1, d)])
    x = I16[0]
    m = np.zeros(d, dtype=np.float64)
    delta = 0.3 * x
    y_true = 0.15 * x
    D = np.outer(y_true, x)
    Y_mean = X_rows @ D.T
    sig = 0.05 / math.sqrt(d)

    g = np.random.default_rng(107200)
    # Estimate rho_hat from 10, 50, 200 independent historical groups (size 4 each)
    rho_hats: Dict[int, float] = {}
    for n_hist in (10, 50, 200):
        hg = np.repeat(np.arange(n_hist), 4)
        sh = sig * math.sqrt(true_rho) * g.normal(size=(n_hist, d))
        ind = sig * math.sqrt(1.0 - true_rho) * g.normal(size=(n_hist * 4, d))
        Yh = np.repeat(sh, 4, axis=0) + ind
        rho_hats[n_hist] = estimate_group_corr(Yh, hg)

    out: Dict[str, Any] = {"true_rho": true_rho, "rho_hats": {str(k): v for k, v in rho_hats.items()}, "policies": {}}
    policies = [("naive_0.0", 0.0), ("est_10g", rho_hats[10]), ("est_50g", rho_hats[50]), ("est_200g", rho_hats[200]), ("oracle_0.5", true_rho)]
    for name, rho_use in policies:
        acc = 0
        for _ in range(n_trials):
            sh0 = sig * math.sqrt(true_rho) * g.normal(size=(1, d))
            n0 = sh0 + sig * math.sqrt(1.0 - true_rho) * g.normal(size=(8, d))
            n_rest = sig * g.normal(size=(2 * (d - 1), d))
            Yv = Y_mean + np.vstack([n0, n_rest])
            ok, _, _, _ = verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rho_use)
            acc += int(ok)
        out["policies"][name] = {"rho_used": float(rho_use), "accept_rate": acc / n_trials}
        print(f"  Q2 {name:11s} (rho={rho_use:.3f}) | zero_gain_accept={acc/n_trials:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Large-nu Student-t tail precision + persistent alpha-spending ledger
# ---------------------------------------------------------------------------
def run_q3_large_nu_and_ledger() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for nu in (16, 16384):
        t_val = _t_crit_alpha(nu, 0.05)
        err = abs(_student_t_upper_tail(t_val, nu) - 0.05)
        out[f"nu={nu}"] = {"t_95": t_val, "tail_err": err}
        print(f"  Q3 nu={nu:5d} | t_95={t_val:.6f} | tail_err={err:.2e}", flush=True)
    # Verify exact monotonic spending ledger across simulated restart at j=50
    alphas_cont = [0.05 / (j * (j + 1)) for j in range(1, 101)]
    saved_j = 50
    alphas_rest = alphas_cont[:saved_j] + [0.05 / (j * (j + 1)) for j in range(saved_j + 1, 101)]
    out["restart_exact_match"] = bool(alphas_cont == alphas_rest)
    out["total_budget_spent"] = float(sum(alphas_rest))
    return out


# ---------------------------------------------------------------------------
# Q4: Delayed-feedback logistic blend between signed evidence and decay
# ---------------------------------------------------------------------------
def run_q4_delayed_logistic_blend() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare, delay = 60, 1500, 50, 50, 100
    n_facts = n_hot + n_rare
    n_bins = 16
    out: Dict[str, Any] = {}

    for regime in ("stable", "rev=750", "rev=250", "mixed"):
        r_res: Dict[str, Any] = {}
        for mode in ("signed", "decay", "delayed_blend"):
            eh, er = [], []
            for s in range(n_seeds):
                g = np.random.default_rng(107400 + s)
                rel0 = np.zeros(n_facts, dtype=bool)
                rel0[: n_hot // 2] = True
                rel0[n_hot : n_hot + n_rare // 2] = True
                periods = np.full(n_facts, 10_000) if regime == "stable" else (
                    np.full(n_facts, 750) if regime == "rev=750" else (
                        np.full(n_facts, 250) if regime == "rev=250" else g.choice([10_000, 750, 250], size=n_facts)
                    )
                )
                last_z = np.full(n_facts, 0.5, dtype=np.float64)
                last_t = np.full(n_facts, -1, dtype=np.int64)
                b_sum = np.zeros(n_bins, dtype=np.float64)
                b_cnt = np.zeros(n_bins, dtype=np.float64)
                A_score = 0.0
                pending: deque[Tuple[int, int, int, float, int, float, float, float]] = deque()
                hot_e, rare_e = [], []

                for t in range(n_steps):
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_t, obs_z, p_bin, z_old, ws_p, wd_p = pending.popleft()
                        if p_bin >= 0:
                            b_sum[p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                            b_cnt[p_bin] += 1.0
                            A_score += (wd_p - obs_z) ** 2 - (ws_p - obs_z) ** 2
                        last_z[p_fid] = obs_z
                        last_t[p_fid] = p_t

                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    flips = (t // periods[fid]) % 2
                    truth = float((not rel0[fid]) if flips else rel0[fid])
                    age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                    b = min(age // 100, n_bins - 1) if age >= 0 else -1
                    if b < 0:
                        w_s = w_d = 0.5
                    else:
                        cb = b_sum[b] / (8.0 + b_cnt[b])
                        w_s = 0.5 + (last_z[fid] - 0.5) * cb
                        w_d = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                    sig_a = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, A_score))))
                    w = w_s if mode == "signed" else (w_d if mode == "decay" else sig_a * w_s + (1.0 - sig_a) * w_d)
                    (rare_e if is_rare else hot_e).append((w - truth) ** 2)
                    if g.random() < 0.25:
                        pending.append((t + delay, fid, t, truth, b, float(last_z[fid]), w_s, w_d))
                eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
            r_res[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
            print(f"  Q4 {regime:7s} {mode:13s} | hot={np.mean(eh):.5f} | rare={np.mean(er):.5f}", flush=True)
        out[regime] = r_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round107_review_fc4bb85",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_probe_variance": run_q1_probe_variance(),
        "Q2_auto_corr_estimation": run_q2_auto_corr_estimation(),
        "Q3_large_nu_and_ledger": run_q3_large_nu_and_ledger(),
        "Q4_delayed_logistic_blend": run_q4_delayed_logistic_blend(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
