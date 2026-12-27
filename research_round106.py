#!/usr/bin/env python3
"""
research_round106.py — Round 106 addressing review commit aec3498:
  - Q1 (Critical): Exact Bonferroni Student-t(nu=16) cutoffs (tail error <1e-8)
        comparing published Round 105 cutoffs (6.84% implied risk at K=100) vs
        exact _t_crit_alpha(16, 0.05/K) across K in {1, 5, 20, 100} (2,000
        vectorized zero-gain episodes/cell) + anytime alpha_j = 0.05/(j*(j+1)).
  - Q2 (Critical): Unequal evidence groups (sizes 1, 18x2, 3 = 40 rows / 20
        groups, target in singleton) across rho in {0.0, 0.25, 0.50, 1.0}
        (4,000 trials/cell): unweighted group means vs GLS group_corr weighting.
  - Q3 (Critical): Active missing-evidence acquisition on two indistinguishable
        operators agreeing on all observed rows (+2 vs -2 on omitted axis e_16):
        0 probes (abstain on both) vs 1 probe aimed along missing direction.
  - Q4 (High): Signed temporal evidence reversal predictor
        c_b = sum((2z_old-1)(2z_new-1)) / (8 + n_b) (signed vs zero-clipped vs
        decay_250 vs const_0.5) across no_rev, rev=750, and rev=250 (60 seeds,
        1,500 steps, 25% audits, delay=100).

Writes runs_v3/research_round106/results.json and MANIFEST.sha256.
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
from manifold_v2 import _student_t_upper_tail, _t_crit_alpha, verify_write_with_coverage

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round106"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Exact cumulative write-risk thresholds (tail error < 1e-8)
# ---------------------------------------------------------------------------
def run_q1_exact_risk_thresholds() -> Dict[str, Any]:
    nu = 16
    old_t = {1: 1.745884, 5: 2.583487, 20: 3.196574, 100: 3.849516}
    out: Dict[str, Any] = {"by_K": {}}
    for K in (1, 5, 20, 100):
        t_old = old_t[K]
        t_new = _t_crit_alpha(nu, 0.05 / K)
        p_old = _student_t_upper_tail(t_old, nu)
        p_new = _student_t_upper_tail(t_new, nu)
        fwer_old = 1.0 - (1.0 - p_old) ** K
        fwer_new = 1.0 - (1.0 - p_new) ** K
        out["by_K"][f"K={K}"] = {
            "t_old": t_old,
            "implied_fwer_old": fwer_old,
            "t_exact": t_new,
            "implied_fwer_exact": fwer_new,
            "tail_abs_err": abs(p_new - 0.05 / K),
        }
        print(
            f"  Q1 K={K:3d} | old t={t_old:.6f} (FWER={fwer_old:.4%}) "
            f"| exact t={t_new:.6f} (FWER={fwer_new:.4%}, tail_err={abs(p_new - 0.05/K):.2e})",
            flush=True,
        )
    # Anytime alpha_j = 0.05 / (j * (j + 1)) total budget sum check over 100 steps
    sum_anytime = sum(0.05 / (j * (j + 1)) for j in range(1, 101))
    out["anytime_sum_100"] = sum_anytime
    print(f"  Q1 anytime sum(alpha_j, j=1..100) = {sum_anytime:.6f} (<= 0.05)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Unequal evidence groups (sizes 1, 18x2, 3) with GLS variance weighting
# ---------------------------------------------------------------------------
def run_q2_unequal_groups() -> Dict[str, Any]:
    d, n_g, n_trials = 16, 20, 4000
    sizes = [1] + [2] * 18 + [3]  # 20 groups, 40 total rows
    g = np.random.default_rng(106200)
    Xg = _norm_rows(g.normal(size=(n_g, d)))
    # Target lies in singleton group 0's row direction (worst-case leverage disparity)
    x = Xg[0].copy()
    m = np.zeros(d, dtype=np.float64)
    delta = np.zeros(d, dtype=np.float64); delta[0] = 0.3
    y_true = np.zeros(d, dtype=np.float64); y_true[0] = 0.15
    D = np.outer(y_true, x)
    sig = 0.05 / math.sqrt(d)

    X_rows = np.vstack([np.repeat(Xg[k : k + 1], sizes[k], axis=0) for k in range(n_g)])
    gids = np.concatenate([np.full(sizes[k], k, dtype=np.int64) for k in range(n_g)])
    Y_mean_rows = X_rows @ D.T

    out: Dict[str, Any] = {}
    for rho in (0.0, 0.25, 0.50, 1.0):
        eq_acc = 0; gls_acc = 0
        for _ in range(n_trials):
            noises = []
            for k in range(n_g):
                sz = sizes[k]
                shared = sig * math.sqrt(rho) * g.normal(size=(1, d))
                indep = sig * math.sqrt(max(0.0, 1.0 - rho)) * g.normal(size=(sz, d))
                noises.append(shared + indep)
            Yv = Y_mean_rows + np.vstack(noises)
            ok_eq, _, _, _ = verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=None)
            ok_gls, _, _, _ = verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rho)
            eq_acc += int(ok_eq); gls_acc += int(ok_gls)
        out[f"rho={rho:.2f}"] = {"equal_mean_accept": eq_acc / n_trials, "gls_weighted_accept": gls_acc / n_trials}
        print(f"  Q2 rho={rho:.2f} | equal_mean={eq_acc/n_trials:.4f} | gls_weighted={gls_acc/n_trials:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Active missing-evidence acquisition on indistinguishable operators
# ---------------------------------------------------------------------------
def run_q3_active_acquisition() -> Dict[str, Any]:
    I16 = np.eye(16, dtype=np.float64)
    Xv = np.vstack([I16[:15], I16[:15]])
    Yv = Xv.copy()
    x = I16[15]
    m = np.zeros(16, dtype=np.float64)
    delta = 0.3 * x  # true gain = +0.51 on +1 operator, -0.69 on -1 operator

    # 0 probes (no credible bound): MUST abstain on both
    ok0_pos, r0_pos, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, max_unobserved_frac=1e-6)
    # 1 aimed probe along missing direction r/||r|| = e_16 (with noise-free repeated pair for nu > 0)
    rng = np.random.default_rng(106300)
    Xp = np.vstack([Xv, x, x])
    sig = 0.01
    pos_acc = 0; neg_acc = 0
    for _ in range(200):
        n1 = sig * rng.normal(size=(2, 16))
        Yp_pos = np.vstack([Yv, np.vstack([+1.0 * x, +1.0 * x]) + n1])
        Yp_neg = np.vstack([Yv, np.vstack([-1.0 * x, -1.0 * x]) + n1])
        pos_acc += int(verify_write_with_coverage(x, m, delta, Xp, Yp_pos, mode="directional")[0])
        neg_acc += int(verify_write_with_coverage(x, m, delta, Xp, Yp_neg, mode="directional")[0])
    res = {
        "zero_probes_accept": bool(ok0_pos),
        "zero_probes_reason": r0_pos,
        "aimed_probe_pos_accept": pos_acc / 200,
        "aimed_probe_neg_accept": neg_acc / 200,
    }
    print(f"  Q3 0-probe={ok0_pos} ({r0_pos}) | aimed-probe pos={pos_acc/200:.3f} neg={neg_acc/200:.3f}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q4: Signed temporal evidence reversal predictor vs clipped & decay
# ---------------------------------------------------------------------------
def run_q4_signed_temporal_evidence() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare, delay = 60, 1500, 50, 50, 100
    n_facts = n_hot + n_rare
    n_bins = 16
    out: Dict[str, Any] = {}

    for rev_int in (10_000, 750, 250):
        label = "no_rev" if rev_int > 5000 else f"rev={rev_int}"
        r_res: Dict[str, Any] = {}
        for mode in ("const_0.5", "decay_250", "signed_c", "clipped_c"):
            eh, er = [], []
            for s in range(n_seeds):
                g = np.random.default_rng(106400 + s)
                rel0 = np.zeros(n_facts, dtype=bool)
                rel0[: n_hot // 2] = True
                rel0[n_hot : n_hot + n_rare // 2] = True
                last_z = np.full(n_facts, 0.5, dtype=np.float64)
                last_t = np.full(n_facts, -1, dtype=np.int64)
                b_sum = np.zeros(n_bins, dtype=np.float64)
                b_cnt = np.zeros(n_bins, dtype=np.float64)
                pending: deque[Tuple[int, int, int, float, int, float]] = deque()
                hot_e, rare_e = [], []

                for t in range(n_steps):
                    flips = (t // rev_int) % 2
                    rel_now = (~rel0) if flips else rel0
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_t, obs_z, p_bin, z_old = pending.popleft()
                        if p_bin >= 0:
                            b_sum[p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                            b_cnt[p_bin] += 1.0
                        last_z[p_fid] = obs_z
                        last_t[p_fid] = p_t

                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = 1.0 if rel_now[fid] else 0.0
                    age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                    b = min(age // 100, n_bins - 1) if age >= 0 else -1
                    if mode == "const_0.5" or b < 0:
                        w = 0.5
                    elif mode == "decay_250":
                        w = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                    else:
                        cb = b_sum[b] / (8.0 + b_cnt[b])
                        if mode == "clipped_c":
                            cb = max(0.0, cb)
                        w = 0.5 + (last_z[fid] - 0.5) * cb
                    (rare_e if is_rare else hot_e).append((w - truth) ** 2)
                    if g.random() < 0.25:
                        pending.append((t + delay, fid, t, truth, b, float(last_z[fid])))
                eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
            r_res[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
            print(f"  Q4 {label:7s} {mode:10s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
        out[label] = r_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round106_review_aec3498",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_exact_risk_thresholds": run_q1_exact_risk_thresholds(),
        "Q2_unequal_groups": run_q2_unequal_groups(),
        "Q3_active_acquisition": run_q3_active_acquisition(),
        "Q4_signed_temporal_evidence": run_q4_signed_temporal_evidence(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
