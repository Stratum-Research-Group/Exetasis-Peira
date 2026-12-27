#!/usr/bin/env python3
"""
research_round105.py — Round 105 addressing review commit cb7c570:
  - Q1 (Critical): Correlated duplicate evidence calibration at zero gain
        across rho in {0.00, 0.25, 0.50, 0.90, 1.00} (4,000 trials/cell,
        20x16 design repeated twice = 40 rows): raw 40-row vs grouped 20-pair-
        mean verify_write_with_coverage(..., group_ids=...).
  - Q2 (Critical): Operator-norm bound misspecification (cb7c570 repro:
        identity with gain 2 on omitted last axis, eps=0.0009, true gain
        -2.916e-7): default, L=1.0, L=2.0, and strict abstention.
  - Q3 (High): Cumulative stream-level risk across K in {1, 5, 20, 100}
        independent zero-gain attempts per episode (500 episodes): unadjusted
        per-decision alpha=0.05 vs Bonferroni-adjusted episode alpha=0.05/K.
  - Q4 (High): Temporal evidence-decay rule w(a) = 0.5 + (z - 0.5) * exp(-a/tau)
        across slow (750) and rapid (250) reversals with 0% and 10% label flips
        (40 streams, 1,500 steps, 25% audits, delay=100): const_0.5, last_audit,
        decay_250, and adaptive_tau_blend.

Writes runs_v3/research_round105/results.json and MANIFEST.sha256.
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
from manifold_v2 import verify_write_with_coverage

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round105"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Correlated duplicate evidence — raw 40 vs grouped 20 pair means
# ---------------------------------------------------------------------------
def run_q1_correlated_evidence() -> Dict[str, Any]:
    d, n_g, n_trials = 16, 20, 4000
    g = np.random.default_rng(105100)
    X0 = _norm_rows(g.normal(size=(n_g, d)))
    X_dup = np.vstack([X0, X0])
    gids = np.concatenate([np.arange(n_g), np.arange(n_g)])
    x = _norm_rows(g.normal(size=(1, d)))[0]
    m = np.zeros(d, dtype=np.float64)
    delta = np.zeros(d, dtype=np.float64); delta[0] = 0.3
    y_true = np.zeros(d, dtype=np.float64); y_true[0] = 0.15
    D = np.outer(y_true, x)
    Y_mean = X0 @ D.T
    Y_dup_mean = np.vstack([Y_mean, Y_mean])
    sig = 0.05 / math.sqrt(d)

    out: Dict[str, Any] = {}
    for rho in (0.00, 0.25, 0.50, 0.90, 1.00):
        raw_acc = 0; grp_acc = 0
        s_ind = math.sqrt(max(0.0, 1.0 - rho * rho))
        for _ in range(n_trials):
            e1 = sig * g.normal(size=(n_g, d))
            e2 = rho * e1 + s_ind * sig * g.normal(size=(n_g, d))
            Y_dup = Y_dup_mean + np.vstack([e1, e2])
            ok_r, _, _, _ = verify_write_with_coverage(x, m, delta, X_dup, Y_dup, mode="directional")
            ok_g, _, _, _ = verify_write_with_coverage(x, m, delta, X_dup, Y_dup, mode="directional", group_ids=gids)
            raw_acc += int(ok_r); grp_acc += int(ok_g)
        out[f"rho={rho:.2f}"] = {"raw_40_accept": raw_acc / n_trials, "grouped_20_accept": grp_acc / n_trials}
        print(f"  Q1 rho={rho:.2f} | raw_40={raw_acc/n_trials:.4f} | grouped_20={grp_acc/n_trials:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Operator-norm bound misspecification (cb7c570 repro)
# ---------------------------------------------------------------------------
def run_q2_bound_misspecification() -> Dict[str, Any]:
    I16 = np.eye(16, dtype=np.float64)
    Xv = np.vstack([I16[:15], I16[:15]])
    Yv = Xv.copy()
    eps = 0.0009
    x = math.sqrt(1.0 - eps * eps) * I16[0] + eps * I16[15]
    # True mapping has gain 2.0 on omitted axis 15
    m_true = math.sqrt(1.0 - eps * eps) * I16[0] + 2.0 * eps * I16[15]
    delta = -0.3 * 2.0 * eps * I16[15]
    true_gain = float(np.sum((m_true - m_true) ** 2) - np.sum((m_true + delta - m_true) ** 2))
    out: Dict[str, Any] = {"true_gain": true_gain, "policies": {}}
    for name, kw in (
        ("default_tol_1e-3", {"max_unobserved_frac": 1e-3}),
        ("under_bound_L1", {"operator_norm_bound": 1.0}),
        ("valid_bound_L2", {"operator_norm_bound": 2.0}),
        ("strict_tol_1e-6", {"max_unobserved_frac": 1e-6}),
    ):
        ok, reason, g_hat, _ = verify_write_with_coverage(x, m_true, delta, Xv, Yv, **kw)
        out["policies"][name] = {"accept": bool(ok), "reason": reason, "g_hat": float(g_hat)}
        print(f"  Q2 {name:18s} | accept={ok} ({reason}) | g_hat={g_hat:+.3e} true={true_gain:+.3e}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q3: Cumulative stream-level risk across K zero-gain attempts
# ---------------------------------------------------------------------------
def run_q3_stream_risk() -> Dict[str, Any]:
    d, nu, n_ep = 16, 16, 500
    n_rows = d + nu
    # Approximate one-sided Student-t(nu=16) critical value for alpha_K = 0.05/K
    t_bonf = {1: 1.745884, 5: 2.583487, 20: 3.196574, 100: 3.849516}
    g = np.random.default_rng(105300)
    Xv = _norm_rows(g.normal(size=(n_rows, d)))
    x = _norm_rows(g.normal(size=(1, d)))[0]
    m = np.zeros(d, dtype=np.float64)
    delta = np.zeros(d, dtype=np.float64); delta[0] = 0.3
    y_true = np.zeros(d, dtype=np.float64); y_true[0] = 0.15
    Y_mean = Xv @ np.outer(y_true, x).T
    sig = 0.05 / math.sqrt(d)

    out: Dict[str, Any] = {}
    for K in (1, 5, 20, 100):
        unadj_any = 0; bonf_any = 0
        for _ in range(n_ep):
            u_hit = False; b_hit = False
            for _ in range(K):
                Yv = Y_mean + sig * g.normal(size=(n_rows, d))
                ok_u, _, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, t_margin=1.745884, mode="directional")
                ok_b, _, _, _ = verify_write_with_coverage(x, m, delta, Xv, Yv, t_margin=t_bonf[K], mode="directional")
                if ok_u: u_hit = True
                if ok_b: b_hit = True
            unadj_any += int(u_hit); bonf_any += int(b_hit)
        out[f"K={K}"] = {"unadj_fwer": unadj_any / n_ep, "bonf_fwer": bonf_any / n_ep, "t_bonf": t_bonf[K]}
        print(f"  Q3 K={K:3d} | unadj_FWER={unadj_any/n_ep:.3f} | bonf_FWER={bonf_any/n_ep:.3f} (t={t_bonf[K]:.3f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Temporal evidence decay w(a) = 0.5 + (z - 0.5) * exp(-a / tau)
# ---------------------------------------------------------------------------
def run_q4_temporal_evidence_decay() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare, delay = 40, 1500, 50, 50, 100
    n_facts = n_hot + n_rare
    taus = (30.0, 100.0, 250.0, 1e9)
    out: Dict[str, Any] = {}

    for rev_int, flip_p in ((750, 0.0), (750, 0.10), (250, 0.0)):
        key = f"rev={rev_int}_flip={flip_p:.2f}"
        c_res: Dict[str, Any] = {}
        for mode in ("const_0.5", "last_audit", "decay_250", "adaptive_tau_blend"):
            eh, er = [], []
            for s in range(n_seeds):
                g = np.random.default_rng(105400 + s)
                rel0 = np.zeros(n_facts, dtype=bool)
                rel0[: n_hot // 2] = True
                rel0[n_hot : n_hot + n_rare // 2] = True
                last_z = np.full(n_facts, 0.5, dtype=np.float64)
                last_t = np.full(n_facts, -1, dtype=np.int64)
                log_tau = np.zeros((n_facts, len(taus)), dtype=np.float64)
                pending: deque[Tuple[int, int, int, float, np.ndarray]] = deque()
                hot_e, rare_e = [], []

                for t in range(n_steps):
                    flips = (t // rev_int) % 2
                    rel_now = (~rel0) if flips else rel0
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_t, obs_z, w_taus_pred = pending.popleft()
                        losses = (w_taus_pred - obs_z) ** 2
                        log_tau[p_fid] = 0.92 * log_tau[p_fid] - 2.0 * losses
                        log_tau[p_fid] -= np.max(log_tau[p_fid])
                        last_z[p_fid] = obs_z
                        last_t[p_fid] = p_t

                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = 1.0 if rel_now[fid] else 0.0
                    age = float(t - last_t[fid]) if last_t[fid] >= 0 else 1e9
                    w_taus = np.array([0.5 if last_t[fid] < 0 else 0.5 + (last_z[fid] - 0.5) * math.exp(-age / tau) for tau in taus])
                    if mode == "const_0.5": w = 0.5
                    elif mode == "last_audit": w = float(last_z[fid])
                    elif mode == "decay_250": w = float(w_taus[2])
                    else:
                        pt = np.exp(log_tau[fid]); pt /= np.sum(pt)
                        w = float(np.dot(pt, w_taus))
                    (rare_e if is_rare else hot_e).append((w - truth) ** 2)
                    if g.random() < 0.25:
                        obs_z = (1.0 - truth) if (g.random() < flip_p) else truth
                        pending.append((t + delay, fid, t, obs_z, w_taus))
                eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
            c_res[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
            print(f"  Q4 {key} {mode:18s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
        out[key] = c_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round105_review_cb7c570",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_correlated_evidence": run_q1_correlated_evidence(),
        "Q2_bound_misspecification": run_q2_bound_misspecification(),
        "Q3_stream_risk": run_q3_stream_risk(),
        "Q4_temporal_evidence_decay": run_q4_temporal_evidence_decay(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
