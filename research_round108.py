#!/usr/bin/env python3
"""
research_round108.py — Round 108 addressing review commit e9ce389:
  - Q1 (Critical): Close missing-direction loophole in verify_probe_only
        (e9ce389 exact pair: x=(1, 0.0009), m=0, delta=(0.3, 0), D_- vs D_+
        agreeing on (1,0) x4) + sweep missing fraction eps in {1e-6..1e-2}.
  - Q2 (Critical): Directional ICC (estimate_directional_group_corr) vs pooled
        ICC when ONLY the write coordinate has correlated errors (rho in
        {0.50, 0.90}, 20 histories x 50 groups x 4 repeats, 1,000 null decisions
        per history).
  - Q3 (High): Persistent crash-safe RiskBudgetLedger replay (distinct IDs,
        duplicate retry, reload across simulated crash, no double charge).
  - Q4 (High): Phase-transition discounted evidence blending (exp(-1/250)) with
        optional constant-0.5 neutral fallback expert across 250->stable,
        stable->250, 750->250, and 250->750 (60 paired streams, 1,500 steps
        per phase, 25% audits, 100-step delay).

Writes runs_v3/research_round108/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v2 import (
    RiskBudgetLedger,
    estimate_directional_group_corr,
    estimate_group_corr,
    verify_probe_only,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round108"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Incomplete directional coverage loophole in verify_probe_only
# ---------------------------------------------------------------------------
def run_q1_probe_coverage() -> Dict[str, Any]:
    m = np.zeros(2, dtype=np.float64)
    delta = np.array([0.3, 0.0], dtype=np.float64)
    Xp = np.repeat(np.array([[1.0, 0.0]], dtype=np.float64), 4, axis=0)
    Yp = np.repeat(np.array([[0.1504, 0.0]], dtype=np.float64), 4, axis=0)
    Xp2 = np.vstack([Xp, [[0.0, 1.0]]])
    Yp_minus = np.vstack([Yp, [[-1.0, 0.0]]])
    Yp_plus = np.vstack([Yp, [[+1.0, 0.0]]])

    out: Dict[str, Any] = {}
    for eps in (1e-6, 1e-4, 9e-4, 1e-2):
        x = np.array([1.0, eps], dtype=np.float64)
        ok_unb, r_unb, _, _ = verify_probe_only(x, m, delta, Xp, Yp)
        ok_m, r_m, _, _ = verify_probe_only(x, m, delta, Xp2, Yp_minus)
        ok_p, r_p, _, _ = verify_probe_only(x, m, delta, Xp2, Yp_plus)
        out[f"eps={eps:.0e}"] = {
            "unbounded_missing": {"accept": bool(ok_unb), "reason": r_unb},
            "after_probe_minus": {"accept": bool(ok_m), "reason": r_m},
            "after_probe_plus": {"accept": bool(ok_p), "reason": r_p},
        }
        print(f"  Q1 eps={eps:.0e} | unb={ok_unb} ({r_unb}) | after_probe: D-={ok_m} D+={ok_p}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Directional ICC vs pooled ICC (only write coordinate correlated)
# ---------------------------------------------------------------------------
def run_q2_directional_icc() -> Dict[str, Any]:
    d, n_hist, n_eval = 16, 20, 1000
    I16 = np.eye(d, dtype=np.float64)
    X_rows = np.vstack([np.repeat(I16[0:1], 8, axis=0)] + [np.repeat(I16[j : j + 1], 2, axis=0) for j in range(1, d)])
    gids = np.concatenate([np.zeros(8, dtype=np.int64)] + [np.array([2 * j - 1, 2 * j], dtype=np.int64) for j in range(1, d)])
    x = I16[0]
    m = np.zeros(d, dtype=np.float64)
    delta = 0.3 * x
    y_true = 0.15 * x
    Y_mean = X_rows @ np.outer(y_true, x).T
    sig = 0.05 / math.sqrt(d)
    hg = np.repeat(np.arange(50), 4)

    out: Dict[str, Any] = {}
    for rho in (0.50, 0.90):
        g = np.random.default_rng(108200 + int(rho * 100))
        pooled_iccs, dir_iccs = [], []
        acc_pool, acc_dir, acc_ora = 0, 0, 0
        for _ in range(n_hist):
            # Only coord 0 correlated; coords 1..15 independent noise
            sh = sig * math.sqrt(rho) * g.normal(size=(50, 1))
            y0 = np.repeat(sh, 4, axis=0) + sig * math.sqrt(1.0 - rho) * g.normal(size=(200, 1))
            Yh = np.hstack([y0, sig * g.normal(size=(200, d - 1))])
            rp = estimate_group_corr(Yh, hg)
            rd = estimate_directional_group_corr(Yh, hg, delta)
            pooled_iccs.append(rp); dir_iccs.append(rd)
            for _ in range(n_eval):
                sh0 = sig * math.sqrt(rho) * g.normal(size=(1, 1))
                n0_0 = sh0 + sig * math.sqrt(1.0 - rho) * g.normal(size=(8, 1))
                n0_r = sig * g.normal(size=(8, d - 1))
                n_rest = sig * g.normal(size=(2 * (d - 1), d))
                Yv = Y_mean + np.vstack([np.hstack([n0_0, n0_r]), n_rest])
                acc_pool += int(verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rp)[0])
                acc_dir += int(verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rd)[0])
                acc_ora += int(verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rho)[0])
        tot = n_hist * n_eval
        out[f"rho={rho:.2f}"] = {
            "mean_pooled_icc": float(np.mean(pooled_iccs)),
            "mean_dir_icc": float(np.mean(dir_iccs)),
            "pooled_false_accept": acc_pool / tot,
            "dir_false_accept": acc_dir / tot,
            "oracle_false_accept": acc_ora / tot,
        }
        print(
            f"  Q2 rho={rho:.2f} | ICC pool={np.mean(pooled_iccs):.4f} dir={np.mean(dir_iccs):.4f} "
            f"| FA: pool={acc_pool/tot:.4f} dir={acc_dir/tot:.4f} ora={acc_ora/tot:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Persistent crash-safe RiskBudgetLedger replay
# ---------------------------------------------------------------------------
def run_q3_persistent_ledger() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "budget.json"
        l1 = RiskBudgetLedger(p, session_id="r108", total_budget=0.05)
        for i in range(1, 51):
            l1.reserve(f"dec-{i}")
        # Simulate crash & reload
        l2 = RiskBudgetLedger(p, session_id="r108", total_budget=0.05)
        dup_before = l2.reserve("dec-25")
        dup_ok = (dup_before[0] == 25)
        for i in range(51, 101):
            l2.reserve(f"dec-{i}")
        l3 = RiskBudgetLedger(p, session_id="r108", total_budget=0.05)
        unique_js = len({v[0] for v in l3.reservations.values()})
        spent = l3.total_spent
    res = {"unique_allocations": unique_js, "dup_retry_ok": dup_ok, "total_spent": spent, "within_budget": spent <= 0.05}
    print(f"  Q3 unique={unique_js}/100 | dup_ok={dup_ok} | spent={spent:.6f} <= 0.05", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q4: Phase-transition discounted evidence blending (with neutral fallback)
# ---------------------------------------------------------------------------
def run_q4_phase_transitions() -> Dict[str, Any]:
    n_seeds, phase_len, n_hot, n_rare, delay = 60, 1500, 50, 50, 100
    n_facts, n_bins = n_hot + n_rare, 16
    disc = math.exp(-1.0 / 250.0)
    transitions = (("250->stable", 250, 100_000), ("stable->250", 100_000, 250), ("750->250", 750, 250), ("250->750", 250, 750))
    out: Dict[str, Any] = {}

    for label, p1, p2 in transitions:
        t_res: Dict[str, Any] = {}
        for mode in ("decay", "cum_blend", "disc_blend", "disc_neutral"):
            eh_p2 = []
            for s in range(n_seeds):
                g = np.random.default_rng(108400 + s)
                rel0 = np.zeros(n_facts, dtype=bool)
                rel0[: n_hot // 2] = True
                rel0[n_hot : n_hot + n_rare // 2] = True
                last_z = np.full(n_facts, 0.5, dtype=np.float64)
                last_t = np.full(n_facts, -1, dtype=np.int64)
                b_sum = np.zeros(n_bins, dtype=np.float64)
                b_cnt = np.zeros(n_bins, dtype=np.float64)
                scores = np.zeros(3 if mode == "disc_neutral" else 2, dtype=np.float64)
                pending: deque[Tuple[int, int, int, float, int, float, np.ndarray]] = deque()
                hot_e2: List[float] = []

                for t in range(2 * phase_len):
                    if mode in ("disc_blend", "disc_neutral"):
                        scores *= disc
                    per = p1 if t < phase_len else p2
                    t_rel = t if t < phase_len else (t - phase_len)
                    flips = (t_rel // per) % 2
                    rel_now = (~rel0) if flips else rel0

                    while pending and pending[0][0] <= t:
                        _, p_fid, p_t, obs_z, p_bin, z_old, ex_p = pending.popleft()
                        if p_bin >= 0:
                            b_sum[p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                            b_cnt[p_bin] += 1.0
                            losses = (ex_p - obs_z) ** 2
                            scores -= losses
                            scores -= np.max(scores)
                        last_z[p_fid] = obs_z
                        last_t[p_fid] = p_t

                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = 1.0 if rel_now[fid] else 0.0
                    age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                    b = min(age // 100, n_bins - 1) if age >= 0 else -1
                    if b < 0:
                        w_s = w_d = 0.5
                    else:
                        w_s = 0.5 + (last_z[fid] - 0.5) * (b_sum[b] / (8.0 + b_cnt[b]))
                        w_d = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                    ex = np.array([w_s, w_d, 0.5]) if mode == "disc_neutral" else np.array([w_s, w_d])
                    if mode == "decay":
                        w = w_d
                    else:
                        pw = np.exp(np.clip(scores, -30.0, 0.0))
                        pw /= np.sum(pw)
                        w = float(np.dot(pw, ex))
                    if t >= phase_len and not is_rare:
                        hot_e2.append((w - truth) ** 2)
                    if g.random() < 0.25:
                        pending.append((t + delay, fid, t, truth, b, float(last_z[fid]), ex))
                eh_p2.append(float(np.mean(hot_e2)))
            t_res[mode] = float(np.mean(eh_p2))
            print(f"  Q4 {label:12s} {mode:12s} | phase2_hot_mse={np.mean(eh_p2):.5f}", flush=True)
        out[label] = t_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round108_review_e9ce389",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_probe_coverage": run_q1_probe_coverage(),
        "Q2_directional_icc": run_q2_directional_icc(),
        "Q3_persistent_ledger": run_q3_persistent_ledger(),
        "Q4_phase_transitions": run_q4_phase_transitions(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
