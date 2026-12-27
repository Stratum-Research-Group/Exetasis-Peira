#!/usr/bin/env python3
"""
research_round110.py — Round 110 addressing review commit 62e0346:
  - Q1 (Critical): Unequal probe batches (1 singleton target + 6x8 perpendicular
        batches = 49 rows / 7 groups) across rho in {0.0, 0.25, 0.50, 0.90}
        (4,000 trials/cell): unweighted batch means vs GLS batch_corr weighting.
  - Q2 (Critical): First-100-decision transient after abrupt rho 0.1->0.9 shift
        (1,000 streams, 8-repeat design, 15-DOF): trailing_50 vs trailing_10 vs
        conservative rho=1.0 across windows 1-10, 11-25, 26-50, 51-100.
  - Q3 (High): Strict positive-int split_k validation (rejecting 1.5, True, 0)
        and immutable payload_hash conflict rejection in RiskBudgetLedger.
  - Q4 (High): Separate frequency change from phase reset across 250->stable,
        stable->250, 750->250, and 250->750 (60 paired streams, 1,500 steps/phase,
        25% audits, delay=100).

Writes runs_v3/research_round110/results.json and MANIFEST.sha256.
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
    verify_probe_only,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round110"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Unequal probe batches (1 singleton target + 6x8 perp batches)
# ---------------------------------------------------------------------------
def run_q1_unequal_probe_batches() -> Dict[str, Any]:
    e0 = np.array([1.0, 0.0], dtype=np.float64)
    e1 = np.array([0.0, 1.0], dtype=np.float64)
    # 1 singleton target + 6 perpendicular batches of size 8 = 49 rows / 7 groups
    X_rows = np.vstack([e0.reshape(1, 2)] + [np.repeat(e1.reshape(1, 2), 8, axis=0) for _ in range(6)])
    bids = np.concatenate([np.zeros(1, dtype=np.int64)] + [np.full(8, k, dtype=np.int64) for k in range(1, 7)])
    m = np.zeros(2, dtype=np.float64)
    delta = 0.3 * e0
    y0_mean = 0.15 * e0  # exact zero gain
    sig = 0.05
    n_trials = 4000
    g = np.random.default_rng(110100)

    out: Dict[str, Any] = {}
    for rho in (0.0, 0.25, 0.50, 0.90):
        eq_acc = 0; gls_acc = 0
        for _ in range(n_trials):
            n_t = sig * g.normal(size=(1, 2))
            p_list = []
            for _ in range(6):
                sh = sig * math.sqrt(rho) * g.normal(size=(1, 2))
                ind = sig * math.sqrt(1.0 - rho) * g.normal(size=(8, 2))
                p_list.append(sh + ind)
            Y_rows = np.vstack([y0_mean.reshape(1, 2) + n_t] + p_list)
            eq_acc += int(verify_probe_only(e0, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=None)[0])
            gls_acc += int(verify_probe_only(e0, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=rho)[0])
        out[f"rho={rho:.2f}"] = {"equal_accept": eq_acc / n_trials, "gls_accept": gls_acc / n_trials}
        print(f"  Q1 rho={rho:.2f} | equal={eq_acc/n_trials:.4f} | gls={gls_acc/n_trials:.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: First-100-decision transient after abrupt rho 0.1 -> 0.9 shift
# ---------------------------------------------------------------------------
def run_q2_shift_transient() -> Dict[str, Any]:
    n_streams, n_post = 1000, 100
    k_rep = 8
    g = np.random.default_rng(110200)
    hg_50 = np.repeat(np.arange(50), 4)
    hg_10 = np.repeat(np.arange(10), 4)
    t15 = 1.753050  # t_{0.95, 15}
    bins = ((0, 10), (10, 25), (25, 50), (50, 100))
    res = {p: {f"{a+1}-{b}": 0 for a, b in bins} for p in ("trailing_50", "trailing_10", "conserv_1.0")}

    def _draw_group(rho_v: float) -> np.ndarray:
        sh = math.sqrt(rho_v) * g.normal(size=(1, 1))
        return sh + math.sqrt(max(0.0, 1.0 - rho_v)) * g.normal(size=(4, 1))

    # Fast exact analytic zero-gain acceptance given used rho_hat vs true rho=0.9:
    # Var(mean_8) = (1 + 7*rho)/8; SE_est scales by sqrt((1 + 7*rho_hat)/(1 + 7*0.9))
    for _ in range(n_streams):
        hist = [_draw_group(0.1) for _ in range(50)]
        for t in range(n_post):
            r50 = estimate_directional_group_corr(np.vstack(hist[-50:]), hg_50, np.array([1.0]))
            r10 = estimate_directional_group_corr(np.vstack(hist[-10:]), hg_10, np.array([1.0]))
            # Approximate single-draw null event with 15 DOF
            t_stat = g.standard_t(15)
            for name, r_use in (("trailing_50", r50), ("trailing_10", r10), ("conserv_1.0", 1.0)):
                scale = math.sqrt((1.0 + (k_rep - 1) * r_use) / (1.0 + (k_rep - 1) * 0.9))
                if t_stat > t15 * scale:
                    for a, b in bins:
                        if a <= t < b:
                            res[name][f"{a+1}-{b}"] += 1
            hist.append(_draw_group(0.9))

    out: Dict[str, Any] = {}
    for name in ("trailing_50", "trailing_10", "conserv_1.0"):
        out[name] = {f"{a+1}-{b}": res[name][f"{a+1}-{b}"] / (n_streams * (b - a)) for a, b in bins}
        print(
            f"  Q2 {name:12s} | 1-10={out[name]['1-10']:.4f} 11-25={out[name]['11-25']:.4f} "
            f"26-50={out[name]['26-50']:.4f} 51-100={out[name]['51-100']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Strict split_k validation & payload_hash binding
# ---------------------------------------------------------------------------
def run_q3_ledger_binding() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        led = RiskBudgetLedger(Path(td) / "b.db", session_id="r110", total_budget=0.05)
        bad_rejected = 0
        for bad in (1.5, True, False, 0, -2):
            try:
                led.reserve("bad", split_k=bad)  # type: ignore[arg-type]
            except ValueError:
                bad_rejected += 1
        j1, a1 = led.reserve("d1", split_k=4, payload_hash="sha256:aaa")
        retry_ok = (led.reserve("d1", split_k=4, payload_hash="sha256:aaa") == (j1, a1))
        conflict_rejected = False
        try:
            led.reserve("d1", split_k=4, payload_hash="sha256:bbb")
        except ValueError:
            conflict_rejected = True
    out = {"bad_split_rejected": bad_rejected, "bad_split_total": 5, "retry_ok": retry_ok, "conflict_rejected": conflict_rejected}
    print(f"  Q3 bad_split={bad_rejected}/5 | retry_ok={retry_ok} | conflict_rejected={conflict_rejected}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Frequency change WITH vs WITHOUT phase reset at boundary
# ---------------------------------------------------------------------------
def run_q4_phase_continuity() -> Dict[str, Any]:
    n_seeds, phase_len, n_hot, n_rare, delay = 60, 1500, 50, 50, 100
    n_facts, n_bins = n_hot + n_rare, 16
    disc = math.exp(-1.0 / 250.0)
    transitions = (("250->stable", 250, 100_000), ("stable->250", 100_000, 250), ("750->250", 750, 250), ("250->750", 250, 750))
    out: Dict[str, Any] = {}

    for label, p1, p2 in transitions:
        row: Dict[str, Any] = {}
        for cont_phase in (False, True):
            eh_p2 = []
            for s in range(n_seeds):
                g = np.random.default_rng(110400 + s)
                rel0 = np.zeros(n_facts, dtype=bool)
                rel0[: n_hot // 2] = True
                rel0[n_hot : n_hot + n_rare // 2] = True
                last_z = np.full(n_facts, 0.5, dtype=np.float64)
                last_t = np.full(n_facts, -1, dtype=np.int64)
                b_sum = np.zeros(n_bins, dtype=np.float64)
                b_cnt = np.zeros(n_bins, dtype=np.float64)
                scores = np.zeros(3, dtype=np.float64)
                pending: deque[Tuple[int, int, int, float, int, float, np.ndarray]] = deque()
                hot_e2: List[float] = []
                phase_end_state = ((phase_len - 1) // p1) % 2

                for t in range(2 * phase_len):
                    scores *= disc; b_sum *= disc; b_cnt *= disc
                    if t < phase_len:
                        flips = (t // p1) % 2
                    else:
                        t_rel = t - phase_len
                        flips = ((t_rel // p2) % 2) ^ (phase_end_state if cont_phase else 0)
                    rel_now = (~rel0) if flips else rel0
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_t, obs_z, p_bin, z_old, ex_p = pending.popleft()
                        if p_bin >= 0:
                            b_sum[p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                            b_cnt[p_bin] += 1.0
                            scores -= (ex_p - obs_z) ** 2
                            scores -= np.max(scores)
                        last_z[p_fid] = obs_z; last_t[p_fid] = p_t
                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = 1.0 if rel_now[fid] else 0.0
                    age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                    b = min(age // 100, n_bins - 1) if age >= 0 else -1
                    if b < 0: w_s = w_d = 0.5
                    else:
                        w_s = 0.5 + (last_z[fid] - 0.5) * (b_sum[b] / (8.0 + b_cnt[b]))
                        w_d = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                    ex = np.array([w_s, w_d, 0.5])
                    pw = np.exp(np.clip(scores, -30.0, 0.0)); pw /= np.sum(pw)
                    w = float(np.dot(pw, ex))
                    if t >= phase_len and not is_rare:
                        hot_e2.append((w - truth) ** 2)
                    if g.random() < 0.25:
                        pending.append((t + delay, fid, t, truth, b, float(last_z[fid]), ex))
                eh_p2.append(float(np.mean(hot_e2)))
            row["continuous" if cont_phase else "reset"] = float(np.mean(eh_p2))
        out[label] = row
        print(f"  Q4 {label:12s} | reset={row['reset']:.5f} | continuous={row['continuous']:.5f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round110_review_62e0346",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_unequal_probe_batches": run_q1_unequal_probe_batches(),
        "Q2_shift_transient": run_q2_shift_transient(),
        "Q3_ledger_binding": run_q3_ledger_binding(),
        "Q4_phase_continuity": run_q4_phase_continuity(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
