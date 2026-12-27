#!/usr/bin/env python3
"""
research_round130_part3.py — Deepening Round 130 #5 (early-futility stop rule)
from review commit 60fe2a0:
  - Stress-test the frozen futility rule (stage-1 e1 mean < 0.05) across
    varying correlations rho in {0.00, 0.25, 0.50, 0.75} at weak useful signal
    beta = 0.40 and break-even beta = 0.15 (500 trials/cell), reporting power,
    false-accept rate, early-stop rate, and batch savings vs plain staged.

Writes runs_v3/research_round130_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import verify_probe_only_interval_bound

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round130_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = 1.6448536269514722
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return min(1.0, center + half)


def run_futility_across_rho() -> Dict[str, Any]:
    rep = 2
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    alpha_p = 0.025
    fut_thr = 0.05
    n_trials = 500
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)

    rows = []
    all_be_ok = True
    for rho in (0.00, 0.25, 0.50, 0.75):
        for beta in (0.15, 0.40):
            rng = np.random.default_rng(130800 + int(rho * 100) + int(beta * 100))
            st_acc = fu_acc = fu_stop = b_st = b_fu = 0
            for _ in range(n_trials):
                b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(32 * rep, 4))
                X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
                bids_all = np.repeat(np.arange(32), rep)
                Y_all = beta * X_all + b_n[bids_all] + w_n

                used_st = stages[0]
                got_st = False
                for B, wt in zip(stages, weights):
                    used_st = B
                    ds, _, _, _ = verify_probe_only_interval_bound(
                        x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                        alpha=alpha_p * wt, max_evals=200, two_sided_bound=True,
                    )
                    if ds == "accept":
                        got_st = True
                        break
                st_acc += int(got_st)
                b_st += used_st

                mask1 = X_all[: 8 * rep, 0] > 0.5
                est_b1 = float(np.mean(Y_all[: 8 * rep][mask1, 0]))
                used_fu = stages[0]
                got_fu = False
                for s_idx, (B, wt) in enumerate(zip(stages, weights), start=1):
                    used_fu = B
                    df, _, _, _ = verify_probe_only_interval_bound(
                        x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                        alpha=alpha_p * wt, max_evals=200, two_sided_bound=True,
                    )
                    if df == "accept":
                        got_fu = True
                        break
                    if s_idx == 1 and est_b1 < fut_thr:
                        fu_stop += 1
                        break
                fu_acc += int(got_fu)
                b_fu += used_fu
            u95 = _wilson_upper_95(fu_acc, n_trials)
            if beta == 0.15 and u95 > 0.05:
                all_be_ok = False
            row = {
                "rho": rho, "beta": beta,
                "staged_rate": st_acc / n_trials, "futility_rate": fu_acc / n_trials,
                "power_diff_pp": round(100.0 * (fu_acc - st_acc) / n_trials, 2),
                "futility_u95": float(u95),
                "staged_mean_B": b_st / n_trials, "futility_mean_B": b_fu / n_trials,
                "batch_savings_pct": round(100.0 * (1.0 - b_fu / b_st), 2),
                "early_stop_rate": fu_stop / n_trials,
            }
            rows.append(row)
            print(
                f"  #5 rho={rho:.2f} beta={beta:.2f} | st={row['staged_rate']:.3f} ({row['staged_mean_B']:.1f}B) "
                f"fut={row['futility_rate']:.3f} ({row['futility_mean_B']:.1f}B, save={row['batch_savings_pct']:.1f}%, diff={row['power_diff_pp']:+.2f}pp)",
                flush=True,
            )
    return {"futility_beta_thr": fut_thr, "n_trials_per_cell": n_trials, "rows": rows, "all_breakeven_u95_le_05": bool(all_be_ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round130_part3_review_60fe2a0",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_5_futility_across_rho": run_futility_across_rho(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
