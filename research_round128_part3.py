#!/usr/bin/env python3
"""
research_round128_part3.py — Deepening Round 128 #1 and #6 from review c1cd9e1:
  - #1 Moving-base break-even check: 2,000 independent 5-step sessions where
        accepted writes actually advance base m -> m + delta, with every step's
        true signal set to the exact break-even beta = m + 0.15 relative to the
        current pre-write base (scoring each committed delta against its actual
        pre-write state).
  - #6 Adaptive batch-acquisition rule under fixed cumulative alpha budget:
        stage 1 uses B=8 (rep=2), stage 2 adds B=8 (total B=16), stage 3 adds
        B=16 (total B=32), spending alpha_s = 0.05 / (s*(s+1)) across stages.
        Validated on 1,000 fresh seeds at break-even beta=0.15 (false-accept
        control) and beneficial beta in {0.40, 0.50, 0.60} vs fixed B=8.

Writes runs_v3/research_round128_part3/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round128_part3"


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


def run_1_moving_base_breakeven() -> Dict[str, Any]:
    rng = np.random.default_rng(128301)
    n_sessions = 2000
    n_steps = 5
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    bids = np.repeat(np.arange(8), 2)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    rhos = (0.0, 0.25, 0.75)

    non_improving_sessions = 0
    total_commits = 0
    defers = 0
    for s in range(n_sessions):
        m = np.zeros(4, dtype=np.float64)
        bad_in_session = False
        for step in range(1, n_steps + 1):
            rho = rhos[(s + step) % len(rhos)]
            alpha_j = 0.05 / (step * (step + 1))
            # Exact break-even relative to ACTUAL pre-write base m:
            # Delta E = ||m + delta - beta||^2 - ||m - beta||^2 = 0 when beta = m + 0.5*delta
            beta_vec = m + 0.5 * delta
            b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(8, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(len(bids), 4))
            Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
            dec, _, _, _ = verify_probe_only_interval_bound(
                x_q, m, delta, X, Y, bids,
                alpha=alpha_j, max_evals=200, two_sided_bound=True,
            )
            if dec == "accept":
                dE = float(np.sum((m + delta - beta_vec) ** 2) - np.sum((m - beta_vec) ** 2))
                if dE >= -1e-12:
                    bad_in_session = True
                m = m + delta
                total_commits += 1
            elif dec == "defer":
                defers += 1
        if bad_in_session:
            non_improving_sessions += 1
    u95 = _wilson_upper_95(non_improving_sessions, n_sessions)
    ok = u95 <= 0.05
    print(f"  #1 moving-base 2k | bad={non_improving_sessions}/{n_sessions} ({non_improving_sessions/n_sessions:.4f}) u95={u95:.4f} commits={total_commits} ok={ok}", flush=True)
    return {
        "sessions": n_sessions,
        "steps_per_session": n_steps,
        "non_improving_sessions": non_improving_sessions,
        "rate": non_improving_sessions / n_sessions,
        "one_sided_95_upper": float(u95),
        "total_commits": total_commits,
        "defers": defers,
        "ok": bool(ok),
    }


def run_6_adaptive_acquisition() -> Dict[str, Any]:
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    rho = 0.25
    rep = 2
    stages = (8, 16, 32)  # cumulative independent batches
    stage_alphas = tuple(0.05 / (s * (s + 1)) for s in range(1, len(stages) + 1))
    n_trials = 1000

    out: Dict[str, Any] = {}
    for beta in (0.15, 0.40, 0.50, 0.60):
        rng = np.random.default_rng(128900 + int(beta * 100))
        acc_fixed8 = 0
        acc_adapt = 0
        tot_batches_used = 0
        for _ in range(n_trials):
            # Pre-generate 32 independent batches so stages reuse prefix consistently
            b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(32, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(32 * rep, 4))
            X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
            bids_all = np.repeat(np.arange(32), rep)
            Y_all = beta * X_all + b_n[bids_all] + w_n

            # Fixed B=8 at alpha=0.025 (same single-test budget as stage 1)
            dec_f8, _, _, _ = verify_probe_only_interval_bound(
                x_q, m0, delta, X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep],
                alpha=0.025, max_evals=200, two_sided_bound=True,
            )
            acc_fixed8 += int(dec_f8 == "accept")

            # Adaptive staged acquisition: 8 -> 16 -> 32 with alpha spending
            got = False
            used = stages[0]
            for B, a_s in zip(stages, stage_alphas):
                used = B
                dec, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                    alpha=a_s, max_evals=200, two_sided_bound=True,
                )
                if dec == "accept":
                    got = True
                    break
            acc_adapt += int(got)
            tot_batches_used += used

        u95_adapt = _wilson_upper_95(acc_adapt, n_trials)
        out[f"beta={beta:.2f}"] = {
            "trials": n_trials,
            "fixed_B8_rate": acc_fixed8 / n_trials,
            "adaptive_8_16_32_rate": acc_adapt / n_trials,
            "adaptive_one_sided_95_upper": float(u95_adapt),
            "mean_batches_used": tot_batches_used / n_trials,
        }
        print(
            f"  #6 adapt beta={beta:.2f} | fixed8={acc_fixed8/n_trials:.3f} "
            f"adapt={acc_adapt/n_trials:.3f} (u95={u95_adapt:.4f}, mean_B={tot_batches_used/n_trials:.1f})",
            flush=True,
        )
    ok = (
        out["beta=0.15"]["adaptive_one_sided_95_upper"] <= 0.05
        and out["beta=0.50"]["adaptive_8_16_32_rate"] > out["beta=0.50"]["fixed_B8_rate"]
    )
    return {"stage_batches": list(stages), "stage_alphas": list(stage_alphas), "results": out, "ok": bool(ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round128_part3_review_c1cd9e1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_moving_base_breakeven": run_1_moving_base_breakeven(),
        "item_6_adaptive_acquisition": run_6_adaptive_acquisition(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
