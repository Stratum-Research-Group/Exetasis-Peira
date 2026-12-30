#!/usr/bin/env python3
"""
research_round236_part4_slope_recalib.py — Round 236 Part 4 (#14)
referencing frozen `round236_worker.py` (`37e5632909b3...`):
  Directly answers review 1d13d69 #14 using the verified 4-encoder
  `scidocs_10k_unseen` measurements from Round 235 Part 2 (`ce981ea`):
    Compares 3 extrapolation regimes on held-out N in {5000, 8000}
    (all calibrated on N <= 2,000 only):
      1. Frozen R231 (a=-0.167396, b=0.249281)
      2. Intercept-only recalibration (frozen slope b=0.249281, fit a_enc)
      3. Full refit (fit both a_enc and b_enc per encoder)
  Tests whether embedding models share a universal slope b up to an
  additive anisotropy intercept, or require encoder-specific slopes.

Writes runs_v3/research_round236_part4_slope_recalib/results.json and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round236_part4_slope_recalib"
SRC_JSON = REPO_ROOT / "runs_v3" / "research_round235_part2_universal_scaling" / "results.json"
FROZEN_A = -0.167396
FROZEN_B = 0.249281


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _rmse(y: np.ndarray, yh: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = json.loads(SRC_JSON.read_text())
    out: Dict[str, Any] = {}

    for label, ed in src["encoders"].items():
        rows = ed["by_N"]
        N = np.array([r["N"] for r in rows], dtype=np.float64)
        y = np.array([r["mean_M_N"] for r in rows], dtype=np.float64)
        x = np.sqrt(np.log(N))
        tr = N <= 2000.0
        te = ~tr

        # 1. Frozen R231
        rmse_frz = _rmse(y[te], FROZEN_A + FROZEN_B * x[te])

        # 2. Intercept-only recalibration (frozen slope b=0.249281)
        a_inc = float(np.mean(y[tr] - FROZEN_B * x[tr]))
        rmse_inc = _rmse(y[te], a_inc + FROZEN_B * x[te])

        # 3. Full refit (fit both a and b)
        b_ref, a_ref = np.polyfit(x[tr], y[tr], 1)
        rmse_ref = _rmse(y[te], float(a_ref) + float(b_ref) * x[te])

        out[label] = {
            "dim": ed["dim"],
            "frozen_r231_rmse": round(rmse_frz, 6),
            "intercept_only_a": round(a_inc, 5),
            "intercept_only_rmse": round(rmse_inc, 6),
            "intercept_vs_frozen_reduction_pct": round((1.0 - rmse_inc / rmse_frz) * 100.0, 2),
            "full_refit_a": round(float(a_ref), 5),
            "full_refit_b": round(float(b_ref), 5),
            "full_refit_rmse": round(rmse_ref, 6),
            "slope_ratio_vs_r231": round(float(b_ref) / FROZEN_B, 3),
        }
        print(
            f"[#14 {label:<10s} d={ed['dim']}] frz={rmse_frz:.5f} -> inc_only={rmse_inc:.5f} "
            f"(-{out[label]['intercept_vs_frozen_reduction_pct']:.1f}%) -> refit={rmse_ref:.5f} "
            f"(b={float(b_ref):.4f}, ratio={out[label]['slope_ratio_vs_r231']:.2f}x)",
            flush=True,
        )

    payload: Dict[str, Any] = {
        "round": "236_part4_slope_recalib",
        "commit": _git_head(),
        "review_commit": "1d13d69",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round236_worker.py"),
        "source_results_sha256": _sha256_file(SRC_JSON),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "frozen_r231_params": {"a": FROZEN_A, "b": FROZEN_B},
        "encoders": out,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R236p4 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
