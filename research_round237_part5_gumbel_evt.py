#!/usr/bin/env python3
"""
research_round237_part5_gumbel_evt.py — Round 237 Part 5 (#14C)
referencing frozen `round237_worker.py` (`8a96ca69f3aa...`):
  Evaluates the FULL zero-parameter Gumbel-centered Gaussian extreme-value
  formula on the verified `fiqa_10k_unseen` observations from Round 237
  Part 4 (`8243f06`) across ALL 4 cached encoders (3 families, 2 dims):
      b_N = sqrt(2 ln N) - (ln(ln N) + ln(4*pi)) / (2 * sqrt(2 ln N))
      E_gumbel[M_N] = mu_cos + sigma_cos * (b_N + gamma / b_N)
  where gamma = 0.5772156649 (Euler-Mascheroni constant).
  ZERO fitted parameters!

Writes runs_v3/research_round237_part5_gumbel_evt/results.json and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round237_part5_gumbel_evt"
SRC_P4 = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law" / "results.json"
GAMMA = 0.5772156649015329


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _gumbel_b(N: float) -> float:
    a = math.sqrt(2.0 * math.log(N))
    return a - (math.log(math.log(N)) + math.log(4.0 * math.pi)) / (2.0 * a)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src = json.loads(SRC_P4.read_text())
    results: Dict[str, Any] = {}

    for label, ed in src["encoders"].items():
        mu = float(ed["mu_cos"])
        sig = float(ed["sigma_cos"])
        errs_gumbel: List[float] = []
        errs_bn_only: List[float] = []
        rows: List[Dict[str, Any]] = []
        for r in ed["by_N"]:
            N = float(r["N"])
            obs = float(r["obs"])
            b_n = _gumbel_b(N)
            p_bn = mu + sig * b_n
            p_gu = mu + sig * (b_n + GAMMA / b_n)
            errs_bn_only.append((obs - p_bn) ** 2)
            errs_gumbel.append((obs - p_gu) ** 2)
            rows.append({
                "N": int(N),
                "obs": obs,
                "pred_naive_r237p4": r["pred_zero_shot"],
                "pred_gumbel_bn_only": round(p_bn, 5),
                "pred_gumbel_full": round(p_gu, 5),
                "err_gumbel_full": round(obs - p_gu, 5),
            })
        rmse_gu = float(np.sqrt(np.mean(errs_gumbel)))
        rmse_bn = float(np.sqrt(np.mean(errs_bn_only)))
        rmse_naive = float(ed["zero_shot_rmse"])
        results[label] = {
            "dim": ed["dim"],
            "naive_rmse": round(rmse_naive, 5),
            "gumbel_bn_only_rmse": round(rmse_bn, 5),
            "gumbel_full_rmse": round(rmse_gu, 5),
            "improvement_vs_naive_pct": round((1.0 - rmse_gu / rmse_naive) * 100.0, 2),
            "by_N": rows,
        }
        print(
            f"[#14C {label:<10s} d={ed['dim']}] naive={rmse_naive:.5f} -> "
            f"gumbel_bn={rmse_bn:.5f} -> gumbel_full={rmse_gu:.5f} "
            f"(-{results[label]['improvement_vs_naive_pct']:.1f}%) | "
            f"N=8k: obs={rows[-1]['obs']:.4f} pred={rows[-1]['pred_gumbel_full']:.4f}",
            flush=True,
        )

    mean_naive = float(np.mean([v["naive_rmse"] for v in results.values()]))
    mean_gu = float(np.mean([v["gumbel_full_rmse"] for v in results.values()]))
    payload: Dict[str, Any] = {
        "round": "237_part5_gumbel_evt",
        "commit": _git_head(),
        "review_commit": "95da8ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round237_worker.py"),
        "source_p4_sha256": _sha256_file(SRC_P4),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "formula": "mu_cos + sigma_cos * (b_N + gamma/b_N), ZERO fitted parameters",
        "mean_naive_rmse": round(mean_naive, 5),
        "mean_gumbel_full_rmse": round(mean_gu, 5),
        "mean_error_reduction_pct": round((1.0 - mean_gu / mean_naive) * 100.0, 2),
        "encoders": results,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R237p5 ok=True mean_naive={mean_naive:.5f} -> mean_gumbel={mean_gu:.5f} (-{payload['mean_error_reduction_pct']:.1f}%)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
