#!/usr/bin/env python3
"""
research_round230_part2_pop_law.py — Round 230 Part 2 (#13 Experiment A & C)
referencing frozen `round230_worker.py` (`6dd6404fe796...`):
  Tests the exact population-size sensitivity of semantic interference across
  N in {250, 500, 750, 1000, 1500, 2000, 5000} with 30 independent pairs per N:
    - Measures E[M_N], std(M_N), within-slice nn_cos_mean, and
      Pearson r(nn_cos_mean, M_N) at EACH N (directly testing Round 229's
      N=1,500 vs N=750 question!).
    - Fits population-size extreme-value law E[M_N] = a + b * log(N) on
      N <= 2000 and evaluates out-of-sample prediction at held-out N = 5000!

Writes runs_v3/research_round230_part2_pop_law/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round230_part2_pop_law"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x); yc = y - np.mean(y)
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return float(np.dot(xc, yc) / denom) if denom > 0.0 else 0.0


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)  # 100k x 384
    total = D.shape[0]
    rng = np.random.default_rng(23013)

    Ns = [250, 500, 750, 1000, 1500, 2000, 5000]
    reps = 30
    q_sample = 128  # fixed query count per pair so runtime stays fast & variance comparable
    rows: List[Dict[str, Any]] = []

    for N in Ns:
        nn_list = np.empty(reps, dtype=np.float64)
        mn_list = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            idx = rng.choice(total, size=2 * N, replace=False)
            A = D[idx[:N]]
            B = D[idx[N:]]
            q_sub = A[:q_sample]
            # Within-population NN cosine (exclude self)
            S_in = q_sub @ A.T
            S_in[np.arange(q_sample), np.arange(q_sample)] = -2.0
            nn_list[r] = float(np.mean(np.max(S_in, axis=1)))
            # Cross-population max cosine M_N
            S_cr = q_sub @ B.T
            mn_list[r] = float(np.mean(np.max(S_cr, axis=1)))
        corr = _pearson(nn_list, mn_list)
        row = {
            "N": N,
            "reps": reps,
            "log_N": round(math.log(N), 5),
            "mean_M_N": round(float(np.mean(mn_list)), 6),
            "std_M_N": round(float(np.std(mn_list)), 6),
            "mean_nn_cos": round(float(np.mean(nn_list)), 6),
            "std_nn_cos": round(float(np.std(nn_list)), 6),
            "pearson_nn_vs_M_N": round(corr, 5),
        }
        rows.append(row)
        print(
            f"[#13A] N={N:>4d} mean_M_N={row['mean_M_N']:.5f} (std={row['std_M_N']:.5f}) "
            f"mean_nn={row['mean_nn_cos']:.5f} r(nn,M_N)={row['pearson_nn_vs_M_N']:+.4f}",
            flush=True,
        )

    # Fit E[M_N] = a + b * log(N) on N <= 2000; test extrapolation at held-out N = 5000!
    log_tr = np.array([math.log(r["N"]) for r in rows[:-1]], dtype=np.float64)
    y_tr = np.array([r["mean_M_N"] for r in rows[:-1]], dtype=np.float64)
    slope, intercept = np.polyfit(log_tr, y_tr, 1)
    y_hat_tr = slope * log_tr + intercept
    ss_res = float(np.sum((y_tr - y_hat_tr) ** 2))
    ss_tot = float(np.sum((y_tr - np.mean(y_tr)) ** 2))
    r2_fit = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    pred_5000 = float(slope * math.log(5000) + intercept)
    actual_5000 = float(rows[-1]["mean_M_N"])
    err_5000 = abs(pred_5000 - actual_5000)

    payload: Dict[str, Any] = {
        "round": "230_part2_pop_law",
        "commit": _git_head(),
        "review_commit": "b23edc5",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round230_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "q_sample_per_pair": q_sample,
        "by_N": rows,
        "log_N_law": {
            "slope_b": round(float(slope), 6),
            "intercept_a": round(float(intercept), 6),
            "train_r2_N_le_2000": round(r2_fit, 6),
            "pred_mean_M_5000": round(pred_5000, 6),
            "actual_mean_M_5000": round(actual_5000, 6),
            "abs_err_5000": round(err_5000, 6),
            "rel_err_5000_pct": round(err_5000 / actual_5000 * 100.0, 3),
        },
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R230p2 ok=True logN_R2={r2_fit:.6f} pred_5k={pred_5000:.5f} actual_5k={actual_5000:.5f} err={err_5000:.5f} ({payload['log_N_law']['rel_err_5000_pct']}%)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
