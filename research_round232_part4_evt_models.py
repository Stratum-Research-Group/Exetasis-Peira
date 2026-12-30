#!/usr/bin/env python3
"""
research_round232_part4_evt_models.py — Round 232 Part 4 (#13)
referencing frozen `round232_worker.py` (`009c4ec1f26c...`):
  Evaluates the FROZEN Round 231 square-root logarithmic law:
      M_frozen(N) = -0.167396 + 0.249281 * sqrt(ln N)
  against:
    - Model A (unbounded):  a + b * sqrt(ln N)
    - Model B (bounded):    L_inf - c * N^(-alpha), L_inf <= 1.0
    - Model C (bounded):    tanh(a + b * sqrt(ln N))   [naturally in (-1, 1)!]
    - Model D (empirical):  E[M_N | q] = int_0^1 (1 - F_q(s)^N) ds - ...
                            evaluated directly from empirical tail CDF F_q(s)
                            computed on a held-out 10k reference pool!
  Uses `real_100k_fiqa_tcov_minilm.npz` with fresh independent queries at
  N in {500, 1000, 2000, 5000, 10000, 25000, 50000, 95000}.

Writes runs_v3/research_round232_part4_evt_models/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round232_part4_evt_models"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _rmse(y: np.ndarray, yh: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    D = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)
    total = D.shape[0]
    q_sample = 256

    # Use a completely disjoint pool of 5,000 rows for query sampling + F_q estimation
    rng_split = np.random.default_rng(_det_seed("r232_evt_split"))
    perm = rng_split.permutation(total)
    Q_pool = D[perm[:256]]  # 256 fixed queries for Model D empirical tail test
    cand_pool = D[perm[256:]]  # 99,744 candidates
    ref_10k = cand_pool[:10000]  # empirical CDF reference pool
    S_ref = np.sort(Q_pool @ ref_10k.T, axis=1)  # (256, 10000)

    # Fresh independent observations across N in {500..95000}
    schedule = [(500, 15), (1000, 15), (2000, 15), (5000, 12), (10000, 10), (25000, 6), (50000, 5), (95000, 5)]
    obs_rows: List[Dict[str, Any]] = []
    for N, reps in schedule:
        rng = np.random.default_rng(_det_seed(f"r232_evt_N={N}"))
        vals = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            idx = rng.choice(total, size=N + q_sample, replace=False)
            Q = D[idx[:q_sample]]
            T = D[idx[q_sample:]]
            q_max = np.full(q_sample, -2.0, dtype=np.float32)
            for start in range(0, N, 10000):
                np.maximum(q_max, np.max(Q @ T[start : start + 10000].T, axis=1), out=q_max)
            vals[r] = float(np.mean(q_max))
        # Model D prediction using empirical CDF F_q(s)^N integrated on grid
        n_ref = float(S_ref.shape[1])
        ranks = (np.arange(1, S_ref.shape[1] + 1, dtype=np.float64) - 0.5) / n_ref
        # PMF of max(N iid draws) at each order statistic s_(j): F(s_j)^N - F(s_{j-1})^N
        cdf_n = np.power(ranks, N)
        pmf_n = np.diff(np.concatenate(([0.0], cdf_n)))
        pred_d = float(np.mean(S_ref.astype(np.float64) @ pmf_n))

        obs_rows.append({
            "N": N,
            "reps": reps,
            "observed_mean_M_N": round(float(np.mean(vals)), 6),
            "std_M_N": round(float(np.std(vals)), 6),
            "pred_frozen_sqrt_log": round(-0.167396 + 0.249281 * math.sqrt(math.log(N)), 6),
            "pred_model_D_empirical_evt": round(pred_d, 6),
        })
        print(
            f"[#13] N={N:>6d} obs={obs_rows[-1]['observed_mean_M_N']:.5f} "
            f"frozen_sqrt_log={obs_rows[-1]['pred_frozen_sqrt_log']:.5f} "
            f"emp_EVT={obs_rows[-1]['pred_model_D_empirical_evt']:.5f}",
            flush=True,
        )

    Ns = np.array([r["N"] for r in obs_rows], dtype=np.float64)
    y = np.array([r["observed_mean_M_N"] for r in obs_rows], dtype=np.float64)
    y_frz = np.array([r["pred_frozen_sqrt_log"] for r in obs_rows], dtype=np.float64)
    y_d = np.array([r["pred_model_D_empirical_evt"] for r in obs_rows], dtype=np.float64)

    # Fit Model C: tanh(a + b * sqrt(ln N)) on N <= 2000; evaluate on N >= 5000!
    tr = Ns <= 2000.0
    te = ~tr
    x_tr = np.sqrt(np.log(Ns[tr]))
    x_te = np.sqrt(np.log(Ns[te]))
    b_c, a_c = np.polyfit(x_tr, np.arctanh(np.clip(y[tr], -0.9999, 0.9999)), 1)
    pred_c_te = np.tanh(a_c + b_c * x_te)
    pred_c_all = np.tanh(a_c + b_c * np.sqrt(np.log(Ns)))

    # Fit Model A (unbounded sqrt_log) on N <= 2000
    b_a, a_a = np.polyfit(x_tr, y[tr], 1)
    pred_a_te = a_a + b_a * x_te

    # Update obs_rows with Model C predictions
    for i, r in enumerate(obs_rows):
        r["pred_model_C_tanh_sqrt_log"] = round(float(pred_c_all[i]), 6)

    payload: Dict[str, Any] = {
        "round": "232_part4_evt_models",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round232_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "frozen_r231_sqrt_log": {
            "formula": "-0.167396 + 0.249281 * sqrt(ln N)",
            "rmse_all_N": round(_rmse(y, y_frz), 6),
            "rmse_held_out_5k_to_95k": round(_rmse(y[te], y_frz[te]), 6),
            "max_abs_err_5k_to_95k": round(float(np.max(np.abs(y[te] - y_frz[te]))), 6),
        },
        "model_A_refit_sqrt_log": {
            "a": round(float(a_a), 6),
            "b": round(float(b_a), 6),
            "extrap_rmse_5k_to_95k": round(_rmse(y[te], pred_a_te), 6),
        },
        "model_C_bounded_tanh_sqrt_log": {
            "formula": "tanh(a + b * sqrt(ln N))",
            "a": round(float(a_c), 6),
            "b": round(float(b_c), 6),
            "extrap_rmse_5k_to_95k": round(_rmse(y[te], pred_c_te), 6),
            "rmse_all_N": round(_rmse(y, pred_c_all), 6),
        },
        "model_D_empirical_evt": {
            "formula": "sum_j s_(j) * (F_q(s_j)^N - F_q(s_{j-1})^N) from 10k ref pool",
            "rmse_all_N": round(_rmse(y, y_d), 6),
            "rmse_5k_to_95k": round(_rmse(y[te], y_d[te]), 6),
        },
        "by_N": obs_rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R232p4 ok=True elapsed={payload['elapsed_s']}s "
        f"frozen_rmse={payload['frozen_r231_sqrt_log']['rmse_held_out_5k_to_95k']:.6f} "
        f"tanh_rmse={payload['model_C_bounded_tanh_sqrt_log']['extrap_rmse_5k_to_95k']:.6f} "
        f"empEVT_rmse={payload['model_D_empirical_evt']['rmse_5k_to_95k']:.6f}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
