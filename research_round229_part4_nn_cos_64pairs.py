#!/usr/bin/env python3
"""
research_round229_part4_nn_cos_64pairs.py — Round 229 Part 4 (#13 replication)
referencing frozen `round229_worker.py` (`8d9f5a3812f5...`):
  Doubles the disjoint-pair sample size from 32 to 64 completely disjoint,
  globally shuffled pairs (128 x 750 = 96,000 real MiniLM docs; ZERO shared
  comparison docs; 32 train / 32 held-out) to test whether `nn_cos_mean`
  achieves statistically significant (`CI95_hi < 0.0`) out-of-sample MAE
  improvement over the constant training-mean baseline.

Writes runs_v3/research_round229_part4_nn_cos_64pairs/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round229_part4_nn_cos_64pairs"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)

    sz = 750
    n_pairs = 64  # 128 x 750 = 96,000 docs, ZERO shared comparison docs!
    rng = np.random.default_rng(2291364)
    perm = rng.permutation(n_pairs * 2 * sz)

    nn_feats = np.empty(n_pairs, dtype=np.float64)
    targets = np.empty(n_pairs, dtype=np.float64)
    for p in range(n_pairs):
        A = D[perm[(2 * p) * sz : (2 * p + 1) * sz]]
        B = D[perm[(2 * p + 1) * sz : (2 * p + 2) * sz]]
        S_in = A @ A.T
        np.fill_diagonal(S_in, -2.0)
        nn_feats[p] = float(np.mean(np.max(S_in, axis=1)))
        targets[p] = float(np.mean(np.max(A @ B.T, axis=1)))

    x_tr, x_te = nn_feats[:32], nn_feats[32:]
    y_tr, y_te = targets[:32], targets[32:]
    y_bar = float(np.mean(y_tr))
    err_base = np.abs(y_te - y_bar)
    mae_base = float(np.mean(err_base))
    ss_base = float(np.sum((y_te - y_bar) ** 2))

    sl, ic = np.polyfit(x_tr, y_tr, 1)
    y_hat = sl * x_te + ic
    err_nn = np.abs(y_te - y_hat)
    mae_nn = float(np.mean(err_nn))
    r2_oos = (1.0 - float(np.sum((y_te - y_hat) ** 2)) / ss_base) if ss_base > 0 else 0.0

    diffs = err_nn - err_base
    bs = rng.integers(0, len(diffs), size=(10_000, len(diffs)))
    bs_means = np.mean(diffs[bs], axis=1)
    ci_lo, ci_hi = float(np.percentile(bs_means, 2.5)), float(np.percentile(bs_means, 97.5))
    sig = bool(ci_hi < 0.0)

    payload: Dict[str, Any] = {
        "round": "229_part4_nn_cos_64pairs",
        "commit": _git_head(),
        "review_commit": "cf36a5a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round229_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_disjoint_pairs": n_pairs,
        "n_train": 32,
        "n_heldout": 32,
        "slice_size": sz,
        "fit_slope": round(float(sl), 6),
        "fit_intercept": round(float(ic), 6),
        "train_mean_baseline_mae": round(mae_base, 6),
        "nn_cos_mean_mae": round(mae_nn, 6),
        "mae_reduction_pct": round((mae_base - mae_nn) / mae_base * 100.0, 2),
        "oos_r2": round(r2_oos, 5),
        "delta_mae_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "sig_beats_baseline_p05": sig,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R229p4 ok=True elapsed={payload['elapsed_s']}s "
        f"mae_base={mae_base:.6f} mae_nn={mae_nn:.6f} (-{payload['mae_reduction_pct']}%) "
        f"oos_r2={r2_oos:.5f} ci95=[{ci_lo:.6f}, {ci_hi:.6f}] sig={sig}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
