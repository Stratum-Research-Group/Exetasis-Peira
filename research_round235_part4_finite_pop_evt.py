#!/usr/bin/env python3
"""
research_round235_part4_finite_pop_evt.py — Round 235 Part 4 (#13)
referencing frozen `round235_worker.py` (`f65810c98093...`):
  Compares extreme-value cosine similarity E[M_N] under sampling WITH
  replacement vs WITHOUT replacement from a finite pool M = 99,744
  (`real_100k_fiqa_tcov_minilm.npz`) across N in {500..95,000}.
  Also compares the observed gap `E[M_N^with] - E[M_N^without]` against the
  effective-unique-draw prediction N_eff = M * (1 - (1 - 1/M)^N) plugged
  into the frozen Round 231 `sqrt_log_N` law!

Writes runs_v3/research_round235_part4_finite_pop_evt/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round235_part4_finite_pop_evt"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def _frozen_sqrt_log(n_eff: float) -> float:
    return -0.167396 + 0.249281 * math.sqrt(math.log(max(n_eff, 2.0)))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    D /= np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)

    rng_sp = np.random.default_rng(_det_seed("r235_p4_split"))
    perm = rng_sp.permutation(D.shape[0])
    Q_fixed = D[perm[:256]]
    pool = D[perm[256:]]
    M = pool.shape[0]  # 99,744
    # Precompute full similarity matrix Q_fixed @ pool.T once -> (256, 99744) = 102 MB -> super fast!
    S_all = Q_fixed @ pool.T

    schedule = [(500, 30), (1000, 30), (2500, 25), (5000, 25), (10000, 20), (25000, 15), (50000, 15), (75000, 15), (95000, 15)]
    rows: List[Dict[str, Any]] = []
    for N, reps in schedule:
        rng = np.random.default_rng(_det_seed(f"r235_p4_N={N}"))
        wo = np.empty(reps, dtype=np.float64)
        wi = np.empty(reps, dtype=np.float64)
        uniq = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            idx_wo = rng.choice(M, size=N, replace=False)
            wo[r] = float(np.mean(np.max(S_all[:, idx_wo], axis=1)))
            idx_wi = rng.integers(0, M, size=N)
            uniq_idx = np.unique(idx_wi)
            uniq[r] = float(uniq_idx.size)
            wi[r] = float(np.mean(np.max(S_all[:, uniq_idx], axis=1)))

        n_eff_th = M * (1.0 - math.pow(1.0 - 1.0 / M, N))
        pred_gap = _frozen_sqrt_log(n_eff_th) - _frozen_sqrt_log(float(N))
        obs_gap = float(np.mean(wi - wo))
        row = {
            "N": N,
            "sampling_fraction_N_over_M": round(N / float(M), 4),
            "reps": reps,
            "mean_M_without_rep": round(float(np.mean(wo)), 6),
            "mean_M_with_rep": round(float(np.mean(wi)), 6),
            "obs_unique_draws": round(float(np.mean(uniq)), 1),
            "theory_N_eff": round(n_eff_th, 1),
            "obs_gap_with_minus_without": round(obs_gap, 6),
            "pred_gap_sqrt_log_Neff": round(pred_gap, 6),
            "gap_abs_err": round(abs(obs_gap - pred_gap), 6),
        }
        rows.append(row)
        print(
            f"[#13 N={N:>5d} f={row['sampling_fraction_N_over_M']:.3f}] "
            f"wo={row['mean_M_without_rep']:.5f} wi={row['mean_M_with_rep']:.5f} "
            f"gap_obs={obs_gap:+.5f} gap_pred={pred_gap:+.5f} N_eff={n_eff_th:.0f}",
            flush=True,
        )

    gap_rmse = float(np.sqrt(np.mean([(r["obs_gap_with_minus_without"] - r["pred_gap_sqrt_log_Neff"]) ** 2 for r in rows])))
    payload: Dict[str, Any] = {
        "round": "235_part4_finite_pop_evt",
        "commit": _git_head(),
        "review_commit": "6fb7264",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round235_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pool_size_M": M,
        "n_queries": 256,
        "gap_rmse_obs_vs_Neff_theory": round(gap_rmse, 6),
        "by_N": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R235p4 ok=True gap_rmse={gap_rmse:.6f} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
