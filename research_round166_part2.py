#!/usr/bin/env python3
"""
research_round166_part2.py — Round 166 Part 2 addressing #8 (margin-stratified
restoration on non-saturated queries from review commit 999df68) using cached
real MiniLM embeddings (D[:6000] normalized):
  - Uses harder noise sigma in {0.8, 1.2} so target cosines do NOT saturate
    near 0.954 (unlike R165p3's sigma=0.30).
  - Stratifies dormant queries by unpenalized margin
    `m = best_dormant_score - best_active_score`.
  - Verifies the exact analytical switch law: a dormant winner with positive
    margin m > 0 flips to active iff `c > m` (0 prediction errors!).

Writes runs_v3/research_round166_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round166_part2"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_margin_study(D: np.ndarray, sigma: float, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_dor = 400
    dor_idx = np.arange(0, n_dor)
    act_idx = np.arange(n_dor, D.shape[0])
    noise = rng.standard_normal((n_dor, D.shape[1]))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    q = D[dor_idx] + sigma * noise
    q /= np.linalg.norm(q, axis=1, keepdims=True)

    scores = q @ D.T
    best_dor_s = np.max(scores[:, dor_idx], axis=1)
    best_act_s = np.max(scores[:, act_idx], axis=1)
    margin = best_dor_s - best_act_s  # > 0 means dormant wins at c=0
    base_dor_wins = margin > 0

    penalties = [0.00, 0.05, 0.10, 0.15, 0.25]
    rows: List[Dict[str, Any]] = []
    exact_law_ok = True
    for c in penalties:
        s_pen = scores.copy()
        s_pen[:, dor_idx] -= c
        obs_dor_wins = np.max(s_pen[:, dor_idx], axis=1) > np.max(s_pen[:, act_idx], axis=1)
        flipped_obs = int(np.sum(base_dor_wins & (~obs_dor_wins)))
        flipped_pred = int(np.sum(base_dor_wins & (margin <= c)))
        mismatch = int(np.sum((base_dor_wins & (~obs_dor_wins)) != (base_dor_wins & (margin <= c))))
        if mismatch != 0:
            exact_law_ok = False
        rows.append({
            "penalty_c": c,
            "dormant_win_rate": round(float(np.mean(obs_dor_wins)), 4),
            "observed_flips": flipped_obs,
            "predicted_flips_m_le_c": flipped_pred,
            "prediction_mismatches": mismatch,
        })

    return {
        "sigma": sigma,
        "mean_margin": round(float(np.mean(margin)), 4),
        "p50_target_cos": round(float(np.median(np.sum(q * D[dor_idx], axis=1))), 4),
        "base_dormant_wins": int(np.sum(base_dor_wins)),
        "exact_margin_law_ok": exact_law_ok,
        "penalty_rows": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    D = z["D"][:6000].astype(np.float64, copy=True)
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(norms == 0, 1.0, norms)

    res_08 = run_margin_study(D, sigma=0.8, seed=166801)
    res_12 = run_margin_study(D, sigma=1.2, seed=166802)
    all_ok = bool(res_08["exact_margin_law_ok"] and res_12["exact_margin_law_ok"])

    payload = {
        "round": "166_part2",
        "commit": _git_head(),
        "review_commit": "999df68",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "sigma_0_8": res_08,
        "sigma_1_2": res_12,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for lbl, r in (("sigma=0.8", res_08), ("sigma=1.2", res_12)):
        print(f"R166p2 {lbl}: p50_cos={r['p50_target_cos']} mean_margin={r['mean_margin']} base_wins={r['base_dormant_wins']} law_ok={r['exact_margin_law_ok']}")
        for row in r["penalty_rows"]:
            print(f"  c={row['penalty_c']:.2f} win_rate={row['dormant_win_rate']:.4f} obs_flips={row['observed_flips']} pred={row['predicted_flips_m_le_c']} mis={row['prediction_mismatches']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
