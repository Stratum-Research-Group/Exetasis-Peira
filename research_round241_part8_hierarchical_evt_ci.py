#!/usr/bin/env python3
"""
research_round241_part8_hierarchical_evt_ci.py — Round 241 Part 8 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Dependency-aware hierarchical (cluster) bootstrap 95% CIs across the
  5-corpus, 20-pair EVT dataset (`runs_v3/research_round241_part6_evt_20pairs/results.json`):
    - Accounts for within-corpus and within-encoder dependence by resampling
      ENTIRE corpora (5 clusters) and ENTIRE encoders (4 clusters) in
      addition to naive pair-level bootstrap (10,000 resamples each).
    - Reports paired Δ RMSE (negative = better!) for:
        1. `always_mbcf - always_gaussian`
        2. `loco_ridge_g1_g2_effd - always_gaussian`
        3. `loco_ridge_g1_g2_effd - always_mbcf`
        4. `loeo_ridge_g1_g2_effd - always_gaussian`
        5. `loeo_ridge_g1_g2_effd - always_mbcf`

Writes runs_v3/research_round241_part8_hierarchical_evt_ci/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part8_hierarchical_evt_ci"
SRC_P6 = REPO_ROOT / "runs_v3" / "research_round241_part6_evt_20pairs" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ridge_oof(pairs: List[Dict[str, Any]], X: np.ndarray, y_adv: np.ndarray, group_key: str) -> np.ndarray:
    groups = sorted(set(p[group_key] for p in pairs))
    preds = np.zeros(len(pairs), dtype=np.int32)
    for g in groups:
        te = np.array([p[group_key] == g for p in pairs])
        tr = ~te
        mu = np.mean(X[tr], axis=0)
        sd = np.maximum(np.std(X[tr], axis=0), 1e-8)
        Z_tr = (X[tr] - mu) / sd
        Z_te = (X[te] - mu) / sd
        ym = float(np.mean(y_adv[tr]))
        w = np.linalg.solve(Z_tr.T @ Z_tr + np.eye(Z_tr.shape[1]), Z_tr.T @ (y_adv[tr] - ym))
        preds[te] = ((ym + Z_te @ w) > 0.0).astype(np.int32)
    return preds


def _boot_ci(diff: np.ndarray, groups: List[str], seed: int, n_boot: int = 10000) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = diff.size
    # Naive pair-level bootstrap
    b_naive = np.array([float(np.mean(diff[rng.integers(0, n, size=n)])) for _ in range(n_boot)])
    # Cluster bootstrap over unique groups
    uniq = sorted(set(groups))
    g_idx = [np.array([i for i, g in enumerate(groups) if g == u], dtype=np.int32) for u in uniq]
    k = len(uniq)
    b_clust = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        idxs = np.concatenate([g_idx[int(p)] for p in pick])
        b_clust[b] = float(np.mean(diff[idxs]))
    return {
        "mean": round(float(np.mean(diff)), 6),
        "naive_ci95": [round(float(np.quantile(b_naive, 0.025)), 6), round(float(np.quantile(b_naive, 0.975)), 6)],
        "cluster_ci95": [round(float(np.quantile(b_clust, 0.025)), 6), round(float(np.quantile(b_clust, 0.975)), 6)],
        "n_clusters": k,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d6 = json.loads(SRC_P6.read_text())
    pairs: List[Dict[str, Any]] = d6["pairs"]

    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])
    y_adv = rg - rm
    mu = np.array([float(p["mu_cos"]) for p in pairs])
    sig = np.array([float(p["sigma_cos"]) for p in pairs])
    g1 = np.array([float(p["skewness"]) for p in pairs])
    g2 = np.array([float(p["excess_kurtosis"]) for p in pairs])
    eff_d = 1.0 / np.maximum(mu * mu + sig * sig, 1e-8)
    X = np.column_stack([g1, g2, eff_d])

    p_loco = _ridge_oof(pairs, X, y_adv, "corpus")
    p_loeo = _ridge_oof(pairs, X, y_adv, "encoder")
    r_loco = np.where(p_loco == 1, rm, rg)
    r_loeo = np.where(p_loeo == 1, rm, rg)

    corpora = [str(p["corpus"]) for p in pairs]
    encoders = [str(p["encoder"]) for p in pairs]

    contrasts = {
        "mbcf_minus_gaussian_by_corpus": _boot_ci(rm - rg, corpora, 241130),
        "mbcf_minus_gaussian_by_encoder": _boot_ci(rm - rg, encoders, 241131),
        "loco_ridge_minus_gaussian": _boot_ci(r_loco - rg, corpora, 241132),
        "loco_ridge_minus_mbcf": _boot_ci(r_loco - rm, corpora, 241133),
        "loeo_ridge_minus_gaussian": _boot_ci(r_loeo - rg, encoders, 241134),
        "loeo_ridge_minus_mbcf": _boot_ci(r_loeo - rm, encoders, 241135),
    }

    payload: Dict[str, Any] = {
        "round": "241_part8_hierarchical_evt_ci",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_P6),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_pairs": len(pairs),
        "n_boot": 10000,
        "contrasts": contrasts,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p8 ok=True elapsed={payload['elapsed_s']}s")
    for k, v in contrasts.items():
        print(f"  {k:32s} mean={v['mean']:+.6f} naive={v['naive_ci95']} cluster={v['cluster_ci95']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
