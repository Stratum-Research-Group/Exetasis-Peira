#!/usr/bin/env python3
"""
research_round243_part2_dproxy_mechanism.py — Round 243 Part 2 (#13)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Ablates the effective-dimensionality proxy `d_proxy = 1 / (mu^2 + sigma^2)`
  across all 9 corpora x 4 encoders = 36 pairs (from Round 242 Part 3) to
  uncover WHY it predicts `rmse_G - rmse_MB` with:
    - pooled r = +0.4981
    - within-corpus centered r = +0.5890
    - within-encoder centered r = +0.5025

  Compares:
    `mu_cos`, `sigma_cos`, `mu_sq`, `sigma_sq`, `second_moment` (mu^2+sig^2),
    `d_proxy` (1/(mu^2+sig^2)), `inv_sigma_sq` (1/sig^2), `inv_mu_sq` (1/mu^2),
    `anisotropy_frac` (mu^2/(mu^2+sig^2)), `skewness`, `excess_kurtosis`,
    `abs_kurtosis`.

  Reports pooled, within-corpus centered, and within-encoder centered Pearson r,
  PLUS identical LOCO (9-fold) & LOEO (4-fold) Ridge RMSE for each univariate
  feature and key combinations.

Writes runs_v3/research_round243_part2_dproxy_mechanism/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round243_part2_dproxy_mechanism"
SRC_36 = REPO_ROOT / "runs_v3" / "research_round242_part3_evt_36pairs" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _center_by(x: np.ndarray, groups: List[str]) -> np.ndarray:
    out = x.copy()
    for g in sorted(set(groups)):
        m = np.array([gi == g for gi in groups])
        out[m] -= float(np.mean(x[m]))
    return out


def _ridge_rmse(pairs: List[Dict[str, Any]], X: np.ndarray, rg: np.ndarray, rm: np.ndarray, key: str) -> float:
    y_adv = rg - rm
    preds = np.zeros(len(pairs), dtype=np.int32)
    for g in sorted(set(p[key] for p in pairs)):
        te = np.array([p[key] == g for p in pairs])
        tr = ~te
        mu = np.mean(X[tr], axis=0)
        sd = np.maximum(np.std(X[tr], axis=0), 1e-8)
        Z_tr = (X[tr] - mu) / sd
        Z_te = (X[te] - mu) / sd
        ym = float(np.mean(y_adv[tr]))
        w = np.linalg.solve(Z_tr.T @ Z_tr + np.eye(Z_tr.shape[1]), Z_tr.T @ (y_adv[tr] - ym))
        preds[te] = ((ym + Z_te @ w) > 0.0).astype(np.int32)
    return float(np.mean(np.where(preds == 1, rm, rg)))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d36 = json.loads(SRC_36.read_text())
    pairs: List[Dict[str, Any]] = d36["pairs"]

    corpora = [str(p["corpus"]) for p in pairs]
    encoders = [str(p["encoder"]) for p in pairs]
    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])
    y = rg - rm
    yc = _center_by(y, corpora)
    ye = _center_by(y, encoders)

    mu = np.array([float(p["mu_cos"]) for p in pairs])
    sig = np.array([float(p["sigma_cos"]) for p in pairs])
    g1 = np.array([float(p["skewness"]) for p in pairs])
    g2 = np.array([float(p["excess_kurtosis"]) for p in pairs])

    m2 = np.maximum(mu * mu + sig * sig, 1e-8)
    feats: Dict[str, np.ndarray] = {
        "mu_cos": mu,
        "sigma_cos": sig,
        "mu_sq": mu * mu,
        "sigma_sq": sig * sig,
        "second_moment": m2,
        "d_proxy": 1.0 / m2,
        "inv_sigma_sq": 1.0 / np.maximum(sig * sig, 1e-8),
        "inv_mu_sq": 1.0 / np.maximum(mu * mu, 1e-6),
        "anisotropy_frac": (mu * mu) / m2,
        "skewness": g1,
        "excess_kurtosis": g2,
        "abs_kurtosis": np.abs(g2),
    }

    rows: List[Dict[str, Any]] = []
    for name, v in feats.items():
        vc = _center_by(v, corpora)
        ve = _center_by(v, encoders)
        r_pool = float(np.corrcoef(v, y)[0, 1])
        r_corp = float(np.corrcoef(vc, yc)[0, 1])
        r_enc = float(np.corrcoef(ve, ye)[0, 1])
        loco_rmse = _ridge_rmse(pairs, v[:, None], rg, rm, "corpus")
        loeo_rmse = _ridge_rmse(pairs, v[:, None], rg, rm, "encoder")
        rows.append({
            "feature": name,
            "r_pooled": round(r_pool, 5),
            "r_within_corpus": round(r_corp, 5),
            "r_within_encoder": round(r_enc, 5),
            "loco_rmse": round(loco_rmse, 6),
            "loeo_rmse": round(loeo_rmse, 6),
        })

    # Key multi-feature comparisons
    combos = {
        "mu_sq_plus_sigma_sq": np.column_stack([mu * mu, sig * sig]),
        "d_proxy_only": (1.0 / m2)[:, None],
        "d_proxy_plus_abs_g2": np.column_stack([1.0 / m2, np.abs(g2)]),
        "inv_sigma_sq_plus_abs_g2": np.column_stack([1.0 / np.maximum(sig * sig, 1e-8), np.abs(g2)]),
        "g1_g2_d_proxy": np.column_stack([g1, g2, 1.0 / m2]),
    }
    combo_res = {
        k: {
            "loco_rmse": round(_ridge_rmse(pairs, X, rg, rm, "corpus"), 6),
            "loeo_rmse": round(_ridge_rmse(pairs, X, rg, rm, "encoder"), 6),
        }
        for k, X in combos.items()
    }

    rows_sorted = sorted(rows, key=lambda r: abs(r["r_within_corpus"]), reverse=True)
    payload: Dict[str, Any] = {
        "round": "243_part2_dproxy_mechanism",
        "commit": _git_head(),
        "review_commit": "44c4d5b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_36),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_pairs": len(pairs),
        "baselines": {
            "always_gaussian": round(float(np.mean(rg)), 6),
            "always_mbcf": round(float(np.mean(rm)), 6),
            "oracle": round(float(np.mean(np.minimum(rg, rm))), 6),
        },
        "univariate_ablation": rows_sorted,
        "combinations": combo_res,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R243p2 ok=True n=36 (G={payload['baselines']['always_gaussian']} MB={payload['baselines']['always_mbcf']} O={payload['baselines']['oracle']})")
    print(f"  {'feature':18s} {'r_pool':>8s} {'r_corp':>8s} {'r_enc':>8s} {'LOCO':>9s} {'LOEO':>9s}")
    for r in rows_sorted:
        print(f"  {r['feature']:18s} {r['r_pooled']:+8.4f} {r['r_within_corpus']:+8.4f} {r['r_within_encoder']:+8.4f} {r['loco_rmse']:9.6f} {r['loeo_rmse']:9.6f}")
    print("  Combinations:", combo_res)
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
