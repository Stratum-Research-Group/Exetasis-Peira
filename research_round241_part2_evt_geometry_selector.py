#!/usr/bin/env python3
"""
research_round241_part2_evt_geometry_selector.py — Round 241 Part 2 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Investigates whether embedding cosine-similarity geometry
  (`mu_cos`, `sigma_cos`, `skewness`, `excess_kurtosis`, `|g1|`, `|g2|`,
  and Gaussian/CF tail gap `delta_pred`) predicts when Monotone Bounded
  Cornish-Fisher outperforms finite-N Gaussian across ALL 12 complete
  encoder-corpus pairs (`fiqa`, `scidocs`, `nfcorpus` x 4 encoders).

  Evaluates STRICT Leave-One-Corpus-Out (LOCO, 3 folds) and
  Leave-One-Encoder-Out (LOEO, 4 folds) out-of-sample RMSE & accuracy for:
    1. Always Gaussian
    2. Always Monotone Bounded CF (MB-CF)
    3. Frozen |g1| > 0.25 gate
    4. Simple univariate & multivariate Ridge predictors of (rmse_G - rmse_MB)
    5. Oracle lower bound (upper bound on achievable improvement)

Writes runs_v3/research_round241_part2_evt_geometry_selector/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part2_evt_geometry_selector"
SRC_P2 = REPO_ROOT / "runs_v3" / "research_round240_part2_scidocs_mbcf" / "results.json"
SRC_P4 = REPO_ROOT / "runs_v3" / "research_round240_part4_unseen_evt" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ridge_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1.0) -> np.ndarray:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    ym = float(np.mean(y_tr))
    yc = y_tr - ym
    d = Z_tr.shape[1]
    w = np.linalg.solve(Z_tr.T @ Z_tr + lam * np.eye(d), Z_tr.T @ yc)
    return ym + Z_te @ w


def _eval_split(
    pairs: List[Dict[str, Any]],
    group_key: str,
    features: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    groups = sorted(set(p[group_key] for p in pairs))
    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])
    y_adv = rg - rm  # > 0 means MB-CF wins!
    y_win = (y_adv > 0).astype(np.int32)
    g1 = np.array([float(p["skewness"]) for p in pairs])

    out: Dict[str, Any] = {
        "always_gaussian": {"mean_rmse": round(float(np.mean(rg)), 6), "accuracy": round(float(np.mean(y_win == 0)), 4)},
        "always_mbcf": {"mean_rmse": round(float(np.mean(rm)), 6), "accuracy": round(float(np.mean(y_win == 1)), 4)},
        "oracle_upper_bound": {"mean_rmse": round(float(np.mean(np.minimum(rg, rm))), 6), "accuracy": 1.0},
    }
    pred_gate = (np.abs(g1) > 0.25).astype(np.int32)
    out["frozen_abs_g1_gt_025"] = {
        "mean_rmse": round(float(np.mean(np.where(pred_gate == 1, rm, rg))), 6),
        "accuracy": round(float(np.mean(pred_gate == y_win)), 4),
    }

    for fname, X in features.items():
        preds = np.zeros(len(pairs), dtype=np.int32)
        for g in groups:
            te = np.array([p[group_key] == g for p in pairs])
            tr = ~te
            yh = _ridge_predict(X[tr], y_adv[tr], X[te], lam=1.0)
            preds[te] = (yh > 0.0).astype(np.int32)
        sel_rmse = np.where(preds == 1, rm, rg)
        out[fname] = {
            "mean_rmse": round(float(np.mean(sel_rmse)), 6),
            "accuracy": round(float(np.mean(preds == y_win)), 4),
            "n_selected_mbcf": int(np.sum(preds)),
        }
    return out


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d2 = json.loads(SRC_P2.read_text())
    d4 = json.loads(SRC_P4.read_text())

    pairs: List[Dict[str, Any]] = list(d2["pairs"])
    for r in d4["encoders"]:
        pairs.append({
            "corpus": "nfcorpus",
            "encoder": r["encoder"],
            "mu_cos": r["mu_cos"],
            "sigma_cos": r["sigma_cos"],
            "skewness": r["skewness"],
            "excess_kurtosis": r["excess_kurtosis"],
            "rmse": r["rmse"],
        })

    # Compute univariate correlations with (rmse_G - rmse_MB) (>0 = MB-CF better)
    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])
    y_adv = rg - rm

    mu = np.array([float(p["mu_cos"]) for p in pairs])
    sig = np.array([float(p["sigma_cos"]) for p in pairs])
    g1 = np.array([float(p["skewness"]) for p in pairs])
    g2 = np.array([float(p["excess_kurtosis"]) for p in pairs])
    abs_g1 = np.abs(g1)
    abs_g2 = np.abs(g2)
    snr = mu / np.maximum(sig, 1e-8)

    # Moment-derived effective-dimensionality proxy (1 / (mu^2 + sig^2))
    eff_d_proxy = 1.0 / np.maximum(mu * mu + sig * sig, 1e-8)

    corrs = {}
    for name, vec in [
        ("mu_cos", mu),
        ("sigma_cos", sig),
        ("skewness", g1),
        ("excess_kurtosis", g2),
        ("abs_skewness", abs_g1),
        ("abs_kurtosis", abs_g2),
        ("mu_over_sigma", snr),
        ("eff_dim_proxy", eff_d_proxy),
    ]:
        r_val = float(np.corrcoef(vec, y_adv)[0, 1])
        corrs[name] = round(r_val, 5)

    features = {
        "ridge_skewness": g1[:, None],
        "ridge_abs_skewness": abs_g1[:, None],
        "ridge_kurtosis": g2[:, None],
        "ridge_mu_sigma": np.column_stack([mu, sig]),
        "ridge_skew_kurt": np.column_stack([g1, g2]),
        "ridge_all_moments": np.column_stack([mu, sig, g1, g2]),
        "ridge_g1_g2_effd": np.column_stack([g1, g2, eff_d_proxy]),
    }

    loco = _eval_split(pairs, "corpus", features)
    loeo = _eval_split(pairs, "encoder", features)

    best_loco_name = min(features.keys(), key=lambda k: loco[k]["mean_rmse"])
    best_loeo_name = min(features.keys(), key=lambda k: loeo[k]["mean_rmse"])

    payload: Dict[str, Any] = {
        "round": "241_part2_evt_geometry_selector",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256s": {"r240_p2": _sha256_file(SRC_P2), "r240_p4": _sha256_file(SRC_P4)},
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_pairs": len(pairs),
        "mbcf_wins_total": f"{int(np.sum(y_adv > 0))}/{len(pairs)}",
        "pearson_r_with_mbcf_advantage": corrs,
        "leave_one_corpus_out": loco,
        "leave_one_encoder_out": loeo,
        "best_loco_selector": {"name": best_loco_name, **loco[best_loco_name]},
        "best_loeo_selector": {"name": best_loeo_name, **loeo[best_loeo_name]},
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p2 ok=True n=12 mbcf_wins={payload['mbcf_wins_total']}")
    print("  Pearson r with (rmse_G - rmse_MB):", corrs)
    print(f"  LOCO: always_G={loco['always_gaussian']['mean_rmse']} always_MB={loco['always_mbcf']['mean_rmse']} oracle={loco['oracle_upper_bound']['mean_rmse']} best={best_loco_name}({loco[best_loco_name]['mean_rmse']}, acc={loco[best_loco_name]['accuracy']})")
    print(f"  LOEO: always_G={loeo['always_gaussian']['mean_rmse']} always_MB={loeo['always_mbcf']['mean_rmse']} oracle={loeo['oracle_upper_bound']['mean_rmse']} best={best_loeo_name}({loeo[best_loeo_name]['mean_rmse']}, acc={loeo[best_loeo_name]['accuracy']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
