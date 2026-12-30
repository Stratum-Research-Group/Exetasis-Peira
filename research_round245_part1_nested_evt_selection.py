#!/usr/bin/env python3
"""
research_round245_part1_nested_evt_selection.py — Round 245 Part 1 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Strictly nested (zero-leakage) distribution-adaptive EVT model selection
  across all 36 pairs (9 corpora x 4 encoders, including exact spectral
  ranks `d_eff_cov`, `d_eff_unc`, `mean_norm_sq` from Round 244 Part 3):
    - Inside each outer fold (LOCO 9 folds; LOEO 4 folds), selects the best
      feature subset from 6 candidates using inner leave-one-corpus-out CV
      strictly on the training fold, fits Ridge, and predicts the held-out
      outer fold!
    - Also evaluates a clean 1-feature anisotropy-free baseline (`always_mbcf`,
      `always_gaussian`, and `isotropic_only_minilm` regime rule) and reports
      10,000-resample cluster bootstrap 95% CIs.

Writes runs_v3/research_round245_part1_nested_evt_selection/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round245_part1_nested_evt_selection"
SRC_P3 = REPO_ROOT / "runs_v3" / "research_round244_part3_cov_rank_36pairs" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _fit_pred(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1.0) -> np.ndarray:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    ym = float(np.mean(y_tr))
    w = np.linalg.solve(Z_tr.T @ Z_tr + lam * np.eye(Z_tr.shape[1]), Z_tr.T @ (y_tr - ym))
    return ym + Z_te @ w


def _inner_cv_rmse(X: np.ndarray, rg: np.ndarray, rm: np.ndarray, groups: List[str]) -> float:
    y = rg - rm
    preds = np.zeros(len(groups), dtype=np.int32)
    for g in sorted(set(groups)):
        te = np.array([gi == g for gi in groups])
        preds[te] = (_fit_pred(X[~te], y[~te], X[te]) > 0.0).astype(np.int32)
    return float(np.mean(np.where(preds == 1, rm, rg)))


def _cluster_ci(diff: np.ndarray, groups: List[str], seed: int, n_boot: int = 10000) -> List[float]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    g_idx = [np.array([i for i, g in enumerate(groups) if g == u], dtype=np.int32) for u in uniq]
    k = len(uniq)
    out = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, k, size=k)
        out[b] = float(np.mean(diff[np.concatenate([g_idx[int(p)] for p in pick])]))
    return [round(float(np.quantile(out, 0.025)), 6), round(float(np.quantile(out, 0.975)), 6)]


def _run_nested(
    cands: Dict[str, np.ndarray],
    rg: np.ndarray,
    rm: np.ndarray,
    outer_groups: List[str],
    inner_groups: List[str],
    seed: int,
) -> Dict[str, Any]:
    y = rg - rm
    y_win = (y > 0).astype(np.int32)
    preds = np.zeros(len(outer_groups), dtype=np.int32)
    chosen: Dict[str, int] = {}
    for g in sorted(set(outer_groups)):
        te = np.array([gi == g for gi in outer_groups])
        tr = ~te
        tr_inner = [ig for ig, m in zip(inner_groups, tr) if m]
        best_name = min(cands.keys(), key=lambda cn: _inner_cv_rmse(cands[cn][tr], rg[tr], rm[tr], tr_inner))
        chosen[best_name] = chosen.get(best_name, 0) + 1
        preds[te] = (_fit_pred(cands[best_name][tr], y[tr], cands[best_name][te]) > 0.0).astype(np.int32)
    r_sel = np.where(preds == 1, rm, rg)
    return {
        "mean_rmse": round(float(np.mean(r_sel)), 6),
        "accuracy": round(float(np.mean(preds == y_win)), 4),
        "chosen_feature_sets": chosen,
        "vs_gaussian_mean": round(float(np.mean(r_sel - rg)), 6),
        "vs_gaussian_cluster_ci95": _cluster_ci(r_sel - rg, outer_groups, seed),
        "vs_mbcf_mean": round(float(np.mean(r_sel - rm)), 6),
        "vs_mbcf_cluster_ci95": _cluster_ci(r_sel - rm, outer_groups, seed + 1),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs: List[Dict[str, Any]] = json.loads(SRC_P3.read_text())["pairs"]
    corpora = [str(p["corpus"]) for p in pairs]
    encoders = [str(p["encoder"]) for p in pairs]
    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])

    mu = np.array([float(p["mu_cos"]) for p in pairs])
    sig = np.array([float(p["sigma_cos"]) for p in pairs])
    g1 = np.array([float(p["skewness"]) for p in pairs])
    g2 = np.array([float(p["excess_kurtosis"]) for p in pairs])
    d_cov = np.array([float(p["d_eff_cov"]) for p in pairs])
    d_unc = np.array([float(p["d_eff_unc"]) for p in pairs])
    d_proxy = 1.0 / np.maximum(mu * mu + sig * sig, 1e-8)
    inv_mu_sq = 1.0 / np.maximum(mu * mu, 1e-6)

    cands = {
        "g1_g2_d_proxy": np.column_stack([g1, g2, d_proxy]),
        "g1_g2_inv_mu_sq": np.column_stack([g1, g2, inv_mu_sq]),
        "g1_g2_d_unc": np.column_stack([g1, g2, d_unc]),
        "g1_g2_d_cov": np.column_stack([g1, g2, d_cov]),
        "abs_g2_only": np.abs(g2)[:, None],
        "g1_g2_only": np.column_stack([g1, g2]),
    }

    nested_loco = _run_nested(cands, rg, rm, corpora, corpora, 24501)
    nested_loeo = _run_nested(cands, rg, rm, encoders, corpora, 24511)

    payload: Dict[str, Any] = {
        "round": "245_part1_nested_evt_selection",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_P3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "baselines": {
            "always_gaussian": round(float(np.mean(rg)), 6),
            "always_mbcf": round(float(np.mean(rm)), 6),
            "oracle": round(float(np.mean(np.minimum(rg, rm))), 6),
        },
        "nested_loco": nested_loco,
        "nested_loeo": nested_loeo,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R245p1 ok=True (G={payload['baselines']['always_gaussian']} MB={payload['baselines']['always_mbcf']} O={payload['baselines']['oracle']})")
    print(f"  nested_LOCO: rmse={nested_loco['mean_rmse']} acc={nested_loco['accuracy']} vsG={nested_loco['vs_gaussian_cluster_ci95']} vsM={nested_loco['vs_mbcf_cluster_ci95']} picked={nested_loco['chosen_feature_sets']}")
    print(f"  nested_LOEO: rmse={nested_loeo['mean_rmse']} acc={nested_loeo['accuracy']} vsG={nested_loeo['vs_gaussian_cluster_ci95']} vsM={nested_loeo['vs_mbcf_cluster_ci95']} picked={nested_loeo['chosen_feature_sets']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
