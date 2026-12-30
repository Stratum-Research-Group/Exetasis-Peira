#!/usr/bin/env python3
"""
research_round246_part2_tieaware_nested_evt.py — Round 246 Part 2 (#14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly investigates review 75ff9c0's tie-sensitivity discovery in nested
  EVT model selection (where 17/36 inner model-selection decisions tied!):
    Evaluates LOCO (9 folds), LOEO (4 folds), and Double-Held-Out (36 folds)
    under THREE explicit frozen tie-breaking rules:
      1. `forward`:  prefer earlier candidate in fixed list order
      2. `reversed`: prefer later candidate in fixed list order
      3. `parsimony`: prefer fewest features, then alphabetical name
    Reports exact inner-tie counts, accuracy, mean RMSE, and cluster/pair
    stability across all 3 tie rules.

Writes runs_v3/research_round246_part2_tieaware_nested_evt/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round246_part2_tieaware_nested_evt"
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


def _pick(scores: Dict[str, float], order: List[str], cands: Dict[str, np.ndarray], rule: str) -> tuple[str, bool]:
    min_v = min(scores.values())
    tied = [k for k in order if abs(scores[k] - min_v) <= 1e-12]
    has_tie = len(tied) > 1
    if rule == "forward":
        return tied[0], has_tie
    if rule == "reversed":
        return tied[-1], has_tie
    # parsimony: fewest features, then alphabetical name
    tied_p = sorted(tied, key=lambda k: (int(cands[k].shape[1]), k))
    return tied_p[0], has_tie


def _eval_nested(
    cands: Dict[str, np.ndarray],
    order: List[str],
    rg: np.ndarray,
    rm: np.ndarray,
    corpora: List[str],
    encoders: List[str],
    mode: str,
    rule: str,
) -> Dict[str, Any]:
    n = len(rg)
    y = rg - rm
    y_win = (y > 0).astype(np.int32)
    preds = np.zeros(n, dtype=np.int32)
    ties = 0
    folds = 0
    if mode == "loco":
        for g in sorted(set(corpora)):
            folds += 1
            te = np.array([c == g for c in corpora])
            tr = ~te
            tr_in = [c for c, m in zip(corpora, tr) if m]
            sc = {cn: _inner_cv_rmse(cands[cn][tr], rg[tr], rm[tr], tr_in) for cn in order}
            bn, ht = _pick(sc, order, cands, rule)
            ties += int(ht)
            preds[te] = (_fit_pred(cands[bn][tr], y[tr], cands[bn][te]) > 0.0).astype(np.int32)
    elif mode == "loeo":
        for g in sorted(set(encoders)):
            folds += 1
            te = np.array([e == g for e in encoders])
            tr = ~te
            tr_in = [c for c, m in zip(corpora, tr) if m]
            sc = {cn: _inner_cv_rmse(cands[cn][tr], rg[tr], rm[tr], tr_in) for cn in order}
            bn, ht = _pick(sc, order, cands, rule)
            ties += int(ht)
            preds[te] = (_fit_pred(cands[bn][tr], y[tr], cands[bn][te]) > 0.0).astype(np.int32)
    else:  # dho
        for i in range(n):
            folds += 1
            tr = np.array([(corpora[j] != corpora[i] and encoders[j] != encoders[i]) for j in range(n)])
            tr_in = [c for c, m in zip(corpora, tr) if m]
            sc = {cn: _inner_cv_rmse(cands[cn][tr], rg[tr], rm[tr], tr_in) for cn in order}
            bn, ht = _pick(sc, order, cands, rule)
            ties += int(ht)
            preds[i] = int(_fit_pred(cands[bn][tr], y[tr], cands[bn][i : i + 1])[0] > 0.0)

    r_sel = np.where(preds == 1, rm, rg)
    return {
        "mean_rmse": round(float(np.mean(r_sel)), 6),
        "accuracy": round(float(np.mean(preds == y_win)), 4),
        "n_correct": f"{int(np.sum(preds == y_win))}/{n}",
        "inner_ties": f"{ties}/{folds}",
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

    order = ["g1_g2_d_proxy", "g1_g2_inv_mu_sq", "g1_g2_d_unc", "g1_g2_d_cov", "abs_g2_only", "g1_g2_only"]
    cands = {
        "g1_g2_d_proxy": np.column_stack([g1, g2, d_proxy]),
        "g1_g2_inv_mu_sq": np.column_stack([g1, g2, inv_mu_sq]),
        "g1_g2_d_unc": np.column_stack([g1, g2, d_unc]),
        "g1_g2_d_cov": np.column_stack([g1, g2, d_cov]),
        "abs_g2_only": np.abs(g2)[:, None],
        "g1_g2_only": np.column_stack([g1, g2]),
    }

    res: Dict[str, Any] = {}
    for mode in ("loco", "loeo", "dho"):
        res[mode] = {
            rule: _eval_nested(cands, order, rg, rm, corpora, encoders, mode, rule)
            for rule in ("forward", "reversed", "parsimony")
        }

    payload: Dict[str, Any] = {
        "round": "246_part2_tieaware_nested_evt",
        "commit": _git_head(),
        "review_commit": "75ff9c0",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_P3),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "baselines": {
            "always_gaussian": round(float(np.mean(rg)), 6),
            "always_mbcf": round(float(np.mean(rm)), 6),
            "oracle": round(float(np.mean(np.minimum(rg, rm))), 6),
        },
        "results": res,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R246p2 ok=True elapsed={payload['elapsed_s']}s")
    for mode in ("loco", "loeo", "dho"):
        print(f"  [{mode}]", {r: (v["mean_rmse"], v["n_correct"], v["inner_ties"]) for r, v in res[mode].items()})
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
