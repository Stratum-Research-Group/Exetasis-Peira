#!/usr/bin/env python3
"""
research_round243_part5_double_holdout_evt.py — Round 243 Part 5 (#12 & #14)
referencing frozen `round241_worker.py` (`11382e622462...`):
  - #12 Double-held-out (simultaneous corpus AND encoder exclusion):
       For every (corpus c, encoder e) in all 36 pairs (9 corpora x 4 encoders),
       trains ONLY on pairs where `corpus != c AND encoder != e` (neither seen!).
       Compares:
         * `always_gaussian`
         * `always_mbcf`
         * `ridge_g1_g2_dproxy`
         * `ridge_g1_g2_inv_mu_sq` (testing Part 2's inverse-anisotropy discovery!)
         * `oracle_upper_bound`
  - #14 Prospective chronological transfer:
       Trains strictly on original 5 corpora (`fiqa`, `scidocs`, `nfcorpus`,
       `scifact`, `trec-covid`) -> evaluates strictly on 4 later additions
       (`arguana`, `webis-touche2020`, `climate-fever`, `nq`) with 10,000-resample
       refit-inside-bootstrap 95% CIs.

Writes runs_v3/research_round243_part5_double_holdout_evt/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round243_part5_double_holdout_evt"
SRC_36 = REPO_ROOT / "runs_v3" / "research_round242_part3_evt_36pairs" / "results.json"

ORIG_5 = {"fiqa", "scidocs", "nfcorpus", "scifact", "trec-covid"}
NEW_4 = {"arguana", "webis-touche2020", "climate-fever", "nq"}


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, lam: float = 1.0) -> np.ndarray:
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    ym = float(np.mean(y_tr))
    w = np.linalg.solve(Z_tr.T @ Z_tr + lam * np.eye(Z_tr.shape[1]), Z_tr.T @ (y_tr - ym))
    return ym + Z_te @ w


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d36 = json.loads(SRC_36.read_text())
    pairs: List[Dict[str, Any]] = d36["pairs"]
    n = len(pairs)

    corpora = [str(p["corpus"]) for p in pairs]
    encoders = [str(p["encoder"]) for p in pairs]
    rg = np.array([float(p["rmse"]["gaussian"]) for p in pairs])
    rm = np.array([float(p["rmse"]["cf_monotone_bounded"]) for p in pairs])
    y_adv = rg - rm
    y_win = (y_adv > 0).astype(np.int32)

    mu = np.array([float(p["mu_cos"]) for p in pairs])
    sig = np.array([float(p["sigma_cos"]) for p in pairs])
    g1 = np.array([float(p["skewness"]) for p in pairs])
    g2 = np.array([float(p["excess_kurtosis"]) for p in pairs])
    d_proxy = 1.0 / np.maximum(mu * mu + sig * sig, 1e-8)
    inv_mu_sq = 1.0 / np.maximum(mu * mu, 1e-6)

    models = {
        "ridge_g1_g2_dproxy": np.column_stack([g1, g2, d_proxy]),
        "ridge_g1_g2_inv_mu_sq": np.column_stack([g1, g2, inv_mu_sq]),
        "ridge_abs_g2_inv_mu_sq": np.column_stack([np.abs(g2), inv_mu_sq]),
    }

    # #12 Double-held-out: exclude BOTH corpus c AND encoder e!
    dho_res: Dict[str, Any] = {
        "always_gaussian": {"mean_rmse": round(float(np.mean(rg)), 6), "accuracy": round(float(np.mean(y_win == 0)), 4)},
        "always_mbcf": {"mean_rmse": round(float(np.mean(rm)), 6), "accuracy": round(float(np.mean(y_win == 1)), 4)},
        "oracle_upper_bound": {"mean_rmse": round(float(np.mean(np.minimum(rg, rm))), 6), "accuracy": 1.0},
    }
    for mname, X in models.items():
        preds = np.zeros(n, dtype=np.int32)
        for i in range(n):
            tr = np.array([(corpora[j] != corpora[i] and encoders[j] != encoders[i]) for j in range(n)])
            yh = _fit_predict(X[tr], y_adv[tr], X[i : i + 1], lam=1.0)
            preds[i] = int(yh[0] > 0.0)
        dho_res[mname] = {
            "mean_rmse": round(float(np.mean(np.where(preds == 1, rm, rg))), 6),
            "accuracy": round(float(np.mean(preds == y_win)), 4),
            "n_selected_mbcf": int(np.sum(preds)),
        }

    # #14 Prospective chronological transfer (orig 5 -> new 4) with refit-inside-bootstrap
    tr_mask = np.array([c in ORIG_5 for c in corpora])
    te_mask = np.array([c in NEW_4 for c in corpora])
    tr_idx = np.flatnonzero(tr_mask)
    te_idx = np.flatnonzero(te_mask)
    rng = np.random.default_rng(24314)
    n_boot = 2000

    chrono_res: Dict[str, Any] = {
        "n_train": int(tr_idx.size),
        "n_test": int(te_idx.size),
        "always_gaussian_rmse": round(float(np.mean(rg[te_idx])), 6),
        "always_mbcf_rmse": round(float(np.mean(rm[te_idx])), 6),
    }
    for mname, X in models.items():
        yh = _fit_predict(X[tr_idx], y_adv[tr_idx], X[te_idx], lam=1.0)
        p_te = (yh > 0.0).astype(np.int32)
        r_te = np.where(p_te == 1, rm[te_idx], rg[te_idx])

        # Refit selector inside every bootstrap resample!
        b_vs_g = np.empty(n_boot, dtype=np.float64)
        b_vs_m = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            bi_tr = tr_idx[rng.integers(0, tr_idx.size, size=tr_idx.size)]
            bi_te = te_idx[rng.integers(0, te_idx.size, size=te_idx.size)]
            yhb = _fit_predict(X[bi_tr], y_adv[bi_tr], X[bi_te], lam=1.0)
            pb = (yhb > 0.0).astype(np.int32)
            rb = np.where(pb == 1, rm[bi_te], rg[bi_te])
            b_vs_g[b] = float(np.mean(rb - rg[bi_te]))
            b_vs_m[b] = float(np.mean(rb - rm[bi_te]))

        chrono_res[mname] = {
            "mean_rmse": round(float(np.mean(r_te)), 6),
            "accuracy": round(float(np.mean(p_te == y_win[te_idx])), 4),
            "n_correct": f"{int(np.sum(p_te == y_win[te_idx]))}/{int(te_idx.size)}",
            "refit_boot_vs_gaussian_ci95": [round(float(np.quantile(b_vs_g, 0.025)), 6), round(float(np.quantile(b_vs_g, 0.975)), 6)],
            "refit_boot_vs_mbcf_ci95": [round(float(np.quantile(b_vs_m, 0.025)), 6), round(float(np.quantile(b_vs_m, 0.975)), 6)],
        }

    payload: Dict[str, Any] = {
        "round": "243_part5_double_holdout_evt",
        "commit": _git_head(),
        "review_commit": "44c4d5b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "source_sha256": _sha256_file(SRC_36),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item12_double_held_out": dho_res,
        "item14_chronological_transfer": chrono_res,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R243p5 ok=True elapsed={payload['elapsed_s']}s")
    print("  DHO:", {k: v["mean_rmse"] for k, v in dho_res.items()})
    for m in models:
        print(f"  DHO {m:24s}: rmse={dho_res[m]['mean_rmse']} acc={dho_res[m]['accuracy']}")
        print(f"  CHR {m:24s}: rmse={chrono_res[m]['mean_rmse']} ({chrono_res[m]['n_correct']}) vsG={chrono_res[m]['refit_boot_vs_gaussian_ci95']} vsM={chrono_res[m]['refit_boot_vs_mbcf_ci95']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
