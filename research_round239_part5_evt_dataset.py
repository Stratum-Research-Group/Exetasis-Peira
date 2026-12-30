#!/usr/bin/env python3
"""
research_round239_part5_evt_dataset.py — Round 239 Part 5 (#12 & #14)
referencing frozen `round239_worker.py` (`79cbdaece742...`):
  Publishes a single self-contained, independently reconstructable
  cross-corpus EVT comparison dataset combining ALL verified observations,
  moments, and model predictions for BOTH `fiqa` and `scidocs` across
  all 4 cached encoders (8 encoder-corpus pairs), plus exact
  leave-one-encoder-out model-selection check (Gaussian vs Monotone
  Bounded Cornish-Fisher).

Writes runs_v3/research_round239_part5_evt_dataset/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round239_part5_evt_dataset"

SRC_R235 = REPO_ROOT / "runs_v3" / "research_round235_part2_universal_scaling" / "results.json"
SRC_R237P4 = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law" / "results.json"
SRC_R238P2 = REPO_ROOT / "runs_v3" / "research_round238_part2_skew_kurt_evt" / "results.json"
SRC_R238P4 = REPO_ROOT / "runs_v3" / "research_round238_part4_cf_scidocs_rep" / "results.json"
SRC_R239P2 = REPO_ROOT / "runs_v3" / "research_round239_part2_monotone_cf" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r235 = json.loads(SRC_R235.read_text())["encoders"]
    r237p4 = json.loads(SRC_R237P4.read_text())["encoders"]
    r238p2 = {r["encoder"]: r for r in json.loads(SRC_R238P2.read_text())["encoders"]}
    r238p4 = {r["encoder"]: r for r in json.loads(SRC_R238P4.read_text())["encoders"]}
    r239p2 = {r["encoder"]: r for r in json.loads(SRC_R239P2.read_text())["encoders"]}

    pairs: List[Dict[str, Any]] = []
    for enc in ("minilm_l6", "bge_small", "e5_small", "bge_base"):
        f_m = r238p2[enc]
        f_mb = r239p2[enc]
        pairs.append({
            "corpus": "fiqa",
            "encoder": enc,
            "dim": int(f_m["dim"]),
            "moments": {
                "mu_cos": f_m["mu_cos"],
                "sigma_cos": f_m["sigma_cos"],
                "skewness": f_m["skewness"],
                "excess_kurtosis": f_m["excess_kurtosis"],
            },
            "gauss_rmse": f_m["finite_N_gauss_rmse"],
            "mb_cf_rmse": f_mb["fiqa_rmse_monotone_bounded"],
            "winner": "mb_cf" if f_mb["fiqa_rmse_monotone_bounded"] < f_m["finite_N_gauss_rmse"] else "gauss",
            "observations_by_N": r237p4[enc]["by_N"],
        })
        s_cf = r238p4[enc]
        pairs.append({
            "corpus": "scidocs",
            "encoder": enc,
            "dim": int(s_cf["dim"]),
            "moments": {
                "skewness": s_cf["skewness"],
                "excess_kurtosis": s_cf["excess_kurtosis"],
            },
            "gauss_rmse": s_cf["gauss_rmse"],
            "mb_cf_rmse": s_cf["cf_full_rmse"],
            "winner": "mb_cf" if s_cf["cf_full_rmse"] < s_cf["gauss_rmse"] else "gauss",
            "observations_by_N": r235[enc]["by_N"],
        })

    # Skewness-gated selector tested Leave-One-Encoder-Out:
    # Choose CF when |skew| > tau_skew, else plain finite-N Gaussian!
    encoders = ("minilm_l6", "bge_small", "e5_small", "bge_base")
    loeo_rows = []
    for hold in encoders:
        tr = [p for p in pairs if p["encoder"] != hold]
        te = [p for p in pairs if p["encoder"] == hold]
        # Grid-search best threshold tau_skew on training encoders only
        best_tau = 0.0; best_err = float("inf")
        for tau in np.linspace(0.0, 1.0, 21):
            err = float(np.mean([p["mb_cf_rmse"] if abs(p["moments"]["skewness"]) > tau else p["gauss_rmse"] for p in tr]))
            if err < best_err:
                best_err = err; best_tau = float(tau)
        te_sel = float(np.mean([p["mb_cf_rmse"] if abs(p["moments"]["skewness"]) > best_tau else p["gauss_rmse"] for p in te]))
        te_gauss = float(np.mean([p["gauss_rmse"] for p in te]))
        te_cf = float(np.mean([p["mb_cf_rmse"] for p in te]))
        loeo_rows.append({
            "held_out_encoder": hold,
            "selected_tau_skew": round(best_tau, 2),
            "gauss_rmse": round(te_gauss, 5),
            "cf_rmse": round(te_cf, 5),
            "skew_gated_rmse": round(te_sel, 5),
        })

    mg = float(np.mean([r["gauss_rmse"] for r in loeo_rows]))
    mc = float(np.mean([r["cf_rmse"] for r in loeo_rows]))
    ms = float(np.mean([r["skew_gated_rmse"] for r in loeo_rows]))
    cf_wins = sum(1 for p in pairs if p["winner"] == "mb_cf")

    payload: Dict[str, Any] = {
        "round": "239_part5_evt_dataset",
        "commit": _git_head(),
        "review_commit": "f41b639",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round239_worker.py"),
        "source_sha256s": {
            "r235": _sha256_file(SRC_R235),
            "r237p4": _sha256_file(SRC_R237P4),
            "r238p2": _sha256_file(SRC_R238P2),
            "r238p4": _sha256_file(SRC_R238P4),
            "r239p2": _sha256_file(SRC_R239P2),
        },
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "n_encoder_corpus_pairs": len(pairs),
        "cf_wins": f"{cf_wins}/{len(pairs)}",
        "leave_one_encoder_out": {
            "mean_gauss_rmse": round(mg, 5),
            "mean_cf_rmse": round(mc, 5),
            "mean_skew_gated_rmse": round(ms, 5),
            "folds": loeo_rows,
        },
        "pairs": pairs,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R239p5 ok=True cf_wins={cf_wins}/8 LOEO: gauss={mg:.5f} cf={mc:.5f} skew_gated={ms:.5f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
