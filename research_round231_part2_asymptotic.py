#!/usr/bin/env python3
"""
research_round231_part2_asymptotic.py — Round 231 Part 2 (#12)
referencing frozen `round231_worker.py` (`23750e37f3fc...`):
  Tests asymptotic saturation of extreme-value cosine similarity E[M_N]
  from N = 250 up to N = 90,000 on `real_100k_fiqa_tcov_minilm.npz`:
    - Uses a FRESH, independent query sample per replicate (disjoint from the
      N candidate documents), eliminating Round 230's shared-query concern.
    - Fits 3 candidate models on N <= 2,000:
        (1) Log law:          a + b * ln(N)
        (2) Sqrt-log law:     a + b * sqrt(ln(N))
        (3) Bounded power:    L_inf - c * N^(-alpha), constrained L_inf <= 1.0
    - Evaluates out-of-sample extrapolation MAE, RMSE, and max error on
      held-out N in {5000, 10000, 25000, 50000, 90000} (45x range!).
    - Also reports full-range fit R^2 and RMSE for all three models.

Writes runs_v3/research_round231_part2_asymptotic/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round231_part2_asymptotic"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _fit_linear(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Fits y = a + b * x; returns (a, b, R^2)."""
    b, a = np.polyfit(x, y, 1)
    yh = a + b * x
    ss_res = float(np.sum((y - yh) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(a), float(b), r2


def _fit_bounded_power(Ns: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """
    Fits y = L_inf - c * N^(-alpha) with L_inf <= 1.0 and c > 0
    via deterministic grid search over alpha in [0.005, 0.80].
    """
    y_max = float(np.max(y))
    best: Dict[str, float] = {"rss": float("inf")}
    for alpha in np.linspace(0.005, 0.80, 320):
        z = np.power(Ns, -alpha)  # decreasing in N
        # Unconstrained OLS: y = L_inf + (-c) * z
        slope, intercept = np.polyfit(z, y, 1)
        c = -float(slope)
        L_inf = float(intercept)
        if L_inf > 1.0:
            # Constrain L_inf = 1.0, solve 1 - y = c * z
            L_inf = 1.0
            c = float(np.dot(z, 1.0 - y) / np.dot(z, z))
        if c <= 0.0 or L_inf < y_max:
            continue
        yh = L_inf - c * z
        rss = float(np.sum((y - yh) ** 2))
        if rss < best["rss"]:
            ss_tot = float(np.sum((y - np.mean(y)) ** 2))
            r2 = 1.0 - rss / ss_tot if ss_tot > 0 else 0.0
            best = {
                "L_inf": L_inf,
                "c": c,
                "alpha": float(alpha),
                "rss": rss,
                "r2": r2,
            }
    return best


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    err = np.abs(y_true - y_pred)
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {
        "mae": round(float(np.mean(err)), 6),
        "rmse": round(rmse, 6),
        "max_abs_err": round(float(np.max(err)), 6),
        "max_rel_err_pct": round(float(np.max(err / y_true) * 100.0), 3),
    }


def _det_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "big")


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)  # 100,000 x 384
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D = D / np.maximum(norms, 1e-12)
    total = D.shape[0]
    q_sample = 256

    schedule: List[Tuple[int, int]] = [
        (250, 20),
        (500, 20),
        (750, 20),
        (1000, 20),
        (1500, 20),
        (2000, 20),
        (5000, 15),
        (10000, 10),
        (25000, 6),
        (50000, 5),
        (90000, 5),
    ]
    rows: List[Dict[str, Any]] = []
    for N, reps in schedule:
        # Independent deterministic RNG per N so each population scale has fresh queries
        rng = np.random.default_rng(_det_seed(f"r231_asymptotic_N={N}"))
        mn_list = np.empty(reps, dtype=np.float64)
        for r in range(reps):
            idx = rng.choice(total, size=N + q_sample, replace=False)
            Q = D[idx[:q_sample]]
            T = D[idx[q_sample:]]
            # Compute max cosine per query in chunks to cap peak memory
            q_max = np.full(q_sample, -2.0, dtype=np.float32)
            chunk = 10000
            for start in range(0, N, chunk):
                S = Q @ T[start : start + chunk].T
                np.maximum(q_max, np.max(S, axis=1), out=q_max)
            mn_list[r] = float(np.mean(q_max))
        row = {
            "N": N,
            "reps": reps,
            "log_N": round(math.log(N), 5),
            "sqrt_log_N": round(math.sqrt(math.log(N)), 5),
            "mean_M_N": round(float(np.mean(mn_list)), 6),
            "std_M_N": round(float(np.std(mn_list)), 6),
            "se_M_N": round(float(np.std(mn_list) / math.sqrt(reps)), 6),
        }
        rows.append(row)
        print(
            f"[#12] N={N:>6d} reps={reps:>2d} mean_M_N={row['mean_M_N']:.5f} "
            f"(std={row['std_M_N']:.5f}, se={row['se_M_N']:.5f})",
            flush=True,
        )

    Ns_all = np.array([r["N"] for r in rows], dtype=np.float64)
    y_all = np.array([r["mean_M_N"] for r in rows], dtype=np.float64)
    tr_mask = Ns_all <= 2000.0
    te_mask = ~tr_mask
    Ns_tr, y_tr = Ns_all[tr_mask], y_all[tr_mask]
    Ns_te, y_te = Ns_all[te_mask], y_all[te_mask]

    # 1. Log law: a + b * ln(N)
    a_log, b_log, r2_log_tr = _fit_linear(np.log(Ns_tr), y_tr)
    pred_log_te = a_log + b_log * np.log(Ns_te)
    a_log_f, b_log_f, r2_log_f = _fit_linear(np.log(Ns_all), y_all)

    # 2. Sqrt-log law: a + b * sqrt(ln(N))
    a_sq, b_sq, r2_sq_tr = _fit_linear(np.sqrt(np.log(Ns_tr)), y_tr)
    pred_sq_te = a_sq + b_sq * np.sqrt(np.log(Ns_te))
    a_sq_f, b_sq_f, r2_sq_f = _fit_linear(np.sqrt(np.log(Ns_all)), y_all)

    # 3. Bounded power law: L_inf - c * N^(-alpha), L_inf <= 1.0
    bp_tr = _fit_bounded_power(Ns_tr, y_tr)
    pred_bp_te = bp_tr["L_inf"] - bp_tr["c"] * np.power(Ns_te, -bp_tr["alpha"])
    bp_f = _fit_bounded_power(Ns_all, y_all)

    models = {
        "log_N": {
            "formula": "a + b * ln(N)",
            "train_N_le_2000": {"a": round(a_log, 6), "b": round(b_log, 6), "r2": round(r2_log_tr, 6)},
            "extrapolation_N_5k_to_90k": _metrics(y_te, pred_log_te),
            "full_range_fit": {"a": round(a_log_f, 6), "b": round(b_log_f, 6), "r2": round(r2_log_f, 6)},
        },
        "sqrt_log_N": {
            "formula": "a + b * sqrt(ln(N))",
            "train_N_le_2000": {"a": round(a_sq, 6), "b": round(b_sq, 6), "r2": round(r2_sq_tr, 6)},
            "extrapolation_N_5k_to_90k": _metrics(y_te, pred_sq_te),
            "full_range_fit": {"a": round(a_sq_f, 6), "b": round(b_sq_f, 6), "r2": round(r2_sq_f, 6)},
        },
        "bounded_power": {
            "formula": "L_inf - c * N^(-alpha), L_inf <= 1.0",
            "train_N_le_2000": {
                "L_inf": round(bp_tr["L_inf"], 6),
                "c": round(bp_tr["c"], 6),
                "alpha": round(bp_tr["alpha"], 6),
                "r2": round(bp_tr["r2"], 6),
            },
            "extrapolation_N_5k_to_90k": _metrics(y_te, pred_bp_te),
            "full_range_fit": {
                "L_inf": round(bp_f["L_inf"], 6),
                "c": round(bp_f["c"], 6),
                "alpha": round(bp_f["alpha"], 6),
                "r2": round(bp_f["r2"], 6),
            },
        },
    }

    best_extrap = min(models.items(), key=lambda kv: kv[1]["extrapolation_N_5k_to_90k"]["rmse"])[0]
    best_full = max(models.items(), key=lambda kv: kv[1]["full_range_fit"]["r2"])[0]

    payload: Dict[str, Any] = {
        "round": "231_part2_asymptotic",
        "commit": _git_head(),
        "review_commit": "652023b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round231_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dataset": "real_100k_fiqa_tcov_minilm.npz",
        "q_sample_independent_per_rep": q_sample,
        "by_N": rows,
        "models": models,
        "best_extrapolation_model": best_extrap,
        "best_full_range_model": best_full,
        "predictions_held_out": [
            {
                "N": int(Ns_te[i]),
                "actual": round(float(y_te[i]), 6),
                "pred_log_N": round(float(pred_log_te[i]), 6),
                "pred_sqrt_log_N": round(float(pred_sq_te[i]), 6),
                "pred_bounded_power": round(float(pred_bp_te[i]), 6),
            }
            for i in range(len(Ns_te))
        ],
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R231p2 ok=True elapsed={payload['elapsed_s']}s "
        f"best_extrap={best_extrap} best_full={best_full}"
    )
    print(
        f"  log_N       extrap_rmse={models['log_N']['extrapolation_N_5k_to_90k']['rmse']:.6f} "
        f"full_R2={models['log_N']['full_range_fit']['r2']:.6f}"
    )
    print(
        f"  sqrt_log_N  extrap_rmse={models['sqrt_log_N']['extrapolation_N_5k_to_90k']['rmse']:.6f} "
        f"full_R2={models['sqrt_log_N']['full_range_fit']['r2']:.6f}"
    )
    print(
        f"  bounded_pwr extrap_rmse={models['bounded_power']['extrapolation_N_5k_to_90k']['rmse']:.6f} "
        f"full_R2={models['bounded_power']['full_range_fit']['r2']:.6f} "
        f"L_inf={models['bounded_power']['full_range_fit']['L_inf']:.4f}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
