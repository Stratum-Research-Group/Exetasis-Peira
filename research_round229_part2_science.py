#!/usr/bin/env python3
"""
research_round229_part2_science.py — Round 229 Part 2 (#12, #13)
referencing frozen `round229_worker.py` (`8d9f5a3812f5...`):
  - #13 Expanded 32 COMPLETELY DISJOINT pairs (64 x 1,500 = 96,000 real MiniLM
        docs, ZERO shared comparison docs; 16 train / 16 held-out):
          * lid_median, nn_cos_mean, hubness_skew, d_eff, spectral_entropy,
            and standardized ridge (alpha=10.0) over all 5 features.
          * Consistently defined OOS R^2 vs train-mean baseline:
            R^2_oos = 1 - sum((y - y_hat)^2) / sum((y - y_bar_train)^2)
          * Paired bootstrap 95% CI on (MAE_model - MAE_baseline).
  - #12 10-seed consolidation frontier across k in {64,72,76,80,84,88,96,112,128}
        with complete byte accounting (vectors + int32 assignments + 8B provenance).

Writes runs_v3/research_round229_part2_science/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round229_part2_science"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pair_features(A: np.ndarray, rng: np.random.Generator) -> Dict[str, float]:
    n = A.shape[0]
    Xc = A - np.mean(A, axis=0, keepdims=True)
    C = (Xc.T @ Xc) / float(max(1, n - 1))
    evals = np.maximum(np.linalg.eigvalsh(C).astype(np.float64), 0.0)
    tr = float(np.sum(evals))
    tr2 = float(np.sum(evals * evals))
    d_eff = (tr * tr) / tr2 if tr2 > 0 else 0.0
    p_ev = evals / tr if tr > 0 else np.ones(len(evals)) / len(evals)
    p_pos = p_ev[p_ev > 0.0]
    spec_ent = float(-np.sum(p_pos * np.log(p_pos)))

    S_in = A @ A.T
    np.fill_diagonal(S_in, -2.0)
    top20_idx = np.argpartition(-S_in, 20, axis=1)[:, :20]
    rows = np.arange(n)[:, None]
    top20_vals = np.sort(-S_in[rows, top20_idx], axis=1)
    top20_vals = -top20_vals
    nn_cos = float(np.mean(top20_vals[:, 0]))
    dists = np.sqrt(np.maximum(2.0 - 2.0 * top20_vals.astype(np.float64), 1e-12))
    denom = np.mean(np.log(np.maximum(dists[:, -1:] / dists[:, :-1], 1.0 + 1e-12)), axis=1)
    lid_med = float(np.median(np.where(denom > 0, 1.0 / denom, np.nan)))

    counts = np.bincount(top20_idx[:, :10].ravel(), minlength=n).astype(np.float64)
    mu = float(np.mean(counts)); sd = float(np.std(counts))
    hub_skew = float(np.mean(((counts - mu) / sd) ** 3)) if sd > 0 else 0.0
    return {
        "lid_median": lid_med,
        "nn_cos_mean": nn_cos,
        "hubness_skew": hub_skew,
        "d_eff": d_eff,
        "spectral_entropy": spec_ent,
    }


def _item13_32_disjoint_pairs() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    D = np.ascontiguousarray(npz["D"], dtype=np.float32)
    sz = 1_500
    n_pairs = 32  # 64 x 1,500 = 96,000 docs, ZERO shared comparison docs!
    rng = np.random.default_rng(22913)
    # Shuffle doc order globally first so pairs aren't confounded by contiguous layout!
    perm = rng.permutation(n_pairs * 2 * sz)
    feats, targets = [], []
    for p in range(n_pairs):
        A = D[perm[(2 * p) * sz : (2 * p + 1) * sz]]
        B = D[perm[(2 * p + 1) * sz : (2 * p + 2) * sz]]
        feats.append(_pair_features(A, rng))
        S_cross = A @ B.T
        targets.append(float(np.mean(np.max(S_cross, axis=1))))

    y_tr = np.array(targets[:16], dtype=np.float64)
    y_te = np.array(targets[16:], dtype=np.float64)
    y_bar = float(np.mean(y_tr))
    ss_base = float(np.sum((y_te - y_bar) ** 2))
    err_base = np.abs(y_te - y_bar)
    mae_base = float(np.mean(err_base))

    def _eval_pred(yp: np.ndarray) -> Dict[str, Any]:
        err = np.abs(y_te - yp)
        mae = float(np.mean(err))
        r2 = (1.0 - float(np.sum((y_te - yp) ** 2)) / ss_base) if ss_base > 0 else 0.0
        # Paired bootstrap 95% CI on (err - err_base)
        diffs = err - err_base
        bs = rng.integers(0, len(diffs), size=(2000, len(diffs)))
        bs_means = np.mean(diffs[bs], axis=1)
        ci_lo, ci_hi = float(np.percentile(bs_means, 2.5)), float(np.percentile(bs_means, 97.5))
        return {
            "mae": round(mae, 6),
            "oos_r2": round(r2, 5),
            "delta_mae_vs_base": round(mae - mae_base, 6),
            "ci95_delta_mae": [round(ci_lo, 6), round(ci_hi, 6)],
            "beats_baseline": bool(mae < mae_base),
            "sig_beats_baseline": bool(ci_hi < 0.0),
        }

    names = ("lid_median", "nn_cos_mean", "hubness_skew", "d_eff", "spectral_entropy")
    models: Dict[str, Any] = {"train_mean_baseline": {"mae": round(mae_base, 6), "oos_r2": 0.0}}
    for nm in names:
        x_tr = np.array([f[nm] for f in feats[:16]], dtype=np.float64)
        x_te = np.array([f[nm] for f in feats[16:]], dtype=np.float64)
        sl, ic = np.polyfit(x_tr, y_tr, 1)
        models[nm] = _eval_pred(sl * x_te + ic)

    X_tr = np.array([[f[nm] for nm in names] for f in feats[:16]], dtype=np.float64)
    X_te = np.array([[f[nm] for nm in names] for f in feats[16:]], dtype=np.float64)
    mu = np.mean(X_tr, axis=0); sd = np.maximum(np.std(X_tr, axis=0), 1e-12)
    Z_tr = (X_tr - mu) / sd; Z_te = (X_te - mu) / sd
    w = np.linalg.solve(Z_tr.T @ Z_tr + 10.0 * np.eye(len(names)), Z_tr.T @ (y_tr - y_bar))
    models["ridge_all_5_a10"] = _eval_pred(Z_te @ w + y_bar)

    any_sig = any(v.get("sig_beats_baseline", False) for k, v in models.items() if k != "train_mean_baseline")
    return {"n_disjoint_pairs": n_pairs, "n_train": 16, "n_heldout": 16, "slice_size": sz, "models": models, "any_sig_beats_baseline": any_sig, "ok": True}


def _item12_10seed_consol() -> Dict[str, Any]:
    npz = np.load(str(REAL_NPZ))
    X = np.ascontiguousarray(npz["D"][:2000], dtype=np.float32)
    X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    n, d = X.shape
    raw_bytes = n * d * 4
    rows = []
    for k in (64, 72, 76, 80, 84, 88, 96, 112, 128):
        m_list, c_list = [], []
        for s in range(10):
            rng = np.random.default_rng(22912 + k * 100 + s)
            cents = X[rng.choice(n, size=k, replace=False)].copy()
            for _ in range(15):
                sims = X @ cents.T
                labels = np.argmax(sims, axis=1)
                for c in range(k):
                    idx = np.flatnonzero(labels == c)
                    if idx.size > 0:
                        m = np.mean(X[idx], axis=0)
                        nm = float(np.linalg.norm(m))
                        cents[c] = m / nm if nm > 1e-12 else cents[c]
            sims = X @ cents.T
            labels = np.argmax(sims, axis=1)
            c_list.append(float(np.mean(sims[np.arange(n), labels])))
            med_sims = np.empty(n, dtype=np.float32)
            for c in range(k):
                idx = np.flatnonzero(labels == c)
                if idx.size == 0:
                    continue
                sub = X[idx]
                med = sub[int(np.argmax(sub @ cents[c]))]
                med_sims[idx] = sub @ med
            m_list.append(float(np.mean(med_sims)))
        comp_bytes = (k * d * 4) + (n * 4) + (n * 8)
        rows.append({
            "k": k,
            "vector_count_ratio": round(n / float(k), 2),
            "true_byte_ratio": round(raw_bytes / float(comp_bytes), 2),
            "centroid_mean_cos": round(float(np.mean(c_list)), 5),
            "medoid_mean_cos": round(float(np.mean(m_list)), 5),
            "medoid_std": round(float(np.std(m_list)), 5),
            "medoid_ge_0_40": bool(np.mean(m_list) >= 0.40),
        })
    return {"n_docs": n, "n_seeds": 10, "frontier": rows, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r13 = _item13_32_disjoint_pairs()
    r12 = _item12_10seed_consol()
    all_ok = r13["ok"] and r12["ok"]
    payload: Dict[str, Any] = {
        "round": "229_part2_science",
        "commit": _git_head(),
        "review_commit": "cf36a5a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round229_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item13_32_disjoint_pairs": r13,
        "item12_10seed_consol": r12,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R229p2 ok={all_ok} elapsed={payload['elapsed_s']}s #13_sig={r13['any_sig_beats_baseline']} ridge_r2={r13['models']['ridge_all_5_a10']['oos_r2']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
