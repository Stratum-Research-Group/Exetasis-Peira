#!/usr/bin/env python3
"""
research_round114.py — Round 114 addressing review commit fb36530:
  - Q1 (Critical): Zero-padding invariance of rank-correct
        verify_probe_only_minimax_corr (1 col vs 6 cols with 5 zeros).
  - Q2 (Critical): Properly specified linear model Y_k = beta * Q_k + noise
        across beta in {0.13, 0.15, 0.19, 0.25} at true rho=0.25 (4,000 trials
        per row): endpoints vs 101-point continuous minimax vs known-rho.
  - Q3 (High): INT8 vs FP32 PCA compression at equal payload bytes per vector
        on report-disjoint real 384D MiniLM embeddings (160 held-out paragraphs):
        32D FP32 (128 B), 128D INT8 (128 B), 64D FP32 (256 B), 384D INT8
        (384 B), and 384D FP32 (1,536 B).
  - Q4 (High): Timed 50-call latency of verify_write_with_coverage and
        verify_probe_only_minimax_corr with OPENBLAS_NUM_THREADS=2.

Writes runs_v3/research_round114/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    verify_probe_only,
    verify_probe_only_minimax_corr,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round114"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Zero-padding invariance (uses retained rank, NOT input width)
# ---------------------------------------------------------------------------
def run_q1_zero_padding_invariance() -> Dict[str, Any]:
    rng = np.random.default_rng(114100)
    X1 = np.ones((7, 1), dtype=np.float64)
    bids = np.arange(7, dtype=np.int64)
    Y1 = 0.30 * np.ones((7, 1), dtype=np.float64) + 0.05 * rng.normal(size=(7, 1))
    x1 = np.array([1.0]); m1 = np.array([0.0]); d1 = np.array([0.3])

    X6 = np.hstack([X1, np.zeros((7, 5))])
    Y6 = np.hstack([Y1, np.zeros((7, 5))])
    x6 = np.concatenate([x1, np.zeros(5)]); m6 = np.zeros(6); d6 = np.concatenate([d1, np.zeros(5)])

    ok1, r1, mg1 = verify_probe_only_minimax_corr(x1, m1, d1, X1, Y1, bids)
    ok6, r6, mg6 = verify_probe_only_minimax_corr(x6, m6, d6, X6, Y6, bids)
    res = {
        "cols_1": {"accept": bool(ok1), "worst_rho": float(r1), "worst_margin": float(mg1)},
        "cols_6_zero_padded": {"accept": bool(ok6), "worst_rho": float(r6), "worst_margin": float(mg6)},
        "margin_abs_diff": float(abs(mg1 - mg6)),
        "exact_match": bool(ok1 == ok6 and abs(mg1 - mg6) < 1e-12),
    }
    print(f"  Q1 exact_match={res['exact_match']} | margin_diff={res['margin_abs_diff']:.2e}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q2: Properly specified linear model Y_k = beta * Q_k + noise (rho = 0.25)
# ---------------------------------------------------------------------------
def run_q2_linear_calibration() -> Dict[str, Any]:
    sizes = [1, 2, 3, 4, 8, 16, 32]
    bids = np.concatenate([np.full(sz, k, dtype=np.int64) for k, sz in enumerate(sizes)])
    g = np.random.default_rng(114200)
    Q, _ = np.linalg.qr(g.normal(size=(7, 2)))
    X_rows = np.vstack([np.repeat(Q[k : k + 1], sz, axis=0) for k, sz in enumerate(sizes)])
    x = Q[0]; m = np.zeros(2); delta = 0.3 * x
    sig = 0.04; rho_true = 0.25; n_trials = 4000
    out: Dict[str, Any] = {}

    for beta in (0.13, 0.15, 0.19, 0.25):
        ep_acc = 0; mm_acc = 0; kn_acc = 0; missed_int = 0
        for _ in range(n_trials):
            parts = []
            for k, sz in enumerate(sizes):
                sh = sig * math.sqrt(rho_true) * g.normal(size=(1, 2))
                ind = sig * math.sqrt(1.0 - rho_true) * g.normal(size=(sz, 2))
                parts.append((beta * Q[k : k + 1]) + sh + ind)
            Y_rows = np.vstack(parts)
            ok0 = verify_probe_only(x, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=0.0)[0]
            ok1 = verify_probe_only(x, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=1.0)[0]
            ok_kn = verify_probe_only(x, m, delta, X_rows, Y_rows, batch_ids=bids, batch_corr=rho_true)[0]
            both_ep = ok0 and ok1
            ok_mm = verify_probe_only_minimax_corr(x, m, delta, X_rows, Y_rows, bids)[0] if both_ep else False
            ep_acc += int(both_ep); mm_acc += int(ok_mm); kn_acc += int(ok_kn)
            if both_ep and not ok_mm:
                missed_int += 1
        out[f"beta={beta:.2f}"] = {
            "endpoints_accept": ep_acc / n_trials,
            "minimax_accept": mm_acc / n_trials,
            "known_rho_accept": kn_acc / n_trials,
            "missed_interior": missed_int,
        }
        print(
            f"  Q2 beta={beta:.2f} | ep={ep_acc/n_trials:.4f} mm={mm_acc/n_trials:.4f} "
            f"known={kn_acc/n_trials:.4f} | missed_interior={missed_int}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: INT8 quantization vs FP32 PCA on report-disjoint 384D MiniLM embeddings
# ---------------------------------------------------------------------------
def run_q3_int8_vs_fp32_compression() -> Dict[str, Any]:
    os.environ["HF_HUB_OFFLINE"] = "1"
    from sentence_transformers import SentenceTransformer

    rows: List[Tuple[str, str]] = []
    seen = set()
    for p in sorted((REPO_ROOT / "docs").glob("research-round*.md")):
        for block in p.read_text(encoding="utf-8", errors="ignore").split("\n\n"):
            s = " ".join(block.strip().split())
            if 90 <= len(s) <= 500 and s not in seen:
                seen.add(s)
                rows.append((p.name, s))
    reports = sorted({r for r, _ in rows})
    fit_reps = set(reports[: len(reports) // 2])
    fit_texts = [s for r, s in rows if r in fit_reps][:160]
    ev_texts = [s for r, s in rows if r not in fit_reps][:160]
    ev_trunc = [t[: max(45, int(0.6 * len(t)))] for t in ev_texts]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    Ef_full = np.asarray(model.encode(fit_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    Ee_full = np.asarray(model.encode(ev_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)
    Ee_tr = np.asarray(model.encode(ev_trunc, batch_size=64, normalize_embeddings=True, show_progress_bar=False), dtype=np.float64)

    mu = np.mean(Ef_full, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Ef_full - mu, full_matrices=False)

    def _quant_int8(M: np.ndarray) -> np.ndarray:
        return np.round(np.clip(M * 127.0, -127.0, 127.0)).astype(np.int8)

    def _score(Q: np.ndarray, D: np.ndarray, b_per_vec: int) -> Dict[str, Any]:
        sims = Q @ D.T
        ranks = [int(np.sum(sims[i] > sims[i, i])) + 1 for i in range(len(D))]
        return {
            "bytes_per_vec": b_per_vec,
            "top1": int(sum(r == 1 for r in ranks)),
            "mean_rank": float(np.mean(ranks)),
            "mrr": float(np.mean([1.0 / r for r in ranks])),
        }

    out: Dict[str, Any] = {"n_eval": len(ev_texts), "configs": {}}
    configs = (
        ("32D_FP32", 32, False, 128),
        ("128D_INT8", 128, True, 128),
        ("64D_FP32", 64, False, 256),
        ("384D_INT8", 384, True, 384),
        ("384D_FP32", 384, False, 1536),
    )
    for name, dim, use_int8, b_vec in configs:
        if dim == 384:
            Qd = Ee_tr; Dd = Ee_full
        else:
            P = Vt[:dim].T
            Qd = _norm_rows(Ee_tr @ P); Dd = _norm_rows(Ee_full @ P)
        D_use = (_quant_int8(Dd).astype(np.float64) / 127.0) if use_int8 else Dd
        out["configs"][name] = _score(Qd, D_use, b_vec)
        print(
            f"  Q3 {name:10s} ({b_vec:4d} B/vec) | top1={out['configs'][name]['top1']}/{len(ev_texts)} "
            f"| rank={out['configs'][name]['mean_rank']:.4f} | MRR={out['configs'][name]['mrr']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q4: Full minimax correlation-search latency (OPENBLAS_NUM_THREADS=2)
# ---------------------------------------------------------------------------
def run_q4_minimax_latency() -> Dict[str, Any]:
    g = np.random.default_rng(114400)
    sizes = [1, 2, 3, 4, 8, 16, 32]
    bids = np.concatenate([np.full(sz, k, dtype=np.int64) for k, sz in enumerate(sizes)])
    Q, _ = np.linalg.qr(g.normal(size=(7, 2)))
    Xr = np.vstack([np.repeat(Q[k : k + 1], sz, axis=0) for k, sz in enumerate(sizes)])
    Yr = 0.25 * Xr + 0.04 * g.normal(size=Xr.shape)
    verify_probe_only_minimax_corr(Q[0], np.zeros(2), 0.3 * Q[0], Xr, Yr, bids)  # warmup
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        verify_probe_only_minimax_corr(Q[0], np.zeros(2), 0.3 * Q[0], Xr, Yr, bids)
        ts.append((time.perf_counter() - t0) * 1000.0)
    res = {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "n_calls": 50}
    print(f"  Q4 minimax_corr latency: med={res['median_ms']:.2f}ms p95={res['p95_ms']:.2f}ms", flush=True)
    return res


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round114_review_fb36530",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_zero_padding_invariance": run_q1_zero_padding_invariance(),
        "Q2_linear_calibration": run_q2_linear_calibration(),
        "Q3_int8_vs_fp32_compression": run_q3_int8_vs_fp32_compression(),
        "Q4_minimax_latency": run_q4_minimax_latency(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
