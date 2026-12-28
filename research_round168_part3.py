#!/usr/bin/env python3
"""
research_round168_part3.py — Round 168 Part 3 addressing #7 (randomized-order
1,000-query paired FP32 vs tiled INT8 + bounded exact rerank on cached real
MiniLM embeddings, eliminating fixed-order bias noted in review commit 69f574c).

Writes runs_v3/research_round168_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round168_part3"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _exact_topk(scores: np.ndarray, k: int = 10) -> np.ndarray:
    idx = np.argpartition(-scores, k - 1)[:k]
    order = np.lexsort((idx, -scores[idx]))
    return idx[order]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    X = z["D"][:50000].astype(np.float32, copy=True)
    Q = z["Q"].astype(np.float32, copy=True)
    n_q = int(Q.shape[0])

    mx = np.max(np.abs(X), axis=1)
    scales = np.where(mx == 0, 1.0, mx).astype(np.float32) / 127.0
    Q8 = np.rint(X / scales[:, None]).clip(-127, 127).astype(np.int8)
    radii = np.linalg.norm(X - (Q8.astype(np.float32) * scales[:, None]), axis=1).astype(np.float32)

    fp32_ms = np.zeros(n_q, dtype=np.float64)
    int8_ms = np.zeros(n_q, dtype=np.float64)
    cand_counts = np.zeros(n_q, dtype=np.int64)
    exact_matches = 0
    tile = 8192
    rng = np.random.default_rng(168700)
    fp32_first_count = 0

    for i in range(n_q):
        qv = Q[i]
        qn = float(np.linalg.norm(qv))
        order = rng.permutation(2)
        if int(order[0]) == 0:
            fp32_first_count += 1
        ref = got = None
        for m in order:
            if m == 0:
                t1 = time.perf_counter()
                ref = _exact_topk(X @ qv, 10)
                fp32_ms[i] = (time.perf_counter() - t1) * 1000.0
            else:
                t1 = time.perf_counter()
                approx = np.empty(X.shape[0], dtype=np.float32)
                for s in range(0, X.shape[0], tile):
                    e = min(X.shape[0], s + tile)
                    approx[s:e] = (Q8[s:e].astype(np.float32) * scales[s:e, None]) @ qv
                seeds = np.argpartition(-approx, 15)[:16]
                s_ex = X[seeds] @ qv
                thr = float(np.partition(s_ex, len(s_ex) - 10)[len(s_ex) - 10])
                cand = np.flatnonzero(approx + qn * radii >= thr - 1e-5)
                all_ids = np.unique(np.concatenate([seeds, cand]))
                all_sc = X[all_ids] @ qv
                ord_i = np.lexsort((all_ids, -all_sc))[:10]
                got = all_ids[ord_i]
                int8_ms[i] = (time.perf_counter() - t1) * 1000.0
                cand_counts[i] = int(all_ids.shape[0])
        if np.array_equal(got, ref):
            exact_matches += 1

    def _boot_ci(pct: float) -> list[float]:
        diffs = []
        for _ in range(2000):
            idx = rng.integers(0, n_q, size=n_q)
            diffs.append(float(np.percentile(int8_ms[idx], pct) - np.percentile(fp32_ms[idx], pct)))
        return [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)]

    payload = {
        "round": "168_part3",
        "commit": _git_head(),
        "review_commit": "69f574c",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": int(X.shape[0]),
        "n_queries": n_q,
        "fp32_first_count": fp32_first_count,
        "exact_ordered_top10_matches": exact_matches,
        "mean_rerank_candidates": round(float(np.mean(cand_counts)), 2),
        "fp32_payload_mb": round(float(X.nbytes) / (1024.0 * 1024.0), 2),
        "int8_compressed_mb": round(float(Q8.nbytes + scales.nbytes + radii.nbytes) / (1024.0 * 1024.0), 2),
        "fp32_p50_p95_p99_ms": [round(float(np.percentile(fp32_ms, p)), 3) for p in (50, 95, 99)],
        "int8_tiled_p50_p95_p99_ms": [round(float(np.percentile(int8_ms, p)), 3) for p in (50, 95, 99)],
        "paired_diff_ci95_p50_ms": _boot_ci(50),
        "paired_diff_ci95_p95_ms": _boot_ci(95),
        "paired_diff_ci95_p99_ms": _boot_ci(99),
        "all_ok": bool(exact_matches == n_q),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(
        f"R168p3 1000q_rand exact={exact_matches}/{n_q} fp32_first={fp32_first_count} "
        f"fp32={payload['fp32_p50_p95_p99_ms']} int8={payload['int8_tiled_p50_p95_p99_ms']} "
        f"ci99={payload['paired_diff_ci95_p99_ms']}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
