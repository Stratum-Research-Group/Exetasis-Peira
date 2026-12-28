#!/usr/bin/env python3
"""
research_round167_part4.py — Round 167 Part 4 addressing #6 (1,000-query
paired FP32 vs tiled INT8 + bounded exact rerank retrieval comparison on real
cached MiniLM embeddings, with paired bootstrap 95% CIs from review commit
adec0fc).

Writes runs_v3/research_round167_part4/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round167_part4"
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

    fp32_ms: List[float] = []
    int8_ms: List[float] = []
    cand_counts: List[int] = []
    exact_matches = 0
    tile = 8192

    for i in range(n_q):
        qv = Q[i]
        qn = float(np.linalg.norm(qv))
        t1 = time.perf_counter()
        ref = _exact_topk(X @ qv, 10)
        fp32_ms.append((time.perf_counter() - t1) * 1000.0)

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
        int8_ms.append((time.perf_counter() - t1) * 1000.0)
        cand_counts.append(int(all_ids.shape[0]))
        if np.array_equal(got, ref):
            exact_matches += 1

    f_arr = np.asarray(fp32_ms)
    i_arr = np.asarray(int8_ms)
    diff = i_arr - f_arr
    rng = np.random.default_rng(167600)
    boot_p99 = []
    for _ in range(2000):
        idx = rng.integers(0, n_q, size=n_q)
        boot_p99.append(float(np.percentile(i_arr[idx], 99) - np.percentile(f_arr[idx], 99)))
    ci_lo, ci_hi = float(np.percentile(boot_p99, 2.5)), float(np.percentile(boot_p99, 97.5))

    payload = {
        "round": "167_part4",
        "commit": _git_head(),
        "review_commit": "adec0fc",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": int(X.shape[0]),
        "n_queries": n_q,
        "fp32_p50_ms": round(float(np.percentile(f_arr, 50)), 3),
        "fp32_p95_ms": round(float(np.percentile(f_arr, 95)), 3),
        "fp32_p99_ms": round(float(np.percentile(f_arr, 99)), 3),
        "int8_tiled_p50_ms": round(float(np.percentile(i_arr, 50)), 3),
        "int8_tiled_p95_ms": round(float(np.percentile(i_arr, 95)), 3),
        "int8_tiled_p99_ms": round(float(np.percentile(i_arr, 99)), 3),
        "paired_p99_diff_ms_ci95": [round(ci_lo, 3), round(ci_hi, 3)],
        "mean_rerank_candidates": round(float(np.mean(cand_counts)), 2),
        "exact_ordered_top10_matches": exact_matches,
        "all_ok": bool(exact_matches == n_q),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(
        f"R167p4 1000q exact={exact_matches}/{n_q} mean_cands={payload['mean_rerank_candidates']} | "
        f"fp32=({payload['fp32_p50_ms']}/{payload['fp32_p95_ms']}/{payload['fp32_p99_ms']})ms "
        f"int8=({payload['int8_tiled_p50_ms']}/{payload['int8_tiled_p95_ms']}/{payload['int8_tiled_p99_ms']})ms "
        f"ci95={payload['paired_p99_diff_ms_ci95']}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
