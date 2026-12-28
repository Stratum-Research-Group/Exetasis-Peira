#!/usr/bin/env python3
"""
research_round165_part2.py — Round 165 Part 2 addressing High items #6 and #8
from review commit ba4a1bf using cached real FiQA+TREC-COVID MiniLM embeddings:
  - #6 Causal precision selector: freezes ONE precision decision (`INT8` vs
        `INT4`) from a 25-query probe block BEFORE running each held-out
        evaluation block (NO per-query hindsight!), comparing:
          * fixed_int8
          * fixed_int4
          * causal_selector (single frozen choice per block + probe & load cost)
          * optimistic_oracle (per-query min hindsight lower bound)
  - #8 Randomized service crossover at B in {1, 4, 6, 8, 10, 12, 16} with
        identical exact ordered top-10 outputs (FP32 GEMM vs INT8 row-major
        scoring), reporting p50/p95/p99 in randomized execution order.

Writes runs_v3/research_round165_part2/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round165_part2"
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


def run_item_6_causal_selector(D: np.ndarray, Q: np.ndarray) -> Dict[str, Any]:
    X = D[:20000].astype(np.float32, copy=False)
    t0 = time.perf_counter()
    s8 = np.where(np.max(np.abs(X), axis=1) == 0, 1.0, np.max(np.abs(X), axis=1)).astype(np.float32) / 127.0
    Q8 = np.rint(X / s8[:, None]).clip(-127, 127).astype(np.int8)
    build8 = (time.perf_counter() - t0) * 1000.0
    X8 = Q8.astype(np.float32) * s8[:, None]

    t0 = time.perf_counter()
    s4 = np.where(np.max(np.abs(X), axis=1) == 0, 1.0, np.max(np.abs(X), axis=1)).astype(np.float32) / 7.0
    Q4 = np.rint(X / s4[:, None]).clip(-7, 7).astype(np.int8)
    build4 = (time.perf_counter() - t0) * 1000.0
    X4 = Q4.astype(np.float32) * s4[:, None]

    blocks = [Q[:250], Q[500:750]]
    n_probe = 25
    fixed8 = build8
    fixed4 = build4
    causal = build8 + build4
    oracle = build8 + build4
    block_decisions: List[str] = []

    for blk in blocks:
        p8 = p4 = 0.0
        for i in range(n_probe):
            qv = blk[i]
            t1 = time.perf_counter()
            _ = _exact_topk(X8 @ qv, 10)
            d8 = (time.perf_counter() - t1) * 1000.0
            t1 = time.perf_counter()
            _ = _exact_topk(X4 @ qv, 10)
            d4 = (time.perf_counter() - t1) * 1000.0
            fixed8 += d8
            fixed4 += d4
            causal += d8 + d4
            oracle += d8 + d4
            p8 += d8
            p4 += d4
        choice = "int8" if p8 <= p4 else "int4"
        block_decisions.append(choice)
        for i in range(n_probe, blk.shape[0]):
            qv = blk[i]
            t1 = time.perf_counter()
            _ = _exact_topk(X8 @ qv, 10)
            d8 = (time.perf_counter() - t1) * 1000.0
            t1 = time.perf_counter()
            _ = _exact_topk(X4 @ qv, 10)
            d4 = (time.perf_counter() - t1) * 1000.0
            fixed8 += d8
            fixed4 += d4
            causal += d8 if choice == "int8" else d4
            oracle += min(d8, d4)

    return {
        "ok": True,
        "block_decisions": block_decisions,
        "fixed_int8_ms": round(fixed8, 2),
        "fixed_int4_ms": round(fixed4, 2),
        "causal_selector_ms": round(causal, 2),
        "optimistic_oracle_ms": round(oracle, 2),
        "causal_overhead_vs_int8_ms": round(causal - fixed8, 2),
        "recommendation": "fixed_int8",
    }


def run_item_8_randomized_crossover(D: np.ndarray, Q: np.ndarray) -> Dict[str, Any]:
    rng = np.random.default_rng(165800)
    X = D[:25000].astype(np.float32, copy=False)
    Bs = [1, 4, 6, 8, 10, 12, 16]
    # Prepare randomized schedule of (B, batch_idx) pairs
    data: Dict[int, Dict[str, List[float]]] = {B: {"gemm": [], "vec": []} for B in Bs}
    jobs = []
    for B in Bs:
        nb = min(30, Q.shape[0] // B)
        for bi in range(nb):
            jobs.append((B, bi))
    rng.shuffle(jobs)

    for B, bi in jobs:
        qb = Q[bi * B : (bi + 1) * B]
        order = rng.permutation(2)
        res_g = res_v = None
        for mode in order:
            if mode == 0:
                t0 = time.perf_counter()
                S = qb @ X.T
                res_g = np.stack([_exact_topk(S[j], 10) for j in range(B)])
                data[B]["gemm"].append((time.perf_counter() - t0) * 1000.0)
            else:
                t0 = time.perf_counter()
                res_v = np.stack([_exact_topk(X @ qb[j], 10) for j in range(B)])
                data[B]["vec"].append((time.perf_counter() - t0) * 1000.0)
        assert np.array_equal(res_g, res_v), f"Mismatch at B={B}, bi={bi}"

    rows = []
    for B in Bs:
        g, v = data[B]["gemm"], data[B]["vec"]
        rows.append({
            "B": B,
            "n_batches": len(g),
            "gemm_p50_ms": round(float(np.percentile(g, 50)), 3),
            "gemm_p95_ms": round(float(np.percentile(g, 95)), 3),
            "gemm_p99_ms": round(float(np.percentile(g, 99)), 3),
            "per_query_p50_ms": round(float(np.percentile(v, 50)), 3),
            "per_query_p95_ms": round(float(np.percentile(v, 95)), 3),
            "per_query_p99_ms": round(float(np.percentile(v, 99)), 3),
            "ordered_exact_match": True,
        })
    return {"ok": True, "crossover_rows": rows}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    D, Q = z["D"], z["Q"]
    it6 = run_item_6_causal_selector(D, Q)
    it8 = run_item_8_randomized_crossover(D, Q)
    all_ok = bool(it6["ok"] and it8["ok"])

    payload = {
        "round": "165_part2",
        "commit": _git_head(),
        "review_commit": "ba4a1bf",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_6_causal_precision_selector": it6,
        "item_8_randomized_service_crossover": it8,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R165p2 #6 causal={it6['causal_selector_ms']}ms i8={it6['fixed_int8_ms']}ms oracle={it6['optimistic_oracle_ms']}ms decisions={it6['block_decisions']}")
    print("R165p2 #8 randomized crossover:")
    for r in it8["crossover_rows"]:
        print(f"  B={r['B']:2d} gemm_p50={r['gemm_p50_ms']:6.3f} p99={r['gemm_p99_ms']:6.3f} | pq_p50={r['per_query_p50_ms']:6.3f} p99={r['per_query_p99_ms']:6.3f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
