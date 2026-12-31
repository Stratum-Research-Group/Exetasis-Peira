#!/usr/bin/env python3
"""
research_round267_part2_c40_batched_serving.py — Round 267 Part 2 (#38–#40, #46)
referencing frozen `round241_worker.py` and `round267_worker.py`.

Benchmarks the frozen `C=40` FP16 candidate generation + original-FP32 reranking
default inside a timed batched serving path on real `100k x 384` embeddings
(`real_100k_fiqa_tcov_minilm.npz`, RTX 5060 Ti):
  - #38 Actual fixed `C=40` timed batched serving (`B in {1, 8, 16, 32, 64}`),
        including GPU FP16 scoring, `torch.topk(..., 40)`, CPU FP32 reranking,
        and `lexsort` tie-breaking inside the wall-clock timer.
  - #39 Heterogeneous per-query authorization masks mixing dense (`80%`),
        sparse (`5` eligible), and empty (`0` eligible) rows inside the SAME
        batch — ZERO unauthorized disclosures.
  - #40 Complete execution accounting: processes ALL `300` queries exactly once
        (including incomplete final batch `300 % 64 = 44`) and validates every
        retained output against an independent CPU FP32 oracle.
  - #46 Candidate-expansion cost law: measures rerank latency across
        `C in {10, 20, 40, 80, 160}` (`p50`, `p99`, linear slope `us/candidate`).

Writes runs_v3/research_round267_part2_c40_batched_serving/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round267_part2_c40_batched_serving"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _norm_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    raw = np.load(NPZ_PATH)
    D_fp32 = _norm_rows(raw["D"].astype(np.float32))
    n_q = 300
    Q_fp32 = _norm_rows(raw["Q"][:n_q].astype(np.float32))
    n_docs, dim = D_fp32.shape
    rng = np.random.default_rng(26702)

    # Heterogeneous per-query authorization masks (#39):
    #   - most rows: 80% dense eligible
    #   - every 37th row: sparse (exactly 5 eligible docs)
    #   - every 73rd row: empty (0 eligible docs)
    rev_np = np.zeros((n_q, n_docs), dtype=bool)
    elig_counts = np.empty(n_q, dtype=np.int64)
    for i in range(n_q):
        if i % 73 == 0:
            rev_np[i, :] = True
            elig_counts[i] = 0
        elif i % 37 == 0:
            rev_np[i, :] = True
            chosen = rng.choice(n_docs, size=5, replace=False)
            rev_np[i, chosen] = False
            elig_counts[i] = 5
        else:
            m = rng.random(n_docs) <= 0.20
            rev_np[i] = m
            elig_counts[i] = int((~m).sum())

    # Independent CPU FP32 oracle for ALL 300 queries
    cpu_ref: List[List[int]] = []
    for i in range(n_q):
        if elig_counts[i] == 0:
            cpu_ref.append([])
            continue
        sc = np.where(rev_np[i], -1e9, D_fp32 @ Q_fp32[i])
        take = min(10, int(elig_counts[i]))
        ids = np.lexsort((np.arange(n_docs), -sc))[:take].tolist()
        cpu_ref.append([int(x) for x in ids])

    Dg_fp16 = torch.from_numpy(D_fp32.astype(np.float16)).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)

    # 1) Actual fixed C=40 timed batched serving across B in {1, 8, 16, 32, 64} (#38–#40)
    batch_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for bs in (1, 8, 16, 32, 64):
            # Warmup
            sc_w = Qg_fp16[:bs] @ Dg_fp16.T
            _ = torch.topk(sc_w, 40, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)

            outputs: List[List[int]] = [[] for _ in range(n_q)]
            visited = 0
            disclosures = 0
            tb0 = time.perf_counter()
            for s in range(0, n_q, bs):
                e = min(s + bs, n_q)
                rev_b = torch.from_numpy(rev_np[s:e]).to(device)
                sc_b = (Qg_fp16[s:e] @ Dg_fp16.T).masked_fill(rev_b, -6e4)
                cand_b = torch.topk(sc_b, 40, dim=1).indices.cpu().numpy()
                for j in range(e - s):
                    qi = s + j
                    ec = int(elig_counts[qi])
                    if ec == 0:
                        outputs[qi] = []
                    else:
                        c = cand_b[j]
                        # Intersect explicitly with eligibility for sparse safety
                        c = c[~rev_np[qi, c]]
                        if c.size == 0:
                            outputs[qi] = []
                        else:
                            s32 = D_fp32[c] @ Q_fp32[qi]
                            take = min(10, ec, c.size)
                            top = c[np.lexsort((c, -s32))[:take]].tolist()
                            outputs[qi] = [int(x) for x in top]
                    for d_id in outputs[qi]:
                        if rev_np[qi, d_id]:
                            disclosures += 1
                    visited += 1
            torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - tb0
            exact = sum(1 for i in range(n_q) if outputs[i] == cpu_ref[i])
            batch_rows.append({
                "batch_size": bs,
                "queries_visited": visited,
                "incomplete_final_batch_size": n_q % bs,
                "wall_s": round(wall_s, 4),
                "sustained_wall_qps": round(n_q / max(wall_s, 1e-9), 1),
                "exact_ordered_matches": f"{exact}/{n_q}",
                "disclosures": disclosures,
                "ok": (visited == n_q and exact == n_q and disclosures == 0),
            })

    # 2) Candidate-expansion cost law (#46): rerank latency vs C in {10, 20, 40, 80, 160}
    cost_rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        cand160 = torch.topk(Qg_fp16 @ Dg_fp16.T, 160, dim=1).indices.cpu().numpy()
    for c_val in (10, 20, 40, 80, 160):
        lats = np.empty(n_q, dtype=np.float64)
        for i in range(n_q):
            c = cand160[i, :c_val]
            tc0 = time.perf_counter()
            s = D_fp32[c] @ Q_fp32[i]
            _ = c[np.lexsort((c, -s))[:10]]
            lats[i] = (time.perf_counter() - tc0) * 1000.0
        cost_rows.append({
            "C": c_val,
            "gathered_kb": round((c_val * dim * 4) / 1024.0, 2),
            "p50_ms": round(float(np.percentile(lats, 50)), 4),
            "p99_ms": round(float(np.percentile(lats, 99)), 4),
        })
    # Fit linear slope (ms per candidate)
    xs = np.array([r["C"] for r in cost_rows], dtype=np.float64)
    ys = np.array([r["p50_ms"] for r in cost_rows], dtype=np.float64)
    slope, intercept = np.polyfit(xs, ys, 1)

    all_ok = all(r["ok"] for r in batch_rows)
    out = {
        "round": "267_part2_c40_batched_serving",
        "commit": _git_head(),
        "review_commit": "3df2d24",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm",
        "n_queries": n_q,
        "empty_rows": int(np.sum(elig_counts == 0)),
        "sparse_5_rows": int(np.sum(elig_counts == 5)),
        "dense_rows": int(np.sum(elig_counts > 5)),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "c40_batched_heterogeneous_38_40": batch_rows,
        "candidate_expansion_cost_law_46": {
            "linear_intercept_ms": round(float(intercept), 5),
            "linear_slope_us_per_cand": round(float(slope * 1000.0), 4),
            "rows": cost_rows,
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
