#!/usr/bin/env python3
"""
research_round201_part6.py — Implements and benchmarks `rerank_selective_fp64_v201`
(the `all_adjacent_10` interior-gap selective FP64 reranker motivated by
Round 201 Parts 4–5):
  - Fast path: FP32 dot product + top-11 selection.
  - Trigger:   if `min_{j=1..10}(s_j - s_{j+1}) < tau`, recompute exact FP64
               scores on ONLY the top-11 candidates (or full row if cutoff gap
               also `< tau`)!
  - Benchmarks pure FP32 vs selective FP64 (`tau=1e-5`) vs full FP64 on
    1,000 real queries x 57,638 real MiniLM docs, AND verifies it catches a
    deliberately injected interior rank 2/3 near-tie (`delta=1e-7`).

Writes runs_v3/research_round201_part6/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round201_part6"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def rerank_selective_fp64_v201(
    D32: np.ndarray,
    q32: np.ndarray,
    k: int = 10,
    tau: float = 1e-5,
) -> Tuple[List[int], str]:
    s32 = D32 @ q32
    idx_cand = np.argpartition(-s32, k)[:k + 1]
    order_local = np.argsort(-s32[idx_cand], kind="mergesort")
    top_idx = idx_cand[order_local]
    top_sc = s32[top_idx]
    gaps = top_sc[:k] - top_sc[1:k + 1]
    if float(gaps.min()) >= tau:
        return [int(x) for x in top_idx[:k]], "fp32"
    # Interior or cutoff gap below tau: exact FP64 rerank on candidate set (or full if cutoff gap < tau)
    q64 = q32.astype(np.float64)
    if float(gaps[k - 1]) < tau:
        s64 = D32.astype(np.float64) @ q64
        top64 = np.argsort(-s64, kind="mergesort")[:k]
        return [int(x) for x in top64], "fp64_full"
    s64_c = D32[top_idx].astype(np.float64) @ q64
    ord_c = np.argsort(-s64_c, kind="mergesort")[:k]
    return [int(top_idx[i]) for i in ord_c], "fp64_cand"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D32 = np.asarray(data["D"][:57_638], dtype=np.float32)
    Q32 = np.asarray(data["Q"][:1000], dtype=np.float32)
    D64 = D32.astype(np.float64)

    # Synthetic interior rank 2/3 near-tie control (delta=1e-7)
    rng = np.random.default_rng(20160)
    d = 384
    q_syn = rng.normal(size=d); q_syn /= np.linalg.norm(q_syn)
    u = rng.normal(size=d); u -= (u @ q_syn) * q_syn; u /= np.linalg.norm(u)
    x_top = 0.85 * q_syn + np.sqrt(1 - 0.85**2) * u
    x_r2 = 0.65 * q_syn + np.sqrt(1 - 0.65**2) * u
    x_r3 = (0.65 - 1e-7) * q_syn + np.sqrt(1 - (0.65 - 1e-7)**2) * u
    bg = np.zeros((15, d), dtype=np.float64)
    for j in range(15):
        v = rng.normal(size=d); v -= (v @ q_syn) * q_syn; v /= np.linalg.norm(v)
        sc = 0.1 + 0.02 * j
        bg[j] = sc * q_syn + np.sqrt(1 - sc**2) * v
    X_syn = np.vstack([x_top, x_r2, x_r3, bg]).astype(np.float32)
    syn_ids, syn_mode = rerank_selective_fp64_v201(X_syn, q_syn.astype(np.float32), k=10, tau=1e-5)
    syn_ok = (syn_mode == "fp64_cand" and syn_ids[:3] == [0, 1, 2])

    # Real benchmark: 200 paired queries across pure FP32 / selective FP64 / full FP64
    n_bench = 200
    t_fp32, t_sel, t_fp64 = [], [], []
    modes: Dict[str, int] = {"fp32": 0, "fp64_cand": 0, "fp64_full": 0}
    mismatches_sel = 0
    for i in range(n_bench):
        q = Q32[i]
        ts = time.perf_counter()
        s32 = D32 @ q
        _ = np.argsort(-s32, kind="mergesort")[:10]
        t_fp32.append((time.perf_counter() - ts) * 1000.0)

        ts = time.perf_counter()
        sel_ids, mode = rerank_selective_fp64_v201(D32, q, k=10, tau=1e-5)
        t_sel.append((time.perf_counter() - ts) * 1000.0)
        modes[mode] += 1

        ts = time.perf_counter()
        s64 = D64 @ q.astype(np.float64)
        ref_ids = [int(x) for x in np.argsort(-s64, kind="mergesort")[:10]]
        t_fp64.append((time.perf_counter() - ts) * 1000.0)
        if sel_ids != ref_ids:
            mismatches_sel += 1

    m32 = float(np.median(t_fp32))
    msel = float(np.median(t_sel))
    m64 = float(np.median(t_fp64))
    payload = {
        "round": "201_part6_selective_fp64_reranker",
        "commit": _git_head(),
        "review_commit": "bbb41d9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "interior_near_tie_control": {"mode": syn_mode, "top3": syn_ids[:3], "ok": syn_ok},
        "n_bench_queries": n_bench,
        "modes": modes,
        "mismatches_vs_fp64": mismatches_sel,
        "median_ms": {"fp32": round(m32, 3), "selective_fp64": round(msel, 3), "full_fp64": round(m64, 3)},
        "speedup_selective_vs_full_fp64": round(m64 / max(msel, 1e-6), 2),
        "all_ok": bool(syn_ok and mismatches_sel == 0 and msel < m64),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R201p6 sel_fp64 ok={payload['all_ok']} syn={payload['interior_near_tie_control']} modes={modes} mm={mismatches_sel} med={payload['median_ms']} spd_vs_64={payload['speedup_selective_vs_full_fp64']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
