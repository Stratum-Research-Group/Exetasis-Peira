#!/usr/bin/env python3
"""
research_round262_part1_batched_gpu_serving.py — Round 262 Part 1
referencing frozen `round241_worker.py` and `round261_worker.py`.

Measures multi-query batched authenticated GPU serving on the cached real
100k FiQA+TREC-COVID MiniLM embeddings (`100,000 x 384` FP32) on CUDA:
  - Sweeps `batch_size in {1, 4, 8, 16, 32, 64}` with per-query authorization
    masks applied before `torch.topk`.
  - Includes CUDA sync and host transfer of top-10 indices inside the timer.
  - Reports `batch_p50_ms`, `batch_p99_ms`, `per_query_ms`, `qps`, peak VRAM,
    and exact ordered parity against the `B=1` reference.

Writes runs_v3/research_round262_part1_batched_gpu_serving/results.json
and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round262_part1_batched_gpu_serving"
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
    D_np = _norm_rows(raw["D"].astype(np.float32))
    Q_np = _norm_rows(raw["Q"][:512].astype(np.float32))
    N_DOCS = D_np.shape[0]

    # Single fixed 80%-eligible mask per store snapshot for clean B=1 vs batched parity
    rng = np.random.default_rng(26201)
    rev_mask_np = rng.random(N_DOCS) <= 0.20

    Dg = torch.from_numpy(D_np).to(device)
    Qg = torch.from_numpy(Q_np).to(device)
    rev_g = torch.from_numpy(rev_mask_np).to(device)
    torch.cuda.reset_peak_memory_stats(device)

    # Reference B=1 outputs for first 256 queries
    ref_out = np.empty((256, 10), dtype=np.int64)
    with torch.no_grad():
        for i in range(256):
            sc = (Dg @ Qg[i]).masked_fill(rev_g, -1e9)
            ref_out[i] = torch.topk(sc, 10).indices.cpu().numpy()

    rows: List[Dict[str, Any]] = []
    with torch.no_grad():
        for bs in (1, 4, 8, 16, 32, 64):
            # Warmup
            for _ in range(3):
                sc = (Qg[:bs] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                _ = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
            torch.cuda.synchronize(device)

            n_batches = 256 // bs
            n_reps = max(1, 32 // n_batches)
            batch_lats = []
            exact_ok = 0
            total_checked = 0
            for rep in range(n_reps):
                for b in range(n_batches):
                    s = b * bs
                    e = s + bs
                    torch.cuda.synchronize(device)
                    tb0 = time.perf_counter()
                    sc = (Qg[s:e] @ Dg.T).masked_fill(rev_g.unsqueeze(0), -1e9)
                    idx = torch.topk(sc, 10, dim=1).indices.cpu().numpy()
                    torch.cuda.synchronize(device)
                    batch_lats.append((time.perf_counter() - tb0) * 1000.0)
                    if rep == 0:
                        for j in range(bs):
                            if np.array_equal(idx[j], ref_out[s + j]):
                                exact_ok += 1
                            total_checked += 1

            ba = np.array(batch_lats)
            p50 = float(np.percentile(ba, 50))
            p99 = float(np.percentile(ba, 99))
            per_q_ms = p50 / bs
            qps = 1000.0 / max(per_q_ms, 1e-6)
            rows.append({
                "batch_size": bs,
                "n_timed_batches": len(batch_lats),
                "batch_p50_ms": round(p50, 3),
                "batch_p99_ms": round(p99, 3),
                "per_query_p50_ms": round(per_q_ms, 4),
                "qps_at_p50": round(qps, 1),
                "parity_vs_b1": f"{exact_ok}/{total_checked}",
                "parity_pct": round(100.0 * exact_ok / max(total_checked, 1), 2),
            })

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
    all_ok = all(r["parity_pct"] == 100.0 for r in rows)

    out = {
        "round": "262_part1_batched_gpu_serving",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm",
        "n_docs": int(N_DOCS),
        "dim": 384,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "batches": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
