#!/usr/bin/env python3
"""
research_round265_part2_rerank_storage_economics.py — Round 265 Part 2 (R264 #44–#45)
referencing frozen `round241_worker.py` and `round264_worker.py`.

Measures original-FP32 `C=40` (and `C=20`) reranking economics from:
  - Resident host RAM (`np.ndarray`)
  - Memory-mapped storage (`np.load(..., mmap_mode="r")`)
on real cached `real_100k_fiqa_tcov_minilm.npz` (`100k x 384` FP32), plus exact
host/GPU/transfer byte accounting extrapolated transparently to `1M` docs.

Writes runs_v3/research_round265_part2_rerank_storage_economics/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round265_part2_rerank_storage_economics"
NPZ_PATH = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bench_rerank(D_src: Any, Q_np: np.ndarray, cand_ids: np.ndarray) -> Dict[str, Any]:
    n_q = cand_ids.shape[0]
    lats = np.empty(n_q, dtype=np.float64)
    # Warm 5 queries
    for i in range(5):
        c = cand_ids[i]
        s = D_src[c] @ Q_np[i]
        _ = c[np.lexsort((c, -s))[:10]]
    for i in range(n_q):
        c = cand_ids[i]
        t0 = time.perf_counter()
        s = D_src[c] @ Q_np[i]
        _ = c[np.lexsort((c, -s))[:10]]
        lats[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "n_queries": int(n_q),
        "p50_ms": round(float(np.percentile(lats, 50)), 4),
        "p99_ms": round(float(np.percentile(lats, 99)), 4),
        "mean_ms": round(float(np.mean(lats)), 4),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    raw = np.load(NPZ_PATH)
    D_fp32 = np.ascontiguousarray(raw["D"].astype(np.float32))
    Q_fp32 = np.ascontiguousarray(raw["Q"][:300].astype(np.float32))
    n_docs, dim = D_fp32.shape

    Dg_fp16 = torch.from_numpy(D_fp32.astype(np.float16)).to(device)
    Qg_fp16 = torch.from_numpy(Q_fp32.astype(np.float16)).to(device)
    with torch.no_grad():
        cand20 = torch.topk(Qg_fp16 @ Dg_fp16.T, 20, dim=1).indices.cpu().numpy()
        cand40 = torch.topk(Qg_fp16 @ Dg_fp16.T, 40, dim=1).indices.cpu().numpy()
    gpu_fp16_bytes = int(Dg_fp16.numel() * Dg_fp16.element_size())
    host_fp32_bytes = int(D_fp32.nbytes)
    del Dg_fp16, Qg_fp16
    torch.cuda.empty_cache()

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        npy_p = Path(td) / "D_fp32.npy"
        np.save(npy_p, D_fp32)
        D_mmap = np.load(npy_p, mmap_mode="r")
        for c_val, c_arr in ((20, cand20), (40, cand40)):
            ram_res = _bench_rerank(D_fp32, Q_fp32, c_arr)
            mm_res = _bench_rerank(D_mmap, Q_fp32, c_arr)
            rows.append({
                "candidate_depth_C": c_val,
                "fp32_bytes_gathered_per_query": int(c_val * dim * 4),
                "resident_ram": ram_res,
                "mmap_file_backed": mm_res,
                "mmap_to_ram_p50_ratio": round(mm_res["p50_ms"] / max(ram_res["p50_ms"], 1e-9), 2),
            })
        del D_mmap

    out = {
        "round": "265_part2_rerank_storage_economics",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v264_sha256": _sha256_file(REPO_ROOT / "round264_worker.py"),
        "corpus": "real_100k_fiqa_tcov_minilm",
        "n_docs": int(n_docs),
        "dim": int(dim),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "memory_accounting_100k": {
            "host_fp32_mb": round(host_fp32_bytes / 1e6, 2),
            "gpu_fp16_mb": round(gpu_fp16_bytes / 1e6, 2),
            "gpu_to_host_ratio": round(gpu_fp16_bytes / host_fp32_bytes, 2),
        },
        "extrapolated_1m_384d": {
            "host_fp32_mb": round(10 * host_fp32_bytes / 1e6, 2),
            "gpu_fp16_mb": round(10 * gpu_fp16_bytes / 1e6, 2),
            "c40_rerank_gather_kb_per_query": round((40 * dim * 4) / 1024.0, 2),
        },
        "benchmarks": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
