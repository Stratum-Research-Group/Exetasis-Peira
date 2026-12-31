#!/usr/bin/env python3
"""
research_round269_part7_storage_temp.py — Round 269 Part 7 (#47–#48)
CPU-only 1M-document storage-temperature decomposition (zero GPU VRAM used).

Replays 128 deterministic C=40 candidate sets against the real cached
`~/.cache/exetasis_beir/real_1m_nq_minilm_fp16.npy` (1,000,000 x 384 FP16,
768 MB) comparing:
  1. Read-only `mmap` — first-touch pass
  2. Read-only `mmap` — warm pass
  3. Resident RAM — warm pass

Records per-query p50/p95/p99/mean latency (ms), minor/major page-fault deltas
(`resource.getrusage`), and exact ordered top-10 parity across all 128 queries.

Writes runs_v3/research_round269_part7_storage_temp/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round269_part7_storage_temp"
NQ_FP16 = Path.home() / ".cache" / "exetasis_beir" / "real_1m_nq_minilm_fp16.npy"
N_QUERIES = 128
C = 40
TOP_K = 10


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bench_pass(mat: np.ndarray, queries: np.ndarray, cand_ids: np.ndarray) -> Dict[str, Any]:
    r0 = resource.getrusage(resource.RUSAGE_SELF)
    lats_ms: List[float] = []
    outputs: List[List[int]] = []
    t_wall0 = time.perf_counter()
    for i in range(queries.shape[0]):
        ids_i = cand_ids[i]
        q_i = queries[i]
        t0 = time.perf_counter()
        vecs = np.asarray(mat[ids_i], dtype=np.float32)
        scores = vecs @ q_i
        order = np.lexsort((ids_i, -scores))[:TOP_K]
        top_ids = ids_i[order].tolist()
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        outputs.append(top_ids)
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    r1 = resource.getrusage(resource.RUSAGE_SELF)
    arr = np.asarray(lats_ms, dtype=np.float64)
    return {
        "n_queries": int(queries.shape[0]),
        "wall_ms": round(wall_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "minflt_delta": int(r1.ru_minflt - r0.ru_minflt),
        "majflt_delta": int(r1.ru_majflt - r0.ru_majflt),
        "outputs": outputs,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assert NQ_FP16.exists(), f"missing {NQ_FP16}"

    rng = np.random.default_rng(26907)
    mm = np.load(NQ_FP16, mmap_mode="r")
    assert mm.shape == (1_000_000, 384), f"unexpected shape {mm.shape}"
    cand_ids = np.stack([rng.choice(1_000_000, size=C, replace=False) for _ in range(N_QUERIES)]).astype(np.int64)
    queries = rng.standard_normal((N_QUERIES, 384), dtype=np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    mm_first = _bench_pass(mm, queries, cand_ids)
    mm_warm = _bench_pass(mm, queries, cand_ids)

    t_load0 = time.perf_counter()
    ram = np.array(mm, copy=True)
    ram_load_ms = (time.perf_counter() - t_load0) * 1000.0
    ram_warm = _bench_pass(ram, queries, cand_ids)

    parity_mm_first = sum(a == b for a, b in zip(mm_first["outputs"], ram_warm["outputs"]))
    parity_mm_warm = sum(a == b for a, b in zip(mm_warm["outputs"], ram_warm["outputs"]))

    # Strip raw output lists from summary JSON to keep manifest compact
    for d in (mm_first, mm_warm, ram_warm):
        d.pop("outputs", None)

    all_ok = (parity_mm_first == N_QUERIES) and (parity_mm_warm == N_QUERIES)
    out = {
        "round": "269_part7_storage_temp",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "corpus_file": str(NQ_FP16),
        "shape": [1_000_000, 384],
        "dtype": "float16",
        "c_depth": C,
        "top_k": TOP_K,
        "ram_load_ms": round(ram_load_ms, 2),
        "mmap_first_touch": mm_first,
        "mmap_warm": mm_warm,
        "ram_warm": ram_warm,
        "parity_mmap_first_vs_ram": f"{parity_mm_first}/{N_QUERIES}",
        "parity_mmap_warm_vs_ram": f"{parity_mm_warm}/{N_QUERIES}",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
