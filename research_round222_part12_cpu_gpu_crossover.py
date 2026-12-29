#!/usr/bin/env python3
"""
research_round222_part12_cpu_gpu_crossover.py — Round 222 Extended Programme
(#37 CPU vs GPU crossover economics) referencing frozen `round222_worker.py`
(`5abe71efd023...`):
  Benchmarks exact FP32 matrix-multiply retrieval on real MiniLM 384-d
  embeddings (`~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz`) across:
    - Corpus sizes `N in {1000, 10000, 57638, 100000}`
    - Query batch sizes `B in {1, 8, 32, 128}`
  Measures CPU FP32 vs GPU FP32 (including host-to-device query transfer and
  CUDA synchronization) and reports crossover speedup ratios.

Writes runs_v3/research_round222_part12_cpu_gpu/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part12_cpu_gpu"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
    npz = np.load(str(REAL_NPZ))
    D_all = np.ascontiguousarray(npz["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(npz["Q"], dtype=np.float32)

    ns = [1_000, 10_000, 57_638, 100_000]
    bs = [1, 8, 32, 128]
    grid: Dict[str, Any] = {}

    for N in ns:
        Dn = D_all[:N]
        Dg = torch.from_numpy(Dn).cuda() if cuda_ok else None
        for B in bs:
            Qb = np.ascontiguousarray(Q_all[:B], dtype=np.float32)
            # CPU warmup + median of 5
            _ = Dn @ Qb.T
            c_times = []
            for _ in range(5):
                ts = time.perf_counter()
                _ = Dn @ Qb.T
                c_times.append((time.perf_counter() - ts) * 1000.0)
            cpu_ms = float(np.median(c_times))

            gpu_ms = None
            speedup = None
            if cuda_ok and Dg is not None:
                qg_w = torch.from_numpy(Qb).cuda()
                _ = Dg @ qg_w.T
                torch.cuda.synchronize()
                g_times = []
                for _ in range(5):
                    ts = time.perf_counter()
                    qg = torch.from_numpy(Qb).cuda()
                    scores = Dg @ qg.T
                    _ = scores.topk(10, dim=0)
                    torch.cuda.synchronize()
                    g_times.append((time.perf_counter() - ts) * 1000.0)
                gpu_ms = float(np.median(g_times))
                speedup = round(cpu_ms / max(gpu_ms, 1e-9), 2)

            grid[f"N{N}_B{B}"] = {
                "N": N,
                "B": B,
                "cpu_fp32_ms": round(cpu_ms, 4),
                "gpu_fp32_ms": round(gpu_ms, 4) if gpu_ms is not None else None,
                "gpu_speedup_x": speedup,
            }

    payload: Dict[str, Any] = {
        "round": "222_part12_cpu_gpu_crossover",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "grid": grid,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p12 ok=True gpu={gpu_name} N100k_B1={grid['N100000_B1']['gpu_speedup_x']}x N100k_B128={grid['N100000_B128']['gpu_speedup_x']}x worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
