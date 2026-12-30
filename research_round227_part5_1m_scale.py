#!/usr/bin/env python3
"""
research_round227_part5_1m_scale.py — Round 227 Part 5 (#15)
referencing frozen `round227_worker.py` (`556e99b15177...`):
  Benchmarks exact FP32 GPU serving on RTX 5060 Ti across 5 scales:
    - 57,638   (100% real MiniLM)
    - 100,000  (100% real MiniLM)
    - 250,000  (100k real + 150k synthetic unit vectors)
    - 500,000  (100k real + 400k synthetic unit vectors)
    - 1,000,000 (100k real + 900k synthetic unit vectors)
  Measures: cold ms, warm single-query p50/p95/p99 ms, batched QPS (1,000 q),
  matrix MiB, peak allocated VRAM MiB, whole-board nvidia-smi power draw, and
  GPU FP32 vs CPU FP32 top-10 parity check (20 queries per scale).

Writes runs_v3/research_round227_part5_1m_scale/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round227_part5_1m_scale"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _sample_power_w() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cuda_ok = bool(torch.cuda.is_available())
    assert cuda_ok, "CUDA GPU required for #15 benchmark"

    npz = np.load(str(REAL_NPZ))
    D_real = np.ascontiguousarray(npz["D"], dtype=np.float32)  # 100k x 384
    Q_raw = np.ascontiguousarray(npz["Q"], dtype=np.float32)
    n_unique_q = int(Q_raw.shape[0])
    # Build exactly 1,000 queries (cycle deterministically only if Q_raw < 1000)
    if n_unique_q >= 1000:
        Q_1k = Q_raw[:1000]
    else:
        reps = (1000 + n_unique_q - 1) // n_unique_q
        Q_1k = np.vstack([Q_raw] * reps)[:1000]
    Q_1k = Q_1k / np.maximum(np.linalg.norm(Q_1k, axis=1, keepdims=True), 1e-12)

    rng = np.random.default_rng(22715)
    # Pre-generate 900k synthetic unit vectors once (1.3 GiB RAM)
    extra_900k = rng.standard_normal((900_000, D_real.shape[1]), dtype=np.float32)
    extra_900k /= np.maximum(np.linalg.norm(extra_900k, axis=1, keepdims=True), 1e-12)

    scales_cfg = [
        ("57638_real", 57_638, 0),
        ("100k_real", 100_000, 0),
        ("250k_mixed", 250_000, 150_000),
        ("500k_mixed", 500_000, 400_000),
        ("1m_mixed", 1_000_000, 900_000),
    ]

    results: Dict[str, Any] = {}
    all_parity_ok = True
    for label, N, n_syn in scales_cfg:
        if n_syn == 0:
            Dn = D_real[:N]
        else:
            Dn = np.vstack([D_real, extra_900k[:n_syn]])
        mat_mib = round(Dn.nbytes / (1024.0 * 1024.0), 2)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Cold: H2D transfer + first query + sync
        t_c0 = time.perf_counter()
        Dg = torch.from_numpy(Dn).cuda()
        Qg = torch.from_numpy(Q_1k).cuda()
        _ = (Qg[:1] @ Dg.T).topk(10, dim=1)
        torch.cuda.synchronize()
        cold_ms = round((time.perf_counter() - t_c0) * 1000.0, 3)

        # Warm single-query p50/p95/p99 (50 distinct queries)
        ts_single: List[float] = []
        for i in range(50):
            qg1 = Qg[i : i + 1]
            ts0 = time.perf_counter()
            _ = (qg1 @ Dg.T).topk(10, dim=1)
            torch.cuda.synchronize()
            ts_single.append((time.perf_counter() - ts0) * 1000.0)

        # Batched 1,000 queries in chunks of 50 (safe VRAM ceiling!)
        t_b0 = time.perf_counter()
        gpu_top20_ids = []
        bs = 50
        for s in range(0, 1000, bs):
            tv, ti = (Qg[s : s + bs] @ Dg.T).topk(10, dim=1)
            if s == 0:
                gpu_top20_ids = ti[:20].cpu().numpy()
        torch.cuda.synchronize()
        dt_b = time.perf_counter() - t_b0
        qps = round(1000.0 / dt_b, 1)
        peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        pwr_w = _sample_power_w()

        # Parity check vs CPU NumPy FP32 on 20 queries
        S_cpu = Q_1k[:20] @ Dn.T
        cpu_ids = np.argsort(-S_cpu, axis=1)[:, :10]
        rec_hits = sum(len(set(gpu_top20_ids[i].tolist()) & set(cpu_ids[i].tolist())) for i in range(20))
        rec10 = round(rec_hits / 200.0, 5)
        parity_ok = (rec10 >= 0.995)
        all_parity_ok = all_parity_ok and parity_ok

        results[label] = {
            "N": N,
            "synthetic_added": n_syn,
            "matrix_mib": mat_mib,
            "peak_allocated_vram_mib": peak_vram_mib,
            "cold_incl_h2d_ms": cold_ms,
            "warm_single_p50_ms": round(float(np.median(ts_single)), 4),
            "warm_single_p95_ms": round(float(np.percentile(ts_single, 95)), 4),
            "warm_single_p99_ms": round(float(np.percentile(ts_single, 99)), 4),
            "batched_1k_qps": qps,
            "board_power_w": pwr_w,
            "cpu_gpu_recall_at_10_20q": rec10,
            "parity_ok": parity_ok,
        }
        print(
            f"[#15] {label:10s} N={N:>9d} mat={mat_mib:>7.1f}MiB cold={cold_ms:>7.1f}ms "
            f"p50={results[label]['warm_single_p50_ms']:.3f}ms p95={results[label]['warm_single_p95_ms']:.3f}ms "
            f"qps={qps:>8.1f} rec@10={rec10}",
            flush=True,
        )
        del Dg, Qg
        torch.cuda.empty_cache()

    all_ok = all_parity_ok
    payload: Dict[str, Any] = {
        "round": "227_part5_1m_scale",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round227_worker.py"),
        "gpu_name": torch.cuda.get_device_name(0),
        "n_unique_queries_available": n_unique_q,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "scales": results,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R227p5 ok={all_ok} elapsed={payload['elapsed_s']}s worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
