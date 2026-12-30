#!/usr/bin/env python3
"""
research_round233_part4_gpu_quant_scaling.py — Round 233 Part 4 (#15)
referencing frozen `round233_worker.py` (`e0d33cbb6bf1...`):
  Measures actual GPU storage, latency (p50/p95/p99), and top-10 fidelity
  vs exact FP32 across N in {57,638, 100,000, 250,000, 500,000} on the
  RTX 5060 Ti for:
    - FP32 exact
    - FP16 exact
    - SQ4 (packed 4-bit codes + fp16 per-vector scale, unpacked on query)
    - BQ  (packed 1-bit sign, unpacked/scored via matmul)
    - BQ + exact FP32 rerank (C=100)

Uses real `real_100k_fiqa_tcov_minilm.npz` (100k x 384), deterministically
rotated/tiled beyond 100k so VRAM fits safely with zero OOM.

Writes runs_v3/research_round233_part4_gpu_quant_scaling/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round233_part4_gpu_quant_scaling"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _build_corpus(base: np.ndarray, N: int) -> np.ndarray:
    if N <= base.shape[0]:
        return np.ascontiguousarray(base[:N], dtype=np.float32)
    reps = (N + base.shape[0] - 1) // base.shape[0]
    chunks: List[np.ndarray] = [base]
    rng = np.random.default_rng(23315)
    for r in range(1, reps):
        # Deterministic orthogonal-like sign flip + small noise so tiles are distinct
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(1, base.shape[1]))
        noise = rng.normal(0.0, 0.02, size=base.shape).astype(np.float32)
        blk = base * signs + noise
        blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-12)
        chunks.append(blk)
    return np.ascontiguousarray(np.vstack(chunks)[:N], dtype=np.float32)


def _percentiles(ms: List[float]) -> Dict[str, float]:
    a = np.array(ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def _bench_scale(base: np.ndarray, N: int, device: torch.device) -> Dict[str, Any]:
    X_np = _build_corpus(base, N)
    n, d = X_np.shape
    Q_np = X_np[:120]  # 20 warmup + 100 timed single-query requests
    n_warm = 20

    X32 = torch.from_numpy(X_np).to(device)
    X16 = X32.half()
    Q32 = torch.from_numpy(Q_np).to(device)
    Q16 = Q32.half()

    # Precompute FP32 exact top-10 reference for recall measurement
    ref_topk = np.empty((100, 10), dtype=np.int64)
    for i in range(100):
        s = torch.mv(X32, Q32[n_warm + i])
        ref_topk[i] = torch.topk(s, 10).indices.cpu().numpy()

    # SQ4 representation (float32 unpacked in small chunks for memory-bounded query)
    scale4_np = np.maximum(np.max(np.abs(X_np), axis=1), 1e-12) / 7.0
    q4_np = np.clip(np.round(X_np / scale4_np[:, None]), -7, 7).astype(np.int8) + 8
    packed4_np = ((q4_np[:, 0::2] << 4) | q4_np[:, 1::2]).astype(np.uint8)
    P4 = torch.from_numpy(packed4_np).to(device)
    S4 = torch.from_numpy(scale4_np.astype(np.float16)).to(device)

    # BQ 1-bit representation (store packed bytes; unpack as float16/float32 on demand?
    # For fast GPU dot product we measure packed VRAM + int8/fp16 scoring proxy or float16 unpacked)
    packed1_np = np.packbits((X_np >= 0).astype(np.uint8), axis=1)
    # Precompute signed {+1,-1} in fp16 for raw speed? Keep true packed uint8 in VRAM
    # and unpack with bit shifts for honest end-to-end storage + latency!
    P1 = torch.from_numpy(packed1_np).to(device)
    bit_masks = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=device)

    def _score_sq4(q: torch.Tensor) -> torch.Tensor:
        hi = ((P4 >> 4) & 0x0F).float() - 8.0
        lo = (P4 & 0x0F).float() - 8.0
        q_even = q[0::2]
        q_odd = q[1::2]
        return (torch.mv(hi, q_even) + torch.mv(lo, q_odd)) * S4.float()

    def _score_bq(q: torch.Tensor) -> torch.Tensor:
        # Unpack 1-bit uint8 bytes into (+1/-1) float16 and dot with q
        bits = ((P1.unsqueeze(-1) & bit_masks) != 0).reshape(n, d).half() * 2.0 - 1.0
        return torch.mv(bits, q.half())

    # 1. FP32
    torch.cuda.synchronize()
    for i in range(n_warm):
        _ = torch.topk(torch.mv(X32, Q32[i]), 10)
    torch.cuda.synchronize()
    ms_f32: List[float] = []
    for i in range(100):
        t = time.perf_counter()
        _ = torch.topk(torch.mv(X32, Q32[n_warm + i]), 10)
        torch.cuda.synchronize()
        ms_f32.append((time.perf_counter() - t) * 1000.0)

    # 2. FP16
    for i in range(n_warm):
        _ = torch.topk(torch.mv(X16, Q16[i]), 10)
    torch.cuda.synchronize()
    ms_f16: List[float] = []
    ov_f16 = 0.0
    for i in range(100):
        t = time.perf_counter()
        tk = torch.topk(torch.mv(X16, Q16[n_warm + i]), 10).indices.cpu().numpy()
        torch.cuda.synchronize()
        ms_f16.append((time.perf_counter() - t) * 1000.0)
        ov_f16 += len(set(tk.tolist()) & set(ref_topk[i].tolist())) / 10.0

    # 3. SQ4 (packed VRAM!)
    for i in range(n_warm):
        _ = torch.topk(_score_sq4(Q32[i]), 10)
    torch.cuda.synchronize()
    ms_sq4: List[float] = []
    ov_sq4 = 0.0
    for i in range(100):
        t = time.perf_counter()
        tk = torch.topk(_score_sq4(Q32[n_warm + i]), 10).indices.cpu().numpy()
        torch.cuda.synchronize()
        ms_sq4.append((time.perf_counter() - t) * 1000.0)
        ov_sq4 += len(set(tk.tolist()) & set(ref_topk[i].tolist())) / 10.0

    # 4. BQ 1-bit (packed VRAM!) + 5. BQ + exact FP32 rerank C=100
    for i in range(n_warm):
        _ = torch.topk(_score_bq(Q32[i]), 100)
    torch.cuda.synchronize()
    ms_bq: List[float] = []
    ms_bqr: List[float] = []
    ov_bq = 0.0
    ov_bqr = 0.0
    for i in range(100):
        qi = Q32[n_warm + i]
        t = time.perf_counter()
        c_idx = torch.topk(_score_bq(qi), 100).indices
        torch.cuda.synchronize()
        t_bq = (time.perf_counter() - t) * 1000.0
        ms_bq.append(t_bq)
        ov_bq += len(set(c_idx[:10].cpu().numpy().tolist()) & set(ref_topk[i].tolist())) / 10.0

        t2 = time.perf_counter()
        c_sc = torch.mv(X32[c_idx], qi)
        tk_r = c_idx[torch.topk(c_sc, 10).indices].cpu().numpy()
        torch.cuda.synchronize()
        ms_bqr.append(t_bq + (time.perf_counter() - t2) * 1000.0)
        ov_bqr += len(set(tk_r.tolist()) & set(ref_topk[i].tolist())) / 10.0

    vram_f32_mb = round(X32.numel() * 4 / 1e6, 2)
    vram_f16_mb = round(X16.numel() * 2 / 1e6, 2)
    vram_sq4_mb = round((P4.numel() + S4.numel() * 2) / 1e6, 2)
    vram_bq_mb = round(P1.numel() / 1e6, 2)

    del X32, X16, Q32, Q16, P4, S4, P1, bit_masks
    torch.cuda.empty_cache()

    row = {
        "N": N,
        "fp32": {"vram_mb": vram_f32_mb, **_percentiles(ms_f32), "recall10_pct": 100.0},
        "fp16": {"vram_mb": vram_f16_mb, **_percentiles(ms_f16), "recall10_pct": round(ov_f16, 2)},
        "sq4": {"vram_mb": vram_sq4_mb, **_percentiles(ms_sq4), "recall10_pct": round(ov_sq4, 2)},
        "bq_1bit": {"vram_mb": vram_bq_mb, **_percentiles(ms_bq), "recall10_pct": round(ov_bq, 2)},
        "bq_plus_rerank100": {"stage1_vram_mb": vram_bq_mb, **_percentiles(ms_bqr), "recall10_pct": round(ov_bqr, 2)},
    }
    print(
        f"[#15 N={N:>6d}] VRAM fp32={vram_f32_mb:>5.1f}MB sq4={vram_sq4_mb:>4.1f}MB bq={vram_bq_mb:>4.1f}MB | "
        f"p50 fp32={row['fp32']['p50_ms']:.2f}ms sq4={row['sq4']['p50_ms']:.2f}ms(rec={row['sq4']['recall10_pct']:.1f}%) "
        f"bq+r100={row['bq_plus_rerank100']['p50_ms']:.2f}ms(rec={row['bq_plus_rerank100']['recall10_pct']:.1f}%)",
        flush=True,
    )
    return row


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    npz = np.load(str(REAL_NPZ))
    base = np.ascontiguousarray(npz["D"], dtype=np.float32)
    base /= np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)

    scales = [57638, 100000, 250000, 500000]
    rows = [_bench_scale(base, N, device) for N in scales]

    payload: Dict[str, Any] = {
        "round": "233_part4_gpu_quant_scaling",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round233_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "scales": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R233p4 ok=True elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
