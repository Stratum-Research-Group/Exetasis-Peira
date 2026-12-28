#!/usr/bin/env python3
"""
research_round169_part3.py — Round 169 Part 3 addressing #7 (randomized 3-way
paired comparison of resident FP32 vs tiled NumPy INT8 vs compiled fused
AVX-512F INT8 on 50,000 x 384 real cached MiniLM embeddings and 1,000 queries
from review commit 0b3053e).

Writes runs_v3/research_round169_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round152 import _C_AVX512_SOURCE

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round169_part3"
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


def _compile_avx512(td: Path) -> ctypes.CDLL:
    c_path = td / "fused_int8.c"
    so_path = td / "libfused_int8.so"
    c_path.write_text(_C_AVX512_SOURCE)
    subprocess.check_call(
        ["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
    )
    lib = ctypes.CDLL(str(so_path))
    lib.fused_int8_dot_f64_masked_avx512.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ]
    lib.fused_int8_dot_f64_masked_avx512.restype = None
    return lib


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    X = np.ascontiguousarray(z["D"][:50000], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N, d = int(X.shape[0]), int(X.shape[1])
    n_q = int(Q.shape[0])

    mx = np.max(np.abs(X), axis=1)
    scales = np.ascontiguousarray(np.where(mx == 0, 1.0, mx).astype(np.float32) / 127.0)
    Q8 = np.ascontiguousarray(np.rint(X / scales[:, None]).clip(-127, 127).astype(np.int8))
    radii = np.ascontiguousarray(
        np.linalg.norm(X - (Q8.astype(np.float32) * scales[:, None]), axis=1).astype(np.float32)
    )
    eligible = np.ones(N, dtype=np.uint8)
    out_f64 = np.empty(N, dtype=np.float64)

    fp32_ms = np.zeros(n_q, dtype=np.float64)
    tiled_ms = np.zeros(n_q, dtype=np.float64)
    avx_ms = np.zeros(n_q, dtype=np.float64)
    exact_tiled = exact_avx = 0
    tile = 8192
    rng = np.random.default_rng(169700)

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn = lib.fused_int8_dot_f64_masked_avx512

        def _rerank(approx: np.ndarray, qv: np.ndarray, qn: float) -> np.ndarray:
            seeds = np.argpartition(-approx, 15)[:16]
            s_ex = X[seeds] @ qv
            thr = float(np.partition(s_ex, len(s_ex) - 10)[len(s_ex) - 10])
            cand = np.flatnonzero(approx + qn * radii >= thr - 1e-5)
            all_ids = np.unique(np.concatenate([seeds, cand]))
            all_sc = X[all_ids] @ qv
            ord_i = np.lexsort((all_ids, -all_sc))[:10]
            return all_ids[ord_i]

        for i in range(n_q):
            qv = np.ascontiguousarray(Q[i], dtype=np.float32)
            qn = float(np.linalg.norm(qv))
            r_fp = r_ti = r_av = None
            for m in rng.permutation(3):
                if m == 0:
                    t1 = time.perf_counter()
                    r_fp = _exact_topk(X @ qv, 10)
                    fp32_ms[i] = (time.perf_counter() - t1) * 1000.0
                elif m == 1:
                    t1 = time.perf_counter()
                    approx = np.empty(N, dtype=np.float32)
                    for s in range(0, N, tile):
                        e = min(N, s + tile)
                        approx[s:e] = (Q8[s:e].astype(np.float32) * scales[s:e, None]) @ qv
                    r_ti = _rerank(approx, qv, qn)
                    tiled_ms[i] = (time.perf_counter() - t1) * 1000.0
                else:
                    t1 = time.perf_counter()
                    fn(Q8.ctypes.data, scales.ctypes.data, eligible.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                    r_av = _rerank(out_f64, qv, qn)
                    avx_ms[i] = (time.perf_counter() - t1) * 1000.0
            if np.array_equal(r_ti, r_fp):
                exact_tiled += 1
            if np.array_equal(r_av, r_fp):
                exact_avx += 1

    def _boot_p99(a: np.ndarray, b: np.ndarray) -> list[float]:
        ds = []
        for _ in range(2000):
            idx = rng.integers(0, n_q, size=n_q)
            ds.append(float(np.percentile(a[idx], 99) - np.percentile(b[idx], 99)))
        return [round(float(np.percentile(ds, 2.5)), 3), round(float(np.percentile(ds, 97.5)), 3)]

    payload = {
        "round": "169_part3",
        "commit": _git_head(),
        "review_commit": "0b3053e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "n_queries": n_q,
        "fp32_payload_mb": round(float(X.nbytes) / (1024.0 * 1024.0), 2),
        "int8_compressed_mb": round(float(Q8.nbytes + scales.nbytes + radii.nbytes) / (1024.0 * 1024.0), 2),
        "exact_ordered_top10_tiled": exact_tiled,
        "exact_ordered_top10_avx512": exact_avx,
        "fp32_p50_p95_p99_ms": [round(float(np.percentile(fp32_ms, p)), 3) for p in (50, 95, 99)],
        "tiled_int8_p50_p95_p99_ms": [round(float(np.percentile(tiled_ms, p)), 3) for p in (50, 95, 99)],
        "fused_avx512_int8_p50_p95_p99_ms": [round(float(np.percentile(avx_ms, p)), 3) for p in (50, 95, 99)],
        "paired_p99_ci95_avx512_minus_fp32_ms": _boot_p99(avx_ms, fp32_ms),
        "paired_p99_ci95_avx512_minus_tiled_ms": _boot_p99(avx_ms, tiled_ms),
        "all_ok": bool(exact_tiled == n_q and exact_avx == n_q),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(
        f"R169p3 3-way 1000q exact=({exact_tiled},{exact_avx})/{n_q} | "
        f"fp32={payload['fp32_p50_p95_p99_ms']} tiled={payload['tiled_int8_p50_p95_p99_ms']} "
        f"avx512={payload['fused_avx512_int8_p50_p95_p99_ms']} "
        f"ci_avx_vs_fp32={payload['paired_p99_ci95_avx512_minus_fp32_ms']}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
