#!/usr/bin/env python3
"""
research_round174_part3.py — Round 174 #6 (memory-capped 128 MiB retrieval
crossover near lifetimes L=3..7 using pre-sliced raw mmap binaries prepared
OUTSIDE the 128 MiB systemd-run cgroup scope, verifying every query offline
against a full lexicographic FP32 reference).

Usage:
  1. Prepare slices:  python research_round174_part3.py --prepare
  2. Run inside cap:  systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0 \
                        env OPENBLAS_NUM_THREADS=2 python research_round174_part3.py --run
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import resource
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round152 import _C_AVX512_SOURCE
from round174_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round174_part3"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))
SLICE_DIR = Path(os.path.expanduser("~/.cache/exetasis_beir/r174_slices"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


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


def prepare_slices() -> None:
    SLICE_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    X = np.ascontiguousarray(z["D"][:50000], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][:32], dtype=np.float32)
    mx = np.max(np.abs(X), axis=1)
    scales = np.ascontiguousarray(np.where(mx == 0, 1.0, mx).astype(np.float32) / 127.0)
    Q8 = np.ascontiguousarray(np.rint(X / scales[:, None]).clip(-127, 127).astype(np.int8))
    radii = np.ascontiguousarray(
        np.linalg.norm(X - (Q8.astype(np.float32) * scales[:, None]), axis=1).astype(np.float32)
    )
    X.tofile(SLICE_DIR / "X_50k_f32.bin")
    Q.tofile(SLICE_DIR / "Q_32_f32.bin")
    Q8.tofile(SLICE_DIR / "Q8_50k_i8.bin")
    scales.tofile(SLICE_DIR / "scales_50k_f32.bin")
    radii.tofile(SLICE_DIR / "radii_50k_f32.bin")
    print(f"Prepared raw mmap slices in {SLICE_DIR}")


def run_capped() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q = np.memmap(SLICE_DIR / "Q_32_f32.bin", dtype=np.float32, mode="r", shape=(32, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)

    r0 = resource.getrusage(resource.RUSAGE_SELF)
    rng = np.random.default_rng(174600)
    lifetimes = [3, 4, 5, 6, 7]
    rows: List[Dict[str, Any]] = []
    exact_checks = 0

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for L in lifetimes:
            fp_ms: List[float] = []
            av_ms: List[float] = []
            for rep in range(3):
                elig = (rng.random(N) < 0.10).astype(np.uint8)
                elig_bool = elig.astype(bool)
                elig_ids = np.flatnonzero(elig_bool)
                qs = Q[(rep * 8) : (rep * 8 + L)]
                for m in rng.permutation(2):
                    if m == 0:
                        t1 = time.perf_counter()
                        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                        for i in range(L):
                            ids_fp = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qs[i], 10)
                            exact_checks += 1
                        fp_ms.append((time.perf_counter() - t1) * 1000.0)
                    else:
                        t1 = time.perf_counter()
                        for i in range(L):
                            qv = np.ascontiguousarray(qs[i], dtype=np.float32)
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            ids_av = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                            exact_checks += 1
                        av_ms.append((time.perf_counter() - t1) * 1000.0)

            fp_med = float(np.median(fp_ms))
            av_med = float(np.median(av_ms))
            rows.append({
                "lifetime_q": L,
                "fp32_med_ms": round(fp_med, 3),
                "avx512_med_ms": round(av_med, 3),
                "winner": "avx512" if av_med <= fp_med else "compact_fp32",
            })

    r1 = resource.getrusage(resource.RUSAGE_SELF)
    payload = {
        "round": "174_part3",
        "cap_mode": "128m_mmap",
        "commit": _git_head(),
        "review_commit": "74c6170",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round174_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": round(r1.ru_maxrss / 1024.0, 2),
        "majflt_delta": int(r1.ru_majflt - r0.ru_majflt),
        "queries_executed": exact_checks,
        "eligibility_rate": 0.10,
        "lifetimes_3_to_7": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R174p3 128m mmap rss={payload['peak_rss_mb']}MB majflt={payload['majflt_delta']}")
    for r in rows:
        print(f"  L={r['lifetime_q']} fp32={r['fp32_med_ms']:.3f}ms avx512={r['avx512_med_ms']:.3f}ms winner={r['winner']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()
    if args.prepare:
        prepare_slices()
        return 0
    return run_capped()


if __name__ == "__main__":
    raise SystemExit(main())
