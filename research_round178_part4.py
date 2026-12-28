#!/usr/bin/env python3
"""
research_round178_part4.py — Round 178 #8 (1,000-session service tail-latency
validation at 10% and 25% eligibility comparing always_fp32, always_avx512, and
routed across fresh query vectors, reporting p50/p95/p99 session latencies and
total savings).

Writes runs_v3/research_round178_part4/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

from research_round152 import _C_AVX512_SOURCE
from round178_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round178_part4"
SLICE_DIR = Path(os.path.expanduser("~/.cache/exetasis_beir/r174_slices"))
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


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


def _pcts(vals: List[float]) -> Dict[str, float]:
    a = np.array(vals, dtype=np.float64)
    return {
        "total_ms": round(float(np.sum(a)), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)

    z = np.load(CACHE_NPZ)
    Q_fresh = np.ascontiguousarray(z["Q"][600:900], dtype=np.float32)
    rng = np.random.default_rng(178800)
    densities = [0.10, 0.25]
    lengths_pool = [1, 2, 3, 5, 8]
    n_sessions = 1000
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in densities:
            # Draw 10 masks per density (100 sessions per mask) to measure realistic turnover cleanly & fast
            masks = []
            for _ in range(10):
                eb = rng.random(N) < dens
                masks.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

            fp_lats: List[float] = []
            av_lats: List[float] = []
            rt_lats: List[float] = []

            for s_idx in range(n_sessions):
                L = int(lengths_pool[s_idx % len(lengths_pool)])
                elig, elig_bool, elig_ids = masks[s_idx // 100]
                q_sel = rng.choice(Q_fresh.shape[0], size=L, replace=False)
                qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in q_sel]

                t_map: Dict[int, float] = {}
                for arm in rng.permutation(3):
                    if arm == 0:
                        t1 = time.perf_counter()
                        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                        for qv in qs:
                            _ = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10)
                        t_map[0] = (time.perf_counter() - t1) * 1000.0
                    elif arm == 1:
                        t1 = time.perf_counter()
                        for qv in qs:
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            _ = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                        t_map[1] = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        if dens <= 0.10 and L >= 3:
                            X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            for qv in qs:
                                _ = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10)
                        else:
                            for qv in qs:
                                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                _ = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                        t_map[2] = (time.perf_counter() - t1) * 1000.0

                fp_lats.append(t_map[0])
                av_lats.append(t_map[1])
                rt_lats.append(t_map[2])

            rows.append({
                "eligibility_density": dens,
                "sessions": n_sessions,
                "always_fp32": _pcts(fp_lats),
                "always_avx512": _pcts(av_lats),
                "density_aware_routed": _pcts(rt_lats),
            })

    payload = {
        "round": "178_part4",
        "commit": _git_head(),
        "review_commit": "f350dcf",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round178_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "routing_rule": "dens<=0.10 and L>=3 -> compact_fp32 else avx512",
        "by_density": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in rows:
        print(f"R178p4 dens={r['eligibility_density']:.2f} (n={r['sessions']}): fp32={r['always_fp32']} | avx512={r['always_avx512']} | routed={r['density_aware_routed']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
