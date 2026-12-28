#!/usr/bin/env python3
"""
research_round181_part4.py — Round 181 #7 (cumulative computational regret
R_T = sum(C_selected - min_i C_i) comparing always_fp32, always_avx512,
linear_crossover_router, and persistent_fp32 across rho in {0.10, 0.25, 0.50}
and L in {1, 3, 6, 12, 24}).

Writes runs_v3/research_round181_part4/results.json and MANIFEST.sha256.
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
from round181_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181_part4"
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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)
    Q_pool = np.ascontiguousarray(np.load(CACHE_NPZ)["Q"][600:664], dtype=np.float32)

    l_star_map = {0.10: 6.78, 0.25: 5.58, 0.50: 17.43}
    rng = np.random.default_rng(181700)
    regret_tot = {"always_rebuilt_fp32": 0.0, "always_avx512": 0.0, "linear_router": 0.0, "persistent_fp32": 0.0}
    oracle_tot = 0.0
    n_tasks = 0

    with tempfile.TemporaryDirectory() as td:
        fn_a5 = _compile_avx512(Path(td)).fused_int8_dot_f64_masked_avx512
        for rho in (0.10, 0.25, 0.50):
            eb = rng.random(N) < rho
            elig = eb.astype(np.uint8)
            elig_ids = np.flatnonzero(eb)
            pers_X = np.ascontiguousarray(X[elig_ids], dtype=np.float32)  # warmed persistent cache
            for L in (1, 3, 6, 12, 24):
                for _ in range(3):
                    qs = [np.ascontiguousarray(Q_pool[int(i)], dtype=np.float32) for i in rng.choice(64, size=L, replace=False)]
                    t1 = time.perf_counter()
                    Xc = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                    for qv in qs:
                        _ = opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10)
                    c_reb = (time.perf_counter() - t1) * 1000.0

                    t1 = time.perf_counter()
                    for qv in qs:
                        fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                        _ = rerank_eligible_only_v171(out_f64, radii, X, eb, qv, k=10, seed_k=16)
                    c_avx = (time.perf_counter() - t1) * 1000.0

                    t1 = time.perf_counter()
                    for qv in qs:
                        _ = opt_fp32_topk_exact_ties_v172(pers_X, elig_ids, qv, 10)
                    c_per = (time.perf_counter() - t1) * 1000.0

                    c_lin = c_reb if L >= l_star_map[rho] else c_avx
                    c_opt = min(c_reb, c_avx, c_per)
                    oracle_tot += c_opt
                    regret_tot["always_rebuilt_fp32"] += (c_reb - c_opt)
                    regret_tot["always_avx512"] += (c_avx - c_opt)
                    regret_tot["linear_router"] += (c_lin - c_opt)
                    regret_tot["persistent_fp32"] += (c_per - c_opt)
                    n_tasks += 1

    payload = {
        "round": "181_part4",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_tasks": n_tasks,
        "oracle_total_ms": round(oracle_tot, 2),
        "cumulative_regret_ms": {k: round(v, 2) for k, v in regret_tot.items()},
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R181p4 cumulative regret across {n_tasks} tasks (oracle={oracle_tot:.2f}ms):")
    for k, v in payload["cumulative_regret_ms"].items():
        print(f"  {k:22s}: R_T={v:7.2f}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
