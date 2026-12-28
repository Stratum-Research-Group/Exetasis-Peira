#!/usr/bin/env python3
"""
research_round180_part2.py — Round 180 #8 (fully verified persistent compact
FP32 cache vs rebuilt compact FP32 vs fixed AVX-512F INT8, preserving and
verifying ALL 22,800 method outputs — 3,800 query positions x 2 densities x 3
methods — with randomized execution order!).

Writes runs_v3/research_round180_part2/results.json and MANIFEST.sha256.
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
from round180_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180_part2"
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


def _pcts(vals: List[float], rebuilds: int) -> Dict[str, Any]:
    a = np.array(vals, dtype=np.float64)
    return {
        "rebuilds": rebuilds,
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
    rng = np.random.default_rng(180800)
    lengths_pool = [1, 2, 3, 5, 8]
    n_sessions = 1000
    total_verified_outputs = 0
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in (0.10, 0.25):
            masks = []
            for _ in range(10):
                eb = rng.random(N) < dens
                masks.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

            rebuilt_lats: List[float] = []
            persist_lats: List[float] = []
            avx_lats: List[float] = []
            pers_cache: Dict[int, np.ndarray] = {}
            pers_rebuilds = 0
            dens_verified = 0

            for s_idx in range(n_sessions):
                mid = s_idx // 100
                L = int(lengths_pool[s_idx % len(lengths_pool)])
                elig, elig_bool, elig_ids = masks[mid]
                q_sel = rng.choice(Q_fresh.shape[0], size=L, replace=False)
                qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in q_sel]

                saved: Dict[int, List[np.ndarray]] = {}
                t_map: Dict[int, float] = {}
                for arm in rng.permutation(3):
                    if arm == 0:
                        t1 = time.perf_counter()
                        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                        saved[0] = [opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10) for qv in qs]
                        t_map[0] = (time.perf_counter() - t1) * 1000.0
                    elif arm == 1:
                        t1 = time.perf_counter()
                        if mid not in pers_cache:
                            pers_cache[mid] = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            pers_rebuilds += 1
                        Xp = pers_cache[mid]
                        saved[1] = [opt_fp32_topk_exact_ties_v172(Xp, elig_ids, qv, 10) for qv in qs]
                        t_map[1] = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        res_a = []
                        for qv in qs:
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            res_a.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                        saved[2] = res_a
                        t_map[2] = (time.perf_counter() - t1) * 1000.0

                # Verify EVERY SINGLE query position across ALL 3 methods!
                for qi in range(L):
                    if not (np.array_equal(saved[0][qi], saved[1][qi]) and np.array_equal(saved[0][qi], saved[2][qi])):
                        raise AssertionError(f"Parity mismatch dens={dens} s={s_idx} q={qi}")
                    dens_verified += 3

                rebuilt_lats.append(t_map[0])
                persist_lats.append(t_map[1])
                avx_lats.append(t_map[2])

            total_verified_outputs += dens_verified
            rows.append({
                "eligibility_density": dens,
                "sessions": n_sessions,
                "verified_outputs": dens_verified,
                "rebuilt_compact_fp32": _pcts(rebuilt_lats, n_sessions),
                "persistent_compact_fp32": _pcts(persist_lats, pers_rebuilds),
                "fixed_avx512_int8": _pcts(avx_lats, 0),
            })

    payload = {
        "round": "180_part2",
        "commit": _git_head(),
        "review_commit": "811ca04",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_verified_outputs": total_verified_outputs,
        "expected_outputs": 22800,
        "by_density": rows,
        "all_ok": bool(total_verified_outputs == 22800),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R180p2 verified_outputs={total_verified_outputs}/22800:")
    for r in rows:
        print(f"  dens={r['eligibility_density']:.2f}: rebuilt={r['rebuilt_compact_fp32']['total_ms']}ms persist={r['persistent_compact_fp32']['total_ms']}ms avx512={r['fixed_avx512_int8']['total_ms']}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
