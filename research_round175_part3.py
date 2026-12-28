#!/usr/bin/env python3
"""
research_round175_part3.py — Round 175 #7 (capped 128 MiB mmap routing across
lengths L=4..8 with independently changing 10% masks, retaining ordered top-10
IDs for EVERY timed query and verifying outside the timer against full eligible
lexicographic FP32 sorting, plus a forced-mismatch self-test).

Run inside:
  systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0 \
    env OPENBLAS_NUM_THREADS=2 python research_round175_part3.py

Writes runs_v3/research_round175_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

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
from round175_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round175_part3"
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


def _full_lex_ref(X: np.ndarray, elig_ids: np.ndarray, qv: np.ndarray, k: int = 10) -> np.ndarray:
    if elig_ids.size == 0:
        return np.empty(0, dtype=np.int64)
    sc = (X[elig_ids] @ qv).astype(np.float64)
    ord_i = np.lexsort((elig_ids, -sc))[: min(k, int(elig_ids.size))]
    return elig_ids[ord_i].astype(np.int64, copy=False)


def _check_parity(got: np.ndarray, ref: np.ndarray, label: str) -> None:
    if not np.array_equal(got, ref):
        raise AssertionError(f"Parity mismatch ({label}): got={got.tolist()} ref={ref.tolist()}")


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Forced mismatch self-test control
    mismatch_caught = False
    try:
        _check_parity(np.array([1, 2], dtype=np.int64), np.array([1, 3], dtype=np.int64), "forced")
    except AssertionError:
        mismatch_caught = True
    if not mismatch_caught:
        raise RuntimeError("Forced mismatch control failed to trigger!")

    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q = np.memmap(SLICE_DIR / "Q_32_f32.bin", dtype=np.float32, mode="r", shape=(32, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)

    r0 = resource.getrusage(resource.RUSAGE_SELF)
    rng = np.random.default_rng(175700)
    lifetimes = [4, 5, 6, 7, 8]
    n_reps = 5
    exact_checks = 0
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for L in lifetimes:
            fp_ms: List[float] = []
            av_ms: List[float] = []
            paired_diffs: List[float] = []
            for rep in range(n_reps):
                elig = (rng.random(N) < 0.10).astype(np.uint8)
                elig_bool = elig.astype(bool)
                elig_ids = np.flatnonzero(elig_bool)
                q_off = (rep * 4) % (32 - L)
                qs = Q[q_off : (q_off + L)]

                fp_saved: List[np.ndarray] = []
                av_saved: List[np.ndarray] = []
                t_fp = 0.0
                t_av = 0.0

                for m in rng.permutation(2):
                    if m == 0:
                        t1 = time.perf_counter()
                        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                        for i in range(L):
                            fp_saved.append(opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qs[i], 10))
                        t_fp = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        for i in range(L):
                            qv = np.ascontiguousarray(qs[i], dtype=np.float32)
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            av_saved.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                        t_av = (time.perf_counter() - t1) * 1000.0

                # Outside timer: verify EVERY SINGLE ordered top-10 ID list!
                for i in range(L):
                    ref = _full_lex_ref(X, elig_ids, qs[i], k=10)
                    _check_parity(fp_saved[i], ref, f"fp32_L{L}_rep{rep}_q{i}")
                    _check_parity(av_saved[i], ref, f"avx512_L{L}_rep{rep}_q{i}")
                    exact_checks += 2

                fp_ms.append(t_fp)
                av_ms.append(t_av)
                paired_diffs.append(t_fp - t_av)

            fp_med = float(np.median(fp_ms))
            av_med = float(np.median(av_ms))
            rows.append({
                "lifetime_q": L,
                "fp32_med_ms": round(fp_med, 3),
                "avx512_med_ms": round(av_med, 3),
                "paired_diff_ms_min": round(float(min(paired_diffs)), 3),
                "paired_diff_ms_max": round(float(max(paired_diffs)), 3),
                "winner": "avx512" if av_med <= fp_med else "compact_fp32",
            })

    r1 = resource.getrusage(resource.RUSAGE_SELF)
    payload = {
        "round": "175_part3",
        "cap_mode": "128m_mmap",
        "commit": _git_head(),
        "review_commit": "e5e8ca1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round175_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "peak_rss_mb": round(r1.ru_maxrss / 1024.0, 2),
        "majflt_delta": int(r1.ru_majflt - r0.ru_majflt),
        "forced_mismatch_control_caught": bool(mismatch_caught),
        "exact_ordered_checks": exact_checks,
        "expected_checks": sum(lifetimes) * n_reps * 2,
        "lifetimes_4_to_8": rows,
        "all_ok": bool(mismatch_caught and exact_checks == sum(lifetimes) * n_reps * 2),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R175p3 128m mmap exact={exact_checks}/{payload['expected_checks']} mismatch_caught={mismatch_caught} majflt={payload['majflt_delta']}")
    for r in rows:
        print(f"  L={r['lifetime_q']} fp32={r['fp32_med_ms']:.3f}ms avx512={r['avx512_med_ms']:.3f}ms diff=[{r['paired_diff_ms_min']:.3f}, {r['paired_diff_ms_max']:.3f}] winner={r['winner']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
