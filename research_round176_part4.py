#!/usr/bin/env python3
"""
research_round176_part4.py — Round 176 #8 (30 randomized paired sessions per
length L=1..8 at 10% eligibility using distinct query vectors, full ordered
parity against lexicographic FP32 sorting for EVERY timed call, and 95%
bootstrap CIs on paired `(fp32 - avx512)` session differences!).

Writes runs_v3/research_round176_part4/results.json and MANIFEST.sha256.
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
from round176_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round176_part4"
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
    sc = (X[elig_ids] @ qv).astype(np.float64)
    ord_i = np.lexsort((elig_ids, -sc))[: min(k, int(elig_ids.size))]
    return elig_ids[ord_i].astype(np.int64, copy=False)


def _boot_ci(vals: np.ndarray, n_boot: int = 5000, seed: int = 176800) -> List[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, vals.size, size=(n_boot, vals.size))
    means = np.mean(vals[idx], axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q = np.memmap(SLICE_DIR / "Q_32_f32.bin", dtype=np.float32, mode="r", shape=(32, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)

    rng = np.random.default_rng(176801)
    lifetimes = list(range(1, 9))
    n_reps = 30
    exact_checks = 0
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for L in lifetimes:
            diffs: List[float] = []
            fp_all: List[float] = []
            av_all: List[float] = []
            for rep in range(n_reps):
                elig = (rng.random(N) < 0.10).astype(np.uint8)
                elig_bool = elig.astype(bool)
                elig_ids = np.flatnonzero(elig_bool)
                q_idx = rng.choice(32, size=L, replace=False)
                qs = [np.ascontiguousarray(Q[int(qi)], dtype=np.float32) for qi in q_idx]

                fp_saved: List[np.ndarray] = []
                av_saved: List[np.ndarray] = []
                t_fp = 0.0
                t_av = 0.0
                for m in rng.permutation(2):
                    if m == 0:
                        t1 = time.perf_counter()
                        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                        for qv in qs:
                            fp_saved.append(opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10))
                        t_fp = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        for qv in qs:
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            av_saved.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                        t_av = (time.perf_counter() - t1) * 1000.0

                for i, qv in enumerate(qs):
                    ref = _full_lex_ref(X, elig_ids, qv, k=10)
                    if not np.array_equal(fp_saved[i], ref) or not np.array_equal(av_saved[i], ref):
                        raise AssertionError(f"Parity mismatch L={L} rep={rep} q={i}")
                    exact_checks += 2

                fp_all.append(t_fp)
                av_all.append(t_av)
                diffs.append(t_fp - t_av)

            d_arr = np.array(diffs, dtype=np.float64)
            ci = _boot_ci(d_arr)
            # positive diff means avx512 faster; negative diff means compact_fp32 faster
            sig_winner = "avx512" if ci[0] > 0 else ("compact_fp32" if ci[1] < 0 else "inconclusive")
            rows.append({
                "lifetime_q": L,
                "fp32_med_ms": round(float(np.median(fp_all)), 3),
                "avx512_med_ms": round(float(np.median(av_all)), 3),
                "diff_mean_ms_fp32_minus_avx512": round(float(np.mean(d_arr)), 4),
                "diff_ci95_boot_ms": ci,
                "stat_winner": sig_winner,
            })

    payload = {
        "round": "176_part4",
        "commit": _git_head(),
        "review_commit": "4faf456",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_reps_per_length": n_reps,
        "exact_ordered_checks": exact_checks,
        "lifetimes_1_to_8": rows,
        "all_ok": bool(exact_checks == sum(lifetimes) * n_reps * 2),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R176p4 30x paired routing exact={exact_checks}:")
    for r in rows:
        print(f"  L={r['lifetime_q']} fp32={r['fp32_med_ms']:.3f}ms avx512={r['avx512_med_ms']:.3f}ms diff={r['diff_mean_ms_fp32_minus_avx512']:+.4f} ci95={r['diff_ci95_boot_ms']} -> {r['stat_winner']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
