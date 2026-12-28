#!/usr/bin/env python3
"""
research_round177_part4.py — Round 177 #8 (out-of-sample evaluation of the
frozen adaptive routing rule:
  L in {1, 2} -> avx512  (L=2 fallback to avx512)
  L >= 3      -> compact_fp32
on FRESH held-out query vectors Q[200:360] never used in R176 Part 4, across
10% and 25% eligibility densities, measuring exact ordered parity, p99 session
latency, and regret vs always-avx512 and always-compact_fp32).

Writes runs_v3/research_round177_part4/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round177_part4"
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


def _full_lex_ref(X: np.ndarray, elig_ids: np.ndarray, qv: np.ndarray, k: int = 10) -> np.ndarray:
    sc = (X[elig_ids] @ qv).astype(np.float64)
    ord_i = np.lexsort((elig_ids, -sc))[: min(k, int(elig_ids.size))]
    return elig_ids[ord_i].astype(np.int64, copy=False)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    N, d = 50000, 384
    X = np.memmap(SLICE_DIR / "X_50k_f32.bin", dtype=np.float32, mode="r", shape=(N, d))
    Q8 = np.memmap(SLICE_DIR / "Q8_50k_i8.bin", dtype=np.int8, mode="r", shape=(N, d))
    scales = np.memmap(SLICE_DIR / "scales_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    radii = np.memmap(SLICE_DIR / "radii_50k_f32.bin", dtype=np.float32, mode="r", shape=(N,))
    out_f64 = np.empty(N, dtype=np.float64)

    # Fresh held-out query vectors Q[200:360] (never used in R176 Part 4's Q[:32]!)
    z = np.load(CACHE_NPZ)
    Q_fresh = np.ascontiguousarray(z["Q"][200:360], dtype=np.float32)

    rng = np.random.default_rng(177800)
    densities = [0.10, 0.25]
    lengths_pool = [1, 2, 3, 5, 8]
    n_sessions = 20
    exact_checks = 0
    results_by_density: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in densities:
            tot_fp, tot_av, tot_rt = 0.0, 0.0, 0.0
            rt_lats: List[float] = []
            av_lats: List[float] = []
            fp_lats: List[float] = []
            for s_idx in range(n_sessions):
                L = int(lengths_pool[s_idx % len(lengths_pool)])
                elig = (rng.random(N) < dens).astype(np.uint8)
                elig_bool = elig.astype(bool)
                elig_ids = np.flatnonzero(elig_bool)
                q_sel = rng.choice(Q_fresh.shape[0], size=L, replace=False)
                qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in q_sel]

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
                        raise AssertionError(f"Parity mismatch dens={dens} s={s_idx} q={i}")
                    exact_checks += 2

                # Frozen rule: L in {1, 2} -> avx512, L >= 3 -> compact_fp32
                t_rt = t_av if L <= 2 else t_fp
                tot_fp += t_fp
                tot_av += t_av
                tot_rt += t_rt
                fp_lats.append(t_fp)
                av_lats.append(t_av)
                rt_lats.append(t_rt)

            best_fixed = min(tot_fp, tot_av)
            regret_ms = tot_rt - best_fixed
            results_by_density.append({
                "eligibility_density": dens,
                "sessions": n_sessions,
                "total_ms_always_fp32": round(tot_fp, 2),
                "total_ms_always_avx512": round(tot_av, 2),
                "total_ms_routed": round(tot_rt, 2),
                "regret_vs_best_fixed_ms": round(regret_ms, 2),
                "routed_beats_both_fixed": bool(tot_rt < tot_fp and tot_rt < tot_av),
                "p99_ms_fp32": round(float(np.percentile(fp_lats, 99)), 3),
                "p99_ms_avx512": round(float(np.percentile(av_lats, 99)), 3),
                "p99_ms_routed": round(float(np.percentile(rt_lats, 99)), 3),
            })

    payload = {
        "round": "177_part4",
        "commit": _git_head(),
        "review_commit": "3a1e843",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "frozen_rule": "L<=2 -> avx512, L>=3 -> compact_fp32",
        "fresh_query_slice": "Q[200:360]",
        "exact_ordered_checks": exact_checks,
        "by_density": results_by_density,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R177p4 OOS routing exact={exact_checks}:")
    for r in results_by_density:
        print(
            f"  dens={r['eligibility_density']:.2f} fp32={r['total_ms_always_fp32']:.2f}ms avx512={r['total_ms_always_avx512']:.2f}ms "
            f"routed={r['total_ms_routed']:.2f}ms regret={r['regret_vs_best_fixed_ms']:+.2f}ms beats_both={r['routed_beats_both_fixed']} "
            f"p99_rt={r['p99_ms_routed']:.3f}ms"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
