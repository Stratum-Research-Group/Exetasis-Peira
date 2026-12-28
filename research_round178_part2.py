#!/usr/bin/env python3
"""
research_round178_part2.py — Round 178 #7 (real EXECUTABLE third-arm adaptive
router benchmarked inside the timer alongside always_fp32 and always_avx512 on
identical randomized sessions across 10% and 25% eligibility, measuring actual
dispatch overhead in us/session against the 71 us / 114 us break-even bounds).

Writes runs_v3/research_round178_part2/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round178_part2"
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


def _dispatch_routed_v178(
    fn_a5: Any,
    X: np.ndarray,
    Q8: np.ndarray,
    scales: np.ndarray,
    radii: np.ndarray,
    elig: np.ndarray,
    elig_bool: np.ndarray,
    elig_ids: np.ndarray,
    out_f64: np.ndarray,
    qs: List[np.ndarray],
    N: int,
    d: int,
) -> List[np.ndarray]:
    """Real executable third-arm router: L<=2 -> AVX-512F, L>=3 -> compact FP32."""
    out: List[np.ndarray] = []
    if len(qs) <= 2:
        for qv in qs:
            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
            out.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
    else:
        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
        for qv in qs:
            out.append(opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10))
    return out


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

    z = np.load(CACHE_NPZ)
    Q_fresh = np.ascontiguousarray(z["Q"][400:560], dtype=np.float32)
    rng = np.random.default_rng(178700)
    densities = [0.10, 0.25]
    lengths_pool = [1, 2, 3, 5, 8]
    n_sessions = 40
    exact_checks = 0
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in densities:
            tot_fp = tot_av = tot_rt = 0.0
            rt_lats: List[float] = []
            for s_idx in range(n_sessions):
                L = int(lengths_pool[s_idx % len(lengths_pool)])
                elig = (rng.random(N) < dens).astype(np.uint8)
                elig_bool = elig.astype(bool)
                elig_ids = np.flatnonzero(elig_bool)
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
                        res_a = []
                        for qv in qs:
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            res_a.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                        saved[1] = res_a
                        t_map[1] = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        saved[2] = _dispatch_routed_v178(
                            fn_a5, X, Q8, scales, radii, elig, elig_bool, elig_ids, out_f64, qs, N, d
                        )
                        t_map[2] = (time.perf_counter() - t1) * 1000.0

                for i, qv in enumerate(qs):
                    ref = _full_lex_ref(X, elig_ids, qv, k=10)
                    for arm in (0, 1, 2):
                        if not np.array_equal(saved[arm][i], ref):
                            raise AssertionError(f"Parity mismatch dens={dens} s={s_idx} arm={arm} q={i}")
                        exact_checks += 1

                tot_fp += t_map[0]
                tot_av += t_map[1]
                tot_rt += t_map[2]
                rt_lats.append(t_map[2])

            best_fixed = min(tot_fp, tot_av)
            rows.append({
                "eligibility_density": dens,
                "sessions": n_sessions,
                "total_ms_always_fp32": round(tot_fp, 2),
                "total_ms_always_avx512": round(tot_av, 2),
                "total_ms_routed_actual": round(tot_rt, 2),
                "regret_vs_best_fixed_ms": round(tot_rt - best_fixed, 2),
                "routed_beats_both_fixed": bool(tot_rt < tot_fp and tot_rt < tot_av),
                "p99_ms_routed": round(float(np.percentile(rt_lats, 99)), 3),
            })

    payload = {
        "round": "178_part2",
        "commit": _git_head(),
        "review_commit": "f350dcf",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round178_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "exact_ordered_checks": exact_checks,
        "by_density": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R178p2 REAL 3-arm router exact={exact_checks}:")
    for r in rows:
        print(f"  dens={r['eligibility_density']:.2f} fp32={r['total_ms_always_fp32']:.2f}ms avx512={r['total_ms_always_avx512']:.2f}ms routed={r['total_ms_routed_actual']:.2f}ms regret={r['regret_vs_best_fixed_ms']:+.2f}ms beats_both={r['routed_beats_both_fixed']} p99={r['p99_ms_routed']:.3f}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
