#!/usr/bin/env python3
"""
research_round188_part6.py — Closes remaining Round 188 gates (#13 and #14):
  - #13 Cache admission break-even: measures exact empirical `C_build`,
        `Q_cache`, and `Q_avx` at density in {0.10, 0.25}, computing predicted
        break-even reuse `L* = C_build / (Q_avx - Q_cache)`.
  - #14 Autonomous routing under churn: alternating BOTH density
        (10% -> 25% -> 10%) AND permission lifetime `L_auth` (1 -> 12 -> 2 -> 18)
        under a 96 MiB bounded cache, randomized execution order, independent
        owned caches, and 100% ordered-output verification.

Writes runs_v3/research_round188_part6/results.json and MANIFEST.sha256.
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
from research_round183_phase3 import _OwnedBoundedLRU
from round180_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round188_part6"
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

    z = np.load(CACHE_NPZ)
    Q_fresh = np.ascontiguousarray(z["Q"][600:900], dtype=np.float32)
    rng = np.random.default_rng(18813)

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        # #13: Exact break-even cost measurement
        breakeven_rows = []
        for dens in (0.10, 0.25):
            eb = rng.random(N) < dens
            elig, elig_bool, elig_ids = eb.astype(np.uint8), eb, np.flatnonzero(eb)
            qs = [np.ascontiguousarray(Q_fresh[i], dtype=np.float32) for i in range(40)]
            # Warmup
            _ = np.ascontiguousarray(X[elig_ids], dtype=np.float32)

            b_times = []
            for _ in range(10):
                t1 = time.perf_counter()
                Xc = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                b_times.append((time.perf_counter() - t1) * 1000.0)
            c_build = float(np.median(b_times))

            qc_times, qa_times = [], []
            for qv in qs:
                t1 = time.perf_counter()
                _ = opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10)
                qc_times.append((time.perf_counter() - t1) * 1000.0)
                t1 = time.perf_counter()
                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                _ = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                qa_times.append((time.perf_counter() - t1) * 1000.0)
            q_cache = float(np.median(qc_times))
            q_avx = float(np.median(qa_times))
            l_star = (c_build / (q_avx - q_cache)) if q_avx > q_cache else None
            breakeven_rows.append({
                "density": dens,
                "c_build_ms": round(c_build, 3),
                "q_cache_ms": round(q_cache, 3),
                "q_avx_ms": round(q_avx, 3),
                "predicted_breakeven_queries_L_star": round(l_star, 2) if l_star is not None else None,
            })

        # #14: Autonomous routing under combined density + L_auth churn (96 MiB budget)
        budget = 96 * 1024 * 1024
        eras = [
            (0.10, 36, 1),
            (0.25, 48, 12),
            (0.10, 36, 2),
            (0.25, 54, 18),
        ]
        lru_p = _OwnedBoundedLRU(budget)
        lru_6 = _OwnedBoundedLRU(budget)
        seen: Dict[int, int] = {}
        tot = {"avx512": 0.0, "persistent": 0.0, "M6": 0.0}
        verified = 0
        mismatches = 0
        mid_cur = 0

        for dens, n_sess, l_auth in eras:
            eb_pool = []
            n_m = (n_sess // l_auth) + 1
            for _ in range(n_m):
                eb = rng.random(N) < dens
                eb_pool.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))
            for s_idx in range(n_sess):
                local_m = s_idx // l_auth
                mid = mid_cur + local_m
                elig, elig_bool, elig_ids = eb_pool[local_m]
                est_b = int(elig_ids.size) * d * 4
                qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in rng.choice(Q_fresh.shape[0], size=2, replace=False)]

                def run_avx() -> List[np.ndarray]:
                    ol = []
                    for qv in qs:
                        fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                        ol.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                    return ol

                sc = seen.get(mid, 0)
                t_map: Dict[int, float] = {}
                saved: Dict[int, List[np.ndarray]] = {}
                for arm in rng.permutation(3):
                    if arm == 0:
                        t1 = time.perf_counter()
                        saved[0] = run_avx()
                        t_map[0] = (time.perf_counter() - t1) * 1000.0
                    elif arm == 1:
                        t1 = time.perf_counter()
                        Xc = lru_p.get_or_build(mid, X, elig_ids)
                        saved[1] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                        t_map[1] = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        if (sc >= 1) and (6 * est_b <= budget):
                            Xc = lru_6.get_or_build(mid, X, elig_ids)
                            saved[2] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                        else:
                            saved[2] = run_avx()
                        t_map[2] = (time.perf_counter() - t1) * 1000.0
                seen[mid] = sc + 1
                for j in range(len(qs)):
                    if not (np.array_equal(saved[0][j], saved[1][j]) and np.array_equal(saved[0][j], saved[2][j])):
                        mismatches += 1
                    verified += 1
                tot["avx512"] += t_map[0]
                tot["persistent"] += t_map[1]
                tot["M6"] += t_map[2]
            mid_cur += n_m

    all_ok = (mismatches == 0 and verified > 0)
    payload = {
        "round": "188_part6_gates_13_14",
        "commit": _git_head(),
        "review_commit": "f229a5e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item13_breakeven": breakeven_rows,
        "item14_churn_96mib": {
            "totals_ms": {k: round(v, 2) for k, v in tot.items()},
            "winner": min(tot, key=tot.get),  # type: ignore[arg-type]
            "m6_cache": {"rebuilds": lru_6.rebuilds, "hits": lru_6.hits},
            "persist_cache": {"rebuilds": lru_p.rebuilds, "hits": lru_p.hits},
            "verified": verified,
            "mismatches": mismatches,
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R188 #13 break-even: {breakeven_rows}")
    print(f"R188 #14 churn 96MiB: {payload['item14_churn_96mib']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
