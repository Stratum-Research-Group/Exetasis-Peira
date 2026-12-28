#!/usr/bin/env python3
"""
research_round170_part3.py — Round 170 Part 3 addressing #7 (permission-filtered
end-to-end fused AVX-512F vs AVX2+FMA vs resident FP32 on 50,000 x 384 real
cached MiniLM embeddings across 100%, 50%, and 10% eligibility masks from
review commit 15f1260).

Verifies ZERO unauthorized IDs and 100% exact ordered top-10 agreement with
the eligibility-filtered FP32 reference on every single query!
Writes runs_v3/research_round170_part3/results.json and MANIFEST.sha256.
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
from round170_worker import rerank_eligible_only_v170

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round170_part3"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _compile_kernels(td: Path) -> ctypes.CDLL:
    c_path = td / "fused_int8.c"
    so_path = td / "libfused_int8.so"
    c_path.write_text(_C_AVX512_SOURCE)
    subprocess.check_call(
        ["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
    )
    lib = ctypes.CDLL(str(so_path))
    sig = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
    ]
    lib.fused_int8_dot_f64_masked_avx2.argtypes = sig
    lib.fused_int8_dot_f64_masked_avx2.restype = None
    lib.fused_int8_dot_f64_masked_avx512.argtypes = sig
    lib.fused_int8_dot_f64_masked_avx512.restype = None
    return lib


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    X = np.ascontiguousarray(z["D"][:50000], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][:300], dtype=np.float32)
    N, d = int(X.shape[0]), int(X.shape[1])
    n_q = int(Q.shape[0])

    mx = np.max(np.abs(X), axis=1)
    scales = np.ascontiguousarray(np.where(mx == 0, 1.0, mx).astype(np.float32) / 127.0)
    Q8 = np.ascontiguousarray(np.rint(X / scales[:, None]).clip(-127, 127).astype(np.int8))
    radii = np.ascontiguousarray(
        np.linalg.norm(X - (Q8.astype(np.float32) * scales[:, None]), axis=1).astype(np.float32)
    )
    out_f64 = np.empty(N, dtype=np.float64)
    rng = np.random.default_rng(170700)

    regime_results: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_kernels(Path(td))
        fn_avx2 = lib.fused_int8_dot_f64_masked_avx2
        fn_avx512 = lib.fused_int8_dot_f64_masked_avx512

        for label, frac in (("elig_100pct", 1.0), ("elig_50pct", 0.5), ("elig_10pct", 0.1)):
            elig = np.ones(N, dtype=np.uint8) if frac >= 1.0 else (rng.random(N) < frac).astype(np.uint8)
            elig_bool = elig.astype(bool)
            elig_ids = np.flatnonzero(elig_bool)

            fp_ms = np.zeros(n_q)
            a2_ms = np.zeros(n_q)
            a5_ms = np.zeros(n_q)
            unauth_a2 = unauth_a5 = match_a2 = match_a5 = 0

            for i in range(n_q):
                qv = np.ascontiguousarray(Q[i], dtype=np.float32)
                r_fp = r_a2 = r_a5 = None
                for m in rng.permutation(3):
                    if m == 0:
                        t1 = time.perf_counter()
                        sc_e = X[elig_ids] @ qv
                        ord_e = np.lexsort((elig_ids, -sc_e))[: min(10, elig_ids.size)]
                        r_fp = elig_ids[ord_e]
                        fp_ms[i] = (time.perf_counter() - t1) * 1000.0
                    elif m == 1:
                        t1 = time.perf_counter()
                        fn_avx2(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                        r_a2 = rerank_eligible_only_v170(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                        a2_ms[i] = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        fn_avx512(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                        r_a5 = rerank_eligible_only_v170(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                        a5_ms[i] = (time.perf_counter() - t1) * 1000.0
                if int(np.sum(~elig_bool[r_a2])) > 0:
                    unauth_a2 += 1
                if int(np.sum(~elig_bool[r_a5])) > 0:
                    unauth_a5 += 1
                if np.array_equal(r_a2, r_fp):
                    match_a2 += 1
                if np.array_equal(r_a5, r_fp):
                    match_a5 += 1

            ok = (unauth_a2 == 0 and unauth_a5 == 0 and match_a2 == n_q and match_a5 == n_q)
            all_ok &= ok
            regime_results[label] = {
                "ok": ok,
                "eligible_count": int(elig_ids.size),
                "fp32_p50_p99_ms": [round(float(np.percentile(fp_ms, 50)), 3), round(float(np.percentile(fp_ms, 99)), 3)],
                "avx2_p50_p99_ms": [round(float(np.percentile(a2_ms, 50)), 3), round(float(np.percentile(a2_ms, 99)), 3)],
                "avx512_p50_p99_ms": [round(float(np.percentile(a5_ms, 50)), 3), round(float(np.percentile(a5_ms, 99)), 3)],
                "exact_match_avx2": match_a2,
                "exact_match_avx512": match_a5,
                "unauthorized_avx2": unauth_a2,
                "unauthorized_avx512": unauth_a5,
            }

    payload = {
        "round": "170_part3",
        "commit": _git_head(),
        "review_commit": "15f1260",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round170_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "n_queries_per_regime": n_q,
        "regimes": regime_results,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for lbl, r in regime_results.items():
        print(f"  {lbl:11s} ok={r['ok']} elig={r['eligible_count']:5d} fp32={r['fp32_p50_p99_ms']} avx2={r['avx2_p50_p99_ms']} avx512={r['avx512_p50_p99_ms']} unauth=({r['unauthorized_avx2']},{r['unauthorized_avx512']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
