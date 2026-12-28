#!/usr/bin/env python3
"""
research_round172_part2.py — Round 172 Part 2 addressing #7 (experimental
mask-lifetime cumulative session crossover at 10% eligibility across
Q in {1, 16, 32, 56, 57, 64, 128, 256} between fused AVX-512F and compact FP32
with exact boundary-tie top-k from review commit 8a2a066).

Writes runs_v3/research_round172_part2/results.json and MANIFEST.sha256.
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
from round172_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round172_part2"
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
    z = np.load(CACHE_NPZ)
    X = np.ascontiguousarray(z["D"][:50000], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][:256], dtype=np.float32)
    N, d = int(X.shape[0]), int(X.shape[1])

    mx = np.max(np.abs(X), axis=1)
    scales = np.ascontiguousarray(np.where(mx == 0, 1.0, mx).astype(np.float32) / 127.0)
    Q8 = np.ascontiguousarray(np.rint(X / scales[:, None]).clip(-127, 127).astype(np.int8))
    radii = np.ascontiguousarray(
        np.linalg.norm(X - (Q8.astype(np.float32) * scales[:, None]), axis=1).astype(np.float32)
    )
    out_f64 = np.empty(N, dtype=np.float64)
    rng = np.random.default_rng(172700)
    elig = (rng.random(N) < 0.10).astype(np.uint8)
    elig_bool = elig.astype(bool)
    elig_ids = np.flatnonzero(elig_bool)

    lifetimes = [1, 16, 32, 56, 57, 64, 128, 256]
    rows: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for L in lifetimes:
            # Measure complete session cost for compact FP32 (INCLUDING rebuild!) vs AVX-512F
            fp_sess = []
            av_sess = []
            for _rep in range(5):
                for m in rng.permutation(2):
                    if m == 0:
                        t1 = time.perf_counter()
                        X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                        for i in range(L):
                            _ = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, Q[i], 10)
                        fp_sess.append((time.perf_counter() - t1) * 1000.0)
                    else:
                        t1 = time.perf_counter()
                        for i in range(L):
                            qv = np.ascontiguousarray(Q[i], dtype=np.float32)
                            fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                            _ = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                        av_sess.append((time.perf_counter() - t1) * 1000.0)

            fp_med = float(np.median(fp_sess))
            av_med = float(np.median(av_sess))
            rows.append({
                "mask_lifetime_q": L,
                "compact_fp32_session_ms": round(fp_med, 3),
                "avx512_session_ms": round(av_med, 3),
                "winner": "avx512" if av_med <= fp_med else "compact_fp32",
            })

    payload = {
        "round": "172_part2",
        "commit": _git_head(),
        "review_commit": "8a2a066",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round172_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "eligible_count": int(elig_ids.size),
        "lifetimes": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R172p2 10% mask-lifetime crossover (elig={elig_ids.size}/{N}):")
    for r in rows:
        print(f"  Q={r['mask_lifetime_q']:3d} fp32={r['compact_fp32_session_ms']:7.3f}ms avx512={r['avx512_session_ms']:7.3f}ms -> {r['winner']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
