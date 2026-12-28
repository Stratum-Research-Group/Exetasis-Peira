#!/usr/bin/env python3
"""
research_round179_part6.py — Round 179 #7 (density-dependent crossover surface
over rho in {0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.00} and
L in {1, 2, 3, 4, 5, 8, 16, 32} on 50k x 384 real FiQA embeddings, estimating
L*(rho) where compact FP32 beats fused AVX-512F INT8!).

Writes runs_v3/research_round179_part6/results.json and MANIFEST.sha256.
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
from round179_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round179_part6"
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
    Q_pool = np.ascontiguousarray(z["Q"][600:664], dtype=np.float32)

    rhos = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.00]
    lengths = [1, 2, 3, 4, 5, 8, 16, 32]
    rng = np.random.default_rng(179700)
    surface: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for rho in rhos:
            eb = np.ones(N, dtype=bool) if rho >= 1.0 else (rng.random(N) < rho)
            elig = eb.astype(np.uint8)
            elig_ids = np.flatnonzero(eb)

            # Measure setup cost C_F(rho) and single-query costs Q_F(rho), Q_I(rho)
            t1 = time.perf_counter()
            X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
            c_f_ms = (time.perf_counter() - t1) * 1000.0

            q_f_list = []
            q_i_list = []
            for qi in range(8):
                qv = Q_pool[qi]
                t1 = time.perf_counter()
                _ = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10)
                q_f_list.append((time.perf_counter() - t1) * 1000.0)
                t1 = time.perf_counter()
                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                _ = rerank_eligible_only_v171(out_f64, radii, X, eb, qv, k=10, seed_k=16)
                q_i_list.append((time.perf_counter() - t1) * 1000.0)

            q_f = float(np.median(q_f_list))
            q_i = float(np.median(q_i_list))
            denom = q_i - q_f
            l_star = round(c_f_ms / denom, 2) if denom > 1e-6 else None

            row_entries = []
            for L in lengths:
                t_fp = c_f_ms + L * q_f
                t_av = L * q_i
                row_entries.append({
                    "L": L,
                    "pred_fp32_ms": round(t_fp, 3),
                    "pred_avx512_ms": round(t_av, 3),
                    "winner": "compact_fp32" if t_fp < t_av else "avx512",
                })
            surface.append({
                "rho": rho,
                "eligible_rows": int(elig_ids.size),
                "C_F_ms": round(c_f_ms, 3),
                "Q_F_ms": round(q_f, 3),
                "Q_I_ms": round(q_i, 3),
                "L_star": l_star,
                "grid": row_entries,
            })

    payload = {
        "round": "179_part6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "surface": surface,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R179p6 density-dependent crossover surface L*(rho):")
    for s in surface:
        print(f"  rho={s['rho']:.2f} ({s['eligible_rows']:5d} rows): C_F={s['C_F_ms']:.3f}ms Q_F={s['Q_F_ms']:.3f}ms Q_I={s['Q_I_ms']:.3f}ms -> L*={s['L_star']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
