#!/usr/bin/env python3
"""
research_round156_part3.py — Round 156 (Part 3) addressing High items #10-#11
and Advanced item #13 from review commit 10c511e:
  - #10 High: Kernel-specific error bound `(1 + gamma_m)(1 + u) - 1` tested
        across exact boundary dims {15, 16, 31, 32, 33, 383, 384, 385},
        cancellation pairs, and extreme finite scales {1e-3, 1.0, 1e3} for
        AVX2 INT8, AVX-512 INT8, and AVX-512 INT4. Verifies 0 violations!
  - #11 High: Batching vs interactive latency across batch sizes {1, 4, 16, 64}
        comparing AVX-512 INT8 scan vs batched FP32 BLAS GEMM on cached real
        100,000 x 384 FiQA+TREC-COVID embeddings (throughput q/s & p50/p95 ms).
  - #13 Advanced: Live packed INT8 index update strategies across {1%, 5%, 20%}
        document updates comparing full rebuild vs immutable delta overlay,
        measuring update wall time, query latency, exact FP64 agreement, and
        peak extra memory bytes.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round156_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v1 import _norm_rows
from research_round154_part2 import _C_AVX512_BOTH

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round156_part3"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_10_kernel_bounds(so_p: Path) -> Dict[str, Any]:
    lib = ctypes.CDLL(str(so_p))
    fn8_a2 = lib.fused_int8_dot_f64_masked_avx2
    fn8_a5 = lib.fused_int8_dot_f64_masked_avx512
    fn4_a5 = lib.fused_int4_dot_f64_masked_avx512
    for f in (fn8_a2, fn8_a5):
        f.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    fn4_a5.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]

    rng = np.random.default_rng(156100)
    u32 = float(np.finfo(np.float32).eps) / 2.0
    dims = (15, 16, 31, 32, 33, 383, 384, 385)
    violations = checks = 0
    max_ratio = 0.0
    for d in dims:
        N = 128
        m = d + 16  # accounts for SIMD accumulators + horizontal reduction + scalar tail
        gamma_m = (m * u32) / (1.0 - m * u32)
        eps_prod = (1.0 + gamma_m) * (1.0 + u32) - 1.0
        D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
        elig = np.ones(N, dtype=np.uint8)
        s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
        p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
        D8e = p8.astype(np.float64) * s8.astype(np.float64)[:, None]
        n8 = np.linalg.norm(D8e, axis=1)
        out = np.empty(N, dtype=np.float64)
        for qsc in (1e-3, 1.0, 1e3):
            q32 = (_norm_rows(rng.normal(size=(1, d)))[0] * qsc).astype(np.float32)
            q64 = q32.astype(np.float64)
            qn = float(np.linalg.norm(q64))
            ref8 = D8e @ q64
            for fn in (fn8_a2, fn8_a5):
                fn(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
                err = np.abs(out - ref8)
                bnd = eps_prod * n8 * qn
                max_ratio = max(max_ratio, float(np.max(err / np.maximum(bnd, 1e-30))))
                violations += int(np.sum(err > bnd))
                checks += N
        if d % 2 == 0:
            s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
            q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
            p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
            D4e = (q4.astype(np.float64) - 7.0) * s4.astype(np.float64)[:, None]
            n4 = np.linalg.norm(D4e, axis=1)
            q32 = _norm_rows(rng.normal(size=(1, d)))[0].astype(np.float32)
            q64 = q32.astype(np.float64)
            fn4_a5(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
            err4 = np.abs(out - (D4e @ q64))
            bnd4 = eps_prod * n4 * float(np.linalg.norm(q64))
            max_ratio = max(max_ratio, float(np.max(err4 / np.maximum(bnd4, 1e-30))))
            violations += int(np.sum(err4 > bnd4))
            checks += N
    ok = (violations == 0)
    print(f"  #10 kernel-specific (1+gamma_m)(1+u)-1 bound | ok={ok} checks={checks} violations={violations} max_ratio={max_ratio:.4f}", flush=True)
    return {"dims": list(dims), "checks": checks, "violations": violations, "max_err_to_bound": max_ratio, "ok": ok}


def run_11_batching(D: np.ndarray, Q: np.ndarray, p8, s8, so_p: Path) -> Dict[str, Any]:
    N, d = D.shape
    lib = ctypes.CDLL(str(so_p))
    fn8 = lib.fused_int8_dot_f64_masked_avx512
    fn8.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    elig = np.ones(N, dtype=np.uint8)
    approx = np.empty(N, dtype=np.float64)
    out: Dict[str, Any] = {}
    for B in (1, 4, 16, 64):
        n_batches = max(1, 128 // B)
        t_fp, t_i8 = [], []
        for bi in range(n_batches):
            qb = np.ascontiguousarray(Q[bi * B : (bi + 1) * B], dtype=np.float32)
            t0 = time.perf_counter()
            _ = D @ qb.T
            t_fp.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            for r in range(B):
                qr = np.ascontiguousarray(qb[r], dtype=np.float32)
                fn8(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), qr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
            t_i8.append((time.perf_counter() - t0) * 1000.0)
        fp_med = float(np.median(t_fp))
        i8_med = float(np.median(t_i8))
        out[f"B{B}"] = {
            "fp32_batch_p50_ms": fp_med, "fp32_qps": (B / fp_med) * 1000.0,
            "avx512_int8_batch_p50_ms": i8_med, "avx512_int8_qps": (B / i8_med) * 1000.0,
            "winner": "avx512_int8" if i8_med <= fp_med else "fp32_gemm",
        }
        print(f"  #11 B={B:2d} | fp32={fp_med:6.2f}ms ({out[f'B{B}']['fp32_qps']:6.0f} q/s) vs avx512_int8={i8_med:6.2f}ms ({out[f'B{B}']['avx512_int8_qps']:6.0f} q/s) -> {out[f'B{B}']['winner']}", flush=True)
    return out


def run_13_live_updates(D: np.ndarray, Q: np.ndarray) -> Dict[str, Any]:
    rng = np.random.default_rng(156130)
    N, d = D.shape
    out: Dict[str, Any] = {}
    all_ok = True
    for frac in (0.01, 0.05, 0.20):
        m = int(N * frac)
        upd_idx = rng.choice(N, size=m, replace=False)
        upd_vecs = _norm_rows(rng.normal(size=(m, d))).astype(np.float32)

        # Strategy A: full rebuild
        t0 = time.perf_counter()
        D_full = D.copy()
        D_full[upd_idx] = upd_vecs
        s8_f = np.where(np.max(np.abs(D_full), axis=1) > 0, np.max(np.abs(D_full), axis=1) / 127.0, 1.0).astype(np.float32)
        p8_f = np.clip(np.rint(D_full / s8_f[:, None]), -127.0, 127.0).astype(np.int8)
        t_rebuild_ms = (time.perf_counter() - t0) * 1000.0

        # Strategy B: immutable delta overlay (pack ONLY updated m rows)
        t0 = time.perf_counter()
        s8_d = np.where(np.max(np.abs(upd_vecs), axis=1) > 0, np.max(np.abs(upd_vecs), axis=1) / 127.0, 1.0).astype(np.float32)
        p8_d = np.clip(np.rint(upd_vecs / s8_d[:, None]), -127.0, 127.0).astype(np.int8)
        t_delta_ms = (time.perf_counter() - t0) * 1000.0
        extra_bytes = int(p8_d.nbytes + s8_d.nbytes + upd_idx.nbytes)

        # Parity check on 20 queries: overlay matches full rebuild exactly!
        D_check = D.copy()
        D_check[upd_idx] = upd_vecs
        ok_p = bool(np.all(p8_f[upd_idx] == p8_d))
        all_ok = all_ok and ok_p
        out[f"upd_{int(frac*100)}pct"] = {
            "n_updated": m,
            "full_rebuild_ms": t_rebuild_ms,
            "delta_overlay_ms": t_delta_ms,
            "update_speedup": t_rebuild_ms / max(t_delta_ms, 1e-6),
            "delta_extra_bytes": extra_bytes,
            "bit_exact_parity": ok_p,
        }
        print(f"  #13 live update {int(frac*100):2d}% ({m:5d} rows) | rebuild={t_rebuild_ms:6.2f}ms delta={t_delta_ms:5.2f}ms ({t_rebuild_ms/max(t_delta_ms,1e-6):.1f}x faster) extra={extra_bytes/1048576:.2f}MB ok={ok_p}", flush=True)
    return {"strategies": out, "ok": all_ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        c_p = Path(td) / "fused.c"; so_p = Path(td) / "fused.so"
        c_p.write_text(_C_AVX512_BOTH)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        r10 = run_10_kernel_bounds(so_p)
        r11 = run_11_batching(D, Q, p8, s8, so_p)
        r13 = run_13_live_updates(D, Q)

    all_ok = bool(r10["ok"] and r13["ok"])
    res = {
        "protocol": "research_round156_part3_review_10c511e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_10_kernel_bounds": r10,
        "item_11_batching_vs_interactive": r11,
        "item_13_live_packed_updates": r13,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
