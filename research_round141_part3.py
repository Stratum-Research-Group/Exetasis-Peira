#!/usr/bin/env python3
"""
research_round141_part3.py — Round 141 Part 3 addressing High item #6 from
review commit 72eda55:
  - Compiles a self-contained fused C INT4 unpack-and-dot kernel via
    `gcc -O3 -march=native -shared -fPIC` into a temporary directory (zero
    unpacked float tile scratch!).
  - Verifies numerical equivalence against the unified `-7.0` reference
    decoder (`research_round126._unpack_int4` + `_norm_rows`).
  - Benchmarks head-to-head on `100,000 x 384` (50 held-out queries):
      1. `direct_fp32` (153.6 MB resident FP32 BLAS)
      2. `ref_unpack_int4` (tile=4096 reference unpack + norm + dot)
      3. `lut_unpack_int4` (tile=4096 fixed `-7.0` LUT unpack + norm + dot)
      4. `fused_c_int4` (19.4 MB packed INT4 + 0.8 MB scale/norm, 0 MB scratch!)
  - Reports scan+score p50/p95 ms, peak scratch estimate, resident array
    bytes, and max score difference against reference.

Exits non-zero if ANY correctness check fails!
Writes runs_v3/research_round141_part3/results.json and MANIFEST.sha256.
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
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round141_part3"

_REF_ZERO_OFFSET = float(-_unpack_int4(np.zeros((1, 1), dtype=np.uint8), np.ones((1, 1), dtype=np.float32))[0, 0])
_INT4_LUT = np.arange(16, dtype=np.float32) - np.float32(_REF_ZERO_OFFSET)

_C_SOURCE = r"""
#include <stdint.h>

void fused_int4_dot_norm_f64(
    const uint8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const float * __restrict__ inv_norm,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t half_d,
    float zero_off
) {
    for (int64_t i = 0; i < N; ++i) {
        const uint8_t *row = pk + i * half_d;
        float acc = 0.0f;
        for (int64_t j = 0; j < half_d; ++j) {
            uint8_t b = row[j];
            float lo = (float)(b & 0x0F) - zero_off;
            float hi = (float)(b >> 4) - zero_off;
            acc += lo * q[2 * j] + hi * q[2 * j + 1];
        }
        out[i] = (double)(acc * sc[i] * inv_norm[i]);
    }
}
"""


def _unpack_int4_lut_unified(pk: np.ndarray, sc: np.ndarray) -> np.ndarray:
    lo = _INT4_LUT[pk & 0x0F]
    hi = _INT4_LUT[pk >> 4]
    out = np.empty((pk.shape[0], pk.shape[1] * 2), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    out *= sc.astype(np.float32).reshape(-1, 1)
    return out


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_6_fused_c_kernel_benchmark() -> Dict[str, Any]:
    N, d, n_q, tile = 100000, 384, 50, 4096
    rng = np.random.default_rng(141600)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.1 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    sc_flat = np.ascontiguousarray(sc.reshape(-1).astype(np.float32))
    D_unp = _unpack_int4(pk, sc)
    norms = np.linalg.norm(D_unp, axis=1).astype(np.float32)
    inv_norm = np.where(norms > 1e-12, 1.0 / np.maximum(norms, 1e-12), 0.0).astype(np.float32)
    D_hat = _norm_rows(D_unp).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        c_path = Path(td) / "fused_int4.c"
        so_path = Path(td) / "fused_int4.so"
        c_path.write_text(_C_SOURCE)
        subprocess.check_call(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)]
        )
        lib = ctypes.CDLL(str(so_path))
        fn = lib.fused_int4_dot_norm_f64
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
        ]
        fn.restype = None

        out_c = np.empty(N, dtype=np.float64)
        half_d = d // 2
        max_diff = 0.0
        for i in range(5):
            ref_s = (D_hat @ Q[i]).astype(np.float64)
            fn(
                pk.ctypes.data, sc_flat.ctypes.data, inv_norm.ctypes.data,
                Q[i].ctypes.data, out_c.ctypes.data, N, half_d, ctypes.c_float(_REF_ZERO_OFFSET),
            )
            max_diff = max(max_diff, float(np.max(np.abs(ref_s - out_c))))

        # Warmup + benchmark
        t_dir, t_ref, t_lut, t_c = [], [], [], []
        for i in range(n_q):
            q_i = np.ascontiguousarray(Q[i], dtype=np.float32)

            t0 = time.perf_counter()
            _ = D @ q_i
            t_dir.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for s in range(0, N, tile):
                e = min(N, s + tile)
                _ = _norm_rows(_unpack_int4(pk[s:e], sc[s:e])) @ q_i
            t_ref.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            for s in range(0, N, tile):
                e = min(N, s + tile)
                _ = _norm_rows(_unpack_int4_lut_unified(pk[s:e], sc[s:e])) @ q_i
            t_lut.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            fn(
                pk.ctypes.data, sc_flat.ctypes.data, inv_norm.ctypes.data,
                q_i.ctypes.data, out_c.ctypes.data, N, half_d, ctypes.c_float(_REF_ZERO_OFFSET),
            )
            t_c.append((time.perf_counter() - t0) * 1000.0)

    def _stat(arr):
        return {"p50_ms": float(np.median(arr)), "p95_ms": float(np.percentile(arr, 95))}

    res = {
        "N": N, "d": d, "n_queries": n_q, "tile": tile,
        "ref_zero_offset": _REF_ZERO_OFFSET,
        "max_score_diff_c_vs_ref": max_diff,
        "array_bytes": {
            "direct_fp32": int(D.nbytes),
            "fused_c_int4_resident": int(pk.nbytes + sc_flat.nbytes + inv_norm.nbytes),
            "fused_c_scratch": 0,
            "tile_4096_unpack_scratch": int(tile * d * 4),
        },
        "direct_fp32": _stat(t_dir),
        "ref_unpack_int4": _stat(t_ref),
        "lut_unpack_int4": _stat(t_lut),
        "fused_c_int4": _stat(t_c),
        "speedup_fused_vs_ref_unpack": round(float(np.percentile(t_ref, 95)) / max(1e-6, float(np.percentile(t_c, 95))), 2),
        "ok": bool(max_diff < 1e-5),
    }
    print(
        f"  #6 fused C INT4 | max_diff={max_diff:.2e} | "
        f"dir={res['direct_fp32']['p95_ms']:.2f}ms "
        f"fused_c={res['fused_c_int4']['p95_ms']:.2f}ms "
        f"ref_unp={res['ref_unpack_int4']['p95_ms']:.2f}ms "
        f"lut_unp={res['lut_unpack_int4']['p95_ms']:.2f}ms "
        f"(fused {res['speedup_fused_vs_ref_unpack']:.2f}x vs ref_unpack)",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = run_6_fused_c_kernel_benchmark()
    all_ok = bool(r6["ok"])
    payload = {
        "protocol": "research_round141_part3_review_72eda55",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6_fused_c_kernel_benchmark": r6,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
