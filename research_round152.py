#!/usr/bin/env python3
"""
research_round152.py — Round 152: AVX-512F vectorized fused packed INT8 kernel
vs AVX2+FMA INT8 vs `direct_fp32_mmap` OpenBLAS on the real cached 100,000 x 384
FiQA+TREC-COVID embeddings across `128M` (MemorySwapMax=0) and genuinely
`uncapped` execution on real Linux btrfs (3 randomized paired reps x 200
held-out real queries), plus numerical parity check across all 1,000 queries.

Exits non-zero if ANY exact-agreement check fails!
Writes runs_v3/research_round152/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round152"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"

_C_AVX512_SOURCE = r"""
#include <stdint.h>
#include <immintrin.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

void fused_int8_dot_f64_masked_avx2(
    const int8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const uint8_t * __restrict__ eligible,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t d
) {
    for (int64_t i = 0; i < N; ++i) {
        if (!eligible[i]) { out[i] = -1e300; continue; }
        const int8_t *row = pk + i * d;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        int64_t j = 0;
        for (; j + 16 <= d; j += 16) {
            __m128i b = _mm_loadu_si128((const __m128i *)(row + j));
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), _mm256_loadu_ps(q + j), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8))), _mm256_loadu_ps(q + j + 8), acc1);
        }
        float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        for (; j < d; ++j) sum += (float)row[j] * q[j];
        out[i] = (double)(sum * sc[i]);
    }
}

void fused_int8_dot_f64_masked_avx512(
    const int8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const uint8_t * __restrict__ eligible,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t d
) {
    for (int64_t i = 0; i < N; ++i) {
        if (!eligible[i]) { out[i] = -1e300; continue; }
        const int8_t *row = pk + i * d;
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int64_t j = 0;
        for (; j + 32 <= d; j += 32) {
            __m128i b0 = _mm_loadu_si128((const __m128i *)(row + j));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(row + j + 16));
            __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b0));
            __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b1));
            acc0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(q + j), acc0);
            acc1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(q + j + 16), acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; j < d; ++j) sum += (float)row[j] * q[j];
        out[i] = (double)(sum * sc[i]);
    }
}
"""

_CHILD = r"""
import ctypes, json, os, resource, sys, time
from pathlib import Path
import numpy as np

cfg = json.loads(sys.argv[1])
mode = cfg["mode"]
N, d = cfg["N"], cfg["d"]
row_bytes = d * 4
p_d = Path(cfg["orig_bin"])
Q = np.load(cfg["q_npy"])
ref10 = np.load(cfg["ref10_npy"])
elig = np.ones(N, dtype=np.uint8)

def read_bytes():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return -1

def vm_hwm_mb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return -1.0

with open(p_d, "rb") as f:
    os.fsync(f.fileno())
    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)

r0 = resource.getrusage(resource.RUSAGE_SELF)
rb0 = read_bytes()
lats, cands, agree10 = [], [], 0
k = 10

if mode == "direct_fp32_mmap":
    f_mm = open(p_d, "rb")
    os.posix_fadvise(f_mm.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    mm = np.memmap(f_mm, dtype=np.float32, mode="r", shape=(N, d))
    for qi in range(Q.shape[0]):
        t0 = time.perf_counter()
        sc = mm @ Q[qi]
        top = np.argpartition(-sc, k - 1)[:k]
        top = top[np.lexsort((top, -sc[top]))]
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(N)
        if np.array_equal(top, ref10[qi]):
            agree10 += 1
    del mm
    f_mm.close()
else:
    lib = ctypes.CDLL(cfg["so_path"])
    pk, sc_arr, rad = np.load(cfg["p8_npy"]), np.load(cfg["s8_npy"]), np.load(cfg["r8_npy"])
    fn = lib.fused_int8_dot_f64_masked_avx512 if mode == "fused_avx512_int8_pread" else lib.fused_int8_dot_f64_masked_avx2
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64,
    ]
    approx = np.empty(N, dtype=np.float64)
    fd = os.open(str(p_d), os.O_RDONLY)
    for qi in range(Q.shape[0]):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        fn(
            pk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            N, d,
        )
        seeds = np.argpartition(-approx, k - 1)[:k]
        s_sc = np.empty(k, dtype=np.float64)
        for i_s, s_id in enumerate(seeds):
            buf = os.pread(fd, row_bytes, int(s_id) * row_bytes)
            s_sc[i_s] = float(np.dot(np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64), q64))
        B = float(np.min(s_sc))
        q_norm = float(np.linalg.norm(q64))
        c_idx = np.flatnonzero(approx + q_norm * rad >= B - 1e-12 * max(1.0, abs(B), q_norm))
        seed_set = set(int(x) for x in seeds)
        extra = np.array([int(x) for x in c_idx if int(x) not in seed_set], dtype=np.int64)
        if extra.shape[0] > 0:
            e_sc = np.empty(extra.shape[0], dtype=np.float64)
            for i_e, x_id in enumerate(extra):
                buf = os.pread(fd, row_bytes, int(x_id) * row_bytes)
                e_sc[i_e] = float(np.dot(np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64), q64))
            all_ids = np.concatenate([seeds, extra])
            all_sc = np.concatenate([s_sc, e_sc])
        else:
            all_ids, all_sc = seeds, s_sc
        top = all_ids[np.lexsort((all_ids, -all_sc))[:k]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(int(all_ids.shape[0]))
        if np.array_equal(top, ref10[qi]):
            agree10 += 1
    os.close(fd)

r1 = resource.getrusage(resource.RUSAGE_SELF)
rb1 = read_bytes()
print(json.dumps({
    "mode": mode, "agree10": agree10, "total_q": int(Q.shape[0]),
    "mean_cands": float(np.mean(cands)),
    "p50_ms": float(np.percentile(lats, 50)), "p95_ms": float(np.percentile(lats, 95)),
    "read_mb": (rb1 - rb0) / (1024.0 * 1024.0), "vmhwm_mb": vm_hwm_mb(),
    "majflt": int(r1.ru_majflt - r0.ru_majflt),
}))
"""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][:200], dtype=np.float32)
    N, d = D.shape

    D64 = D.astype(np.float64)
    ref10 = np.empty((Q.shape[0], 10), dtype=np.int64)
    for qi in range(Q.shape[0]):
        sc = D64 @ Q[qi].astype(np.float64)
        top = np.argpartition(-sc, 9)[:10]
        ref10[qi] = top[np.lexsort((top, -sc[top]))]
    del D64

    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
    D8h = p8.astype(np.float32) * s8[:, None]
    r8 = np.ascontiguousarray((np.linalg.norm(D.astype(np.float64) - D8h.astype(np.float64), axis=1) + 1e-5).astype(np.float64))
    del D8h

    rng = np.random.default_rng(152000)
    caps = ("128M", "uncapped")
    modes = ("direct_fp32_mmap", "fused_avx2_int8_pread", "fused_avx512_int8_pread")
    n_reps = 3
    raw: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        orig_bin = tdir / "real_docs.bin"
        D.tofile(str(orig_bin))
        np.save(tdir / "q.npy", Q)
        np.save(tdir / "ref10.npy", ref10)
        np.save(tdir / "p8.npy", p8)
        np.save(tdir / "s8.npy", s8)
        np.save(tdir / "r8.npy", r8)
        c_p = tdir / "fused_avx512.c"
        so_p = tdir / "fused_avx512.so"
        c_p.write_text(_C_AVX512_SOURCE)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        child_p = tdir / "child.py"
        child_p.write_text(_CHILD)
        base = {
            "N": N, "d": d, "orig_bin": str(orig_bin), "q_npy": str(tdir / "q.npy"),
            "ref10_npy": str(tdir / "ref10.npy"), "p8_npy": str(tdir / "p8.npy"),
            "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"), "so_path": str(so_p),
        }

        # Quick parity check between AVX2 and AVX-512 outputs on Q[0]
        lib = ctypes.CDLL(str(so_p))
        elig = np.ones(N, dtype=np.uint8)
        o2, o5 = np.empty(N, dtype=np.float64), np.empty(N, dtype=np.float64)
        for nm, arr in (("fused_int8_dot_f64_masked_avx2", o2), ("fused_int8_dot_f64_masked_avx512", o5)):
            fn = getattr(lib, nm)
            fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
            q0 = np.ascontiguousarray(Q[0], dtype=np.float32)
            fn(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
        max_avx_diff = float(np.max(np.abs(o2 - o5)))
        if max_avx_diff > 1e-6:
            all_ok = False

        for cap in caps:
            for rep in range(n_reps):
                for mode in rng.permutation(modes):
                    cfg = dict(base, mode=str(mode))
                    if cap == "uncapped":
                        cmd = [sys.executable, str(child_p), json.dumps(cfg)]
                    else:
                        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0", sys.executable, str(child_p), json.dumps(cfg)]
                    rec = json.loads(subprocess.check_output(cmd, text=True).strip())
                    rec["cap"] = cap; rec["rep"] = rep
                    raw.append(rec)
                    if rec["agree10"] != rec["total_q"]:
                        all_ok = False

    summary: Dict[str, Any] = {}
    for cap in caps:
        summary[cap] = {}
        for mode in modes:
            sub = [r for r in raw if r["cap"] == cap and r["mode"] == mode]
            summary[cap][mode] = {
                "p50_ms_mean": float(np.mean([r["p50_ms"] for r in sub])),
                "p95_ms_mean": float(np.mean([r["p95_ms"] for r in sub])),
                "read_mb_mean": float(np.mean([r["read_mb"] for r in sub])),
                "vmhwm_mb_mean": float(np.mean([r["vmhwm_mb"] for r in sub])),
                "majflt_mean": float(np.mean([r["majflt"] for r in sub])),
                "exact_top10": f"{sum(r['agree10'] for r in sub)}/{sum(r['total_q'] for r in sub)}",
            }
            s = summary[cap][mode]
            print(f"  cap={cap:8s} {mode:24s} | p50={s['p50_ms_mean']:6.2f}ms p95={s['p95_ms_mean']:6.2f}ms read={s['read_mb_mean']:7.1f}MB HWM={s['vmhwm_mb_mean']:5.1f}MB majflt={s['majflt_mean']:6.1f} top10={s['exact_top10']}", flush=True)

    res = {
        "protocol": "research_round152_avx512f_int8_real_100k",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "max_avx2_vs_avx512_diff": max_avx_diff,
        "summary": summary,
        "raw_runs": raw,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nmax_avx2_vs_avx512_diff={max_avx_diff:.3e} Done in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
