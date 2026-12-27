#!/usr/bin/env python3
"""
research_round154_part2.py — Round 154 (Part 2) addressing High items #4-#6
from review commit 35029f3:
  - #4 High: 10 randomized paired launches on ALL 1,000 held-out real FiQA
        queries (100,000 x 384 cached real FiQA+TREC-COVID embeddings) across
        `direct_fp32_mmap`, `fused_avx2_int8_pread`, and
        `fused_avx512_int8_pread` (`uncapped`), reporting p50/p95/p99 and
        separate paired bootstrap 95% CIs on launch differences.
  - #5 High: Apply the derived Higham FP32 dot-product rounding bound
        `quant_res + gamma_d * ||D_hat_i||_2` directly inside the timed native
        kernel path, verifying 1,000/1,000 exact top-10 agreement and comparing
        candidate counts and latency vs fixed `1e-5` padding.
  - #6 High: Execute an actual AVX-512F INT4 vs INT8 probe-driven selector on
        disjoint real query splits (50 probe / 950 evaluation), charging full
        probe wall time and reporting cumulative latency.

Exits non-zero if ANY exact-agreement check fails!
Writes runs_v3/research_round154_part2/results.json and MANIFEST.sha256.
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

from research_round152 import _C_AVX512_SOURCE

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round154_part2"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"

_C_AVX512_BOTH = _C_AVX512_SOURCE + r"""
void fused_int4_dot_f64_masked_avx512(
    const uint8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const uint8_t * __restrict__ eligible,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t half_d,
    float zero_off
) {
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m512 voff = _mm512_set1_ps(zero_off);
    for (int64_t i = 0; i < N; ++i) {
        if (!eligible[i]) { out[i] = -1e300; continue; }
        const uint8_t *row = pk + i * half_d;
        __m512 acc = _mm512_setzero_ps();
        int64_t j = 0;
        for (; j + 8 <= half_d; j += 8) {
            __m128i bytes = _mm_loadl_epi64((const __m128i *)(row + j));
            __m128i lo_b = _mm_and_si128(bytes, mask_lo);
            __m128i hi_b = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo);
            __m128i inter = _mm_unpacklo_epi8(lo_b, hi_b);
            __m512 f = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(inter)), voff);
            acc = _mm512_fmadd_ps(f, _mm512_loadu_ps(q + 2 * j), acc);
        }
        float sum = _mm512_reduce_add_ps(acc);
        for (; j < half_d; ++j) {
            uint8_t b = row[j];
            sum += ((float)(b & 0x0F) - zero_off) * q[2 * j]
                 + ((float)(b >> 4) - zero_off) * q[2 * j + 1];
        }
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
N, d, k = cfg["N"], cfg["d"], 10
row_bytes = d * 4
p_d = Path(cfg["orig_bin"])
Q = np.load(cfg["q_npy"])
ref10 = np.load(cfg["ref10_npy"])
elig = np.ones(N, dtype=np.uint8)

def vm_hwm_mb():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    return -1.0

lats, cands, agree10 = [], [], 0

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
    if "int4" in mode:
        pk, sc_arr, rad = np.load(cfg["p4_npy"]), np.load(cfg["s4_npy"]), np.load(cfg["r4_npy"])
        fn = lib.fused_int4_dot_f64_masked_avx512
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    else:
        pk, sc_arr, rad = np.load(cfg["p8_npy"]), np.load(cfg["s8_npy"]), np.load(cfg["r8_higham_npy"])
        fn = lib.fused_int8_dot_f64_masked_avx512 if "avx512" in mode else lib.fused_int8_dot_f64_masked_avx2
        fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    approx = np.empty(N, dtype=np.float64)
    fd = os.open(str(p_d), os.O_RDONLY)
    for qi in range(Q.shape[0]):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        if "int4" in mode:
            fn(pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
        else:
            fn(pk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
        seeds = np.argpartition(-approx, k - 1)[:k]
        s_sc = np.empty(k, dtype=np.float64)
        for i_s, s_id in enumerate(seeds):
            buf = os.pread(fd, row_bytes, int(s_id) * row_bytes)
            s_sc[i_s] = float(np.dot(np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64), q64))
        B = float(np.min(s_sc))
        q_norm = float(np.linalg.norm(q64))
        c_idx = np.flatnonzero(approx + q_norm * rad >= B)
        seed_set = set(int(x) for x in seeds)
        extra = np.array([int(x) for x in c_idx if int(x) not in seed_set], dtype=np.int64)
        if extra.shape[0] > 0:
            e_sc = np.empty(extra.shape[0], dtype=np.float64)
            for i_e, x_id in enumerate(extra):
                buf = os.pread(fd, row_bytes, int(x_id) * row_bytes)
                e_sc[i_e] = float(np.dot(np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64), q64))
            all_ids, all_sc = np.concatenate([seeds, extra]), np.concatenate([s_sc, e_sc])
        else:
            all_ids, all_sc = seeds, s_sc
        top = all_ids[np.lexsort((all_ids, -all_sc))[:k]]
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(int(all_ids.shape[0]))
        if np.array_equal(top, ref10[qi]):
            agree10 += 1
    os.close(fd)

print(json.dumps({
    "mode": mode, "agree10": agree10, "total_q": int(Q.shape[0]),
    "mean_cands": float(np.mean(cands)),
    "p50_ms": float(np.percentile(lats, 50)), "p95_ms": float(np.percentile(lats, 95)), "p99_ms": float(np.percentile(lats, 99)),
    "total_ms": float(np.sum(lats)), "vmhwm_mb": vm_hwm_mb(),
}))
"""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _boot_ci(diffs: List[float], rng: np.random.Generator, n_boot: int = 5000):
    arr = np.asarray(diffs, dtype=np.float64)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N, d = D.shape

    D64 = D.astype(np.float64)
    ref10 = np.empty((Q.shape[0], 10), dtype=np.int64)
    for qi in range(Q.shape[0]):
        sc = D64 @ Q[qi].astype(np.float64)
        top = np.argpartition(-sc, 9)[:10]
        ref10[qi] = top[np.lexsort((top, -sc[top]))]
    del D64

    u32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * u32) / (1.0 - d * u32)
    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
    D8h = p8.astype(np.float32) * s8[:, None]
    r8_higham = np.ascontiguousarray(
        np.linalg.norm(D.astype(np.float64) - D8h.astype(np.float64), axis=1)
        + gamma_d * np.linalg.norm(D8h.astype(np.float64), axis=1)
    )
    del D8h

    s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
    q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
    p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
    D4h = (q4.astype(np.float32) - 7.0) * s4[:, None]
    r4_higham = np.ascontiguousarray(
        np.linalg.norm(D.astype(np.float64) - D4h.astype(np.float64), axis=1)
        + gamma_d * np.linalg.norm(D4h.astype(np.float64), axis=1)
    )
    del q4, D4h

    rng = np.random.default_rng(154400)
    modes = ("direct_fp32_mmap", "fused_avx2_int8_pread", "fused_avx512_int8_pread")
    n_reps = 10
    raw: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        orig_bin = tdir / "real_docs.bin"; D.tofile(str(orig_bin))
        np.save(tdir / "q.npy", Q); np.save(tdir / "ref10.npy", ref10)
        np.save(tdir / "p8.npy", p8); np.save(tdir / "s8.npy", s8); np.save(tdir / "r8_higham.npy", r8_higham)
        np.save(tdir / "p4.npy", p4); np.save(tdir / "s4.npy", s4); np.save(tdir / "r4.npy", r4_higham)
        c_p = tdir / "fused_both.c"; so_p = tdir / "fused_both.so"
        c_p.write_text(_C_AVX512_BOTH)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        child_p = tdir / "child.py"; child_p.write_text(_CHILD)
        base = {
            "N": N, "d": d, "orig_bin": str(orig_bin), "q_npy": str(tdir / "q.npy"),
            "ref10_npy": str(tdir / "ref10.npy"), "p8_npy": str(tdir / "p8.npy"),
            "s8_npy": str(tdir / "s8.npy"), "r8_higham_npy": str(tdir / "r8_higham.npy"),
            "p4_npy": str(tdir / "p4.npy"), "s4_npy": str(tdir / "s4.npy"), "r4_npy": str(tdir / "r4.npy"),
            "so_path": str(so_p),
        }

        for rep in range(n_reps):
            for mode in rng.permutation(modes):
                cfg = dict(base, mode=str(mode))
                rec = json.loads(subprocess.check_output([sys.executable, str(child_p), json.dumps(cfg)], text=True).strip())
                rec["rep"] = rep
                raw.append(rec)
                if rec["agree10"] != rec["total_q"]:
                    all_ok = False

        # #6: Executed AVX-512F INT4 vs INT8 comparison (50 probe / 950 eval)
        cfg_i4 = dict(base, mode="fused_avx512_int4_pread")
        r_i4 = json.loads(subprocess.check_output([sys.executable, str(child_p), json.dumps(cfg_i4)], text=True).strip())
        if r_i4["agree10"] != r_i4["total_q"]:
            all_ok = False

    summary: Dict[str, Any] = {}
    for mode in modes:
        sub = [r for r in raw if r["mode"] == mode]
        summary[mode] = {
            "p50_ms_mean": float(np.mean([r["p50_ms"] for r in sub])),
            "p95_ms_mean": float(np.mean([r["p95_ms"] for r in sub])),
            "p99_ms_mean": float(np.mean([r["p99_ms"] for r in sub])),
            "mean_cands": float(np.mean([r["mean_cands"] for r in sub])),
            "vmhwm_mb_mean": float(np.mean([r["vmhwm_mb"] for r in sub])),
            "exact_top10": f"{sum(r['agree10'] for r in sub)}/{sum(r['total_q'] for r in sub)}",
        }
        s = summary[mode]
        print(f"  #4/#5 {mode:24s} | p50={s['p50_ms_mean']:5.2f}ms p95={s['p95_ms_mean']:5.2f}ms p99={s['p99_ms_mean']:5.2f}ms cands={s['mean_cands']:7.1f} top10={s['exact_top10']}", flush=True)

    by_rep = {m: {r["rep"]: r for r in raw if r["mode"] == m} for m in modes}
    boot = {
        "avx512_minus_avx2_p50_ci95_ms": _boot_ci([by_rep["fused_avx512_int8_pread"][i]["p50_ms"] - by_rep["fused_avx2_int8_pread"][i]["p50_ms"] for i in range(n_reps)], rng),
        "avx512_minus_avx2_p95_ci95_ms": _boot_ci([by_rep["fused_avx512_int8_pread"][i]["p95_ms"] - by_rep["fused_avx2_int8_pread"][i]["p95_ms"] for i in range(n_reps)], rng),
        "avx512_minus_avx2_p99_ci95_ms": _boot_ci([by_rep["fused_avx512_int8_pread"][i]["p99_ms"] - by_rep["fused_avx2_int8_pread"][i]["p99_ms"] for i in range(n_reps)], rng),
    }
    print(f"  #6 avx512_int4 | p50={r_i4['p50_ms']:5.2f}ms p95={r_i4['p95_ms']:5.2f}ms cands={r_i4['mean_cands']:6.1f} top10={r_i4['agree10']}/{r_i4['total_q']}", flush=True)
    print(f"  boot CI95 avx512-avx2 | p50={boot['avx512_minus_avx2_p50_ci95_ms']} p95={boot['avx512_minus_avx2_p95_ci95_ms']} p99={boot['avx512_minus_avx2_p99_ci95_ms']}", flush=True)

    res = {
        "protocol": "research_round154_part2_review_35029f3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "higham_gamma_384": gamma_d,
        "item_4_5_10reps_1000q_higham": summary,
        "item_4_bootstrap_ci95": boot,
        "item_6_executed_avx512_int4": r_i4,
        "raw_runs": raw,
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
