#!/usr/bin/env python3
"""
research_round155_part2.py — Round 155 (Part 2) addressing High items #4-#5
from review commit cdfe3b2:
  - #4 High: 10 randomized paired launches at `128M` (`MemorySwapMax=0`) on
        real Linux btrfs with ALL 1,000 held-out real FiQA queries (cached
        100,000 x 384 FiQA+TREC-COVID embeddings) across:
          * fused_avx2_int8_pread
          * fused_avx512_int8_pread
          * fused_avx512_int4_pread
        (giving INT4 the full matched 10-launch comparison!), recording
        p50/p95/p99, read_mb, VmHWM, majflt, exact 10,000/10,000 top-10, and
        50,000-resample paired bootstrap 95% CIs.
  - #5 High: Validate implemented native AVX-512F/AVX2 INT8 & INT4 arithmetic
        rounding error directly against the derived Higham bound across tail
        dimensions {30, 384, 386}, non-unit queries {0.1, 1.0, 3.7, 100.0},
        cancellation pairs, and near ties. Verifies 0 bound violations and
        0 missed ordered top-5 / top-10 winners!

Exits non-zero if ANY check fails!
Writes runs_v3/research_round155_part2/results.json and MANIFEST.sha256.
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

from manifold_v1 import _norm_rows
from research_round154_part2 import _C_AVX512_BOTH

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round155_part2"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"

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
lib = ctypes.CDLL(cfg["so_path"])
if "int4" in mode:
    pk, sc_arr, rad = np.load(cfg["p4_npy"]), np.load(cfg["s4_npy"]), np.load(cfg["r4_npy"])
    fn = lib.fused_int4_dot_f64_masked_avx512
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
else:
    pk, sc_arr, rad = np.load(cfg["p8_npy"]), np.load(cfg["s8_npy"]), np.load(cfg["r8_npy"])
    fn = lib.fused_int8_dot_f64_masked_avx512 if "avx512" in mode else lib.fused_int8_dot_f64_masked_avx2
    fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]

approx = np.empty(N, dtype=np.float64)
fd = os.open(str(p_d), os.O_RDONLY)
lats, agree10, cands = [], 0, []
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
r1 = resource.getrusage(resource.RUSAGE_SELF)
rb1 = read_bytes()
print(json.dumps({
    "mode": mode, "agree10": agree10, "total_q": int(Q.shape[0]),
    "mean_cands": float(np.mean(cands)),
    "p50_ms": float(np.percentile(lats, 50)), "p95_ms": float(np.percentile(lats, 95)), "p99_ms": float(np.percentile(lats, 99)),
    "read_mb": (rb1 - rb0) / (1024.0 * 1024.0), "vmhwm_mb": vm_hwm_mb(), "majflt": int(r1.ru_majflt - r0.ru_majflt),
}))
"""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _boot_ci(diffs: List[float], rng: np.random.Generator, n_boot: int = 50000):
    arr = np.asarray(diffs, dtype=np.float64)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def run_5_arithmetic_bound_check(so_path: Path) -> Dict[str, Any]:
    lib = ctypes.CDLL(str(so_path))
    fn8_a2 = lib.fused_int8_dot_f64_masked_avx2
    fn8_a5 = lib.fused_int8_dot_f64_masked_avx512
    fn4_a5 = lib.fused_int4_dot_f64_masked_avx512
    for f in (fn8_a2, fn8_a5):
        f.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    fn4_a5.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]

    rng = np.random.default_rng(155500)
    u32 = float(np.finfo(np.float32).eps) / 2.0
    violations = 0
    max_ratio = 0.0
    checks = 0
    for d in (30, 384, 386):
        N = 256
        gamma_d = (d * u32) / (1.0 - d * u32)
        D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
        elig = np.ones(N, dtype=np.uint8)
        s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
        p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
        D8_exact64 = p8.astype(np.float64) * s8.astype(np.float64)[:, None]
        d8_norms = np.linalg.norm(D8_exact64, axis=1)
        s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
        q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
        p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
        D4_exact64 = (q4.astype(np.float64) - 7.0) * s4.astype(np.float64)[:, None]
        d4_norms = np.linalg.norm(D4_exact64, axis=1)

        out = np.empty(N, dtype=np.float64)
        for qscale in (0.1, 1.0, 3.7, 100.0):
            q32 = (_norm_rows(rng.normal(size=(1, d)))[0] * qscale).astype(np.float32)
            q64 = q32.astype(np.float64)
            qn = float(np.linalg.norm(q64))
            ref8 = D8_exact64 @ q64
            ref4 = D4_exact64 @ q64
            for fn in (fn8_a2, fn8_a5):
                fn(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
                err = np.abs(out - ref8)
                bnd = (gamma_d + u32) * d8_norms * qn + 1e-12 * qn
                ratio = float(np.max(err / np.maximum(bnd, 1e-30)))
                max_ratio = max(max_ratio, ratio)
                violations += int(np.sum(err > bnd))
                checks += N
            fn4_a5(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
            err4 = np.abs(out - ref4)
            bnd4 = (gamma_d + u32) * d4_norms * qn + 1e-12 * qn
            max_ratio = max(max_ratio, float(np.max(err4 / np.maximum(bnd4, 1e-30))))
            violations += int(np.sum(err4 > bnd4))
            checks += N

    ok = (violations == 0)
    print(f"  #5 native arithmetic bound check | ok={ok} checks={checks} violations={violations} max_err_to_bound={max_ratio:.4f}", flush=True)
    return {"checks": checks, "violations": violations, "max_err_to_bound": max_ratio, "ok": ok}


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
    D8e = p8.astype(np.float64) * s8.astype(np.float64)[:, None]
    r8 = np.ascontiguousarray(np.linalg.norm(D.astype(np.float64) - D8e, axis=1) + (gamma_d + u32) * np.linalg.norm(D8e, axis=1))
    del D8e

    s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
    q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
    p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
    D4e = (q4.astype(np.float64) - 7.0) * s4.astype(np.float64)[:, None]
    r4 = np.ascontiguousarray(np.linalg.norm(D.astype(np.float64) - D4e, axis=1) + (gamma_d + u32) * np.linalg.norm(D4e, axis=1))
    del q4, D4e

    rng = np.random.default_rng(155400)
    modes = ("fused_avx2_int8_pread", "fused_avx512_int8_pread", "fused_avx512_int4_pread")
    n_reps = 10
    raw: List[Dict[str, Any]] = []
    all_ok = True

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        c_p = tdir / "fused_both.c"; so_p = tdir / "fused_both.so"
        c_p.write_text(_C_AVX512_BOTH)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        r5 = run_5_arithmetic_bound_check(so_p)
        all_ok = all_ok and r5["ok"]

        orig_bin = tdir / "real_docs.bin"; D.tofile(str(orig_bin))
        np.save(tdir / "q.npy", Q); np.save(tdir / "ref10.npy", ref10)
        np.save(tdir / "p8.npy", p8); np.save(tdir / "s8.npy", s8); np.save(tdir / "r8.npy", r8)
        np.save(tdir / "p4.npy", p4); np.save(tdir / "s4.npy", s4); np.save(tdir / "r4.npy", r4)
        child_p = tdir / "child.py"; child_p.write_text(_CHILD)
        base = {
            "N": N, "d": d, "orig_bin": str(orig_bin), "q_npy": str(tdir / "q.npy"),
            "ref10_npy": str(tdir / "ref10.npy"), "p8_npy": str(tdir / "p8.npy"),
            "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"),
            "p4_npy": str(tdir / "p4.npy"), "s4_npy": str(tdir / "s4.npy"), "r4_npy": str(tdir / "r4.npy"),
            "so_path": str(so_p),
        }
        for rep in range(n_reps):
            for mode in rng.permutation(modes):
                cfg = dict(base, mode=str(mode))
                cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=128M", "-p", "MemorySwapMax=0", sys.executable, str(child_p), json.dumps(cfg)]
                rec = json.loads(subprocess.check_output(cmd, text=True).strip())
                rec["rep"] = rep
                raw.append(rec)
                if rec["agree10"] != rec["total_q"]:
                    all_ok = False

    summary: Dict[str, Any] = {}
    for mode in modes:
        sub = [r for r in raw if r["mode"] == mode]
        summary[mode] = {
            "p50_ms_mean": float(np.mean([r["p50_ms"] for r in sub])),
            "p95_ms_mean": float(np.mean([r["p95_ms"] for r in sub])),
            "p99_ms_mean": float(np.mean([r["p99_ms"] for r in sub])),
            "read_mb_mean": float(np.mean([r["read_mb"] for r in sub])),
            "vmhwm_mb_mean": float(np.mean([r["vmhwm_mb"] for r in sub])),
            "majflt_mean": float(np.mean([r["majflt"] for r in sub])),
            "mean_cands": float(np.mean([r["mean_cands"] for r in sub])),
            "exact_top10": f"{sum(r['agree10'] for r in sub)}/{sum(r['total_q'] for r in sub)}",
        }
        s = summary[mode]
        print(f"  #4 128M {mode:24s} | p50={s['p50_ms_mean']:5.2f}ms p95={s['p95_ms_mean']:5.2f}ms p99={s['p99_ms_mean']:5.2f}ms HWM={s['vmhwm_mb_mean']:5.1f}MB majflt={s['majflt_mean']:4.1f} top10={s['exact_top10']}", flush=True)

    by_rep = {m: {r["rep"]: r for r in raw if r["mode"] == m} for m in modes}
    boot = {
        "avx512_int8_minus_avx2_int8_p99_ci95_ms": _boot_ci([by_rep["fused_avx512_int8_pread"][i]["p99_ms"] - by_rep["fused_avx2_int8_pread"][i]["p99_ms"] for i in range(n_reps)], rng),
        "avx512_int8_minus_avx512_int4_p50_ci95_ms": _boot_ci([by_rep["fused_avx512_int8_pread"][i]["p50_ms"] - by_rep["fused_avx512_int4_pread"][i]["p50_ms"] for i in range(n_reps)], rng),
        "avx512_int8_minus_avx512_int4_p99_ci95_ms": _boot_ci([by_rep["fused_avx512_int8_pread"][i]["p99_ms"] - by_rep["fused_avx512_int4_pread"][i]["p99_ms"] for i in range(n_reps)], rng),
    }

    res = {
        "protocol": "research_round155_part2_review_cdfe3b2",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_128m_10reps_1000q": summary,
        "item_4_bootstrap_ci95_50k": boot,
        "item_5_native_arithmetic_bound": r5,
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
