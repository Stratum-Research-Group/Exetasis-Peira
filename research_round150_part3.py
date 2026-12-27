#!/usr/bin/env python3
"""
research_round150_part3.py — Round 150 (Part 3): Compiled fused-packed C
kernel comparison (`INT8` vs `INT4` vs `FP32` mmap BLAS) under kernel-enforced
cgroup v2 memory caps (`MemoryMax in {128M, 160M, 192M}`, `MemorySwapMax=0`)
on Linux btrfs (`100,000 x 384`, 146.48 MiB FP32 backing, 20 held-out queries,
randomized paired order across 3 repetitions).

NOTE: Uses synthetic clustered vectors (`sigma=0.05` + diffuse tail) for the
100,000-vector cgroup memory-pressure benchmark; review 57a4077 #6's
>= 100,000 distinct REAL-document corpus requirement remains explicitly open
until an external 100k+ retrieval corpus is staged locally.

Exits non-zero if ANY exact-winner check fails!
Writes runs_v3/research_round150_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round150_part3"

_C_SOURCE = r"""
#include <stdint.h>

void fused_int4_dot_f64_masked(
    const uint8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const uint8_t * __restrict__ eligible,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t half_d,
    float zero_off
) {
    for (int64_t i = 0; i < N; ++i) {
        if (!eligible[i]) {
            out[i] = -1e300;
            continue;
        }
        const uint8_t *row = pk + i * half_d;
        float acc = 0.0f;
        for (int64_t j = 0; j < half_d; ++j) {
            uint8_t b = row[j];
            float lo = (float)(b & 0x0F) - zero_off;
            float hi = (float)(b >> 4) - zero_off;
            acc += lo * q[2 * j] + hi * q[2 * j + 1];
        }
        out[i] = (double)(acc * sc[i]);
    }
}

void fused_int8_dot_f64_masked(
    const int8_t * __restrict__ pk,
    const float * __restrict__ sc,
    const uint8_t * __restrict__ eligible,
    const float * __restrict__ q,
    double * __restrict__ out,
    int64_t N,
    int64_t d
) {
    for (int64_t i = 0; i < N; ++i) {
        if (!eligible[i]) {
            out[i] = -1e300;
            continue;
        }
        const int8_t *row = pk + i * d;
        float acc = 0.0f;
        for (int64_t j = 0; j < d; ++j) {
            acc += (float)row[j] * q[j];
        }
        out[i] = (double)(acc * sc[i]);
    }
}
"""

_CHILD_SCRIPT = r"""
import ctypes, json, os, resource, sys, time
from pathlib import Path
import numpy as np

cfg = json.loads(sys.argv[1])
mode = cfg["mode"]
N, d = cfg["N"], cfg["d"]
row_bytes = d * 4
p_d = Path(cfg["orig_bin"])
Q = np.load(cfg["q_npy"])
ref = np.load(cfg["ref_npy"])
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
lats, cands, agree = [], [], 0

if mode == "direct_fp32_mmap":
    f_mm = open(p_d, "rb")
    os.posix_fadvise(f_mm.fileno(), 0, 0, os.POSIX_FADV_RANDOM)
    mm = np.memmap(f_mm, dtype=np.float32, mode="r", shape=(N, d))
    for qi in range(Q.shape[0]):
        q32 = Q[qi]
        t0 = time.perf_counter()
        sc = mm @ q32
        winner = int(np.argmax(sc))
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(N)
        if winner == int(ref[qi]):
            agree += 1
    del mm
    f_mm.close()
else:
    lib = ctypes.CDLL(cfg["so_path"])
    if mode == "fused_c_int4_pread":
        pk = np.load(cfg["p4_npy"])
        sc_arr = np.load(cfg["s4_npy"])
        rad = np.load(cfg["r4_npy"])
        fn = lib.fused_int4_dot_f64_masked
        fn.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float,
        ]
    else:
        pk = np.load(cfg["p8_npy"])
        sc_arr = np.load(cfg["s8_npy"])
        rad = np.load(cfg["r8_npy"])
        fn = lib.fused_int8_dot_f64_masked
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
        if mode == "fused_c_int4_pread":
            fn(
                pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                N, d // 2, ctypes.c_float(7.0),
            )
        else:
            fn(
                pk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                N, d,
            )
        sk = 5
        seeds = np.argpartition(-approx, sk - 1)[:sk]
        best_id, best_sc = -1, -1e300
        for s_id in seeds:
            buf = os.pread(fd, row_bytes, int(s_id) * row_bytes)
            v = np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64)
            sv = float(np.dot(v, q64))
            if sv > best_sc or (sv == best_sc and int(s_id) < best_id):
                best_sc, best_id = sv, int(s_id)
        q_norm = float(np.linalg.norm(q64))
        c_idx = np.flatnonzero(approx + q_norm * rad >= best_sc - 1e-12 * max(1.0, abs(best_sc), q_norm))
        seed_set = set(int(x) for x in seeds)
        extra = [int(x) for x in c_idx if int(x) not in seed_set]
        for x_id in extra:
            buf = os.pread(fd, row_bytes, x_id * row_bytes)
            v = np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64)
            sv = float(np.dot(v, q64))
            if sv > best_sc or (sv == best_sc and x_id < best_id):
                best_sc, best_id = sv, x_id
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(sk + len(extra))
        if best_id == int(ref[qi]):
            agree += 1
    os.close(fd)

r1 = resource.getrusage(resource.RUSAGE_SELF)
rb1 = read_bytes()
print(json.dumps({
    "mode": mode,
    "agree": agree,
    "total_q": int(Q.shape[0]),
    "mean_cands": float(np.mean(cands)),
    "p50_ms": float(np.percentile(lats, 50)),
    "p95_ms": float(np.percentile(lats, 95)),
    "read_mb": (rb1 - rb0) / (1024.0 * 1024.0),
    "vmhwm_mb": vm_hwm_mb(),
    "majflt": int(r1.ru_majflt - r0.ru_majflt),
}))
"""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _prepare(tdir: Path, N: int = 100000, d: int = 384, n_q: int = 20) -> Dict[str, Any]:
    from manifold_v1 import _norm_rows

    rng = np.random.default_rng(150600)
    # Realistic mixed isotropic + clustered geometry
    centers = _norm_rows(rng.normal(size=(100, d)))
    assign = rng.integers(0, 100, size=N)
    D = _norm_rows(centers[assign] + rng.normal(scale=0.15, size=(N, d))).astype(np.float32)
    q_src = rng.choice(N, size=n_q, replace=False)
    Q = _norm_rows(D[q_src].astype(np.float64) + rng.normal(scale=0.05, size=(n_q, d))).astype(np.float32)

    # Full FP64 ground-truth oracle winners
    D64 = D.astype(np.float64)
    ref = np.array([int(np.argmax(D64 @ Q[i].astype(np.float64))) for i in range(n_q)], dtype=np.int64)

    # Pack INT4 (-7.0 symmetric)
    s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
    q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
    p4 = ((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    D4h = (q4.astype(np.float32) - 7.0) * s4[:, None]
    r4 = (np.linalg.norm(D.astype(np.float64) - D4h.astype(np.float64), axis=1) + 1e-5).astype(np.float64)

    # Pack INT8 (symmetric -127..127)
    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8)
    D8h = p8.astype(np.float32) * s8[:, None]
    r8 = (np.linalg.norm(D.astype(np.float64) - D8h.astype(np.float64), axis=1) + 1e-5).astype(np.float64)

    orig_bin = tdir / "docs_fp32.bin"
    D.tofile(str(orig_bin))
    np.save(tdir / "q.npy", Q)
    np.save(tdir / "ref.npy", ref)
    np.save(tdir / "p4.npy", np.ascontiguousarray(p4))
    np.save(tdir / "s4.npy", np.ascontiguousarray(s4))
    np.save(tdir / "r4.npy", np.ascontiguousarray(r4))
    np.save(tdir / "p8.npy", np.ascontiguousarray(p8))
    np.save(tdir / "s8.npy", np.ascontiguousarray(s8))
    np.save(tdir / "r8.npy", np.ascontiguousarray(r8))

    c_path = tdir / "fused.c"
    so_path = tdir / "fused.so"
    c_path.write_text(_C_SOURCE)
    subprocess.check_call(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)])
    child_path = tdir / "child.py"
    child_path.write_text(_CHILD_SCRIPT)

    return {
        "N": N, "d": d, "n_q": n_q,
        "orig_bin": str(orig_bin), "q_npy": str(tdir / "q.npy"), "ref_npy": str(tdir / "ref.npy"),
        "p4_npy": str(tdir / "p4.npy"), "s4_npy": str(tdir / "s4.npy"), "r4_npy": str(tdir / "r4.npy"),
        "p8_npy": str(tdir / "p8.npy"), "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"),
        "so_path": str(so_path), "child_py": str(child_path),
        "storage_bytes": {
            "fp32_backing": int(D.nbytes),
            "int4_packed_total": int(p4.nbytes + s4.nbytes + r4.nbytes),
            "int8_packed_total": int(p8.nbytes + s8.nbytes + r8.nbytes),
        },
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(150601)
    caps = ("128M", "160M", "192M")
    modes = ("direct_fp32_mmap", "fused_c_int4_pread", "fused_c_int8_pread")
    n_reps = 3

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        prep = _prepare(Path(td))
        raw_runs: List[Dict[str, Any]] = []
        all_ok = True
        for cap in caps:
            for rep in range(n_reps):
                order = list(rng.permutation(modes))
                for mode in order:
                    cfg = dict(prep, mode=mode)
                    cmd = [
                        "systemd-run", "--user", "--scope", "-q",
                        "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0",
                        sys.executable, prep["child_py"], json.dumps(cfg),
                    ]
                    out = subprocess.check_output(cmd, text=True).strip()
                    rec = json.loads(out)
                    rec["cap"] = cap
                    rec["rep"] = rep
                    raw_runs.append(rec)
                    if rec["agree"] != rec["total_q"]:
                        all_ok = False

    summary: Dict[str, Any] = {}
    for cap in caps:
        summary[cap] = {}
        for mode in modes:
            sub = [r for r in raw_runs if r["cap"] == cap and r["mode"] == mode]
            summary[cap][mode] = {
                "p50_ms_mean": float(np.mean([r["p50_ms"] for r in sub])),
                "p50_ms_sd": float(np.std([r["p50_ms"] for r in sub])),
                "p95_ms_mean": float(np.mean([r["p95_ms"] for r in sub])),
                "read_mb_mean": float(np.mean([r["read_mb"] for r in sub])),
                "vmhwm_mb_mean": float(np.mean([r["vmhwm_mb"] for r in sub])),
                "mean_cands": float(np.mean([r["mean_cands"] for r in sub])),
                "majflt_mean": float(np.mean([r["majflt"] for r in sub])),
                "exact_winners": f"{sum(r['agree'] for r in sub)}/{sum(r['total_q'] for r in sub)}",
            }
            s = summary[cap][mode]
            print(
                f"  cap={cap} {mode:20s} | p50={s['p50_ms_mean']:6.2f}ms p95={s['p95_ms_mean']:6.2f}ms "
                f"read={s['read_mb_mean']:6.1f}MB HWM={s['vmhwm_mb_mean']:5.1f}MB "
                f"cands={s['mean_cands']:7.1f} majflt={s['majflt_mean']:5.1f} win={s['exact_winners']}",
                flush=True,
            )

    res = {
        "protocol": "research_round150_part3_packed_c_int8_vs_int4_vs_fp32_cgroup",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "note": "Synthetic 100,000x384 mixed clustered corpus for compiled packed-kernel cgroup v2 comparison; real 100k+ external retrieval corpus remains open.",
        "storage_bytes": prep["storage_bytes"],
        "caps": list(caps),
        "n_reps": n_reps,
        "summary": summary,
        "raw_runs": raw_runs,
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
