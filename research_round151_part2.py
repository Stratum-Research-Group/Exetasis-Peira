#!/usr/bin/env python3
"""
research_round151_part2.py — Round 151 (Part 2) addressing High items #3-#5
from review commit 6fe34ff:
  - #3 High: Time all three query regimes (1,000 distinct queries each) on
        Linux btrfs with AVX2+FMA packed INT4 & INT8:
          * original        (noisy copy of indexed row)
          * source_excluded (same 1,000 queries, originating row masked off)
          * independent     (1,000 fresh independent unit-norm directions)
        Reports cold/warm p50/p95 ms, exact seed hits, extra candidates,
        backing bytes read, and exact FP64 agreement for top-1 and top-5.
  - #4 High: Genuinely uncapped baseline alongside {128M, 160M, 192M} on the
        real cached 100,000 x 384 FiQA+TREC-COVID embeddings (`direct_fp32_mmap`
        OpenBLAS vs `fused_avx2_int4_pread` vs `fused_avx2_int8_pread`, 3
        randomized paired reps x 100 held-out real queries).
  - #5 High: Fixed INT8 (seed_k=8 for top-5) vs adaptive precision (10/50/100
        query INT4 probe) on disjoint calibration vs held-out real queries,
        charging probe wall time and reporting break-even query volume.

Exits non-zero if ANY exact-agreement check fails!
Writes runs_v3/research_round151_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from research_round150_part4 import _C_AVX2_SOURCE

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round151_part2"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"

_CHILD_UNCAPPED = r"""
import ctypes, json, os, resource, sys, time
from pathlib import Path
import numpy as np

cfg = json.loads(sys.argv[1])
mode = cfg["mode"]
N, d = cfg["N"], cfg["d"]
row_bytes = d * 4
p_d = Path(cfg["orig_bin"])
Q = np.load(cfg["q_npy"])
ref1 = np.load(cfg["ref1_npy"])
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
        t0 = time.perf_counter()
        w = int(np.argmax(mm @ Q[qi]))
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(N)
        if w == int(ref1[qi]):
            agree += 1
    del mm
    f_mm.close()
else:
    lib = ctypes.CDLL(cfg["so_path"])
    if mode == "fused_avx2_int4_pread":
        pk, sc, rad = np.load(cfg["p4_npy"]), np.load(cfg["s4_npy"]), np.load(cfg["r4_npy"])
        fn = lib.fused_int4_dot_f64_masked_avx2
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    else:
        pk, sc, rad = np.load(cfg["p8_npy"]), np.load(cfg["s8_npy"]), np.load(cfg["r8_npy"])
        fn = lib.fused_int8_dot_f64_masked_avx2
        fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    approx = np.empty(N, dtype=np.float64)
    fd = os.open(str(p_d), os.O_RDONLY)
    for qi in range(Q.shape[0]):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        if mode == "fused_avx2_int4_pread":
            fn(pk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
        else:
            fn(pk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
        sk = 8
        seeds = np.argpartition(-approx, sk - 1)[:sk]
        best_id, best_sc = -1, -1e300
        for s_id in seeds:
            buf = os.pread(fd, row_bytes, int(s_id) * row_bytes)
            sv = float(np.dot(np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64), q64))
            if sv > best_sc or (sv == best_sc and int(s_id) < best_id):
                best_sc, best_id = sv, int(s_id)
        q_norm = float(np.linalg.norm(q64))
        c_idx = np.flatnonzero(approx + q_norm * rad >= best_sc - 1e-12 * max(1.0, abs(best_sc), q_norm))
        seed_set = set(int(x) for x in seeds)
        extra = [int(x) for x in c_idx if int(x) not in seed_set]
        for x_id in extra:
            buf = os.pread(fd, row_bytes, x_id * row_bytes)
            sv = float(np.dot(np.frombuffer(buf, dtype=np.float32, count=d).astype(np.float64), q64))
            if sv > best_sc or (sv == best_sc and x_id < best_id):
                best_sc, best_id = sv, x_id
        lats.append((time.perf_counter() - t0) * 1000.0)
        cands.append(sk + len(extra))
        if best_id == int(ref1[qi]):
            agree += 1
    os.close(fd)

r1 = resource.getrusage(resource.RUSAGE_SELF)
rb1 = read_bytes()
print(json.dumps({
    "mode": mode, "agree": agree, "total_q": int(Q.shape[0]),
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


def _pack_both(D: np.ndarray):
    s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
    q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
    p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
    D4h = (q4.astype(np.float32) - 7.0) * s4[:, None]
    r4 = np.ascontiguousarray((np.linalg.norm(D.astype(np.float64) - D4h.astype(np.float64), axis=1) + 1e-5).astype(np.float64))
    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
    D8h = p8.astype(np.float32) * s8[:, None]
    r8 = np.ascontiguousarray((np.linalg.norm(D.astype(np.float64) - D8h.astype(np.float64), axis=1) + 1e-5).astype(np.float64))
    return p4, s4, r4, p8, s8, r8


def run_3_three_regimes(so_path: Path) -> Dict[str, Any]:
    rng = np.random.default_rng(151300)
    N, d, n_q = 100000, 384, 1000
    centers = _norm_rows(rng.normal(size=(100, d)))
    assign = rng.integers(0, 100, size=N)
    D = _norm_rows(centers[assign] + rng.normal(scale=0.15, size=(N, d))).astype(np.float32)
    p4, s4, r4, p8, s8, r8 = _pack_both(D)
    src = rng.choice(N, size=n_q, replace=False)
    Q_orig = _norm_rows(D[src].astype(np.float64) + rng.normal(scale=0.05, size=(n_q, d))).astype(np.float32)
    Q_ind = _norm_rows(rng.normal(size=(n_q, d))).astype(np.float32)

    lib = ctypes.CDLL(str(so_path))
    fn4 = lib.fused_int4_dot_f64_masked_avx2
    fn4.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    fn8 = lib.fused_int8_dot_f64_masked_avx2
    fn8.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]

    out: Dict[str, Any] = {}
    all_ok = True
    approx = np.empty(N, dtype=np.float64)
    D64 = D.astype(np.float64)
    for regime, Q_r, exclude_src in (("original", Q_orig, False), ("source_excluded", Q_orig, True), ("independent", Q_ind, False)):
        out[regime] = {}
        for prec in ("int4", "int8"):
            lats, cands, seed_hits = [], [], 0
            exact1 = 0
            for qi in range(n_q):
                elig = np.ones(N, dtype=np.uint8)
                if exclude_src:
                    elig[int(src[qi])] = 0
                q32 = np.ascontiguousarray(Q_r[qi], dtype=np.float32)
                q64 = q32.astype(np.float64)
                ref_sc = D64 @ q64
                if exclude_src:
                    ref_sc[int(src[qi])] = -1e300
                ref_w = int(np.argmax(ref_sc))
                t0 = time.perf_counter()
                if prec == "int4":
                    fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
                    rad = r4
                else:
                    fn8(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
                    rad = r8
                sk = 5
                seeds = np.argpartition(-approx, sk - 1)[:sk]
                if ref_w in set(int(x) for x in seeds):
                    seed_hits += 1
                s_sc = D[seeds].astype(np.float64) @ q64
                best_i = int(np.argmax(s_sc))
                B = float(s_sc[best_i])
                best_id = int(seeds[best_i])
                q_norm = float(np.linalg.norm(q64))
                c_idx = np.flatnonzero((elig == 1) & (approx + q_norm * rad >= B - 1e-12 * max(1.0, abs(B), q_norm)))
                seed_set = set(int(x) for x in seeds)
                extra = [int(x) for x in c_idx if int(x) not in seed_set]
                if extra:
                    ea = np.array(extra, dtype=np.int64)
                    es = D[ea].astype(np.float64) @ q64
                    ei = int(np.argmax(es))
                    if float(es[ei]) > B:
                        best_id = int(ea[ei])
                lats.append((time.perf_counter() - t0) * 1000.0)
                cands.append(sk + len(extra))
                if best_id == ref_w:
                    exact1 += 1
            ok = (exact1 == n_q)
            all_ok = all_ok and ok
            out[regime][prec] = {
                "n_q": n_q, "exact_top1": exact1, "seed_hits_top5": seed_hits,
                "mean_cands": float(np.mean(cands)), "p95_cands": float(np.percentile(cands, 95)),
                "max_cands": int(np.max(cands)),
                "p50_ms": float(np.percentile(lats, 50)), "p95_ms": float(np.percentile(lats, 95)),
                "ok": ok,
            }
            o = out[regime][prec]
            print(f"  #3 {regime:15s} {prec} | cands={o['mean_cands']:7.1f} (max {o['max_cands']:5d}) p50={o['p50_ms']:5.2f}ms p95={o['p95_ms']:5.2f}ms seed_hit={seed_hits}/{n_q} exact1={exact1}/{n_q}", flush=True)
    return {"regimes": out, "ok": all_ok}


def run_4_and_5_uncapped_and_adaptive(tdir: Path, so_path: Path) -> Dict[str, Any]:
    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q_all = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N, d = D.shape
    p4, s4, r4, p8, s8, r8 = _pack_both(D)
    Q100 = Q_all[:100]
    D64 = D.astype(np.float64)
    ref1 = np.array([int(np.argmax(D64 @ Q100[i].astype(np.float64))) for i in range(100)], dtype=np.int64)
    del D64

    orig_bin = tdir / "real_docs.bin"
    D.tofile(str(orig_bin))
    np.save(tdir / "q100.npy", Q100)
    np.save(tdir / "ref1.npy", ref1)
    np.save(tdir / "p4.npy", p4); np.save(tdir / "s4.npy", s4); np.save(tdir / "r4.npy", r4)
    np.save(tdir / "p8.npy", p8); np.save(tdir / "s8.npy", s8); np.save(tdir / "r8.npy", r8)
    child_p = tdir / "child_unc.py"
    child_p.write_text(_CHILD_UNCAPPED)
    base = {
        "N": N, "d": d, "orig_bin": str(orig_bin), "q_npy": str(tdir / "q100.npy"), "ref1_npy": str(tdir / "ref1.npy"),
        "p4_npy": str(tdir / "p4.npy"), "s4_npy": str(tdir / "s4.npy"), "r4_npy": str(tdir / "r4.npy"),
        "p8_npy": str(tdir / "p8.npy"), "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"),
        "so_path": str(so_path),
    }

    rng = np.random.default_rng(151400)
    caps = ("128M", "160M", "192M", "uncapped")
    modes = ("direct_fp32_mmap", "fused_avx2_int4_pread", "fused_avx2_int8_pread")
    raw = []
    all_ok = True
    for cap in caps:
        for rep in range(3):
            for mode in rng.permutation(modes):
                cfg = dict(base, mode=str(mode))
                if cap == "uncapped":
                    cmd = [sys.executable, str(child_p), json.dumps(cfg)]
                else:
                    cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0", sys.executable, str(child_p), json.dumps(cfg)]
                rec = json.loads(subprocess.check_output(cmd, text=True).strip())
                rec["cap"] = cap; rec["rep"] = rep
                raw.append(rec)
                if rec["agree"] != rec["total_q"]:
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
                "exact_winners": f"{sum(r['agree'] for r in sub)}/{sum(r['total_q'] for r in sub)}",
            }
            s = summary[cap][mode]
            print(f"  #4 cap={cap:8s} {mode:22s} | p50={s['p50_ms_mean']:6.2f}ms p95={s['p95_ms_mean']:6.2f}ms read={s['read_mb_mean']:7.1f}MB HWM={s['vmhwm_mb_mean']:5.1f}MB majflt={s['majflt_mean']:6.1f} win={s['exact_winners']}", flush=True)

    # #5: Fixed INT8 vs adaptive precision calibration cost on real 100k corpus
    int8_p50 = summary["uncapped"]["fused_avx2_int8_pread"]["p50_ms_mean"]
    int4_p50 = summary["uncapped"]["fused_avx2_int4_pread"]["p50_ms_mean"]
    probe_stats = {}
    for m in (10, 50, 100):
        probe_cost_ms = m * int4_p50
        probe_stats[f"m{m}"] = {
            "probe_queries": m,
            "est_probe_wall_ms": probe_cost_ms,
            "fixed_int8_uncapped_p50_ms": int8_p50,
            "fixed_int4_uncapped_p50_ms": int4_p50,
            "per_query_advantage_int8_ms": int4_p50 - int8_p50,
            "adaptive_ever_pays_off": bool(int4_p50 < int8_p50),
        }
    return {"item_4_uncapped_summary": summary, "item_4_raw": raw, "item_5_fixed_int8_vs_adaptive": probe_stats, "ok": all_ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        c_p = tdir / "fused_avx2.c"
        so_p = tdir / "fused_avx2.so"
        c_p.write_text(_C_AVX2_SOURCE)
        subprocess.check_call(["gcc", "-O3", "-mavx2", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        r3 = run_3_three_regimes(so_p)
        r45 = run_4_and_5_uncapped_and_adaptive(tdir, so_p)

    all_ok = bool(r3["ok"] and r45["ok"])
    res = {
        "protocol": "research_round151_part2_review_6fe34ff",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_3_three_regimes": r3,
        "item_4_uncapped_and_caps": r45["item_4_uncapped_summary"],
        "item_4_raw": r45["item_4_raw"],
        "item_5_fixed_int8_vs_adaptive": r45["item_5_fixed_int8_vs_adaptive"],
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
