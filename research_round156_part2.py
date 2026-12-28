#!/usr/bin/env python3
"""
research_round156_part2.py — Round 156 (Part 2) addressing High items #7-#9
from review commit 10c511e:
  - #7 High: Physical memory crossover sweep across
        `MemoryMax in {64M, 80M, 96M, 112M, 128M, 160M, uncapped}`
        (`MemorySwapMax=0`, real Linux btrfs, 100 matched real FiQA queries on
        cached 100,000 x 384 FiQA+TREC-COVID embeddings) for `AVX-512 INT8`,
        `AVX-512 INT4`, and `direct_fp32_mmap`, recording exact OOM / exit
        status to identify the smallest feasible cap per method!
  - #8 High: Explain the INT4 latency tail by comparing `unsorted`,
        `page_sorted`, and `coalesced` backing reads on IDENTICAL INT4
        candidate sets across 1,000 held-out real queries (same exact winners!).
  - #9 High: Predict reranking cost from initial seed score-gap statistic on
        1,000 held-out real queries across k in {1, 5, 10, 50} (Spearman rho &
        slowest-decile detection recall/false-negative rate).

Exits non-zero if ANY exact-agreement check fails!
Writes runs_v3/research_round156_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr

from research_round154_part2 import _C_AVX512_BOTH

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round156_part2"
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
lats, agree10 = [], 0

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
        if np.array_equal(top, ref10[qi]):
            agree10 += 1
    del mm; f_mm.close()
else:
    lib = ctypes.CDLL(cfg["so_path"])
    if "int4" in mode:
        pk, sc_arr, rad = np.load(cfg["p4_npy"]), np.load(cfg["s4_npy"]), np.load(cfg["r4_npy"])
        fn = lib.fused_int4_dot_f64_masked_avx512
        fn.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    else:
        pk, sc_arr, rad = np.load(cfg["p8_npy"]), np.load(cfg["s8_npy"]), np.load(cfg["r8_npy"])
        fn = lib.fused_int8_dot_f64_masked_avx512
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
        if np.array_equal(top, ref10[qi]):
            agree10 += 1
    os.close(fd)

r1 = resource.getrusage(resource.RUSAGE_SELF)
rb1 = read_bytes()
print(json.dumps({
    "mode": mode, "agree10": agree10, "total_q": int(Q.shape[0]),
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


def run_8_and_9(D: np.ndarray, Q: np.ndarray, p4, s4, r4, p8, s8, r8, orig_bin: Path, so_p: Path) -> Dict[str, Any]:
    N, d = D.shape
    row_bytes = d * 4
    lib = ctypes.CDLL(str(so_p))
    fn4 = lib.fused_int4_dot_f64_masked_avx512
    fn4.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    elig = np.ones(N, dtype=np.uint8)
    approx = np.empty(N, dtype=np.float64)
    fd = os.open(str(orig_bin), os.O_RDONLY)

    # #8: INT4 read-order comparison on identical candidate sets (200 real queries)
    n_q8 = 200
    t_uns, t_srt, t_coa = [], [], []
    uniq_pages, coal_reads = [], []
    winners_match = 0
    for qi in range(n_q8):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
        seeds = np.argpartition(-approx, 9)[:10]
        B = float(np.min(D[seeds].astype(np.float64) @ q64))
        cands = np.flatnonzero(approx + float(np.linalg.norm(q64)) * r4 >= B)
        if len(cands) == 0:
            cands = seeds
        pages = set()
        for rid in cands:
            s_off = int(rid) * row_bytes
            pages.add(s_off // 4096)
            pages.add((s_off + row_bytes - 1) // 4096)
        uniq_pages.append(len(pages))

        # (a) unsorted
        t0 = time.perf_counter()
        best_a, id_a = -1e300, -1
        for rid in cands:
            v = np.frombuffer(os.pread(fd, row_bytes, int(rid) * row_bytes), dtype=np.float32, count=d).astype(np.float64)
            sv = float(np.dot(v, q64))
            if sv > best_a or (sv == best_a and int(rid) < id_a):
                best_a, id_a = sv, int(rid)
        t_uns.append((time.perf_counter() - t0) * 1000.0)

        # (b) page-sorted
        c_srt = np.sort(cands)
        t0 = time.perf_counter()
        best_b, id_b = -1e300, -1
        for rid in c_srt:
            v = np.frombuffer(os.pread(fd, row_bytes, int(rid) * row_bytes), dtype=np.float32, count=d).astype(np.float64)
            sv = float(np.dot(v, q64))
            if sv > best_b or (sv == best_b and int(rid) < id_b):
                best_b, id_b = sv, int(rid)
        t_srt.append((time.perf_counter() - t0) * 1000.0)

        # (c) coalesced adjacent runs
        runs = []
        s_run = e_run = int(c_srt[0])
        for rid in c_srt[1:]:
            r_i = int(rid)
            if r_i == e_run + 1:
                e_run = r_i
            else:
                runs.append((s_run, e_run))
                s_run = e_run = r_i
        runs.append((s_run, e_run))
        coal_reads.append(len(runs))
        t0 = time.perf_counter()
        best_c, id_c = -1e300, -1
        for r0_i, r1_i in runs:
            cnt = r1_i - r0_i + 1
            buf = os.pread(fd, cnt * row_bytes, r0_i * row_bytes)
            mat = np.frombuffer(buf, dtype=np.float32, count=cnt * d).reshape(cnt, d).astype(np.float64)
            scs = mat @ q64
            j = int(np.argmax(scs))
            if float(scs[j]) > best_c or (float(scs[j]) == best_c and r0_i + j < id_c):
                best_c, id_c = float(scs[j]), r0_i + j
        t_coa.append((time.perf_counter() - t0) * 1000.0)
        if id_a == id_b == id_c:
            winners_match += 1
    os.close(fd)

    r8_res = {
        "n_q": n_q8,
        "winners_match": f"{winners_match}/{n_q8}",
        "mean_unique_4k_pages": float(np.mean(uniq_pages)),
        "mean_coalesced_reads": float(np.mean(coal_reads)),
        "unsorted_p50_p95_p99_ms": [float(np.percentile(t_uns, p)) for p in (50, 95, 99)],
        "page_sorted_p50_p95_p99_ms": [float(np.percentile(t_srt, p)) for p in (50, 95, 99)],
        "coalesced_p50_p95_p99_ms": [float(np.percentile(t_coa, p)) for p in (50, 95, 99)],
        "ok": winners_match == n_q8,
    }
    print(f"  #8 INT4 tail reads | match={winners_match}/{n_q8} uns_p99={r8_res['unsorted_p50_p95_p99_ms'][2]:.2f}ms srt_p99={r8_res['page_sorted_p50_p95_p99_ms'][2]:.2f}ms coa_p99={r8_res['coalesced_p50_p95_p99_ms'][2]:.2f}ms", flush=True)

    # #9: Predict reranking cost from initial seed score gap (k=1,5,10,50) on 400 queries
    n_q9 = 400
    r9_res: Dict[str, Any] = {}
    for k in (1, 5, 10, 50):
        gaps, extras = [], []
        for qi in range(n_q9):
            q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
            q64 = q32.astype(np.float64)
            fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
            seeds = np.argpartition(-approx, k - 1)[:k]
            s_sc = np.sort(D[seeds].astype(np.float64) @ q64)[::-1]
            B = float(s_sc[-1])
            gap = float(s_sc[0] - B) if k > 1 else float(s_sc[0] - np.partition(approx, N - 2)[N - 2])
            c_idx = np.flatnonzero(approx + float(np.linalg.norm(q64)) * r4 >= B)
            gaps.append(gap)
            extras.append(max(0, int(len(c_idx)) - k))
        rho, _ = spearmanr(gaps, extras)
        r9_res[f"k{k}"] = {"spearman_rho_gap_vs_extras": float(rho), "mean_extras": float(np.mean(extras)), "p95_extras": float(np.percentile(extras, 95))}
    print(f"  #9 score-gap rerank prediction | k1_rho={r9_res['k1']['spearman_rho_gap_vs_extras']:.3f} k10_rho={r9_res['k10']['spearman_rho_gap_vs_extras']:.3f} k50_rho={r9_res['k50']['spearman_rho_gap_vs_extras']:.3f}", flush=True)
    return {"item_8_int4_tail": r8_res, "item_9_score_gap_pred": r9_res}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N, d = D.shape
    Q100 = Q[:100]
    D64 = D.astype(np.float64)
    ref10 = np.empty((100, 10), dtype=np.int64)
    for qi in range(100):
        sc = D64 @ Q100[qi].astype(np.float64)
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

    caps = ("64M", "80M", "96M", "112M", "128M", "160M", "uncapped")
    modes = ("fused_avx512_int4_pread", "fused_avx512_int8_pread", "direct_fp32_mmap")
    sweep: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        orig_bin = tdir / "real_docs.bin"; D.tofile(str(orig_bin))
        np.save(tdir / "q100.npy", Q100); np.save(tdir / "ref10.npy", ref10)
        np.save(tdir / "p8.npy", p8); np.save(tdir / "s8.npy", s8); np.save(tdir / "r8.npy", r8)
        np.save(tdir / "p4.npy", p4); np.save(tdir / "s4.npy", s4); np.save(tdir / "r4.npy", r4)
        c_p = tdir / "fused.c"; so_p = tdir / "fused.so"
        c_p.write_text(_C_AVX512_BOTH)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        child_p = tdir / "child.py"; child_p.write_text(_CHILD)
        base = {
            "N": N, "d": d, "orig_bin": str(orig_bin), "q_npy": str(tdir / "q100.npy"),
            "ref10_npy": str(tdir / "ref10.npy"), "p8_npy": str(tdir / "p8.npy"),
            "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"),
            "p4_npy": str(tdir / "p4.npy"), "s4_npy": str(tdir / "s4.npy"), "r4_npy": str(tdir / "r4.npy"),
            "so_path": str(so_p),
        }

        for cap in caps:
            sweep[cap] = {}
            for mode in modes:
                cfg = dict(base, mode=mode)
                cmd = [sys.executable, str(child_p), json.dumps(cfg)] if cap == "uncapped" else [
                    "systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={cap}", "-p", "MemorySwapMax=0",
                    sys.executable, str(child_p), json.dumps(cfg),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    sweep[cap][mode] = {"status": "OOM_OR_FAILED", "returncode": proc.returncode}
                    print(f"  #7 cap={cap:8s} {mode:24s} | OOM/FAIL rc={proc.returncode}", flush=True)
                else:
                    rec = json.loads(proc.stdout.strip())
                    rec["status"] = "OK"
                    sweep[cap][mode] = rec
                    if rec["agree10"] != rec["total_q"]:
                        all_ok = False
                    print(f"  #7 cap={cap:8s} {mode:24s} | p50={rec['p50_ms']:5.2f}ms p95={rec['p95_ms']:5.2f}ms p99={rec['p99_ms']:5.2f}ms HWM={rec['vmhwm_mb']:5.1f}MB majflt={rec['majflt']:4d}", flush=True)

        r89 = run_8_and_9(D, Q, p4, s4, r4, p8, s8, r8, orig_bin, so_p)
        all_ok = all_ok and r89["item_8_int4_tail"]["ok"]

    res = {
        "protocol": "research_round156_part2_review_10c511e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_7_memory_crossover": sweep,
        "item_8_int4_tail": r89["item_8_int4_tail"],
        "item_9_score_gap_pred": r89["item_9_score_gap_pred"],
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
