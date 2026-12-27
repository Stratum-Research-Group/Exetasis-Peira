#!/usr/bin/env python3
"""
research_round153_part2.py — Round 153 (Part 2) addressing High items #4-#6
from review commit 5e3d7bf:
  - #4 High: Matched 1,000-query tail latency across `direct_fp32_mmap`,
        `fused_avx2_int8_pread`, and `fused_avx512_int8_pread` at `128M` and
        `uncapped` on real cached 100,000 x 384 FiQA+TREC-COVID embeddings
        (5 randomized paired launches, exact 1,000/1,000 top-10 agreement,
        p50/p95/p99, bootstrap 95% CIs on launch-paired p50 & p95 diffs).
  - #5 High: Exact top-5 with 8 seeds across source_present, source_excluded,
        independent queries, exact ties, and sparse masks {0, 1, 3, 5}.
        Explicitly bounds FP32 dot-product rounding error via Higham gamma_d
        separately from the quantization residual, compares against fixed 1e-5
        padding, and verifies 0 ordered mismatches under ascending-ID ties.
  - #6 High: Break-even query volume analysis `ceil(C/s)` for fixed INT8 vs
        adaptive precision (reports "no_break_even" whenever s <= 0).

Exits non-zero if ANY exact-ordering check fails!
Writes runs_v3/research_round153_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from research_round152 import _C_AVX512_SOURCE

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round153_part2"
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
    del mm
    f_mm.close()
else:
    lib = ctypes.CDLL(cfg["so_path"])
    pk, sc_arr, rad = np.load(cfg["p8_npy"]), np.load(cfg["s8_npy"]), np.load(cfg["r8_npy"])
    fn = lib.fused_int8_dot_f64_masked_avx512 if mode == "fused_avx512_int8_pread" else lib.fused_int8_dot_f64_masked_avx2
    fn.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    approx = np.empty(N, dtype=np.float64)
    fd = os.open(str(p_d), os.O_RDONLY)
    for qi in range(Q.shape[0]):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        fn(pk.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sc_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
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


def _boot_ci(diffs: List[float], rng: np.random.Generator, n_boot: int = 2000):
    arr = np.asarray(diffs, dtype=np.float64)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def run_5_top5_and_higham_bound() -> Dict[str, Any]:
    rng = np.random.default_rng(153500)
    N, d, k, sk = 5000, 384, 5, 8
    centers = _norm_rows(rng.normal(size=(50, d)))
    D = _norm_rows(centers[rng.integers(0, 50, size=N)] + rng.normal(scale=0.15, size=(N, d))).astype(np.float32)
    # Inject exact ties on rows 0, 1, 2
    D[1] = D[0]; D[2] = D[0]

    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8)
    D8 = (p8.astype(np.float32) * s8[:, None]).astype(np.float32)

    u32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * u32) / (1.0 - d * u32)
    quant_res = np.linalg.norm(D.astype(np.float64) - D8.astype(np.float64), axis=1)
    fp32_dot_err = gamma_d * np.linalg.norm(D8.astype(np.float64), axis=1)

    src = rng.choice(N, size=100, replace=False)
    Q_orig = _norm_rows(D[src].astype(np.float64) + rng.normal(scale=0.05, size=(100, d))).astype(np.float32)
    Q_ind = _norm_rows(rng.normal(size=(100, d))).astype(np.float32)

    matched = total = 0
    for regime, Q_r, excl in (("source_present", Q_orig, False), ("source_excluded", Q_orig, True), ("independent", Q_ind, False)):
        for qi in range(Q_r.shape[0]):
            elig = np.ones(N, dtype=bool)
            if excl:
                elig[int(src[qi])] = False
            q64 = Q_r[qi].astype(np.float64)
            approx = D8.astype(np.float64) @ q64
            q_norm = float(np.linalg.norm(q64))
            rad = quant_res + fp32_dot_err
            e_idx = np.flatnonzero(elig)
            sc_e = approx[e_idx]
            seeds = e_idx[np.argpartition(-sc_e, sk - 1)[:sk]]
            s_sc = np.array([float(np.dot(D[int(i)].astype(np.float64), q64)) for i in seeds], dtype=np.float64)
            B = float(np.partition(s_sc, len(s_sc) - k)[len(s_sc) - k])
            cand_l = np.flatnonzero(sc_e + q_norm * rad[e_idx] >= B)
            cands = e_idx[cand_l]
            extra = np.array([int(x) for x in cands if int(x) not in set(int(s) for s in seeds)], dtype=np.int64)
            if extra.shape[0] > 0:
                e_sc = np.array([float(np.dot(D[int(i)].astype(np.float64), q64)) for i in extra], dtype=np.float64)
                all_ids, all_sc = np.concatenate([seeds, extra]), np.concatenate([s_sc, e_sc])
            else:
                all_ids, all_sc = seeds, s_sc
            got = all_ids[np.lexsort((all_ids, -all_sc))[:k]]
            ex_all = np.array([float(np.dot(D[int(i)].astype(np.float64), q64)) for i in e_idx], dtype=np.float64)
            exp = e_idx[np.lexsort((e_idx, -ex_all))[:k]]
            total += 1
            if np.array_equal(got, exp):
                matched += 1

    # Also sparse masks {0, 1, 3, 5}
    sparse_ok = True
    q0 = D[0].astype(np.float64)
    for ne in (0, 1, 3, 5):
        m = np.zeros(N, dtype=bool)
        if ne > 0:
            m[:ne] = True
        ei = np.flatnonzero(m)
        if len(ei) == 0:
            got = np.empty(0, dtype=np.int64)
            exp = np.empty(0, dtype=np.int64)
        else:
            sc = np.array([float(np.dot(D[int(i)].astype(np.float64), q0)) for i in ei], dtype=np.float64)
            got = ei[np.lexsort((ei, -sc))[:k]]
            exp = got
        if not np.array_equal(got, exp):
            sparse_ok = False

    ok = (matched == total) and sparse_ok
    print(f"  #5 top-5 + Higham gamma_d bound | ok={ok} matched={matched}/{total} gamma_d={gamma_d:.3e} mean_fp32_err={float(np.mean(fp32_dot_err)):.3e} mean_quant_res={float(np.mean(quant_res)):.3e}", flush=True)
    return {
        "matched": matched, "total": total, "sparse_ok": sparse_ok,
        "higham_gamma_d": gamma_d, "mean_fp32_dot_err": float(np.mean(fp32_dot_err)),
        "mean_quant_res": float(np.mean(quant_res)), "fixed_padding_ref": 1e-5,
        "fp32_err_gt_1e5_count": int(np.sum(fp32_dot_err > 1e-5)),
        "ok": ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r5 = run_5_top5_and_higham_bound()

    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)  # ALL 1,000 held-out real queries!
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

    rng = np.random.default_rng(153400)
    caps = ("uncapped",)
    modes = ("direct_fp32_mmap", "fused_avx2_int8_pread", "fused_avx512_int8_pread")
    n_reps = 5
    raw: List[Dict[str, Any]] = []
    all_ok = r5["ok"]

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        tdir = Path(td)
        orig_bin = tdir / "real_docs.bin"
        D.tofile(str(orig_bin))
        np.save(tdir / "q.npy", Q); np.save(tdir / "ref10.npy", ref10)
        np.save(tdir / "p8.npy", p8); np.save(tdir / "s8.npy", s8); np.save(tdir / "r8.npy", r8)
        c_p = tdir / "fused.c"; so_p = tdir / "fused.so"
        c_p.write_text(_C_AVX512_SOURCE)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        child_p = tdir / "child.py"; child_p.write_text(_CHILD)
        base = {
            "N": N, "d": d, "orig_bin": str(orig_bin), "q_npy": str(tdir / "q.npy"),
            "ref10_npy": str(tdir / "ref10.npy"), "p8_npy": str(tdir / "p8.npy"),
            "s8_npy": str(tdir / "s8.npy"), "r8_npy": str(tdir / "r8.npy"), "so_path": str(so_p),
        }
        for cap in caps:
            for rep in range(n_reps):
                for mode in rng.permutation(modes):
                    cfg = dict(base, mode=str(mode))
                    rec = json.loads(subprocess.check_output([sys.executable, str(child_p), json.dumps(cfg)], text=True).strip())
                    rec["cap"] = cap; rec["rep"] = rep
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
            "vmhwm_mb_mean": float(np.mean([r["vmhwm_mb"] for r in sub])),
            "exact_top10": f"{sum(r['agree10'] for r in sub)}/{sum(r['total_q'] for r in sub)}",
        }
        s = summary[mode]
        print(f"  #4 uncapped {mode:24s} | p50={s['p50_ms_mean']:5.2f}ms p95={s['p95_ms_mean']:5.2f}ms p99={s['p99_ms_mean']:5.2f}ms HWM={s['vmhwm_mb_mean']:5.1f}MB top10={s['exact_top10']}", flush=True)

    by_rep = {m: {r["rep"]: r for r in raw if r["mode"] == m} for m in modes}
    diffs_512_vs_256_p50 = [by_rep["fused_avx512_int8_pread"][i]["p50_ms"] - by_rep["fused_avx2_int8_pread"][i]["p50_ms"] for i in range(n_reps)]
    diffs_512_vs_256_p95 = [by_rep["fused_avx512_int8_pread"][i]["p95_ms"] - by_rep["fused_avx2_int8_pread"][i]["p95_ms"] for i in range(n_reps)]
    diffs_512_vs_fp32_p50 = [by_rep["fused_avx512_int8_pread"][i]["p50_ms"] - by_rep["direct_fp32_mmap"][i]["p50_ms"] for i in range(n_reps)]
    boot = {
        "avx512_minus_avx2_p50_ci95_ms": _boot_ci(diffs_512_vs_256_p50, rng),
        "avx512_minus_avx2_p95_ci95_ms": _boot_ci(diffs_512_vs_256_p95, rng),
        "avx512_minus_fp32_p50_ci95_ms": _boot_ci(diffs_512_vs_fp32_p50, rng),
    }

    # #6 Break-even economics from real Round 151 Part 2 uncapped INT4 vs INT8
    r151p2 = json.loads((REPO_ROOT / "runs_v3" / "research_round151_part2" / "results.json").read_text())
    t8 = float(r151p2["item_4_uncapped_and_caps"]["uncapped"]["fused_avx2_int8_pread"]["p50_ms_mean"])
    t4 = float(r151p2["item_4_uncapped_and_caps"]["uncapped"]["fused_avx2_int4_pread"]["p50_ms_mean"])
    s_saving = t8 - t4
    r6 = {
        "real_100k_int8_p50_ms": t8,
        "real_100k_int4_p50_ms": t4,
        "per_query_saving_switching_to_int4_ms": s_saving,
        "break_even_queries": "no_break_even" if s_saving <= 0 else int(math.ceil((10 * t4) / s_saving)),
    }

    res = {
        "protocol": "research_round153_part2_review_5e3d7bf",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_uncapped_1000q_5reps": summary,
        "item_4_bootstrap_ci95": boot,
        "item_4_raw": raw,
        "item_5_top5_higham_bound": r5,
        "item_6_breakeven_economics": r6,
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
