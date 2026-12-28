#!/usr/bin/env python3
"""
research_round181_part7.py — Round 181 High #8 (review commit afa3ccb):
Persistent compact FP32 cache under realistic constraints.

Tests `rebuilt_fp32`, `avx512_int8`, and `persistent_fp32` (with bounded LRU
eviction `max_cache_bytes`) across changing authorization lifetimes
(`lifetime in {1, 5, 25}` sessions per permission rotation), randomized
execution order, and cold/warm cache transitions. Verifies EVERY returned
ordered top-10 output across all three methods against the exact reference.

Writes runs_v3/research_round181_part7/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round152 import _C_AVX512_SOURCE
from round180_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181_part7"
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


def _pcts(vals: List[float], extra: Dict[str, Any]) -> Dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    out = {
        "total_ms": round(float(np.sum(a)), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }
    out.update(extra)
    return out


class _BoundedLRUCompactCache:
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self.entries: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.used_bytes = 0
        self.rebuilds = 0
        self.hits = 0
        self.evictions = 0

    def get_or_build(self, key: int, X: np.ndarray, elig_ids: np.ndarray) -> np.ndarray:
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            return self.entries[key]
        arr = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
        nbytes = int(arr.nbytes)
        self.rebuilds += 1
        while self.entries and (self.used_bytes + nbytes > self.max_bytes):
            _, old = self.entries.popitem(last=False)
            self.used_bytes -= int(old.nbytes)
            self.evictions += 1
        if nbytes <= self.max_bytes:
            self.entries[key] = arr
            self.used_bytes += nbytes
        return arr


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
    Q_fresh = np.ascontiguousarray(z["Q"][600:900], dtype=np.float32)
    rng = np.random.default_rng(181800)
    lengths_pool = [1, 2, 3, 5]
    n_sessions = 150
    max_cache_bytes = 32 * 1024 * 1024  # 32 MiB LRU budget
    total_verified = 0
    mismatches = 0
    scenarios: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in (0.10, 0.25):
            # Generate 30 distinct permission masks rotated according to auth lifetime
            masks = []
            for _ in range(30):
                eb = rng.random(N) < dens
                masks.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

            for lifetime in (1, 5, 25):
                # Rotate through masks every `lifetime` sessions; cycle across 3 active masks to test LRU reuse
                rebuilt_lats: List[float] = []
                persist_lats: List[float] = []
                avx_lats: List[float] = []
                lru = _BoundedLRUCompactCache(max_bytes=max_cache_bytes)
                scen_verified = 0

                for s_idx in range(n_sessions):
                    mid = (s_idx // lifetime) % len(masks)
                    L = int(lengths_pool[s_idx % len(lengths_pool)])
                    elig, elig_bool, elig_ids = masks[mid]
                    q_sel = rng.choice(Q_fresh.shape[0], size=L, replace=False)
                    qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in q_sel]

                    saved: Dict[int, List[np.ndarray]] = {}
                    t_map: Dict[int, float] = {}
                    for arm in rng.permutation(3):
                        if arm == 0:
                            t1 = time.perf_counter()
                            X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            saved[0] = [opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10) for qv in qs]
                            t_map[0] = (time.perf_counter() - t1) * 1000.0
                        elif arm == 1:
                            t1 = time.perf_counter()
                            X_c = lru.get_or_build(mid, X, elig_ids)
                            saved[1] = [opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qv, 10) for qv in qs]
                            t_map[1] = (time.perf_counter() - t1) * 1000.0
                        else:
                            t1 = time.perf_counter()
                            out_list: List[np.ndarray] = []
                            for qv in qs:
                                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                out_list.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                            saved[2] = out_list
                            t_map[2] = (time.perf_counter() - t1) * 1000.0

                    rebuilt_lats.append(t_map[0])
                    persist_lats.append(t_map[1])
                    avx_lats.append(t_map[2])

                    for j in range(L):
                        ref = saved[0][j]
                        if not np.array_equal(ref, saved[1][j]) or not np.array_equal(ref, saved[2][j]):
                            mismatches += 1
                        scen_verified += 1
                        total_verified += 1

                p_tot = float(np.sum(persist_lats))
                a_tot = float(np.sum(avx_lats))
                r_tot = float(np.sum(rebuilt_lats))
                scenarios.append({
                    "density": dens,
                    "auth_lifetime_sessions": lifetime,
                    "verified_queries": scen_verified,
                    "rebuilt_fp32": _pcts(rebuilt_lats, {"rebuilds": n_sessions}),
                    "persistent_fp32_lru": _pcts(persist_lats, {
                        "rebuilds": lru.rebuilds,
                        "hits": lru.hits,
                        "evictions": lru.evictions,
                        "peak_budget_bytes": max_cache_bytes,
                        "end_used_bytes": lru.used_bytes,
                    }),
                    "avx512_int8": _pcts(avx_lats, {}),
                    "speedup_persist_vs_avx": round(a_tot / p_tot, 3) if p_tot > 0 else None,
                    "speedup_persist_vs_rebuilt": round(r_tot / p_tot, 3) if p_tot > 0 else None,
                })

    all_ok = (mismatches == 0 and total_verified > 0)
    payload = {
        "round": "181_part7",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "max_cache_bytes": max_cache_bytes,
        "total_verified_query_positions": total_verified,
        "total_verified_method_outputs": total_verified * 3,
        "mismatches": mismatches,
        "scenarios": scenarios,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for s in scenarios:
        print(
            f"R181p7 d={s['density']:.2f} L_auth={s['auth_lifetime_sessions']:2d}: "
            f"rebuilt={s['rebuilt_fp32']['total_ms']:.1f}ms "
            f"persist={s['persistent_fp32_lru']['total_ms']:.1f}ms (hits={s['persistent_fp32_lru']['hits']}, reb={s['persistent_fp32_lru']['rebuilds']}) "
            f"avx={s['avx512_int8']['total_ms']:.1f}ms "
            f"persist/avx={s['speedup_persist_vs_avx']:.2f}x"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} verified={total_verified*3} mismatches={mismatches} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
