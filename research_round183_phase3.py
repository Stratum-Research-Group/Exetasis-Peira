#!/usr/bin/env python3
"""
research_round183_phase3.py — Round 183 Phase 3 Computational Economics
(#11–#12, review commit 1edf75e):
  - #11 Independent executable causal routing: executes **4 truly independent
        arms** where `causal_router` owns its **OWN initially empty cache**
        and PAYS for every rebuild it triggers! Zero shared cache, zero
        post-hoc timing selection, 100% ordered output verification.
  - #12 Routing under changing permission regimes (dynamic `L_auth` regime
        shifts: 1 -> 15 -> 2 -> 20) at 10% and 25% eligibility.

Writes runs_v3/research_round183_phase3/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round183_phase3"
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


class _OwnedBoundedLRU:
    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self.entries: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self.used = 0
        self.hits = 0
        self.rebuilds = 0

    def has(self, key: int) -> bool:
        return key in self.entries

    def get_or_build(self, key: int, X: np.ndarray, elig_ids: np.ndarray) -> np.ndarray:
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hits += 1
            return self.entries[key]
        arr = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
        nb = int(arr.nbytes)
        self.rebuilds += 1
        while self.entries and self.used + nb > self.max_bytes:
            _, old = self.entries.popitem(last=False)
            self.used -= int(old.nbytes)
        if nb <= self.max_bytes:
            self.entries[key] = arr
            self.used += nb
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
    rng = np.random.default_rng(18311)
    max_cache_bytes = 32 * 1024 * 1024

    # #12: Dynamic regime schedule: alternating short-lived & long-lived permission eras
    # (era_name, n_sessions, L_auth)
    regimes = [
        ("short_1", 40, 1),
        ("long_15", 60, 15),
        ("short_2", 40, 2),
        ("long_20", 60, 20),
    ]
    total_verified = 0
    mismatches = 0
    summary_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in (0.10, 0.25):
            # Pre-generate unique permission masks
            masks = []
            for _ in range(200):
                eb = rng.random(N) < dens
                masks.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

            # SEPARATE caches for persistent arm vs causal router arm!
            persist_lru = _OwnedBoundedLRU(max_cache_bytes)
            causal_lru = _OwnedBoundedLRU(max_cache_bytes)
            seen_counts: Dict[int, int] = {}

            tot = {"rebuilt_fp32": 0.0, "persistent_fp32": 0.0, "avx512_int8": 0.0, "causal_router": 0.0, "oracle": 0.0}
            mid_cursor = 0

            for rname, n_sess, L_auth in regimes:
                for s_idx in range(n_sess):
                    mid = mid_cursor + (s_idx // L_auth)
                    elig, elig_bool, elig_ids = masks[mid]
                    qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in rng.choice(Q_fresh.shape[0], size=2, replace=False)]

                    saved: Dict[int, List[np.ndarray]] = {}
                    t_map: Dict[int, float] = {}
                    # Run all 4 INDEPENDENT arms in randomized order
                    for arm in rng.permutation(4):
                        if arm == 0:  # rebuilt_fp32
                            t1 = time.perf_counter()
                            Xc = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            saved[0] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                            t_map[0] = (time.perf_counter() - t1) * 1000.0
                        elif arm == 1:  # persistent_fp32 (own cache)
                            t1 = time.perf_counter()
                            Xc = persist_lru.get_or_build(mid, X, elig_ids)
                            saved[1] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                            t_map[1] = (time.perf_counter() - t1) * 1000.0
                        elif arm == 2:  # avx512_int8
                            t1 = time.perf_counter()
                            ol = []
                            for qv in qs:
                                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                ol.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                            saved[2] = ol
                            t_map[2] = (time.perf_counter() - t1) * 1000.0
                        else:  # causal_router (OWN initially empty cache, PAYS for every rebuild!)
                            t1 = time.perf_counter()
                            seen = seen_counts.get(mid, 0)
                            # Strictly causal policy:
                            # - seen == 0: run AVX-512 (no cold FP32 build!)
                            # - seen >= 1: build into OWN causal_lru (pays full build cost on seen==1!) and reuse on seen>=2
                            if seen == 0:
                                ol = []
                                for qv in qs:
                                    fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                    ol.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                                saved[3] = ol
                            else:
                                Xc = causal_lru.get_or_build(mid, X, elig_ids)
                                saved[3] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                            t_map[3] = (time.perf_counter() - t1) * 1000.0
                    seen_counts[mid] = seen_counts.get(mid, 0) + 1

                    for j in range(len(qs)):
                        ref = saved[0][j]
                        if not (np.array_equal(ref, saved[1][j]) and np.array_equal(ref, saved[2][j]) and np.array_equal(ref, saved[3][j])):
                            mismatches += 1
                        total_verified += 1

                    tot["rebuilt_fp32"] += t_map[0]
                    tot["persistent_fp32"] += t_map[1]
                    tot["avx512_int8"] += t_map[2]
                    tot["causal_router"] += t_map[3]
                    tot["oracle"] += min(t_map[0], t_map[1], t_map[2])

                mid_cursor += (n_sess // L_auth) + 1

            summary_rows.append({
                "density": dens,
                "total_ms": {k: round(v, 2) for k, v in tot.items()},
                "regret_ms": {k: round(tot[k] - tot["oracle"], 2) for k in ("rebuilt_fp32", "persistent_fp32", "avx512_int8", "causal_router")},
                "persist_cache": {"rebuilds": persist_lru.rebuilds, "hits": persist_lru.hits},
                "causal_cache": {"rebuilds": causal_lru.rebuilds, "hits": causal_lru.hits},
            })

    all_ok = (mismatches == 0 and total_verified > 0)
    payload = {
        "round": "183_phase3",
        "commit": _git_head(),
        "review_commit": "1edf75e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_verified_method_outputs": total_verified * 4,
        "mismatches": mismatches,
        "summary_rows": summary_rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in summary_rows:
        print(
            f"R183p3 d={r['density']:.2f} regret: "
            f"rebuilt={r['regret_ms']['rebuilt_fp32']:.1f}ms "
            f"persist={r['regret_ms']['persistent_fp32']:.1f}ms (reb={r['persist_cache']['rebuilds']},hit={r['persist_cache']['hits']}) "
            f"avx={r['regret_ms']['avx512_int8']:.1f}ms "
            f"causal={r['regret_ms']['causal_router']:.1f}ms (reb={r['causal_cache']['rebuilds']},hit={r['causal_cache']['hits']})"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} verified={total_verified*4} mismatches={mismatches} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
