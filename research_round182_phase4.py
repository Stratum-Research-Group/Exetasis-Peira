#!/usr/bin/env python3
"""
research_round182_phase4.py — Round 182 Phase 4 Computational Economics
(#14–#15, review commit 7a106e7):
  - #14 Fine-grained authorization-lifetime crossover
        L_auth in {1, 2, 3, 4, 5, 8, 12, 20} at 10% and 25% eligibility with
        bounded 32 MiB LRU cache and 100% ordered-output verification.
  - #15 Causal computational routing (NO future information!):
        Online controller uses only past observed mask-reuse counts (`seen_before`)
        and past empirical timings to choose between `avx512` (cold/short-lived)
        and `persistent_fp32_lru` (reused), compared against `always_rebuilt_fp32`,
        `always_avx512`, `always_persistent_fp32`, and hindsight `oracle`!

Writes runs_v3/research_round182_phase4/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_phase4"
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


class _BoundedLRU:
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
    rng = np.random.default_rng(18214)
    max_cache_bytes = 32 * 1024 * 1024
    n_sessions = 80
    lifetimes = [1, 2, 3, 4, 5, 8, 12, 20]
    total_verified = 0
    mismatches = 0
    crossover_rows: List[Dict[str, Any]] = []

    # #15 causal router state accumulated across the workload (NO future knowledge)
    regret_totals = {
        "always_rebuilt_fp32": 0.0,
        "always_avx512": 0.0,
        "always_persistent_fp32": 0.0,
        "causal_router": 0.0,
    }
    oracle_total = 0.0

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for dens in (0.10, 0.25):
            masks = []
            for _ in range(n_sessions):
                eb = rng.random(N) < dens
                masks.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

            first_persist_win_L: int | None = None
            for L_auth in lifetimes:
                lru = _BoundedLRU(max_cache_bytes)
                seen_counts: Dict[int, int] = {}
                t_reb = t_per = t_avx = t_causal = t_ora = 0.0
                for s_idx in range(n_sessions):
                    mid = (s_idx // L_auth) % len(masks)
                    elig, elig_bool, elig_ids = masks[mid]
                    qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in rng.choice(Q_fresh.shape[0], size=2, replace=False)]

                    saved: Dict[int, List[np.ndarray]] = {}
                    t_map: Dict[int, float] = {}
                    for arm in rng.permutation(3):
                        if arm == 0:
                            t1 = time.perf_counter()
                            Xc = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            saved[0] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                            t_map[0] = (time.perf_counter() - t1) * 1000.0
                        elif arm == 1:
                            t1 = time.perf_counter()
                            Xc = lru.get_or_build(mid, X, elig_ids)
                            saved[1] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                            t_map[1] = (time.perf_counter() - t1) * 1000.0
                        else:
                            t1 = time.perf_counter()
                            out_l = []
                            for qv in qs:
                                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                out_l.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                            saved[2] = out_l
                            t_map[2] = (time.perf_counter() - t1) * 1000.0

                    for j in range(len(qs)):
                        if not (np.array_equal(saved[0][j], saved[1][j]) and np.array_equal(saved[0][j], saved[2][j])):
                            mismatches += 1
                        total_verified += 1

                    # Causal router: if mask has been seen >= 1 time before, use persistent_fp32 (hit!)
                    # else use avx512 (avoid cold rebuild penalty!). Strictly causal — zero future knowledge.
                    seen_before = seen_counts.get(mid, 0)
                    seen_counts[mid] = seen_before + 1
                    chosen_causal = t_map[1] if (seen_before >= 1 and lru.has(mid)) else t_map[2]

                    opt_t = min(t_map[0], t_map[1], t_map[2])
                    t_reb += t_map[0]
                    t_per += t_map[1]
                    t_avx += t_map[2]
                    t_causal += chosen_causal
                    t_ora += opt_t

                if first_persist_win_L is None and t_per < t_avx:
                    first_persist_win_L = L_auth

                regret_totals["always_rebuilt_fp32"] += (t_reb - t_ora)
                regret_totals["always_avx512"] += (t_avx - t_ora)
                regret_totals["always_persistent_fp32"] += (t_per - t_ora)
                regret_totals["causal_router"] += (t_causal - t_ora)
                oracle_total += t_ora

                crossover_rows.append({
                    "density": dens,
                    "L_auth": L_auth,
                    "rebuilt_ms": round(t_reb, 2),
                    "persistent_lru_ms": round(t_per, 2),
                    "avx512_ms": round(t_avx, 2),
                    "causal_router_ms": round(t_causal, 2),
                    "oracle_ms": round(t_ora, 2),
                    "persist_vs_avx_speedup": round(t_avx / max(1e-9, t_per), 3),
                    "first_persist_win_L": first_persist_win_L,
                })

    all_ok = (mismatches == 0 and total_verified > 0)
    payload = {
        "round": "182_phase4",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_verified_method_outputs": total_verified * 3,
        "mismatches": mismatches,
        "oracle_total_ms": round(oracle_total, 2),
        "cumulative_regret_ms": {k: round(v, 2) for k, v in regret_totals.items()},
        "crossover_rows": crossover_rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R182 #14-15 verified={total_verified*3} mismatches={mismatches} oracle={oracle_total:.1f}ms")
    for k, v in payload["cumulative_regret_ms"].items():
        print(f"  {k:24s}: R_T={v:7.2f}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
