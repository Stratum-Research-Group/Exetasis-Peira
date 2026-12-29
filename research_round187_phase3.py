#!/usr/bin/env python3
"""
research_round187_phase3.py — Round 187 Phase 3 Genuine M=4 vs M=6 Separation
(review commit 3fe574e):
  At density=0.25 (`slice_bytes ~ 18.3 MiB`):
    - 4 * slice_bytes ~ 73.2 MiB
    - 6 * slice_bytes ~ 109.8 MiB
  Tests `budget_mib = 88` (strictly BETWEEN `4x` and `6x`!) so `M=4` ACTIVELY
  caches while `M=6` falls back to AVX-512, cleanly separating their decisions
  under randomized execution order!

Writes runs_v3/research_round187_phase3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round152 import _C_AVX512_SOURCE
from research_round183_phase3 import _OwnedBoundedLRU
from round180_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round187_phase3"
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
    rng = np.random.default_rng(18710)
    n_masks = 25
    n_sessions = 200
    zipf_w = 1.0 / (np.arange(1, n_masks + 1, dtype=np.float64) ** 1.1)
    zipf_p = zipf_w / np.sum(zipf_w)
    seq = rng.choice(n_masks, size=n_sessions, p=zipf_p)

    budget_mib = 88
    budget = budget_mib * 1024 * 1024
    lru_4 = _OwnedBoundedLRU(budget)
    lru_6 = _OwnedBoundedLRU(budget)
    seen: Dict[int, int] = {}
    tot = {"avx512": 0.0, "M4": 0.0, "M6": 0.0}
    m4_counts = {"avx": 0, "build": 0, "hit": 0}
    m6_counts = {"avx": 0, "build": 0, "hit": 0}
    verified = 0
    mismatches = 0

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512
        eb_list = []
        for _ in range(n_masks):
            eb = rng.random(N) < 0.25
            eb_list.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

        for mid in seq:
            mid = int(mid)
            elig, elig_bool, elig_ids = eb_list[mid]
            est_b = int(elig_ids.size) * d * 4
            qs = [np.ascontiguousarray(Q_fresh[int(qi)], dtype=np.float32) for qi in rng.choice(Q_fresh.shape[0], size=2, replace=False)]

            def run_avx() -> List[np.ndarray]:
                ol = []
                for qv in qs:
                    fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                    ol.append(rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16))
                return ol

            sc = seen.get(mid, 0)
            t_map: Dict[int, float] = {}
            saved: Dict[int, List[np.ndarray]] = {}

            for arm in rng.permutation(3):
                if arm == 0:
                    t1 = time.perf_counter()
                    saved[0] = run_avx()
                    t_map[0] = (time.perf_counter() - t1) * 1000.0
                elif arm == 1:
                    t1 = time.perf_counter()
                    if (sc >= 1) and (4 * est_b <= budget):
                        m4_counts["hit" if lru_4.has(mid) else "build"] += 1
                        Xc = lru_4.get_or_build(mid, X, elig_ids)
                        saved[1] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                    else:
                        m4_counts["avx"] += 1
                        saved[1] = run_avx()
                    t_map[1] = (time.perf_counter() - t1) * 1000.0
                else:
                    t1 = time.perf_counter()
                    if (sc >= 1) and (6 * est_b <= budget):
                        m6_counts["hit" if lru_6.has(mid) else "build"] += 1
                        Xc = lru_6.get_or_build(mid, X, elig_ids)
                        saved[2] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                    else:
                        m6_counts["avx"] += 1
                        saved[2] = run_avx()
                    t_map[2] = (time.perf_counter() - t1) * 1000.0
            seen[mid] = sc + 1

            for j in range(len(qs)):
                if not (np.array_equal(saved[0][j], saved[1][j]) and np.array_equal(saved[0][j], saved[2][j])):
                    mismatches += 1
                verified += 1
            tot["avx512"] += t_map[0]
            tot["M4"] += t_map[1]
            tot["M6"] += t_map[2]

    separated = bool(m4_counts["hit"] > 0 and m6_counts["hit"] == 0)
    all_ok = bool(mismatches == 0 and separated)
    payload = {
        "round": "187_phase3_m4_vs_m6_88mib",
        "commit": _git_head(),
        "review_commit": "3fe574e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "budget_mib": budget_mib,
        "totals_ms": {k: round(v, 2) for k, v in tot.items()},
        "m4_counts": m4_counts,
        "m6_counts": m6_counts,
        "decisions_separated": separated,
        "verified_checks": verified,
        "mismatches": mismatches,
        "winner": min(tot, key=tot.get),  # type: ignore[arg-type]
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R187p3 88MiB: totals={payload['totals_ms']} winner={payload['winner']}")
    print(f"  M4={m4_counts}  M6={m6_counts}  separated={separated}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} verified={verified} mismatches={mismatches} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
