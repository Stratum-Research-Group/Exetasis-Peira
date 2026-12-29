#!/usr/bin/env python3
"""
research_round184_phase3.py — Round 184 Phase 3 Computational Economics
(#10–#11, review commit 5049ac9):
  Sweeps larger memory budgets (`16, 32, 64, 128 MiB`) and slice admission
  thresholds `M in {2, 3, 4, 6}` on a held-out Zipfian mask-reuse workload,
  with EVERY routing arm owning its own initially empty LRU cache and paying
  for every rebuild it triggers. 100% ordered-output verification.

Writes runs_v3/research_round184_phase3/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round184_phase3"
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
    rng = np.random.default_rng(18410)
    n_masks = 25
    n_sessions = 160
    zipf_w = 1.0 / (np.arange(1, n_masks + 1, dtype=np.float64) ** 1.1)
    zipf_p = zipf_w / np.sum(zipf_w)
    seq = rng.choice(n_masks, size=n_sessions, p=zipf_p)

    m_vals = (2, 3, 4, 6)
    budgets = (16, 32, 64, 128)
    totals: Dict[str, float] = {"avx512": 0.0, "persistent": 0.0, **{f"M{m}": 0.0 for m in m_vals}}
    rows: List[Dict[str, Any]] = []
    verified = 0
    mismatches = 0

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512
        eb_list = []
        for _ in range(n_masks):
            eb = rng.random(N) < 0.25
            eb_list.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

        for mb in budgets:
            budget = mb * 1024 * 1024
            lru_p = _OwnedBoundedLRU(budget)
            lrus = {m: _OwnedBoundedLRU(budget) for m in m_vals}
            seen: Dict[int, int] = {}
            b_tot = {"avx512": 0.0, "persistent": 0.0, **{f"M{m}": 0.0 for m in m_vals}}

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

                t1 = time.perf_counter()
                ref_list = run_avx()
                b_tot["avx512"] += (time.perf_counter() - t1) * 1000.0

                t1 = time.perf_counter()
                Xc = lru_p.get_or_build(mid, X, elig_ids)
                p_list = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                b_tot["persistent"] += (time.perf_counter() - t1) * 1000.0

                sc = seen.get(mid, 0)
                for m in m_vals:
                    t1 = time.perf_counter()
                    if (sc >= 1) and (m * est_b <= budget):
                        Xc = lrus[m].get_or_build(mid, X, elig_ids)
                        ml = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                    else:
                        ml = run_avx()
                    b_tot[f"M{m}"] += (time.perf_counter() - t1) * 1000.0
                    for j in range(len(qs)):
                        if not (np.array_equal(ref_list[j], p_list[j]) and np.array_equal(ref_list[j], ml[j])):
                            mismatches += 1
                        verified += 1
                seen[mid] = sc + 1

            for k in totals:
                totals[k] += b_tot[k]
            rows.append({"budget_mib": mb, "totals_ms": {k: round(v, 2) for k, v in b_tot.items()}})

    all_ok = (mismatches == 0 and verified > 0)
    payload = {
        "round": "184_phase3",
        "commit": _git_head(),
        "review_commit": "5049ac9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "density": 0.25,
        "verified_checks": verified,
        "mismatches": mismatches,
        "grand_totals_ms": {k: round(v, 2) for k, v in totals.items()},
        "rows": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in rows:
        print(f"R184p3 {r['budget_mib']:3d}MiB: {r['totals_ms']}")
    print(f"GRAND TOTALS: {payload['grand_totals_ms']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} verified={verified} mismatches={mismatches} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
