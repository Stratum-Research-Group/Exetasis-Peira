#!/usr/bin/env python3
"""
research_round186_phase3.py — Round 186 Phase 3 Build-vs-Hit Deconfounded
Randomized Routing (#9–#12, review commit be11d25):
  - Explicitly separates EVERY `M=6` session into:
      * `avx_calls` (fallback)
      * `cache_builds` (cold rebuild paid by M6's own cache!)
      * `cache_hits` (genuine cached FP32 reuse!)
  - Randomizes execution order of all arms on every session across
    `128 / 192 / 256 MiB` (`density=0.25`, `200` Zipfian sessions).
  - 100% ordered-output verification.

Writes runs_v3/research_round186_phase3/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round186_phase3"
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
    rng = np.random.default_rng(18610)
    n_masks = 25
    n_sessions = 200
    zipf_w = 1.0 / (np.arange(1, n_masks + 1, dtype=np.float64) ** 1.1)
    zipf_p = zipf_w / np.sum(zipf_w)
    seq = rng.choice(n_masks, size=n_sessions, p=zipf_p)

    verified = 0
    mismatches = 0
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512
        eb_list = []
        for _ in range(n_masks):
            eb = rng.random(N) < 0.25
            eb_list.append((eb.astype(np.uint8), eb, np.flatnonzero(eb)))

        for mb in (128, 192, 256):
            budget = mb * 1024 * 1024
            lru_p = _OwnedBoundedLRU(budget)
            lru_6 = _OwnedBoundedLRU(budget)
            seen: Dict[int, int] = {}
            tot = {"avx512": 0.0, "persistent": 0.0, "M6": 0.0}
            splits = {
                "avx_fallback": {"n": 0, "delta_ms": 0.0},
                "cache_build": {"n": 0, "delta_ms": 0.0},
                "cache_hit": {"n": 0, "delta_ms": 0.0},
            }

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
                m6_cat = "avx_fallback"

                for arm in rng.permutation(3):
                    if arm == 0:
                        t1 = time.perf_counter()
                        saved[0] = run_avx()
                        t_map[0] = (time.perf_counter() - t1) * 1000.0
                    elif arm == 1:
                        t1 = time.perf_counter()
                        Xc = lru_p.get_or_build(mid, X, elig_ids)
                        saved[1] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                        t_map[1] = (time.perf_counter() - t1) * 1000.0
                    else:
                        t1 = time.perf_counter()
                        if (sc >= 1) and (6 * est_b <= budget):
                            m6_cat = "cache_hit" if lru_6.has(mid) else "cache_build"
                            Xc = lru_6.get_or_build(mid, X, elig_ids)
                            saved[2] = [opt_fp32_topk_exact_ties_v172(Xc, elig_ids, qv, 10) for qv in qs]
                        else:
                            saved[2] = run_avx()
                        t_map[2] = (time.perf_counter() - t1) * 1000.0
                seen[mid] = sc + 1

                for j in range(len(qs)):
                    ref = saved[0][j]
                    if not (np.array_equal(ref, saved[1][j]) and np.array_equal(ref, saved[2][j])):
                        mismatches += 1
                    verified += 1

                tot["avx512"] += t_map[0]
                tot["persistent"] += t_map[1]
                tot["M6"] += t_map[2]
                splits[m6_cat]["n"] += 1
                splits[m6_cat]["delta_ms"] += (t_map[2] - t_map[0])

            for k in splits:
                splits[k]["delta_ms"] = round(splits[k]["delta_ms"], 2)
            rows.append({
                "budget_mib": mb,
                "totals_ms": {k: round(v, 2) for k, v in tot.items()},
                "m6_vs_avx_pct": round((tot["avx512"] - tot["M6"]) / tot["avx512"] * 100.0, 2),
                "m6_breakdown_vs_avx": splits,
            })

    all_ok = (mismatches == 0 and verified > 0)
    payload = {
        "round": "186_phase3_build_vs_hit",
        "commit": _git_head(),
        "review_commit": "be11d25",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "verified_checks": verified,
        "mismatches": mismatches,
        "rows": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in rows:
        print(f"R186p3 {r['budget_mib']:3d}MiB totals={r['totals_ms']} gain={r['m6_vs_avx_pct']:+.2f}% splits={r['m6_breakdown_vs_avx']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} verified={verified} mismatches={mismatches} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
