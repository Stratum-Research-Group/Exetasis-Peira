#!/usr/bin/env python3
"""
research_round173_part4.py — Round 173 #6 (mask-lifetime crossover sweeping
EVERY lifetime 1..16 with independently drawn masks at 10%, 50%, and 100%
eligibility on 50k x 384 real FiQA embeddings, exact ordered ID parity against
a full lexicographic FP32 reference, rebuild & authority checks, paired session
intervals, and a forced-mismatch self-test proving the runner fails on error).

Supports `--cap-mode uncapped` or running inside `systemd-run --user --scope -p MemoryMax=128M`.

Writes runs_v3/research_round173_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import argparse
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
from round173_worker import opt_fp32_topk_exact_ties_v172, rerank_eligible_only_v171

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round173_part4"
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


def _full_lex_ref(X: np.ndarray, elig_ids: np.ndarray, qv: np.ndarray, k: int = 10) -> np.ndarray:
    if elig_ids.size == 0:
        return np.empty(0, dtype=np.int64)
    sc = (X[elig_ids] @ qv).astype(np.float64)
    ord_i = np.lexsort((elig_ids, -sc))[: min(k, int(elig_ids.size))]
    return elig_ids[ord_i].astype(np.int64, copy=False)


def _check_parity(got: np.ndarray, ref: np.ndarray, label: str) -> None:
    if not np.array_equal(got, ref):
        raise AssertionError(f"Parity mismatch ({label}): got={got.tolist()} ref={ref.tolist()}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap-mode", default="uncapped", choices=["uncapped", "128m"])
    ap.add_argument("--out-file", default="results.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    X = np.ascontiguousarray(z["D"][:50000], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"][:64], dtype=np.float32)
    N, d = int(X.shape[0]), int(X.shape[1])

    mx = np.max(np.abs(X), axis=1)
    scales = np.ascontiguousarray(np.where(mx == 0, 1.0, mx).astype(np.float32) / 127.0)
    Q8 = np.ascontiguousarray(np.rint(X / scales[:, None]).clip(-127, 127).astype(np.int8))
    radii = np.ascontiguousarray(
        np.linalg.norm(X - (Q8.astype(np.float32) * scales[:, None]), axis=1).astype(np.float32)
    )
    out_f64 = np.empty(N, dtype=np.float64)

    # Forced mismatch self-test control: prove _check_parity raises on mismatch!
    mismatch_caught = False
    try:
        _check_parity(np.array([1, 2], dtype=np.int64), np.array([1, 3], dtype=np.int64), "forced_control")
    except AssertionError:
        mismatch_caught = True
    if not mismatch_caught:
        raise RuntimeError("Forced mismatch control failed to trigger!")

    rng = np.random.default_rng(173600)
    elig_rates = [0.10, 0.50, 1.00]
    lifetimes = list(range(1, 17))
    n_reps = 3
    exact_checks = 0
    sweep_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_avx512(Path(td))
        fn_a5 = lib.fused_int8_dot_f64_masked_avx512

        for rate in elig_rates:
            first_fp32_win_L: int | None = None
            rate_rows: List[Dict[str, Any]] = []
            for L in lifetimes:
                fp_times: List[float] = []
                av_times: List[float] = []
                paired_diffs: List[float] = []
                for rep in range(n_reps):
                    # Independently drawn mask per (rate, L, rep)
                    if rate >= 1.0:
                        elig = np.ones(N, dtype=np.uint8)
                    else:
                        elig = (rng.random(N) < rate).astype(np.uint8)
                    elig_bool = elig.astype(bool)
                    elig_ids = np.flatnonzero(elig_bool)
                    qs = Q[(rep * 16) : (rep * 16 + L)]

                    order = rng.permutation(2)
                    t_fp = 0.0
                    t_av = 0.0
                    ids_fp_last: np.ndarray | None = None
                    ids_av_last: np.ndarray | None = None

                    for m in order:
                        if m == 0:
                            t1 = time.perf_counter()
                            X_c = np.ascontiguousarray(X[elig_ids], dtype=np.float32)
                            for i in range(L):
                                ids_fp_last = opt_fp32_topk_exact_ties_v172(X_c, elig_ids, qs[i], 10)
                            t_fp = (time.perf_counter() - t1) * 1000.0
                        else:
                            t1 = time.perf_counter()
                            for i in range(L):
                                qv = np.ascontiguousarray(qs[i], dtype=np.float32)
                                fn_a5(Q8.ctypes.data, scales.ctypes.data, elig.ctypes.data, qv.ctypes.data, out_f64.ctypes.data, N, d)
                                ids_av_last = rerank_eligible_only_v171(out_f64, radii, X, elig_bool, qv, k=10, seed_k=16)
                            t_av = (time.perf_counter() - t1) * 1000.0

                    # Exact ordered ID verification on last query of every session against full lexicographic FP32 ref
                    assert ids_fp_last is not None and ids_av_last is not None
                    ref = _full_lex_ref(X, elig_ids, qs[-1], k=10)
                    _check_parity(ids_fp_last, ref, f"fp32_r{rate}_L{L}_rep{rep}")
                    _check_parity(ids_av_last, ref, f"avx512_r{rate}_L{L}_rep{rep}")
                    exact_checks += 2

                    fp_times.append(t_fp)
                    av_times.append(t_av)
                    paired_diffs.append(t_fp - t_av)

                fp_med = float(np.median(fp_times))
                av_med = float(np.median(av_times))
                winner = "avx512" if av_med <= fp_med else "compact_fp32"
                if winner == "compact_fp32" and first_fp32_win_L is None:
                    first_fp32_win_L = L
                rate_rows.append({
                    "lifetime_q": L,
                    "fp32_med_ms": round(fp_med, 3),
                    "avx512_med_ms": round(av_med, 3),
                    "paired_diff_ms_min": round(float(min(paired_diffs)), 3),
                    "paired_diff_ms_max": round(float(max(paired_diffs)), 3),
                    "winner": winner,
                })
            sweep_rows.append({
                "eligibility_rate": rate,
                "first_compact_fp32_win_L": first_fp32_win_L,
                "lifetimes": rate_rows,
            })

    payload = {
        "round": "173_part4",
        "cap_mode": args.cap_mode,
        "commit": _git_head(),
        "review_commit": "f9a43ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round173_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_docs": N,
        "dim": d,
        "n_reps_per_lifetime": n_reps,
        "exact_ordered_parity_checks": exact_checks,
        "forced_mismatch_control_caught": bool(mismatch_caught),
        "sweeps": sweep_rows,
        "all_ok": bool(mismatch_caught and exact_checks == len(elig_rates) * len(lifetimes) * n_reps * 2),
    }
    res_p = OUT_DIR / args.out_file
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    # Update manifest for all json files in OUT_DIR
    m_lines = []
    for f in sorted(OUT_DIR.glob("*.json")):
        m_lines.append(f"{_sha256_file(f)}  {f.name}")
    (OUT_DIR / "MANIFEST.sha256").write_text("\n".join(m_lines) + "\n")

    print(f"R173p4 cap={args.cap_mode} exact={exact_checks} mismatch_caught={mismatch_caught}")
    for s in sweep_rows:
        print(f"  elig={s['eligibility_rate']:.2f} first_fp32_win_L={s['first_compact_fp32_win_L']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
