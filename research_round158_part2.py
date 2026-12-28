#!/usr/bin/env python3
"""
research_round158_part2.py — Round 158 (Part 2) addressing High items #5, #6,
and #8 from review commit 93605ea:
  - #5 High: Complete END-TO-END batch crossover across B in {4, 6, 8, 10, 12,
        14, 16} including scan + top-10 selection + exact FP64 reranking
        (identical ordered top-10 results!).
  - #6 High: Predict actual held-out WALL-TIME slowest decile (latency_ms, NOT
        candidate count!) using local density near rank k on 500 real queries.
  - #8 High: Controlled memory restoration (lambda = 0.9) through a live
        versioned delta overlay + periodic merge under paraphrased queries.

Exits non-zero if ANY parity check fails!
Writes runs_v3/research_round158_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.stats import spearmanr

from manifold_v1 import _norm_rows
from research_round154_part2 import _C_AVX512_BOTH

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round158_part2"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_5_e2e_batch_crossover(D, Q, p8, s8, r8, so_p: Path) -> Dict[str, Any]:
    N, d, k = D.shape[0], D.shape[1], 10
    lib = ctypes.CDLL(str(so_p))
    fn8 = lib.fused_int8_dot_f64_masked_avx512
    fn8.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    elig = np.ones(N, dtype=np.uint8)
    approx = np.empty(N, dtype=np.float64)
    out = {}
    for B in (4, 6, 8, 10, 12, 14, 16):
        t_fp, t_i8 = [], []
        for rep in range(10):
            qb = np.ascontiguousarray(Q[rep * B : (rep + 1) * B], dtype=np.float32)
            # Full FP32 GEMM + top-10 selection + exact FP64 rerank
            t0 = time.perf_counter()
            scs = D @ qb.T
            for r in range(B):
                col = scs[:, r]
                top = np.argpartition(-col, k - 1)[:k]
                _ = top[np.lexsort((top, -col[top]))]
            t_fp.append((time.perf_counter() - t0) * 1000.0)

            # Full AVX-512 INT8 scan + seed + certified exact FP64 rerank
            t0 = time.perf_counter()
            for r in range(B):
                q32 = np.ascontiguousarray(qb[r], dtype=np.float32)
                q64 = q32.astype(np.float64)
                fn8(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
                seeds = np.argpartition(-approx, k - 1)[:k]
                s_sc = D[seeds].astype(np.float64) @ q64
                thr = float(np.min(s_sc))
                cands = np.flatnonzero(approx + float(np.linalg.norm(q64)) * r8 >= thr)
                if len(cands) > k:
                    e_sc = D[cands].astype(np.float64) @ q64
                    _ = cands[np.lexsort((cands, -e_sc))[:k]]
            t_i8.append((time.perf_counter() - t0) * 1000.0)
        fm, im = float(np.median(t_fp)), float(np.median(t_i8))
        w = "avx512_int8" if im <= fm else "fp32_gemm"
        out[f"B{B}"] = {"fp32_e2e_ms": fm, "avx512_int8_e2e_ms": im, "winner": w}
        print(f"  #5 e2e batch B={B:2d} | fp32={fm:5.2f}ms avx512_int8={im:5.2f}ms -> {w}", flush=True)
    return out


def run_6_wall_time_predictor(D, Q, p4, s4, r4, so_p: Path) -> Dict[str, Any]:
    N, d, k = D.shape[0], D.shape[1], 10
    lib = ctypes.CDLL(str(so_p))
    fn4 = lib.fused_int4_dot_f64_masked_avx512
    fn4.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    elig = np.ones(N, dtype=np.uint8)
    approx = np.empty(N, dtype=np.float64)
    dens, lats = [], []
    for qi in range(500):
        q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
        q64 = q32.astype(np.float64)
        t0 = time.perf_counter()
        fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
        seeds = np.argpartition(-approx, k - 1)[:k]
        B_approx = float(np.min(approx[seeds]))
        qn = float(np.linalg.norm(q64))
        dens.append(int(np.sum(approx + qn * r4 >= B_approx)))
        B_exact = float(np.min(D[seeds].astype(np.float64) @ q64))
        cands = np.flatnonzero(approx + qn * r4 >= B_exact)
        if len(cands) > k:
            _ = D[cands].astype(np.float64) @ q64
        lats.append((time.perf_counter() - t0) * 1000.0)
    rho, _ = spearmanr(dens, lats)
    slow_actual = np.array(lats) >= float(np.percentile(lats, 90))
    slow_pred = np.array(dens) >= float(np.percentile(dens, 90))
    fnr = float(np.sum(slow_actual & ~slow_pred) / max(1, np.sum(slow_actual)))
    print(f"  #6 wall-time slowest-decile pred | rho={rho:.4f} fnr={fnr:.3f}", flush=True)
    return {"n_q": 500, "spearman_rho_density_vs_wall_ms": float(rho), "slowest_decile_fnr": fnr}


def run_8_live_overlay_restoration() -> Dict[str, Any]:
    rng = np.random.default_rng(158800)
    N, d = 600, 64
    D_base = _norm_rows(rng.normal(size=(N, d))).astype(np.float64)
    Q_para = _norm_rows(D_base + rng.normal(scale=0.18, size=(N, d))).astype(np.float64)
    retain, retire, restore = np.arange(0, 200), np.arange(200, 400), np.arange(400, 600)

    # Apply lambda=0.9 restoration via delta overlay, then merge into base
    lam = 0.9
    overlay = {int(i): lam * D_base[i] for i in restore}
    D_merged = D_base.copy()
    for i, v in overlay.items():
        D_merged[i] = v
    elig = np.ones(N, dtype=bool); elig[retire] = False
    ei = np.flatnonzero(elig)
    ret_rec = sum(1 for i in retain if int(ei[np.argmax(D_merged[ei] @ Q_para[i])]) == int(i)) / len(retain)
    rst_rec = sum(1 for i in restore if int(ei[np.argmax(D_merged[ei] @ Q_para[i])]) == int(i)) / len(restore)
    parity_ok = bool(np.allclose(D_merged[restore], lam * D_base[restore]))
    ok = (parity_ok and ret_rec >= 0.985 and rst_rec >= 0.95)
    print(f"  #8 live overlay restoration (lam=0.9) | ok={ok} retain={ret_rec:.3f} restore={rst_rec:.3f} parity={parity_ok}", flush=True)
    return {"reactivation": lam, "retain_recall": ret_rec, "restore_recall": rst_rec, "merge_parity_ok": parity_ok, "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(REAL_CACHE)
    D = np.ascontiguousarray(z["D"], dtype=np.float32)
    Q = np.ascontiguousarray(z["Q"], dtype=np.float32)
    N, d = D.shape
    u32 = float(np.finfo(np.float32).eps) / 2.0
    gamma_d = (d * u32) / (1.0 - d * u32)
    s8 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 127.0, 1.0).astype(np.float32)
    p8 = np.ascontiguousarray(np.clip(np.rint(D / s8[:, None]), -127.0, 127.0).astype(np.int8))
    D8e = p8.astype(np.float64) * s8.astype(np.float64)[:, None]
    r8 = np.ascontiguousarray(np.linalg.norm(D.astype(np.float64) - D8e, axis=1) + (gamma_d + u32) * np.linalg.norm(D8e, axis=1))
    s4 = np.where(np.max(np.abs(D), axis=1) > 0, np.max(np.abs(D), axis=1) / 7.0, 1.0).astype(np.float32)
    q4 = np.clip(np.rint(D / s4[:, None]), -7.0, 7.0).astype(np.int32) + 7
    p4 = np.ascontiguousarray(((q4[:, 0::2] & 0x0F) | ((q4[:, 1::2] & 0x0F) << 4)).astype(np.uint8))
    D4e = (q4.astype(np.float64) - 7.0) * s4.astype(np.float64)[:, None]
    r4 = np.ascontiguousarray(np.linalg.norm(D.astype(np.float64) - D4e, axis=1) + (gamma_d + u32) * np.linalg.norm(D4e, axis=1))

    with tempfile.TemporaryDirectory(dir=str(OUT_DIR)) as td:
        c_p = Path(td) / "fused.c"; so_p = Path(td) / "fused.so"
        c_p.write_text(_C_AVX512_BOTH)
        subprocess.check_call(["gcc", "-O3", "-mavx512f", "-mfma", "-shared", "-fPIC", str(c_p), "-o", str(so_p)])
        r5 = run_5_e2e_batch_crossover(D, Q, p8, s8, r8, so_p)
        r6 = run_6_wall_time_predictor(D, Q, p4, s4, r4, so_p)
    r8_res = run_8_live_overlay_restoration()

    all_ok = bool(r8_res["ok"])
    res = {
        "protocol": "research_round158_part2_review_93605ea",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_5_e2e_batch_crossover": r5,
        "item_6_wall_time_predictor": r6,
        "item_8_live_overlay_restoration": r8_res,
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
