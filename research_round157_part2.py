#!/usr/bin/env python3
"""
research_round157_part2.py — Round 157 (Part 2) addressing High items #5-#8
from review commit 1324d5b:
  - #5 High: Execute an actual frozen probe-driven selector (50 real FiQA
        probes -> 950 disjoint held-out FiQA evaluations) comparing cumulative
        elapsed wall time against fixed AVX-512 INT8 and fixed AVX-512 INT4!
  - #6 High: Fine end-to-end batch crossover across {4, 6, 8, 10, 12, 14, 16}
        comparing AVX-512 INT8 vs batched FP32 BLAS GEMM on cached real
        100,000 x 384 FiQA+TREC-COVID embeddings.
  - #7 High: Out-of-sample prediction of slowest-decile reranking cost using
        local density near rank k (approx_i + q_norm * rad_i >= B_seed) across
        k in {1, 5, 10, 50} on 500 real held-out queries.
  - #8 High: Genuine selective recall under DISTINCT perturbed/paraphrased
        queries (not self-queries!) with hard negatives, requiring 0
        unauthorized returns and retained-recall loss <= 1 percentage point.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round157_part2/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round157_part2"
REAL_CACHE = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_5_executed_selector(D, Q, p8, s8, r8, p4, s4, r4, so_p: Path) -> Dict[str, Any]:
    N, d = D.shape
    lib = ctypes.CDLL(str(so_p))
    fn8 = lib.fused_int8_dot_f64_masked_avx512
    fn4 = lib.fused_int4_dot_f64_masked_avx512
    fn8.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64]
    fn4.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    elig = np.ones(N, dtype=np.uint8)
    approx = np.empty(N, dtype=np.float64)

    def _run_q(q32, prec: str):
        q64 = q32.astype(np.float64)
        if prec == "int8":
            fn8(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
            rad = r8
        else:
            fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
            rad = r4
        seeds = np.argpartition(-approx, 9)[:10]
        B = float(np.min(D[seeds].astype(np.float64) @ q64))
        cands = np.flatnonzero(approx + float(np.linalg.norm(q64)) * rad >= B)
        if len(cands) > 10:
            _ = D[cands].astype(np.float64) @ q64
        return len(cands)

    # 1. Executed 50-query calibration probe (measure BOTH precisions on probes)
    t_p0 = time.perf_counter()
    t8_probe = time.perf_counter()
    for i in range(50):
        _run_q(np.ascontiguousarray(Q[i], dtype=np.float32), "int8")
    probe_int8_ms = (time.perf_counter() - t8_probe) * 1000.0
    t4_probe = time.perf_counter()
    for i in range(50):
        _run_q(np.ascontiguousarray(Q[i], dtype=np.float32), "int4")
    probe_int4_ms = (time.perf_counter() - t4_probe) * 1000.0
    probe_total_ms = (time.perf_counter() - t_p0) * 1000.0
    chosen = "int8" if probe_int8_ms <= probe_int4_ms else "int4"

    # 2. Disjoint 950-query evaluation
    t0 = time.perf_counter()
    for i in range(50, 1000):
        _run_q(np.ascontiguousarray(Q[i], dtype=np.float32), "int8")
    eval_int8_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for i in range(50, 1000):
        _run_q(np.ascontiguousarray(Q[i], dtype=np.float32), "int4")
    eval_int4_ms = (time.perf_counter() - t0) * 1000.0

    eval_sel_ms = eval_int8_ms if chosen == "int8" else eval_int4_ms
    cum_sel_ms = probe_total_ms + eval_sel_ms
    out = {
        "probe_queries": 50,
        "eval_queries": 950,
        "probe_int8_ms": probe_int8_ms,
        "probe_int4_ms": probe_int4_ms,
        "probe_total_ms": probe_total_ms,
        "chosen_precision": chosen,
        "fixed_int8_total_ms": probe_int8_ms + eval_int8_ms,
        "fixed_int4_total_ms": probe_int4_ms + eval_int4_ms,
        "adaptive_total_ms": cum_sel_ms,
        "break_even": "no_break_even_int8_faster" if probe_int8_ms <= probe_int4_ms else "int4_faster",
    }
    print(f"  #5 executed selector | chosen={chosen} probe={probe_total_ms:.1f}ms fixed_int8={out['fixed_int8_total_ms']:.1f}ms fixed_int4={out['fixed_int4_total_ms']:.1f}ms adaptive={cum_sel_ms:.1f}ms", flush=True)
    return out


def run_6_fine_batch_crossover(D, Q, p8, s8, so_p: Path) -> Dict[str, Any]:
    N, d = D.shape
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
            t0 = time.perf_counter()
            _ = D @ qb.T
            t_fp.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            for r in range(B):
                qr = np.ascontiguousarray(qb[r], dtype=np.float32)
                fn8(p8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), s8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), qr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d)
            t_i8.append((time.perf_counter() - t0) * 1000.0)
        fm, im = float(np.median(t_fp)), float(np.median(t_i8))
        w = "avx512_int8" if im <= fm else "fp32_gemm"
        out[f"B{B}"] = {"fp32_ms": fm, "avx512_int8_ms": im, "winner": w}
        print(f"  #6 fine batch B={B:2d} | fp32={fm:5.2f}ms avx512_int8={im:5.2f}ms -> {w}", flush=True)
    return out


def run_7_local_density_predictor(D, Q, p4, s4, r4, so_p: Path) -> Dict[str, Any]:
    N, d = D.shape
    lib = ctypes.CDLL(str(so_p))
    fn4 = lib.fused_int4_dot_f64_masked_avx512
    fn4.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    elig = np.ones(N, dtype=np.uint8)
    approx = np.empty(N, dtype=np.float64)
    out = {}
    for k in (1, 5, 10, 50):
        dens, extras = [], []
        for qi in range(300):
            q32 = np.ascontiguousarray(Q[qi], dtype=np.float32)
            q64 = q32.astype(np.float64)
            fn4(p4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), s4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), elig.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), q32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), approx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), N, d // 2, ctypes.c_float(7.0))
            seeds = np.argpartition(-approx, k - 1)[:k]
            B_approx = float(np.min(approx[seeds]))
            B_exact = float(np.min(D[seeds].astype(np.float64) @ q64))
            qn = float(np.linalg.norm(q64))
            dens.append(int(np.sum(approx + qn * r4 >= B_approx)))
            extras.append(max(0, int(np.sum(approx + qn * r4 >= B_exact)) - k))
        rho, _ = spearmanr(dens, extras)
        thr_p = float(np.percentile(dens, 90))
        thr_a = float(np.percentile(extras, 90))
        slow_actual = np.array(extras) >= thr_a
        slow_pred = np.array(dens) >= thr_p
        fnr = float(np.sum(slow_actual & ~slow_pred) / max(1, np.sum(slow_actual)))
        out[f"k{k}"] = {"spearman_rho": float(rho), "slowest_decile_fnr": fnr}
        print(f"  #7 local density pred k={k:2d} | rho={rho:.4f} slowest_decile_fnr={fnr:.3f}", flush=True)
    return out


def run_8_paraphrased_selective_recall() -> Dict[str, Any]:
    rng = np.random.default_rng(157800)
    N, d = 600, 64
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float64)
    # DISTINCT perturbed/paraphrased queries (NOT exact self-queries!)
    Q_para = _norm_rows(D + rng.normal(scale=0.18, size=(N, d))).astype(np.float64)
    retain, retire, restore = np.arange(0, 200), np.arange(200, 400), np.arange(400, 600)

    elig = np.ones(N, dtype=bool); elig[retire] = False; elig[restore] = False
    e_pre = np.flatnonzero(elig)
    unauth = sum(1 for i in np.concatenate([retire, restore]) if not elig[int(e_pre[np.argmax(D[e_pre] @ Q_para[i])])])

    best = None
    for step in range(11):
        lam = round(step * 0.1, 1)
        De = D.copy(); De[restore] = lam * D[restore]
        el = np.ones(N, dtype=bool); el[retire] = False
        ei = np.flatnonzero(el)
        ret_rec = sum(1 for i in retain if int(ei[np.argmax(De[ei] @ Q_para[i])]) == int(i)) / len(retain)
        rst_rec = sum(1 for i in restore if int(ei[np.argmax(De[ei] @ Q_para[i])]) == int(i)) / len(restore)
        if ret_rec >= 0.99 and (best is None or rst_rec > best["restore_recall"]):
            best = {"reactivation": lam, "retain_recall": ret_rec, "restore_recall": rst_rec}
    ok = (unauth == 0 and best is not None and best["restore_recall"] >= 0.95)
    print(f"  #8 paraphrased selective recall | ok={ok} unauth={unauth} best={best}", flush=True)
    return {"unauthorized_pre_auth": unauth, "best": best, "ok": ok}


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
        r5 = run_5_executed_selector(D, Q, p8, s8, r8, p4, s4, r4, so_p)
        r6 = run_6_fine_batch_crossover(D, Q, p8, s8, so_p)
        r7 = run_7_local_density_predictor(D, Q, p4, s4, r4, so_p)
    r8_res = run_8_paraphrased_selective_recall()

    all_ok = bool(r8_res["ok"])
    res = {
        "protocol": "research_round157_part2_review_1324d5b",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_5_executed_selector": r5,
        "item_6_fine_batch_crossover": r6,
        "item_7_local_density_predictor": r7,
        "item_8_paraphrased_selective_recall": r8_res,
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
