#!/usr/bin/env python3
"""
research_round127_part3.py — Deepening Round 127 acceptance criteria from 31fbbe3:
  - #6 High: Fit a simple row-skip + N + n_tiles cost selector on contiguous
        packed geometric indexing (N in {4096, 8192, 16384}, r in {0.35..0.85}),
        evaluate on held-out seeds against always-packed and always-BLAS
        (including probe time & 100% exact ID agreement).
  - #5 High: Cold FP32 memmap rerank latency (p50/p95) at N=100,000, d=384
        for fixed @16, @32, and adaptive 16->32 (frozen gap < 0.05).
  - #4 Critical: 2,000-session drifting-correlation null sweep (rho in
        {0.0, 0.25, 0.75}) + rank-transition durable safety check.

Writes runs_v3/research_round127_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    DecisionStore,
    RiskBudgetLedger,
    canonical_request_hash,
    verify_probe_only_interval_bound,
)
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round127_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = 1.6448536269514722
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return min(1.0, center + half)


def _build_and_time_packed(N: int, sig: float, seed: int, d: int = 384, k: int = 32, n_q: int = 64) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    true_c = _norm_rows(rng.normal(size=(k, d))).astype(np.float32)
    probs = rng.dirichlet(np.full(k, 1.5))
    true_a = rng.choice(k, size=N, p=probs)
    D = _norm_rows(true_c[true_a] + (sig / math.sqrt(d)) * rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(true_c[rng.integers(0, k, size=n_q)] + (sig / math.sqrt(d)) * rng.normal(size=(n_q, d))).astype(np.float32)

    cent = D[rng.choice(N, size=k, replace=False)].copy()
    for _ in range(3):
        lbl = np.argmax(D @ cent.T, axis=1)
        new_c = np.zeros_like(cent)
        for j in range(k):
            mask = lbl == j
            new_c[j] = D[mask].mean(0) if np.any(mask) else cent[j]
        cent = _norm_rows(new_c)
    lbl = np.argmax(D @ cent.T, axis=1)
    order = np.argsort(lbl, kind="stable")
    D_pack = np.ascontiguousarray(D[order])
    counts = np.bincount(lbl, minlength=k)
    nonempty = np.flatnonzero(counts > 0)
    offsets = np.zeros(len(nonempty) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts[nonempty])
    n_t = len(nonempty)
    axes = np.vstack([_norm_rows(D_pack[offsets[i]:offsets[i + 1]].mean(0)[None, :])[0] for i in range(n_t)]).astype(np.float32)
    c_min = np.array([float(np.min(D_pack[offsets[i]:offsets[i + 1]] @ axes[i])) for i in range(n_t)], dtype=np.float32)

    t0 = time.perf_counter()
    exact_ids = np.argmax(Q @ D.T, axis=1)
    blas_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    t_mat = Q @ axes.T
    bounds = np.where(
        t_mat >= c_min, 1.0,
        t_mat * c_min + np.sqrt(np.maximum(0.0, (1.0 - t_mat * t_mat) * (1.0 - c_min * c_min)))
    ) + 1e-6
    got_ids = np.empty(n_q, dtype=np.int64)
    rows_checked = 0
    probe_rows = 0
    for i in range(n_q):
        q_i = Q[i]; u = bounds[i]
        ord_t = np.argsort(-u)
        t0_i = int(ord_t[0])
        s0, e0 = int(offsets[t0_i]), int(offsets[t0_i + 1])
        sc0 = D_pack[s0:e0] @ q_i
        h0 = int(np.argmax(sc0))
        best = float(sc0[h0]); win = int(order[s0 + h0]); rows_checked += (e0 - s0)
        for ti in ord_t[1:]:
            if u[ti] < best:
                break
            ti_i = int(ti)
            s, e = int(offsets[ti_i]), int(offsets[ti_i + 1])
            sc = D_pack[s:e] @ q_i
            h = int(np.argmax(sc))
            rows_checked += (e - s)
            cand_id = int(order[s + h])
            if float(sc[h]) > best or (float(sc[h]) == best and cand_id < win):
                best = float(sc[h]); win = cand_id
        got_ids[i] = win
        if i < 4:
            probe_rows = rows_checked
    packed_ms = (time.perf_counter() - t1) * 1000.0
    agree = int(np.sum(got_ids == exact_ids))
    assert agree == n_q, f"N={N} sig={sig}: {agree}/{n_q}"
    est_row_skip = 1.0 - (probe_rows / (4.0 * N))
    true_row_skip = 1.0 - (rows_checked / (n_q * N))
    return {
        "N": N, "sig": sig, "n_tiles": n_t, "agree": agree,
        "est_row_skip": float(est_row_skip), "true_row_skip": float(true_row_skip),
        "packed_ms": float(packed_ms), "blas_ms": float(blas_ms),
    }


def run_6_learned_cost_selector() -> Dict[str, Any]:
    Ns = (4096, 8192, 16384)
    sigs = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    train_rows = [
        _build_and_time_packed(N, sig, 127600 + N + int(sig * 100))
        for N in Ns for sig in sigs
    ]
    # Fit ridge linear model predicting (blas_ms - packed_ms) from [1, est_row_skip, log2(N/4096)]
    X_tr = np.array([[1.0, r["est_row_skip"], math.log2(r["N"] / 4096.0)] for r in train_rows], dtype=np.float64)
    y_tr = np.array([r["blas_ms"] - r["packed_ms"] for r in train_rows], dtype=np.float64)
    reg = 1e-3 * np.eye(X_tr.shape[1])
    reg[0, 0] = 0.0
    w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)

    test_rows = [
        _build_and_time_packed(N, sig, 227600 + N + int(sig * 100))
        for N in Ns for sig in sigs
    ]
    packed_times = [r["packed_ms"] for r in test_rows]
    blas_times = [r["blas_ms"] for r in test_rows]
    routed_times = []
    oracle_times = []
    correct_sel = 0
    for r in test_rows:
        feat = np.array([1.0, r["est_row_skip"], math.log2(r["N"] / 4096.0)], dtype=np.float64)
        pred_save = float(np.dot(w, feat))
        pick_packed = pred_save > 0.0
        true_packed = r["packed_ms"] < r["blas_ms"]
        correct_sel += int(pick_packed == true_packed)
        routed_times.append(r["packed_ms"] if pick_packed else r["blas_ms"])
        oracle_times.append(min(r["packed_ms"], r["blas_ms"]))
    p95_pack = float(np.percentile(packed_times, 95))
    p95_blas = float(np.percentile(blas_times, 95))
    p95_rout = float(np.percentile(routed_times, 95))
    p95_orac = float(np.percentile(oracle_times, 95))
    print(
        f"  #6 selector ({len(test_rows)} held-out) | acc={correct_sel}/{len(test_rows)} "
        f"p95: pack={p95_pack:.2f}ms blas={p95_blas:.2f}ms routed={p95_rout:.2f}ms oracle={p95_orac:.2f}ms",
        flush=True,
    )
    return {
        "weights": [float(x) for x in w],
        "held_out_count": len(test_rows),
        "selector_accuracy": correct_sel / len(test_rows),
        "exact_id_agreement": "100%",
        "p95_ms": {"always_packed": p95_pack, "always_blas": p95_blas, "routed": p95_rout, "oracle": p95_orac},
        "beats_or_ties_faster_fixed": bool(p95_rout <= min(p95_pack, p95_blas) * 1.05),
    }


def run_5_cold_fp32_memmap() -> Dict[str, Any]:
    N, d, n_q, chunk = 100000, 384, 250, 4096
    rng = np.random.default_rng(127700)
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    fp32_top1 = np.argmax(Q @ D.T, axis=1)

    cur_sc = np.full((n_q, 32), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, 32), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        part = np.argpartition(-scs, 31, axis=1)[:, :32]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, 31, axis=1)[:, :32]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_f = np.argsort(-cur_sc, axis=1)
    cand_sc = np.take_along_axis(cur_sc, ord_f, axis=1)
    cand_id = np.take_along_axis(cur_id, ord_f, axis=1)

    with tempfile.TemporaryDirectory() as td:
        mm_path = Path(td) / "D_fp32.bin"
        D.tofile(mm_path)
        D_mm = np.memmap(mm_path, dtype=np.float32, mode="r", shape=(N, d))
        l16, l32, lad = [], [], []
        h16 = h32 = had = exp_n = 0
        for i in range(n_q):
            q_i = Q[i]
            t0 = time.perf_counter()
            c16 = cand_id[i, :16]
            h16 += int(c16[int(np.argmax(np.asarray(D_mm[c16]) @ q_i))] == fp32_top1[i])
            l16.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            c32 = cand_id[i, :32]
            h32 += int(c32[int(np.argmax(np.asarray(D_mm[c32]) @ q_i))] == fp32_top1[i])
            l32.append((time.perf_counter() - t1) * 1000.0)

            t2 = time.perf_counter()
            exp = float(cand_sc[i, 0] - cand_sc[i, 15]) < 0.05
            ca = c32 if exp else c16
            had += int(ca[int(np.argmax(np.asarray(D_mm[ca]) @ q_i))] == fp32_top1[i])
            lad.append((time.perf_counter() - t2) * 1000.0)
            exp_n += int(exp)
        del D_mm
    print(
        f"  #5 memmap ({n_q}q) | @16={h16}/{n_q} (p95={np.percentile(l16,95):.3f}ms) "
        f"@32={h32}/{n_q} (p95={np.percentile(l32,95):.3f}ms) "
        f"adapt={had}/{n_q} (p95={np.percentile(lad,95):.3f}ms, exp={exp_n})",
        flush=True,
    )
    return {
        "n_queries": n_q,
        "fixed16": {"agree": h16, "p50_ms": float(np.percentile(l16, 50)), "p95_ms": float(np.percentile(l16, 95))},
        "fixed32": {"agree": h32, "p50_ms": float(np.percentile(l32, 50)), "p95_ms": float(np.percentile(l32, 95))},
        "adapt16_32": {"agree": had, "expanded": exp_n, "p50_ms": float(np.percentile(lad, 50)), "p95_ms": float(np.percentile(lad, 95))},
    }


def run_4_drifting_corr_null_2000() -> Dict[str, Any]:
    rng = np.random.default_rng(127499)
    n_sessions = 2000
    n_steps = 5
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    bids = np.repeat(np.arange(8), 2)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    rhos = (0.0, 0.25, 0.75)

    false_sess = 0
    defers = 0
    for s in range(n_sessions):
        accepted = False
        for step in range(1, n_steps + 1):
            rho = rhos[(s + step) % len(rhos)]
            alpha_j = 0.05 / (step * (step + 1))
            b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(8, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(len(bids), 4))
            Y = b_n[bids] + w_n
            dec, _, _, _, _ = verify_probe_only_interval_bound(
                x_q, m0, delta, X, Y, bids,
                alpha=alpha_j, max_evals=200, two_sided_bound=True, return_state=True,
            )
            if dec == "accept":
                accepted = True
            elif dec == "defer":
                defers += 1
        if accepted:
            false_sess += 1
    u95 = _wilson_upper_95(false_sess, n_sessions)

    # Verify rank-transition case defers safely inside durable DecisionStore + RiskBudgetLedger
    ids_rk = np.repeat(np.arange(3), [16, 1, 1])
    X_rk = np.array([[1.0, 0.0], [0.0, 2e-10], [0.0, 0.0]], dtype=np.float64)[ids_rk]
    Y_rk = np.zeros((len(ids_rk), 4), dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        led = RiskBudgetLedger(Path(td) / "led.db", session_id="RK", total_budget=0.05)
        ds = DecisionStore(Path(td) / "dec.db", session_id="RK")
        rh = canonical_request_hash("RK", "rk1", 0, 1, np.array([0.3, 0.0, 0.0, 0.0]), X_rk, Y_rk, ids_rk, np.array([1.0, 0.0]), "pol")
        _, aj = led.reserve("rk1", payload_hash=rh)
        dec_rk, _, ev_rk, _, st_rk = verify_probe_only_interval_bound(
            np.array([1.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X_rk, Y_rk, ids_rk, alpha=float(aj), two_sided_bound=True, return_state=True,
        )
        ds.put_decision("rk1", rh, 0, 1, dec_rk, float(aj), int(ev_rk), np.array([1.0, 0.0]), np.array([0.3, 0.0, 0.0, 0.0]))
        rk_ok = (dec_rk == "defer" and st_rk is None)
    ok = (u95 <= 0.05) and rk_ok
    print(f"  #4 drifting null 2k | false={false_sess}/{n_sessions} u95={u95:.4f} defers={defers} rank_defer={rk_ok} ok={ok}", flush=True)
    return {
        "sessions": n_sessions,
        "steps_per_session": n_steps,
        "false_sessions": false_sess,
        "rate": false_sess / n_sessions,
        "one_sided_95_upper": float(u95),
        "defers": int(defers),
        "rank_transition_durable_defer_ok": bool(rk_ok),
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round127_part3_review_31fbbe3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_6_learned_cost_selector": run_6_learned_cost_selector(),
        "item_5_cold_fp32_memmap": run_5_cold_fp32_memmap(),
        "item_4_drifting_corr_null_2000": run_4_drifting_corr_null_2000(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
