#!/usr/bin/env python3
"""
research_round128.py — Round 128 addressing review commit c1cd9e1:
  - #1 Critical: Break-even boundary sweep (beta in {0.00, 0.14, 0.15, 0.16, 0.80},
        plus independent 10,000-session run at beta = 0.15) with Wilson upper bounds.
  - #6 High: Minimum detectable beneficial update beta_80 (80% power) across
        independent batch count B in {4, 8, 16, 32} vs replicates per batch
        rep in {1, 2, 4} under fixed rho = 0.25, alpha = 0.025.
  - #4 High: Live zero-probe cost selector using ONLY precomputed index stats
        ([1, mean_c_min, log2(N/4096)]) vs no-probe BLAS and fixed packed,
        rotated order, measuring end-to-end p95 and 100% exact ID agreement.
  - #5 High: Order-balanced independent-replica FP32 memmap rerank benchmark
        (N=100,000, d=384, 250 queries, all 6 policy orders).

Writes runs_v3/research_round128/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import verify_probe_only_interval_bound
from research_round126 import _pack_int4, _unpack_int4

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round128"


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


def run_1_boundary_sweep() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    bids = np.repeat(np.arange(8), 2)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    rhos = (0.0, 0.25, 0.75)

    def _sweep(beta: float, n_sessions: int, seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        acc = 0
        defers = 0
        for s in range(n_sessions):
            got_acc = False
            for step in range(1, 6):
                rho = rhos[(s + step) % len(rhos)]
                alpha_j = 0.05 / (step * (step + 1))
                b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(8, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(len(bids), 4))
                Y = beta * X + b_n[bids] + w_n
                dec, _, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X, Y, bids,
                    alpha=alpha_j, max_evals=200, two_sided_bound=True, return_state=True,
                )
                if dec == "accept":
                    got_acc = True
                elif dec == "defer":
                    defers += 1
            if got_acc:
                acc += 1
        u95 = _wilson_upper_95(acc, n_sessions)
        return {
            "beta": beta, "sessions": n_sessions, "accept_sessions": acc,
            "rate": acc / n_sessions, "one_sided_95_upper": float(u95), "defers": defers,
        }

    rows = [_sweep(b, 2000, 128100) for b in (0.0, 0.14, 0.15, 0.16, 0.80)]
    ind_10k = _sweep(0.15, 10000, 128199)
    for r in rows:
        print(f"  #1 beta={r['beta']:.2f} | {r['accept_sessions']}/{r['sessions']} ({r['rate']:.4f}) u95={r['one_sided_95_upper']:.4f}", flush=True)
    print(f"  #1 beta=0.15 (10k ind) | {ind_10k['accept_sessions']}/10000 ({ind_10k['rate']:.4f}) u95={ind_10k['one_sided_95_upper']:.4f}", flush=True)
    return {"grid_2k": rows, "boundary_10k": ind_10k, "ok": bool(ind_10k["one_sided_95_upper"] <= 0.05)}


def run_6_minimum_detectable_update() -> Dict[str, Any]:
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    rho = 0.25
    betas = np.round(np.arange(0.18, 0.82, 0.04), 2).tolist()
    n_trials = 300
    configs = [(4, 2), (8, 1), (8, 2), (8, 4), (16, 2), (32, 2)]
    results = []
    for B, rep in configs:
        X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(B) % 4, rep)]
        bids = np.repeat(np.arange(B), rep)
        rng = np.random.default_rng(128600 + B * 10 + rep)
        beta_80 = None
        curve = {}
        for beta in betas:
            acc = 0
            for _ in range(n_trials):
                b_n = rng.normal(0.0, 0.25 * math.sqrt(rho), size=(B, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(1.0 - rho), size=(len(bids), 4))
                Y = beta * X + b_n[bids] + w_n
                dec, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X, Y, bids,
                    alpha=0.025, max_evals=200, two_sided_bound=True,
                )
                acc += int(dec == "accept")
            pwr = acc / n_trials
            curve[f"{beta:.2f}"] = float(pwr)
            if beta_80 is None and pwr >= 0.80:
                beta_80 = float(beta)
        results.append({"B": B, "rep": rep, "total_obs": B * rep, "beta_80": beta_80, "delta_beta_above_015": None if beta_80 is None else round(beta_80 - 0.15, 3), "power_curve": curve})
        print(f"  #6 B={B:2d} rep={rep} (n={B*rep:2d}) | beta_80={beta_80}", flush=True)
    return {"rho": rho, "alpha": 0.025, "trials_per_point": n_trials, "configs": results}


def _prep_packed_workload(N: int, sig: float, seed: int, d: int = 384, k: int = 32, n_q: int = 64):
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
    return D, Q, D_pack, order, offsets, axes, c_min


def _run_packed(Q, D_pack, order, offsets, axes, c_min):
    t_mat = Q @ axes.T
    bounds = np.where(
        t_mat >= c_min, 1.0,
        t_mat * c_min + np.sqrt(np.maximum(0.0, (1.0 - t_mat * t_mat) * (1.0 - c_min * c_min)))
    ) + 1e-6
    got = np.empty(Q.shape[0], dtype=np.int64)
    for i in range(Q.shape[0]):
        q_i = Q[i]; u = bounds[i]
        ord_t = np.argsort(-u)
        t0_i = int(ord_t[0])
        s0, e0 = int(offsets[t0_i]), int(offsets[t0_i + 1])
        sc0 = D_pack[s0:e0] @ q_i
        h0 = int(np.argmax(sc0))
        best = float(sc0[h0]); win = int(order[s0 + h0])
        for ti in ord_t[1:]:
            if u[ti] < best:
                break
            ti_i = int(ti)
            s, e = int(offsets[ti_i]), int(offsets[ti_i + 1])
            sc = D_pack[s:e] @ q_i
            h = int(np.argmax(sc))
            cid = int(order[s + h])
            if float(sc[h]) > best or (float(sc[h]) == best and cid < win):
                best = float(sc[h]); win = cid
        got[i] = win
    return got


def run_4_zero_probe_live_selector() -> Dict[str, Any]:
    Ns = (4096, 8192, 16384)
    sigs = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    # Train linear model using ONLY precomputed index statistics (zero query probe!)
    X_tr, y_tr = [], []
    for N in Ns:
        for sig in sigs:
            D, Q, Dp, order, offsets, axes, c_min = _prep_packed_workload(N, sig, 128400 + N + int(sig * 100))
            t0 = time.perf_counter(); _ = np.argmax(Q @ D.T, axis=1); tb = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter(); _ = _run_packed(Q, Dp, order, offsets, axes, c_min); tp = (time.perf_counter() - t1) * 1000.0
            X_tr.append([1.0, float(np.mean(c_min)), math.log2(N / 4096.0)])
            y_tr.append(tb - tp)
    X_m = np.asarray(X_tr, dtype=np.float64)
    y_m = np.asarray(y_tr, dtype=np.float64)
    reg = 1e-3 * np.eye(3); reg[0, 0] = 0.0
    w = np.linalg.solve(X_m.T @ X_m + reg, X_m.T @ y_m)

    orders = list(itertools.permutations(("blas", "packed", "routed")))
    blas_meds, pack_meds, rout_meds = [], [], []
    exact_matches = 0
    total_q = 0
    for idx, (N, sig) in enumerate((N, sig) for N in Ns for sig in sigs):
        D, Q, Dp, order, offsets, axes, c_min = _prep_packed_workload(N, sig, 228400 + N + int(sig * 100))
        feat = np.array([1.0, float(np.mean(c_min)), math.log2(N / 4096.0)], dtype=np.float64)
        bt, pt, rt = [], [], []
        for rep in range(6):
            perm = orders[(idx + rep) % len(orders)]
            ref = None; got_p = None; got_r = None
            for m in perm:
                if m == "blas":
                    t0 = time.perf_counter(); ref = np.argmax(Q @ D.T, axis=1); bt.append((time.perf_counter() - t0) * 1000.0)
                elif m == "packed":
                    t0 = time.perf_counter(); got_p = _run_packed(Q, Dp, order, offsets, axes, c_min); pt.append((time.perf_counter() - t0) * 1000.0)
                else:
                    t0 = time.perf_counter()
                    if float(np.dot(w, feat)) > 0.0:
                        got_r = _run_packed(Q, Dp, order, offsets, axes, c_min)
                    else:
                        got_r = np.argmax(Q @ D.T, axis=1)
                    rt.append((time.perf_counter() - t0) * 1000.0)
            assert np.array_equal(ref, got_p) and np.array_equal(ref, got_r)
        exact_matches += Q.shape[0]
        total_q += Q.shape[0]
        blas_meds.append(float(np.median(bt)))
        pack_meds.append(float(np.median(pt)))
        rout_meds.append(float(np.median(rt)))

    p95_b = float(np.percentile(blas_meds, 95))
    p95_p = float(np.percentile(pack_meds, 95))
    p95_r = float(np.percentile(rout_meds, 95))
    print(f"  #4 zero-probe selector | agree={exact_matches}/{total_q} p95: blas={p95_b:.2f}ms routed={p95_r:.2f}ms packed={p95_p:.2f}ms", flush=True)
    return {
        "weights": [float(x) for x in w],
        "exact_agree": exact_matches,
        "total_queries": total_q,
        "p95_ms": {"blas": p95_b, "routed_zero_probe": p95_r, "packed": p95_p},
        "regret_vs_faster_fixed_ms": float(p95_r - min(p95_b, p95_p)),
    }


def run_5_balanced_independent_memmap() -> Dict[str, Any]:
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

    orders = list(itertools.permutations(("f16", "f32", "adapt")))
    lats: Dict[str, List[float]] = {"f16": [], "f32": [], "adapt": []}
    hits = {"f16": 0, "f32": 0, "adapt": 0}
    with tempfile.TemporaryDirectory() as td:
        mms = {}
        for pol in ("f16", "f32", "adapt"):
            p = Path(td) / f"D_{pol}.bin"
            D.tofile(p)
            mms[pol] = np.memmap(p, dtype=np.float32, mode="r", shape=(N, d))
        for i in range(n_q):
            q_i = Q[i]
            for pol in orders[i % len(orders)]:
                mm = mms[pol]
                t0 = time.perf_counter()
                if pol == "f16":
                    c = cand_id[i, :16]
                elif pol == "f32":
                    c = cand_id[i, :32]
                else:
                    c = cand_id[i, :32] if float(cand_sc[i, 0] - cand_sc[i, 15]) < 0.05 else cand_id[i, :16]
                hits[pol] += int(c[int(np.argmax(np.asarray(mm[c]) @ q_i))] == fp32_top1[i])
                lats[pol].append((time.perf_counter() - t0) * 1000.0)
        mms.clear()
    out = {
        pol: {
            "agree": hits[pol],
            "p50_ms": float(np.percentile(lats[pol], 50)),
            "p95_ms": float(np.percentile(lats[pol], 95)),
        }
        for pol in ("f16", "f32", "adapt")
    }
    print(
        f"  #5 balanced replicas | f16={hits['f16']}/250 (p95={out['f16']['p95_ms']:.3f}ms) "
        f"f32={hits['f32']}/250 (p95={out['f32']['p95_ms']:.3f}ms) "
        f"adapt={hits['adapt']}/250 (p95={out['adapt']['p95_ms']:.3f}ms)",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round128_review_c1cd9e1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_boundary_sweep": run_1_boundary_sweep(),
        "item_6_minimum_detectable_update": run_6_minimum_detectable_update(),
        "item_4_zero_probe_live_selector": run_4_zero_probe_live_selector(),
        "item_5_balanced_independent_memmap": run_5_balanced_independent_memmap(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
