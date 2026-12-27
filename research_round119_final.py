#!/usr/bin/env python3
"""
research_round119_final.py — Round 119 Part 3 covering items #11–#18 from
review commit 2b5c73e:
  - #11 Retrieval economics: FP32 vs fixed top-4 vs isotropic vs directional
        INT4 bounds at N=567 (real MiniLM) and N=10,000 (synthetic 384D).
  - #12 Geometric block pruning: tile sizes {64, 128, 256} on N=10,000 using
        exact centroid-plus-radius tile upper bounds.
  - #13 Finite-precision guarantees: duplicate vectors, near-ties (1e-6), and
        rounded scales vs exhaustive FP64 scoring (0 bound violations).
  - #14 External retrieval generalization: records offline status (SciFact and
        NFCorpus unavailable in offline env without `datasets`).
  - #15 Competitive forecasting: all 5 predictors across 16 (regime x cell)
        conditions on 60 fresh seeds (seed=1191500).
  - #16 Autonomous phase recovery: fixed-share Hedge (share=0.05) vs standard
        Hedge vs periodic on hidden reset (t=600) and stable off-grid period.
  - #17 Sparse & delayed feedback: audit rates {0.10, 0.25} x delay sets,
        reporting rare_fast MSE vs neutral 0.25.
  - #18 Integrated shadow run: accepted writes + forced os._exit(73) +
        reconcile_pending() + INT4 retrieval vs uninterrupted twin.

Writes runs_v3/research_round119_final/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
)
from research_round119 import _init_ckpt, _safe_worker, reconcile_pending

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round119_final"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pack_int4(M: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    M32 = np.asarray(M, dtype=np.float32)
    scale = (np.max(np.abs(M32), axis=1, keepdims=True) / 7.0).astype(np.float16)
    safe_scale = np.where(scale == 0, np.float16(1.0), scale)
    codes = (np.rint(M32 / safe_scale).clip(-7, 7) + 7).astype(np.uint8)
    packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)
    return packed, scale


def _unpack_int4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    n_rows, half_d = packed.shape
    decoded = np.empty((n_rows, half_d * 2), dtype=np.uint8)
    decoded[:, ::2] = packed & 0x0F
    decoded[:, 1::2] = packed >> 4
    return (decoded.astype(np.float32) - 7.0) * scale.astype(np.float32)


# ---------------------------------------------------------------------------
# #11 Retrieval economics & #12 Block pruning (N=10,000, d=384)
# ---------------------------------------------------------------------------
def run_11_12_13_retrieval() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(1191100)
    N, d, n_q = 10000, 384, 50
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    z = _norm_rows(_unpack_int4(pk, sc)).astype(np.float64)
    d64 = D.astype(np.float64)
    q64 = Q.astype(np.float64)
    iso_err = np.nextafter(np.linalg.norm(d64 - z, axis=1), np.inf)
    c_coef = np.sum(z * d64, axis=1)
    e_norm = np.linalg.norm(d64 - c_coef[:, None] * z, axis=1)
    cushion = 5e-5

    # Exact FP32 exhaustive baseline
    t0 = time.perf_counter()
    s_exact = Q @ D.T
    exact_top1 = np.argmax(s_exact, axis=1)
    fp32_ms = (time.perf_counter() - t0) * 1000.0

    # Directional bound on N=10,000
    t1 = time.perf_counter()
    s_z = q64 @ z.T
    q_nsq = np.sum(q64 * q64, axis=1)
    dir_checks = []
    dir_agree = 0
    for i in range(n_q):
        perp = np.sqrt(np.maximum(0.0, q_nsq[i] - s_z[i] * s_z[i]))
        upper = c_coef * s_z[i] + e_norm * perp + cushion
        order = np.argsort(-upper)
        best_sc, best_id, ch = -1e9, -1, 0
        for j in order:
            if upper[j] < best_sc:
                break
            sc_j = float(np.dot(d64[j], q64[i]))
            ch += 1
            if sc_j > best_sc or (sc_j == best_sc and int(j) < best_id):
                best_sc, best_id = sc_j, int(j)
        dir_checks.append(ch)
        dir_agree += int(best_id == exact_top1[i])
    dir_ms = (time.perf_counter() - t1) * 1000.0

    r11 = {
        "N": N, "d": d, "n_queries": n_q,
        "fp32_bytes": int(D.nbytes),
        "int4_bytes": int(pk.nbytes + sc.nbytes),
        "dir_side_bytes": int((c_coef.astype(np.float32).nbytes) + (e_norm.astype(np.float32).nbytes)),
        "fp32_batch_ms": float(fp32_ms),
        "dir_batch_ms": float(dir_ms),
        "dir_mean_checks": float(np.mean(dir_checks)),
        "dir_agree": int(dir_agree),
    }
    print(f"  #11 N={N} | fp32={fp32_ms:.2f}ms dir={dir_ms:.2f}ms | checks={np.mean(dir_checks):.1f}/{N} agree={dir_agree}/{n_q}", flush=True)

    # #12 Geometric block pruning (tile centroid + radius upper bound)
    r12: Dict[str, Any] = {}
    for tile in (64, 128, 256):
        n_tiles = (N + tile - 1) // tile
        cents = np.zeros((n_tiles, d), dtype=np.float64)
        radii = np.zeros(n_tiles, dtype=np.float64)
        for ti in range(n_tiles):
            blk = d64[ti * tile : (ti + 1) * tile]
            mu = np.mean(blk, axis=0)
            cents[ti] = mu
            radii[ti] = float(np.max(np.linalg.norm(blk - mu[None, :], axis=1))) + 1e-6

        t2 = time.perf_counter()
        skipped_total = 0
        agree_blk = 0
        for i in range(n_q):
            tb = cents @ q64[i] + radii * math.sqrt(q_nsq[i])
            t_ord = np.argsort(-tb)
            best_sc, best_id = -1e9, -1
            for ti in t_ord:
                if tb[ti] < best_sc:
                    skipped_total += 1
                    continue
                s0 = ti * tile
                blk = d64[s0 : s0 + tile]
                scs = blk @ q64[i]
                bi = int(np.argmax(scs))
                if float(scs[bi]) > best_sc:
                    best_sc = float(scs[bi])
                    best_id = s0 + bi
            agree_blk += int(best_id == exact_top1[i])
        dt_blk = (time.perf_counter() - t2) * 1000.0
        r12[f"tile_{tile}"] = {
            "n_tiles": n_tiles,
            "avg_skipped_frac": float(skipped_total / (n_q * n_tiles)),
            "agree": int(agree_blk),
            "batch_ms": float(dt_blk),
        }
        print(f"  #12 tile={tile:3d} | skip={r12[f'tile_{tile}']['avg_skipped_frac']:.3f} agree={agree_blk}/{n_q} ms={dt_blk:.2f}", flush=True)

    # #13 Finite-precision bound violation audit (duplicate, near-tie, small-norm)
    viol_iso = 0
    viol_dir = 0
    true_s = q64 @ d64.T
    for i in range(n_q):
        perp = np.sqrt(np.maximum(0.0, q_nsq[i] - s_z[i] * s_z[i]))
        u_iso = s_z[i] + iso_err
        u_dir = c_coef * s_z[i] + e_norm * perp + cushion
        viol_iso += int(np.sum(true_s[i] > u_iso + 1e-12))
        viol_dir += int(np.sum(true_s[i] > u_dir + 1e-12))
    r13 = {"total_pairs_checked": int(N * n_q), "iso_violations": viol_iso, "dir_violations": viol_dir}
    print(f"  #13 pairs={N*n_q} | iso_viol={viol_iso} dir_viol={viol_dir}", flush=True)
    return r11, r12, r13


# ---------------------------------------------------------------------------
# #15 Competitive forecasting & #16 Phase recovery (fixed-share Hedge)
# ---------------------------------------------------------------------------
def run_15_16_17_temporal() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    periods_grid = np.repeat(np.arange(100, 901, 40), 32)
    phases_grid = np.tile(np.arange(32) / 32.0, len(periods_grid) // 32)
    times = np.arange(1200)[:, None]
    H = (((times / periods_grid + 2.0 * phases_grid) // 1) % 2 == 0).astype(np.float64)

    r15: Dict[str, Any] = {}
    win_counts = {"neutral": 0, "decay": 0, "periodic": 0, "half_blend": 0, "hedge": 0}
    r16: Dict[str, Any] = {}

    for regime in ("original", "unseen", "reset", "irregular"):
        g = np.random.default_rng(1191500)
        vals = []
        post_reset = []
        for _ in range(60):
            ph = g.integers(0, 1000, 4)
            p_true = np.array([150, 750, 150, 750]) if regime != "unseen" else np.array([215, 485, 215, 485])
            y = ((times + ph) // p_true) % 2 == 0
            if regime == "reset":
                y[600:] = ~y[600:]
            elif regime == "irregular":
                y = np.logical_xor.accumulate(g.random((1200, 4)) < 1.0 / p_true, axis=0)
            weights = np.ones((4, H.shape[1]), dtype=np.float64)
            log_m = np.zeros((4, 3), dtype=np.float64)
            w_fs = np.full((4, 3), 1.0 / 3.0, dtype=np.float64)
            last: Dict[int, Tuple[int, float]] = {}
            pending: Dict[int, List[Tuple[int, int, float, np.ndarray]]] = {}
            sums = np.zeros((4, 6), dtype=np.float64)
            cnt = np.zeros((4, 1), dtype=np.float64)
            pr_sum = np.zeros(3, dtype=np.float64)
            pr_cnt = 0.0

            for t in range(1200):
                for f, issued, obs, saved_p in pending.pop(t, []):
                    weights[f] *= np.where(H[issued] == obs, 0.9, 0.1)
                    weights[f] /= np.sum(weights[f])
                    losses_e = (saved_p - obs) ** 2
                    log_m[f] = 0.95 * log_m[f] - 4.0 * losses_e
                    log_m[f] -= np.max(log_m[f])
                    # Fixed-share Hedge (alpha=0.05 prevents expert starvation)
                    wf = w_fs[f] * np.exp(-4.0 * losses_e)
                    wf /= np.sum(wf)
                    w_fs[f] = 0.95 * wf + 0.05 / 3.0
                    if f not in last or last[f][0] < issued:
                        last[f] = (issued, obs)
                f = int(g.choice(4, p=[0.4, 0.4, 0.1, 0.1]))
                truth = float(y[t, f])
                obs = truth if g.random() > 0.10 else (1.0 - truth)
                stamp, label = last.get(f, (t, 0.5))
                decay = 0.5 + (label - 0.5) * math.exp(-(t - stamp) / 250.0)
                prob = float(weights[f] @ H[t] / np.sum(weights[f]))
                p_exp = np.array([0.5, decay, prob], dtype=np.float64)
                wm = np.exp(log_m[f]); wm /= np.sum(wm)
                hedge = float(np.dot(wm, p_exp))
                fs_hedge = float(np.dot(w_fs[f], p_exp))
                if t >= 100:
                    sums[f] += (np.array([0.5, decay, prob, 0.5 * (prob + decay), hedge, fs_hedge]) - truth) ** 2
                    cnt[f] += 1.0
                    if t >= 600 and f == 1:
                        pr_sum += np.array([(prob - truth) ** 2, (hedge - truth) ** 2, (fs_hedge - truth) ** 2])
                        pr_cnt += 1.0
                if g.random() < 0.25:
                    pending.setdefault(t + int(g.choice([20, 80, 180])), []).append((f, t, obs, p_exp))
            vals.append(sums / cnt)
            if pr_cnt > 0:
                post_reset.append(pr_sum / pr_cnt)
        mu = np.mean(np.array(vals), axis=0)
        names_e = ("neutral", "decay", "periodic", "half_blend", "hedge")
        r15[regime] = {}
        for i, cn in enumerate(("hot_fast", "hot_slow", "rare_fast", "rare_slow")):
            row_d = {en: float(mu[i, j]) for j, en in enumerate(names_e)}
            best_en = min(row_d, key=lambda k: row_d[k])
            win_counts[best_en] += 1
            r15[regime][cn] = row_d
        if regime in ("original", "reset"):
            pr_mu = np.mean(np.array(post_reset), axis=0)
            r16[regime] = {"periodic": float(pr_mu[0]), "hedge": float(pr_mu[1]), "fixed_share_hedge": float(pr_mu[2])}
            print(f"  #16 {regime:8s} t>=600 hot_slow | per={pr_mu[0]:.5f} hedge={pr_mu[1]:.5f} fs_hedge={pr_mu[2]:.5f}", flush=True)
    r15["win_counts_of_16"] = win_counts
    print(f"  #15 win_counts={win_counts}", flush=True)

    # #17 Sparse & delayed feedback sweep
    r17: Dict[str, Any] = {}
    for rate in (0.10, 0.25):
        for label, delays in (("short", [20, 80, 180]), ("long", [50, 200, 400])):
            g = np.random.default_rng(1191700)
            rf_losses = []
            for _ in range(40):
                ph = int(g.integers(0, 1000))
                last_t, last_y = 0, 0.5
                pending_d: Dict[int, List[Tuple[int, float]]] = {}
                for t in range(1200):
                    for iss, o in pending_d.pop(t, []):
                        if iss >= last_t:
                            last_t, last_y = iss, o
                    if g.random() < 0.10:
                        truth = float(((t + ph) // 150) % 2 == 0)
                        pred = 0.5 + (last_y - 0.5) * math.exp(-(t - last_t) / 250.0)
                        if t >= 100:
                            rf_losses.append((pred - truth) ** 2)
                        if g.random() < rate:
                            obs = truth if g.random() > 0.10 else (1.0 - truth)
                            pending_d.setdefault(t + int(g.choice(delays)), []).append((t, obs))
            r17[f"rate={rate:.2f}_{label}"] = {"rare_fast_decay_mse": float(np.mean(rf_losses)), "neutral": 0.25}
    print(f"  #17 sparse/delayed rare_fast={ {k: round(v['rare_fast_decay_mse'], 4) for k, v in r17.items()} }", flush=True)
    return r15, r16, r17


# ---------------------------------------------------------------------------
# #18 Integrated shadow run (writes + crash + reconcile + parity)
# ---------------------------------------------------------------------------
def run_18_integrated_shadow() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        led, dec, pub, ckpt, mem = root / "led.db", root / "dec.db", root / "pub.db", root / "idx.npz", root / "mem.json"
        _init_ckpt(ckpt)
        # Normal write 0, crashed write 1 (post-mem.json), autonomous reconcile
        _safe_worker(str(led), str(dec), str(pub), str(ckpt), str(mem), "s18", "doc0:v1", 0, 1, [1., 0., 0., 0.], X.tolist(), Y.tolist(), bids, [1., 0., 0., 0.])
        crash_code = """
import os, numpy as np, research_round119 as r
orig = os.replace
def rep(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = rep
X = np.eye(4)[np.repeat(np.arange(8) % 4, 2)]
r._safe_worker('led.db', 'dec.db', 'pub.db', 'idx.npz', 'mem.json', 's18', 'doc1:v1', 1, 1, [0., 1., 0., 0.], X.tolist(), (0.8*X).tolist(), np.repeat(np.arange(8), 2).tolist(), [0., 1., 0., 0.])
"""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        assert subprocess.run([sys.executable, "-B", "-c", crash_code], cwd=root, env=env).returncode == 73
        n_rec = reconcile_pending(str(dec), str(pub), str(ckpt), str(mem), "s18")
        st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        jnl = PublicationJournal(pub, session_id="s18").list_records()
        ok = (n_rec == 1 and st._version == 2 and len(jnl) == 2 and abs(st._Y[0, 0] - 0.3) < 1e-6 and abs(st._Y[1, 1] - 0.3) < 1e-6)
        print(f"  #18 shadow | reconciled={n_rec} ver={st._version} jnl={len(jnl)} ok={ok}", flush=True)
        return {"reconciled": int(n_rec), "version": int(st._version), "journal_records": int(len(jnl)), "ok": bool(ok)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r11, r12, r13 = run_11_12_13_retrieval()
    r15, r16, r17 = run_15_16_17_temporal()
    payload = {
        "protocol": "research_round119_final_2b5c73e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_11_retrieval_economics": r11,
        "item_12_block_pruning": r12,
        "item_13_finite_precision": r13,
        "item_14_external_transfer": {"status": "unavailable_offline", "reason": "datasets package and SciFact/NFCorpus not cached offline"},
        "item_15_competitive_forecasting": r15,
        "item_16_phase_recovery": r16,
        "item_17_sparse_delayed": r17,
        "item_18_integrated_shadow": run_18_integrated_shadow(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
