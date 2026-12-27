#!/usr/bin/env python3
"""
research_round126.py — Round 126 addressing review commit 70ec04d:
  - #1 & #2 Critical: Fault-injected queue truncation through _worker_v124
        (intact, empty, partial [0, 1/64], point [0, 0], positive control) +
        sample 345 resumed at caps {32, 64} verifying 325 unique evaluations.
  - #3 Critical: Re-verify all 6 unified fault-matrix scenarios pass 6/6 OK.
  - #4 Critical: 10,000-session null-risk validation through
        verify_probe_only_interval_bound(..., return_state=True) under ledger
        alpha_j = 0.05 / (j*(j+1)).
  - #5 High: Fixed {16, 32} vs adaptive 16->32 on 100k vectors across seeds
        {125700, 126700, 126701} (1,000 queries total sampled cleanly).

Writes runs_v3/research_round126/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    verify_probe_only_interval_bound,
)
from research_round124 import _init_ckpt, _worker_v124, run_1_2_3_fault_matrix

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round126"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _upper95(k: int, n: int) -> float:
    p = k / n
    z = 1.6448536269514722
    den = 1.0 + z * z / n
    return float(min(1.0, ((p + z * z / (2.0 * n)) + z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / den))


def run_1_2_queue_integrity() -> Dict[str, Any]:
    ids = np.repeat(np.arange(9), [128] + [1] * 8)
    X = np.ones((len(ids), 1), dtype=np.float64)
    Y_base = np.zeros((len(ids), 4), dtype=np.float64)
    Y_base[ids == 0, 0] = 0.8
    out: Dict[str, Any] = {}

    for mode in ("intact", "empty", "partial", "wrong", "positive"):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))
            Y = Y_base.copy()
            if mode == "positive":
                Y[:, 0] = 0.8
            args = (led, dec, pub, ckpt, mem, "A", "d:v1", 0, 1, [1.0, 0.0, 0.0, 0.0], X.tolist(), Y.tolist(), ids.tolist(), [1.0])
            first = _worker_v124(*args, max_evals=1)
            assert first["decision"] == "defer"
            with sqlite3.connect(dec) as db:
                obj = json.loads(db.execute("SELECT state_json FROM iv_states").fetchone()[0])
                if mode == "empty":
                    obj["pending"] = []
                elif mode == "partial":
                    obj["pending"] = [[0.0, 0.015625]]
                elif mode == "wrong":
                    obj["pending"] = [[0.0, 0.0]]
                if mode != "intact":
                    db.execute("UPDATE iv_states SET state_json=?", (json.dumps(obj),))
            res = _worker_v124(*args, max_evals=1000)
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            exp_dec = "defer" if mode == "empty" else ("accept" if mode == "positive" else "reject")
            exp_ver = 1 if mode == "positive" else 0
            ok = (res["decision"] == exp_dec and int(st._version) == exp_ver)
            out[mode] = {"decision": res["decision"], "version": int(st._version), "value": float(st._Y[0, 0]), "ok": bool(ok)}
            print(f"  #1 {mode:8s} | dec={res['decision']:6s} ver={st._version} val={st._Y[0,0]:.2f} ok={ok}", flush=True)

    # Sample 345 unique evaluations at caps {32, 64}
    Xs = np.linalg.qr(np.random.default_rng(116300).normal(size=(7, 2)))[0]
    sizes = np.array([1, 2, 4, 8, 32, 256, 2048])
    ids_s = np.arange(7).repeat(sizes)
    g = np.random.default_rng(116301)
    _ = g.normal(size=(500, 7))
    y345 = (0.19 * Xs[:, 0] + 0.04 * g.normal(size=(500, 7)) * np.sqrt(0.25 + 0.75 / sizes))[345]
    s_out: Dict[str, Any] = {}
    for cap in (32, 64):
        st = None
        dec_s = "defer"
        chunks = 0
        while dec_s == "defer":
            dec_s, _, n_tot, _, st = verify_probe_only_interval_bound(
                np.array([1.0, 0.0]), np.zeros(1), np.array([0.3]), Xs[ids_s], y345[ids_s, None], ids_s,
                alpha=0.05, max_evals=cap, tight_bound=True, two_sided_bound=True, state=st, return_state=True,
            )
            chunks += 1
        s_out[f"cap_{cap}"] = {"decision": dec_s, "chunks": chunks, "unique_evals": int(n_tot), "ok": bool(dec_s == "accept" and n_tot == 325)}
        print(f"  #2 sample345 cap={cap:2d} | chunks={chunks:2d} uniq={n_tot} dec={dec_s}", flush=True)
    out["sample_345"] = s_out
    return out


def run_4_10k_null_sessions() -> Dict[str, Any]:
    rng = np.random.default_rng(126400)
    sizes = np.array([1, 2, 3, 4, 8, 16, 32])
    ids = np.arange(7).repeat(sizes)
    X = np.linalg.qr(rng.normal(size=(7, 2)))[0]
    X_rows = X[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    d = np.array([0.3], dtype=np.float64)
    sd = 0.04 * np.sqrt(0.25 + 0.75 / sizes)
    alphas = [0.05 / (j * (j + 1)) for j in range(1, 11)]
    n_sessions = 10000
    hits = defers = 0
    for _ in range(n_sessions):
        any_acc = False
        for a in alphas:
            yb = 0.15 * X[:, 0] + sd * rng.normal(size=7)
            dec, _, _, _, _ = verify_probe_only_interval_bound(
                x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=100,
                tight_bound=True, two_sided_bound=True, return_state=True,
            )
            if dec == "accept":
                any_acc = True
            elif dec == "defer":
                defers += 1
        hits += int(any_acc)
    u95 = _upper95(hits, n_sessions)
    print(f"  #4 10k null sessions | false={hits}/{n_sessions} ({hits/n_sessions:.4f}) upper95={u95:.4f} defers={defers} <=0.05:{u95<=0.05}", flush=True)
    return {"n_sessions": n_sessions, "steps": 10, "false_sessions": hits, "fwer": hits / n_sessions, "one_sided_95_upper": u95, "defers": defers, "within_budget": bool(u95 <= 0.05)}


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


def run_5_adaptive_16_to_32() -> Dict[str, Any]:
    N, d, n_q, chunk = 100000, 384, 250, 4096
    tot_16 = tot_32 = tot_ad = tot_exp = tot_q = 0
    for seed in (125700, 126700, 126701):
        rng = np.random.default_rng(seed)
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
        for i in range(n_q):
            c16 = cand_id[i, :16]
            c32 = cand_id[i, :32]
            tot_16 += int(c16[int(np.argmax(D[c16] @ Q[i]))] == fp32_top1[i])
            tot_32 += int(c32[int(np.argmax(D[c32] @ Q[i]))] == fp32_top1[i])
            exp = float(cand_sc[i, 0] - cand_sc[i, 15]) < 0.05
            ca = c32 if exp else c16
            tot_exp += int(exp)
            tot_ad += int(ca[int(np.argmax(D[ca] @ Q[i]))] == fp32_top1[i])
        tot_q += n_q
    mean_c = (16 * (tot_q - tot_exp) + 32 * tot_exp) / tot_q
    print(f"  #5 3 seeds ({tot_q}q) | @16={tot_16}/{tot_q} @32={tot_32}/{tot_q} adapt16->32={tot_ad}/{tot_q} (mean_c={mean_c:.2f})", flush=True)
    return {"total_queries": tot_q, "top16_agree": tot_16, "top32_agree": tot_32, "adapt_16_32_agree": tot_ad, "expanded_to_32": tot_exp, "mean_candidates": float(mean_c)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round126_review_70ec04d",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "items_1_2_queue_integrity": run_1_2_queue_integrity(),
        "item_3_fault_matrix_reverify": run_1_2_3_fault_matrix(),
        "item_4_10k_null_sessions": run_4_10k_null_sessions(),
        "item_5_adaptive_16_to_32": run_5_adaptive_16_to_32(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
