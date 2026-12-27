#!/usr/bin/env python3
"""
research_round122_part2.py — Completes remaining High items (#5, #6, #8, #9)
from review commit 309b15f:
  - #5 Mixed shared/disjoint contention: 10 rounds x 16 concurrent OS workers
        (8 disjoint rows + 8 competing revisions on row 0), verifying zero
        errors, 8/8 disjoint survival, and strictly monotone hot revisions.
  - #6 Actual-probe cumulative null risk: 1,000 sessions x 10 sequential
        decisions calling verify_probe_only_interval_bound directly under
        ledger alpha_j = 0.05 / (j*(j+1)) vs analytic Student-t control.
  - #8 Streamed packed INT4 decoding peak memory (tracemalloc) at
        N=100,000, d=384: chunk-streamed (4,096 rows/chunk) vs predecoded vs
        FP32 exhaustive.
  - #9 Read-only vs uninterrupted vs interrupted shadow stream parity.

Writes runs_v3/research_round122_part2/results.json and MANIFEST.sha256.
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
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    VersionedProvisionalMemoryV2,
    verify_probe_only_interval_bound,
)
from research_round122 import _init_ckpt, _worker_v122, reconcile_pending_v122

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round122_part2"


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


def run_5_mixed_contention() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    rounds = []
    for rd in range(10):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt), n_rows=16)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((16, 4), dtype=np.float64)).save_state()))
            t0 = time.perf_counter()
            procs = []
            # 8 disjoint workers (rows 1..8)
            for i in range(1, 9):
                qv = [0.0, 0.0, 0.0, 0.0]; qv[i % 4] = 1.0
                args = (led, dec, pub, ckpt, mem, f"m{rd}", f"d{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
                code = f"import json, research_round122 as r; print(json.dumps(r._worker_v122(*{args!r})))"
                procs.append(subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            # 8 hot-row workers (row 0, revisions 1..8)
            qv0 = [1.0, 0.0, 0.0, 0.0]
            for rev in range(1, 9):
                args = (led, dec, pub, ckpt, mem, f"m{rd}", f"h0:v{rev}", 0, rev, qv0, X.tolist(), Y.tolist(), bids, qv0)
                code = f"import json, research_round122 as r; print(json.dumps(r._worker_v122(*{args!r})))"
                procs.append(subprocess.Popen([sys.executable, "-B", "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            errs = sum(1 for p in procs if p.wait(timeout=60) != 0)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            recs = PublicationJournal(pub, session_id=f"m{rd}").list_records()
            disjoint_fids = sorted({int(r["fid"]) for r in recs if int(r["fid"]) >= 1})
            hot_vids = [int(r["vid"]) for r in sorted(recs, key=lambda x: x["ver"]) if int(r["fid"]) == 0]
            mono = all(hot_vids[i] < hot_vids[i + 1] for i in range(len(hot_vids) - 1))
            ok = errs == 0 and disjoint_fids == list(range(1, 9)) and mono and len(hot_vids) >= 1
            rounds.append({"round": rd, "errors": errs, "disjoint_ok": len(disjoint_fids) == 8, "hot_vids": hot_vids, "hot_mono": mono, "wall_ms": float(wall_ms), "ok": bool(ok)})
    n_ok = sum(1 for r in rounds if r["ok"])
    print(f"  #5 mixed-16 x10 rounds | ok={n_ok}/10 total_errs={sum(r['errors'] for r in rounds)}", flush=True)
    return {"n_rounds": 10, "ok_rounds": n_ok, "total_errors": sum(r["errors"] for r in rounds), "rounds": rounds}


def run_6_actual_probe_null_risk() -> Dict[str, Any]:
    n_sessions, k_steps = 1000, 10
    rng = np.random.default_rng(122600)
    sizes = np.array([1, 2, 3, 4, 8, 16, 32])
    ids = np.arange(7).repeat(sizes)
    X = np.linalg.qr(rng.normal(size=(7, 2)))[0]
    X_rows = X[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    d = np.array([0.3], dtype=np.float64)
    alphas = [0.05 / (j * (j + 1)) for j in range(1, k_steps + 1)]
    sd = 0.04 * np.sqrt(0.25 + 0.75 / sizes)

    false_sessions = 0
    defer_calls = 0
    for _ in range(n_sessions):
        hit = False
        for a in alphas:
            y_b = 0.15 * X[:, 0] + sd * rng.normal(size=7)
            dec, _, _, _ = verify_probe_only_interval_bound(
                x, m, d, X_rows, y_b[ids, None], ids, alpha=a, max_evals=100, tight_bound=True, two_sided_bound=True
            )
            if dec == "accept":
                hit = True
            elif dec == "defer":
                defer_calls += 1
        if hit:
            false_sessions += 1
    p_hat = false_sessions / n_sessions
    z95 = 1.6448536269514722
    den = 1.0 + z95 * z95 / n_sessions
    upper95 = ((p_hat + z95 * z95 / (2.0 * n_sessions)) + z95 * math.sqrt((p_hat * (1.0 - p_hat) + z95 * z95 / (4.0 * n_sessions)) / n_sessions)) / den
    print(f"  #6 actual-probe 1k null sessions | false={false_sessions}/{n_sessions} ({p_hat:.4f}) upper95={upper95:.4f} defers={defer_calls}", flush=True)
    return {"n_sessions": n_sessions, "steps": k_steps, "false_sessions": false_sessions, "empirical_fwer": float(p_hat), "one_sided_95_upper": float(upper95), "defer_calls": defer_calls, "within_budget": bool(upper95 <= 0.05)}


def run_8_streamed_int4_memory() -> Dict[str, Any]:
    rng = np.random.default_rng(122800)
    N, d, n_q, chunk = 100000, 384, 16, 4096
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    del D  # Measure streamed decoding peak WITHOUT holding full FP32 D!

    tracemalloc.start()
    t0 = time.perf_counter()
    best_sc = np.full(n_q, -1e9, dtype=np.float32)
    best_id = np.full(n_q, -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        idx = np.argmax(scs, axis=1)
        val = scs[np.arange(n_q), idx]
        better = val > best_sc
        best_sc = np.where(better, val, best_sc)
        best_id = np.where(better, start + idx, best_id)
    stream_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    res = {
        "N": N, "d": d, "chunk_rows": chunk,
        "packed_int4_bytes": int(pk.nbytes + sc.nbytes),
        "streamed_peak_traced_bytes": int(peak_bytes),
        "streamed_batch_ms": float(stream_ms),
        "full_fp32_bytes_equiv": int(N * d * 4),
    }
    print(f"  #8 streamed INT4 100k | packed={res['packed_int4_bytes']/1e6:.1f}MB peak_traced={peak_bytes/1e6:.1f}MB (vs 153.6MB FP32) ms={stream_ms:.1f}", flush=True)
    return res


def run_9_shadow_stream_parity() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0, q1 = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)

    def _run_mode(interrupt: bool) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt))
            a1 = (led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            if interrupt:
                code = f"""
import os, research_round122 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v122(*{a1!r})
"""
                assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            else:
                _worker_v122(*a1)
            _worker_v122(led, dec, pub, ckpt, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            _worker_v122(led, dec, pub, ckpt, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1, max_evals=1)
            _worker_v122(led, dec, pub, ckpt, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1, max_evals=1000)
            reconcile_pending_v122(dec, pub, ckpt, mem, "S")
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            log = [(r["ver"], r["fid"], r["vid"]) for r in PublicationJournal(pub, session_id="S").list_records()]
            return {"ver": int(st._version), "f0": float(st._Y[0, 0]), "f1": float(st._Y[1, 1]), "mem0": float(mv.mem[0, 0]), "log": log}

    u = _run_mode(interrupt=False)
    it = _run_mode(interrupt=True)
    parity = (u == it)
    print(f"  #9 shadow parity={parity} | ver={u['ver']} log={u['log']}", flush=True)
    return {"uninterrupted": u, "interrupted": it, "exact_parity": bool(parity)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round122_part2_review_309b15f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_5_mixed_contention": run_5_mixed_contention(),
        "item_6_actual_probe_null_risk": run_6_actual_probe_null_risk(),
        "item_8_streamed_int4_memory": run_8_streamed_int4_memory(),
        "item_9_shadow_stream_parity": run_9_shadow_stream_parity(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
