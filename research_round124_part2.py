#!/usr/bin/env python3
"""
research_round124_part2.py — Completes remaining Round 124 items (#4, #7, #8)
from review commit 22d6629:
  - #4 Critical: Null-risk validation through the ACTUAL unified resumable
        verify_probe_only_interval_bound(..., return_state=True) path across
        stationary, missing-direction (must be 0% accept!), and repeated-cap
        continuation conditions.
  - #7 High: Streamed INT4 top-{8, 16, 32} shortlist + FP32 reranking at
        N=100,000, d=384 (50 queries) with tracemalloc peak measurement.
  - #8 High: Full lifecycle parity (read-only, uninterrupted, interrupted)
        combining crash-after-memory, overtaking v2, stale v1b reject,
        missing-direction defer, cap=1->1 resume, 100 subsequent writes, and
        historical replay of d0:v1 returning original version=1.

Writes runs_v3/research_round124_part2/results.json and MANIFEST.sha256.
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
from research_round124 import _init_ckpt, _worker_v124

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round124_part2"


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


def run_4_resumable_null_risk() -> Dict[str, Any]:
    rng = np.random.default_rng(124400)
    sizes = np.array([1, 2, 3, 4, 8, 16, 32])
    ids = np.arange(7).repeat(sizes)
    X = np.linalg.qr(rng.normal(size=(7, 2)))[0]
    X_rows = X[ids]
    x = np.array([1.0, 0.0], dtype=np.float64)
    m = np.zeros(1, dtype=np.float64)
    d = np.array([0.3], dtype=np.float64)
    sd = 0.04 * np.sqrt(0.25 + 0.75 / sizes)
    alphas = [0.05 / (j * (j + 1)) for j in range(1, 11)]
    out: Dict[str, Any] = {}

    for cond, n_sess in (("stationary", 2000), ("repeated_caps", 2000)):
        hits = defers = 0
        for _ in range(n_sess):
            any_acc = False
            for a in alphas:
                yb = 0.15 * X[:, 0] + sd * rng.normal(size=7)
                if cond == "repeated_caps":
                    dec, _, _, _, st = verify_probe_only_interval_bound(
                        x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=2,
                        tight_bound=True, two_sided_bound=True, return_state=True,
                    )
                    if dec == "defer" and st is not None:
                        defers += 1
                        dec, _, _, _, _ = verify_probe_only_interval_bound(
                            x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=200,
                            tight_bound=True, two_sided_bound=True, state=st, return_state=True,
                        )
                else:
                    dec, _, _, _, _ = verify_probe_only_interval_bound(
                        x, m, d, X_rows, yb[ids, None], ids, alpha=a, max_evals=200,
                        tight_bound=True, two_sided_bound=True, return_state=True,
                    )
                if dec == "accept":
                    any_acc = True
                elif dec == "defer":
                    defers += 1
            hits += int(any_acc)
        u95 = _upper95(hits, n_sess)
        out[cond] = {"false_sessions": hits, "n_sessions": n_sess, "fwer": hits / n_sess, "upper95": u95, "defers": defers, "within_budget": bool(u95 <= 0.05)}
        print(f"  #4 {cond:14s} | false={hits}/{n_sess} ({hits/n_sess:.4f}) upper95={u95:.4f} defers={defers}", flush=True)

    # Missing-direction condition: MUST have 0 false accepts and 100% defer!
    Xm = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Xm[:, 3] = 0.0
    idsm = np.repeat(np.arange(8), 2)
    m_acc = 0
    m_def = 0
    for _ in range(1000):
        dec, _, _, _, _ = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 1.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            Xm, 0.8 * Xm, idsm, alpha=0.025, two_sided_bound=True, return_state=True,
        )
        m_acc += int(dec == "accept")
        m_def += int(dec == "defer")
    out["missing_direction"] = {"n_trials": 1000, "accepts": m_acc, "defers": m_def, "ok": bool(m_acc == 0 and m_def == 1000)}
    print(f"  #4 missing_dir    | accepts={m_acc}/1000 defers={m_def}/1000 ok={out['missing_direction']['ok']}", flush=True)
    return out


def run_7_100k_streamed_rerank() -> Dict[str, Any]:
    rng = np.random.default_rng(124700)
    N, d, n_q, chunk = 100000, 384, 50, 4096
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
    pk, sc = _pack_int4(D)
    fp32_top1 = np.argmax(Q @ D.T, axis=1)

    tracemalloc.start()
    t0 = time.perf_counter()
    top_k_max = 32
    cur_sc = np.full((n_q, top_k_max), -1e9, dtype=np.float32)
    cur_id = np.full((n_q, top_k_max), -1, dtype=np.int64)
    for start in range(0, N, chunk):
        end = min(N, start + chunk)
        blk = _norm_rows(_unpack_int4(pk[start:end], sc[start:end])).astype(np.float32)
        scs = Q @ blk.T
        k_loc = min(top_k_max, end - start)
        part = np.argpartition(-scs, k_loc - 1, axis=1)[:, :k_loc]
        psc = np.take_along_axis(scs, part, axis=1)
        pid = start + part
        all_sc = np.hstack([cur_sc, psc])
        all_id = np.hstack([cur_id, pid])
        keep = np.argpartition(-all_sc, top_k_max - 1, axis=1)[:, :top_k_max]
        cur_sc = np.take_along_axis(all_sc, keep, axis=1)
        cur_id = np.take_along_axis(all_id, keep, axis=1)
    ord_final = np.argsort(-cur_sc, axis=1)
    cand_ids = np.take_along_axis(cur_id, ord_final, axis=1)
    scan_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_extra = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rr: Dict[str, Any] = {}
    for K in (8, 16, 32):
        t1 = time.perf_counter()
        agree = 0
        for i in range(n_q):
            c = cand_ids[i, :K]
            win = int(c[int(np.argmax(D[c] @ Q[i]))])
            agree += int(win == fp32_top1[i])
        rr[f"top{K}"] = {"agree": agree, "agree_frac": agree / n_q, "rerank_ms": float((time.perf_counter() - t1) * 1000.0)}
    print(f"  #7 100k streamed | scan={scan_ms:.1f}ms extra_peak={peak_extra/1e6:.1f}MB | @8={rr['top8']['agree']}/50 @16={rr['top16']['agree']}/50 @32={rr['top32']['agree']}/50", flush=True)
    return {
        "N": N, "d": d, "n_queries": n_q, "chunk": chunk,
        "packed_int4_bytes": int(pk.nbytes + sc.nbytes),
        "traced_extra_peak_bytes": int(peak_extra),
        "scan_ms": float(scan_ms),
        "rerank": rr,
    }


def run_8_full_lifecycle() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    Xm = X.copy(); Xm[:, 3] = 0.0
    bids = np.repeat(np.arange(8), 2).tolist()
    q0, q1 = [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ); env["PYTHONPATH"] = str(REPO_ROOT)

    def _run(mode: str) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ckpt, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ckpt), n_rows=105)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((105, 4), dtype=np.float64)).save_state()))
            if mode == "read_only":
                st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                return {"ver": int(st._version), "f0": float(st._Y[0, 0]), "f1": float(st._Y[1, 1]), "jnl_n": 0}
            a1 = (led, dec, pub, ckpt, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            if mode == "interrupted":
                code = f"""
import os, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith('mem.json'): os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
                assert subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode == 73
            else:
                _worker_v124(*a1)
            # Overtaking f0:v2 must drain f0:v1 first
            _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            # Stale f0:v1b rejected
            r_stale = _worker_v124(led, dec, pub, ckpt, mem, "S", "f0:v1b", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            # Missing-direction deferred (no publication)
            r_amb = _worker_v124(led, dec, pub, ckpt, mem, "S", "amb:v1", 104, 1, q0, Xm.tolist(), (0.8 * Xm).tolist(), bids, [1., 0., 0., 1.])
            # Resumable f1:v1 (cap=1 -> cap=1)
            r_d1 = _worker_v124(led, dec, pub, ckpt, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1, max_evals=1)
            r_d2 = _worker_v124(led, dec, pub, ckpt, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1, max_evals=1)
            # 100 subsequent writes on rows 2..101
            for i in range(2, 102):
                qv = [0., 0., 0., 0.]; qv[i % 4] = 1.0
                _worker_v124(led, dec, pub, ckpt, mem, "S", f"w{i}:v1", i, 1, qv, X.tolist(), Y.tolist(), bids, qv)
            # Historical replay of f0:v1 MUST still return version=1
            r_rep = _worker_v124(*a1)
            st = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl_n = len(PublicationJournal(pub, session_id="S").list_records())
            return {
                "ver": int(st._version), "f0": float(st._Y[0, 0]), "f1": float(st._Y[1, 1]),
                "mem0": float(mv.mem[0, 0]), "mem1": float(mv.mem[1, 1]), "jnl_n": jnl_n,
                "stale": r_stale["decision"], "amb": r_amb["decision"],
                "d1": r_d1["decision"], "d2": r_d2["decision"], "replay_v1_ver": int(r_rep["version"]),
            }

    ro = _run("read_only")
    un = _run("uninterrupted")
    it = _run("interrupted")
    parity = (un == it)
    print(f"  #8 full lifecycle | parity={parity} ver={un['ver']} jnl={un['jnl_n']} replay_v1={un['replay_v1_ver']} amb={un['amb']}", flush=True)
    return {"read_only": ro, "uninterrupted": un, "interrupted": it, "exact_parity": bool(parity)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round124_part2_review_22d6629",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_resumable_null_risk": run_4_resumable_null_risk(),
        "item_7_100k_streamed_rerank": run_7_100k_streamed_rerank(),
        "item_8_full_lifecycle": run_8_full_lifecycle(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
