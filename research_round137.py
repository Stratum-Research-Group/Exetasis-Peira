#!/usr/bin/env python3
"""
research_round137.py — Round 137 verification suite addressing review commit
0a246b3 (#1, #2, #3, #5):
  - #1 Critical: Migrate previously quarantined Round 135 records
        (`Round 134 -> 135 -> 136/137`), verifying next +0.30 produces 0.30
        (NEVER 0.60!) on both `legacy_neg_fid` and `legacy_empty_pid`.
  - #2 Critical: Exact FP64 committed-memory restoration preferring committed
        FP64 proposal target_json (sub-1e-6 delta 0.30 + 5e-7 preserved!).
  - #3 Critical: Valid large commits (+2e38, -2e38) replay idempotently without
        overflow; actual fresh overflow (2e38 + 2e38) rejected with zero spend.
  - #5 High: Mathematically bounded adaptive shortlist retrieval
        (|q . (x - x_hat)| <= ||x - x_hat||_2) on original, sigma=0.010, and
        near-duplicate sigma=0.003 (100k x 384, 1,000 queries each).

Writes runs_v3/research_round137/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import _init_ckpt
from research_round126 import _pack_int4, _unpack_int4
from round137_worker import UnifiedStateStoreV137, unified_staged_worker_v137

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round137"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_1_migrate_prior_quarantine() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d0 = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    for label, bad_pid, bad_fid, corrupt_row in (("r135_quarantined_neg", "p_neg", -1, 7), ("r135_quarantined_empty", "", 0, 0)):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            corrupt = np.zeros((8, 4), dtype=np.float64)
            corrupt[corrupt_row, 0] = 0.30
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(corrupt).save_state()))
            ss = UnifiedStateStoreV137(Path(stg))
            ss.put_proposal(bad_pid, "S", "hbad", bad_fid, 0, 1, x0, np.zeros(4), d0, 0.025, (8, 16, 32), (1 / 9, 2 / 9, 6 / 9), 2)
            # Simulate Round 135 having already marked it 'invalid_quarantined'
            ss.set_status(bad_pid, "invalid_quarantined")
            ss.close()
            # Valid +0.30 write on the affected row MUST repair 0.30 -> 0.00 first, then produce 0.30 (NEVER 0.60!)
            rv = unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "p_valid", corrupt_row, 1, 0, x0, d0, X, 0.8 * X, bids)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            ss = UnifiedStateStoreV137(Path(stg))
            st_bad = str(ss.get_proposal(bad_pid)[12])
            ss.close()
            ok = (rv["decision"] == "accept" and st_bad == "invalid_quarantined_repaired" and abs(float(mv.mem[corrupt_row, 0]) - 0.30) < 1e-12 and float(st._Y[corrupt_row, 0]) == float(np.float32(0.30)))
            cases[label] = {"status": st_bad, "mem": float(mv.mem[corrupt_row, 0]), "idx": float(st._Y[corrupt_row, 0]), "ok": bool(ok)}
            assert ok
    print(f"  #1 migrate prior quarantine (134->135->137) | ok=True cases={cases}", flush=True)
    return {"cases": cases, "ok": True}


def run_2_exact_fp64_restore() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        _init_ckpt(Path(ck), n_rows=8)
        Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4))).save_state()))
        # Commit 0.30 then sub-1e-6 increment +5e-7 -> exact FP64 0.3000005
        assert unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "p1", 0, 1, 0, x0, np.array([0.30, 0., 0., 0.]), X, 0.8 * X, bids)["decision"] == "accept"
        assert unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "p2", 0, 2, 1, x0, np.array([5e-7, 0., 0., 0.]), X, 0.8 * X, bids)["decision"] == "accept"
        # Corrupt row 0 with stranded invalid empty-key write (0.99)
        mv_c = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        mv_c.mem[0, 0] = 0.99
        Path(mem).write_text(json.dumps(mv_c.save_state()))
        ss = UnifiedStateStoreV137(Path(stg))
        ss.put_proposal("", "S", "hbad", 0, 0, 1, x0, np.zeros(4), np.array([0.99, 0., 0., 0.]), 0.025, (8, 16, 32), (1 / 9, 2 / 9, 6 / 9), 2)
        ss.set_status("", "invalid_quarantined")
        ss.close()
        # Trigger recovery via unrelated write on fact 1
        assert unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "p3", 1, 1, 0, x0, np.array([0.10, 0., 0., 0.]), X, 0.8 * X, bids)["decision"] == "accept"
        mv_r = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
        exp = 0.30 + 5e-7
        ok = (float(mv_r.mem[0, 0]) == exp)
        assert ok, f"got {mv_r.mem[0,0]} != {exp}"
    print(f"  #2 exact FP64 restore (sub-1e-6) | ok=True restored={mv_r.mem[0,0]:.8f} expected={exp:.8f}", flush=True)
    return {"restored_f64": float(mv_r.mem[0, 0]), "expected_f64": exp, "ok": True}


def run_3_large_boundary_replay() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, 2)]
    bids = np.repeat(np.arange(32), 2)
    x0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    for sign in (+1.0, -1.0):
        with tempfile.TemporaryDirectory() as td:
            r = Path(td)
            led, stg, pub, ck, mem = [str(r / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=4)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4))).save_state()))
            val = sign * 2e38
            d = np.array([val, 0., 0., 0.], dtype=np.float64)
            Y = np.full_like(X, val) * X[:, :1]
            r1 = unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "pl", 0, 1, 0, x0, d, X, Y, bids)
            r2 = unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "pl", 0, 1, 0, x0, d, X, Y, bids)
            # Actual fresh overflow on top of already-committed ±2e38 MUST raise ValueError
            ovf_raised = False
            try:
                unified_staged_worker_v137(led, stg, pub, ck, mem, "S", "p_ovf", 0, 2, 1, x0, d, X, Y, bids)
            except ValueError:
                ovf_raised = True
            ok = (r1["decision"] == "accept" and r2["replayed"] is True and ovf_raised)
            cases[f"sign_{int(sign):+d}"] = {"r1": r1["decision"], "r2_replayed": r2["replayed"], "fresh_overflow_raised": ovf_raised, "ok": bool(ok)}
            assert ok
    print(f"  #3 ±2e38 replay & fresh overflow | ok=True cases={cases}", flush=True)
    return {"cases": cases, "ok": True}


def run_5_exact_error_bound_adaptive_shortlist() -> Dict[str, Any]:
    N, d, n_q = 100000, 384, 1000
    rows = []
    for label, sib_sig in (("original", None), ("similar_0.010", 0.010), ("near_dup_0.003", 0.003)):
        rng = np.random.default_rng(136500 if sib_sig is None else (137500 + int(sib_sig * 10000)))
        if sib_sig is None:
            D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
            Q = _norm_rows(D[:n_q] + 0.35 * rng.normal(size=(n_q, d))).astype(np.float32)
        else:
            centers = _norm_rows(rng.normal(size=(1000, d))).astype(np.float32)
            assign = np.repeat(np.arange(1000), 100)
            D = _norm_rows(centers[assign] + sib_sig * rng.normal(size=(N, d))).astype(np.float32)
            Q = _norm_rows(centers[rng.integers(0, 1000, size=n_q)] + 0.02 * rng.normal(size=(n_q, d))).astype(np.float32)
        pk, sc = _pack_int4(D)
        Dh = _norm_rows(_unpack_int4(pk, sc)).astype(np.float32)
        # Per-vector exact residual norm bound ||x - x_hat||_2 (+tiny FP32 margin)
        err_r = np.linalg.norm(D - Dh, axis=1).astype(np.float32) + np.float32(1e-5)

        exact_win = np.argmax(Q @ D.T, axis=1)
        S_hat = Q @ Dh.T
        ord_h = np.argsort(-S_hat, axis=1)

        miss_16 = miss_64 = miss_bnd = 0
        tot_bnd_cands = 0
        for i in range(n_q):
            w = int(exact_win[i])
            r_h = ord_h[i]
            miss_16 += int(w not in r_h[:16])
            miss_64 += int(w not in r_h[:64])
            # Certified adaptive shortlist: u_j = s_hat_j + e_j >= max_k(s_hat_k - e_k)
            sh = S_hat[i]
            lb_max = float(np.max(sh - err_r))
            keep = np.flatnonzero((sh + err_r) >= lb_max)
            tot_bnd_cands += int(keep.size)
            miss_bnd += int(w not in keep)
        rec = {
            "workload": label, "n_queries": n_q,
            "fixed16_misses": miss_16, "fixed64_misses": miss_64,
            "bound_adaptive_misses": miss_bnd,
            "bound_mean_candidates": tot_bnd_cands / n_q,
            "ok": bool(miss_bnd == 0),
        }
        rows.append(rec)
        print(
            f"  #5 {label:15s} | miss@16={miss_16:3d} miss@64={miss_64:2d} "
            f"bound_miss={miss_bnd} (mean_c={tot_bnd_cands/n_q:.1f})",
            flush=True,
        )
    return {"rows": rows, "ok": all(r["ok"] for r in rows)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round137_review_0a246b3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round137_worker.py"),
        "item_1_migrate_prior_quarantine": run_1_migrate_prior_quarantine(),
        "item_2_exact_fp64_restore": run_2_exact_fp64_restore(),
        "item_3_large_boundary_replay": run_3_large_boundary_replay(),
        "item_5_exact_error_bound_adaptive_shortlist": run_5_exact_error_bound_adaptive_shortlist(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
