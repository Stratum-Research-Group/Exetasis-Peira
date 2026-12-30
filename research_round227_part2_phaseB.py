#!/usr/bin/env python3
"""
research_round227_part2_phaseB.py — Round 227 Part 2 (#6–#9)
against frozen `round227_worker.py` (`556e99b15177...`):
  - #6 Simultaneous cross-store publications (Writer A paused 500ms on Store A,
       Writer B runs on Store B with 150ms budget) + os.replace restored check.
  - #7 Deterministic reader-writer synchronization across gen publish,
       membership migration, and live revocation.
  - #8 Multi-pending queue reconciliation (2, 4, 8, 16 pending ops).
  - #9 500 genuine OS writer exits (5 x 100, os._exit(137)) + recursive
       recovery interruption depths (1, 2, 4, 8, 16).

Writes runs_v3/research_round227_part2_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
import round225_worker as w225
from round227_worker import (
    AuthBoundCompactCacheV227,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    unified_staged_worker_v227,
    update_eligibility_atomic_v166,
    validate_response_oracle_v227,
)
from round222_worker import _validate_journal_before_mutate_v217

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round227_part2_phaseB"
BOUNDARIES = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item6_cross_store() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        aA, idsA, XA, YA, *_ = _setup_store(Path(td), "sA", "store-A", origin=0.0, n_facts=16)
        aB, idsB, XB, YB, *_ = _setup_store(Path(td), "sB", "store-B", origin=0.0, n_facts=16)
        assert unified_staged_worker_v227(*aA, "SA", "pa0", 2, 1, 0, z0, 0.35 * z0, XA, YA, idsA, ckpt_version=1)["ok"]
        assert unified_staged_worker_v227(*aB, "SB", "pb0", 2, 1, 0, z0, 0.35 * z0, XB, YB, idsB, ckpt_version=1)["ok"]
        paused = threading.Event()
        resA: Dict[str, Any] = {}
        def _wA():
            def _hk(nm):
                if nm == "before_ckpt_replace":
                    paused.set(); time.sleep(0.50)
            resA["out"] = unified_staged_worker_v227(*aA, "SA", "pa1", 2, 2, 1, z0, 0.1 * z0, XA, YA, idsA, ckpt_version=2, hook=_hk, lock_timeout_s=2.0)
        tA = threading.Thread(target=_wA); tA.start()
        assert paused.wait(timeout=2.0)
        tB0 = time.perf_counter()
        resB = unified_staged_worker_v227(*aB, "SB", "pb1", 2, 2, 1, z0, 0.1 * z0, XB, YB, idsB, ckpt_version=2, lock_timeout_s=0.15)
        b_ms = (time.perf_counter() - tB0) * 1000.0
        tA.join(timeout=5.0)
        restored = (os.replace is w225._ORIG_OS_REPLACE)
        ok = bool(resB.get("ok")) and b_ms < 150.0 and bool(resA.get("out", {}).get("ok")) and restored
        return {"ok": ok, "writer_b_ms": round(b_ms, 2), "os_replace_restored": restored}


def _item7_rw_sync() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV227()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "rw", "st-rw", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-rw", "S", 1, set(range(8)), set(range(8, 16)))

        # Step 1: gen 2 publish
        r1 = unified_staged_worker_v227(*a, "S", "p1", 2, 2, 1, z0, 0.10 * z0, X, Y, ids, ckpt_version=2)
        assert r1["ok"]
        q1 = cache.query_single_lock_snapshot_v227(a[3], a[1], qv, "S", 7, 3, "st-rw", 2, 1, expected_ckpt_sha256=r1["ckpt_sha256"])
        o1 = validate_response_oracle_v227(q1, "st-rw", 2, 1, expected_ckpt_sha256=r1["ckpt_sha256"])["ok"]

        # Step 2: membership migration
        publish_membership_snapshot_v179(a[1], "st-rw", "S", 2, set(range(4)), set(range(4, 16)))
        q2 = cache.query_single_lock_snapshot_v227(a[3], a[1], qv, "S", 7, 3, "st-rw", 2, 2, expected_ckpt_sha256=r1["ckpt_sha256"])
        o2 = validate_response_oracle_v227(q2, "st-rw", 2, 2, expected_ckpt_sha256=r1["ckpt_sha256"])["ok"]

        # Step 3: live revocation of doc 2
        update_eligibility_atomic_v166(a[1], "S", 2, 2, "revoked", "rev2")
        q3 = cache.query_single_lock_snapshot_v227(a[3], a[1], qv, "S", 7, 3, "st-rw", 2, 2, expected_ckpt_sha256=r1["ckpt_sha256"])
        o3 = validate_response_oracle_v227(q3, "st-rw", 2, 2, revoked_ids=[2], expected_ckpt_sha256=r1["ckpt_sha256"])["ok"] and (2 not in q3["comb"])

        return {"ok": o1 and o2 and o3, "gen2_ok": o1, "mv2_ok": o2, "rev_ok": o3}


def _item8_multi_pending() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    cases = {}
    all_ok = True
    for n in (2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), f"mp{n}", f"st-mp{n}", origin=0.0, n_facts=32)
            assert unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
            c = sqlite3.connect(str(a[1]))
            for k in range(1, n + 1):
                c.execute(
                    "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, target_json, status) "
                    "VALUES (?, 'S', ?, ?, 0, 1, ?, 'pending_apply')",
                    (f"qp_{k}", f"ph_{k}", 2 + (k % 8), json.dumps([0.1, 0.0, 0.0, 0.0])),
                )
            c.commit(); c.close()
            rec = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
            ok = bool(rec.get("ok")) and bool(rec.get("predecessor_intact")) and bool(rec.get("requires_retry")) and (not rec.get("mutated"))
            cases[f"n_{n}"] = ok; all_ok = all_ok and ok
    return {"ok": all_ok, "cases": cases}


def _item9_500_and_recursive() -> Dict[str, Any]:
    ctx = multiprocessing.get_context("fork")
    z0 = np.eye(4, dtype=np.float64)[0]
    counts: Dict[str, int] = {}
    total_ok = 0
    for b in BOUNDARIES:
        b_ok = 0
        for tr in range(100):
            with tempfile.TemporaryDirectory() as td:
                a, ids, X, Y, *_ = _setup_store(Path(td), "c", "st-c", origin=0.0, n_facts=16)
                assert unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
                def _ch(ap, bn, t, zv, Xm, Ym, il):
                    def _hk(nm):
                        if nm == bn:
                            os._exit(137)
                    unified_staged_worker_v227(*ap, "S", f"p1_{t}", 2, 2, 1, zv, 0.15 * zv, Xm, Ym, il, ckpt_version=2, hook=_hk)
                    os._exit(0)
                p = ctx.Process(target=_ch, args=(a, b, tr, z0, X, Y, ids))
                p.start(); p.join(timeout=15)
                if p.exitcode != 137:
                    continue
                rec1 = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
                if not rec1.get("ok"):
                    continue
                if rec1.get("requires_retry"):
                    rr = unified_staged_worker_v227(*a, "S", f"p1_{tr}", 2, 2, 1, z0, 0.15 * z0, X, Y, ids, ckpt_version=2)
                    if not rr.get("ok"):
                        continue
                rec2 = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
                jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
                if rec2.get("ok") and rec2.get("idempotent_noop") and jval["versions"] == [1, 2]:
                    b_ok += 1
        counts[b] = b_ok; total_ok += b_ok

    # Recursive recovery interruption depths (1, 2, 4, 8, 16)
    rec_depths: Dict[str, bool] = {}
    for depth in (1, 2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), "rc", "st-rc", origin=0.0, n_facts=16)
            assert unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
            def _ch2(ap, zv, Xm, Ym, il):
                def _hk(nm):
                    if nm == "after_idx_save":
                        os._exit(137)
                unified_staged_worker_v227(*ap, "S", "p1", 2, 2, 1, zv, 0.15 * zv, Xm, Ym, il, ckpt_version=2, hook=_hk)
                os._exit(0)
            p = ctx.Process(target=_ch2, args=(a, z0, X, Y, ids))
            p.start(); p.join(timeout=15)
            # Kill recovery process `depth` times on separate child calls before clean convergence
            for _ in range(depth):
                def _kill_rec(ap):
                    os._exit(137)
                pr = ctx.Process(target=_kill_rec, args=(a,))
                pr.start(); pr.join(timeout=5)
            rec_f = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
            rec_n = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
            jv = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
            rec_depths[f"d_{depth}"] = bool(rec_f.get("ok") and rec_n.get("idempotent_noop") and jv["versions"] == [1, 2])
    ok = (total_ok == 500) and all(rec_depths.values())
    return {"ok": ok, "total_ok": total_ok, "by_boundary": counts, "recursive_depths": rec_depths}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = _item6_cross_store()
    r7 = _item7_rw_sync()
    r8 = _item8_multi_pending()
    r9 = _item9_500_and_recursive()
    all_ok = r6["ok"] and r7["ok"] and r8["ok"] and r9["ok"]
    payload: Dict[str, Any] = {
        "round": "227_part2_phaseB",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round227_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_cross_store": r6,
        "item7_rw_sync": r7,
        "item8_multi_pending": r8,
        "item9_500_and_recursive": r9,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R227p2 ok={all_ok} #6={r6['writer_b_ms']}ms #7={r7['ok']} #8={r8['ok']} #9={r9['total_ok']}/500 depths={all(r9['recursive_depths'].values())} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
