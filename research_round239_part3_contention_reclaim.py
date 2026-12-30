#!/usr/bin/env python3
"""
research_round239_part3_contention_reclaim.py — Round 239 Part 3 (#7 & #9)
referencing frozen `round239_worker.py` (`79cbdaece742...`):
  - #7 Mixed-deadline writer contention: races 2, 8, and 32 concurrent
       writers with mixed lock deadlines (5ms, 25ms, 100ms, 2.0s) against
       the same store & generation 1. Reconciles exact outcome counts,
       single durable owner, zero pending digests, and unified ledger parity.
  - #9 Resource reclamation: executes 2,000 lock lifetimes (1,000 successful
       + 1,000 failed timeouts) and measures open file descriptors via
       `/proc/self/fd` before and after.

Writes runs_v3/research_round239_part3_contention_reclaim/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round239_worker as w239
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round239_part3_contention_reclaim"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _count_fds() -> int:
    fd_dir = Path("/proc/self/fd")
    return len(list(fd_dir.iterdir())) if fd_dir.exists() else -1


def _race_mixed(n_writers: int) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    deadlines = (0.005, 0.025, 0.100, 2.0)
    barrier = threading.Barrier(n_writers)
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), f"mx{n_writers}", f"st-mx{n_writers}", origin=0.0, n_facts=8)
        stg_p = Path(a[1])

        def _w(i: int) -> Dict[str, Any]:
            barrier.wait()
            to = deadlines[i % len(deadlines)]
            return w239.unified_staged_worker_v239(
                *a, "S", f"mw{i}", 0, 1, 0, z0, (0.1 + 0.01 * i) * z0, X, Y, ids,
                ckpt_version=1, lock_timeout_s=to,
            )

        with ThreadPoolExecutor(max_workers=n_writers) as ex:
            outs = list(ex.map(_w, range(n_writers)))

        winners = sum(1 for r in outs if r.get("ok") is True and r.get("committed") is True)
        timeouts = sum(1 for r in outs if r.get("ok") is False and "timeout" in str(r.get("reason", "")))
        rejections = sum(1 for r in outs if r.get("ok") is False and "timeout" not in str(r.get("reason", "")))

        conn = sqlite3.connect(str(stg_p))
        try:
            sm = w239._read_store_meta_rw(conn)
        finally:
            conn.close()
        db_ver = int(sm["ckpt_version"]) if "ckpt_version" in sm else -1
        la = json.loads(sm.get("op_ledger_json", "{}"))
        lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        pend = json.loads(sm.get("pending_op_digests_json", "{}"))
        ok = bool(
            winners == 1
            and (winners + timeouts + rejections) == n_writers
            and db_ver == 1
            and la == lb
            and len(la) == 1
            and len(pend) == 0
        )
        return {
            "n_writers": n_writers,
            "winners": winners,
            "timeouts": timeouts,
            "rejections": rejections,
            "db_version": db_ver,
            "ledgers_match": (la == lb and len(la) == 1),
            "pending_remaining": len(pend),
            "ok": ok,
        }


def _reclaim_test(n_each: int = 1000) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "idx.npz"
        ck_p.write_bytes(b"ckpt")
        fd_before = _count_fds()
        ok_cnt = 0
        to_cnt = 0
        for _ in range(n_each):
            cm = w239.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic() + 0.5, budget_ms=500.0)
            cm.__enter__()
            cm.__exit__(None, None, None)
            ok_cnt += 1

        # Hold lock in background thread for 1,000 failed timeouts
        held = threading.Event()
        release = threading.Event()
        def _holder() -> None:
            cm_h = w239.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic() + 10.0, budget_ms=10000.0)
            cm_h.__enter__()
            held.set()
            release.wait(timeout=10.0)
            cm_h.__exit__(None, None, None)
        ht = threading.Thread(target=_holder, daemon=True)
        ht.start()
        held.wait(timeout=2.0)
        try:
            for _ in range(n_each):
                cm_f = w239.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic(), budget_ms=0.0)
                try:
                    cm_f.__enter__()
                    cm_f.__exit__(None, None, None)
                except TimeoutError:
                    to_cnt += 1
        finally:
            release.set()
            ht.join(timeout=2.0)

        fd_after = _count_fds()
        fd_delta = fd_after - fd_before
        return {
            "successful_locks": ok_cnt,
            "failed_timeouts": to_cnt,
            "fd_before": fd_before,
            "fd_after": fd_after,
            "fd_delta": fd_delta,
            "ok": bool(ok_cnt == n_each and to_cnt == n_each and fd_delta <= 2),
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    races = [_race_mixed(n) for n in (2, 8, 32)]
    reclaim = _reclaim_test(1000)
    all_ok = bool(all(r["ok"] for r in races) and reclaim["ok"])

    payload: Dict[str, Any] = {
        "round": "239_part3_contention_reclaim",
        "commit": _git_head(),
        "review_commit": "f41b639",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round239_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "mixed_deadline_races": races,
        "resource_reclamation": reclaim,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in races:
        print(f"[#7 n={r['n_writers']:>2d}] ok={r['ok']} win={r['winners']} to={r['timeouts']} rej={r['rejections']} pend={r['pending_remaining']}")
    print(f"[#9 reclaim] ok={reclaim['ok']} ok_locks={reclaim['successful_locks']} to={reclaim['failed_timeouts']} fd_before={reclaim['fd_before']} fd_after={reclaim['fd_after']} delta={reclaim['fd_delta']}")
    print(f"R239p3 ok={all_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
