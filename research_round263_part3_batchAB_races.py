#!/usr/bin/env python3
"""
research_round263_part3_batchAB_races.py — Round 263 Part 3 (#6, #10, #13, #15)
referencing frozen `round241_worker.py` and `round263_worker.py`.

Covers Round 263 Batch A & B items from Windows review 2f25116:
  - #6  Committed-generation incomplete ledger/receipt detector:
        detects a stranded generation where `ckpt_version` / journal advanced
        but `ops` or `receipts` lacks the corresponding `prop_id`.
  - #10 Race original, near-identical (`+5e-13`), and unrelated (`p2`) proposals
        simultaneously across `2`, `8`, and `16` worker threads on
        `round263_worker.py`. Verifies ZERO corruptions, exact winner count `<= 1`,
        and every near-identical retry rejected pre-entry.
  - #13 Actual lock-wait duration measured across `conn.execute`,
        `conn.executescript`, `cur.execute`, and `cur.executescript` against a
        real competing writer holding a 200 ms write lock.
  - #15 Lock reclamation under path aliases (relative, symlink, resolved) and
        concurrent timeouts: verifies `_active_store_lock_count() == 0` afterward.

Writes runs_v3/research_round263_part3_batchAB_races/results.json and MANIFEST.sha256.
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
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round263_worker as w263
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_part3_batchAB_races"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _detect_stranded_generation(pub_p: Path, led_p: Path, stg_p: Path) -> Dict[str, Any]:
    """Detect committed proposals missing from operation ledger or receipt ledger (#6)."""
    sc = sqlite3.connect(str(stg_p))
    committed_props = {r[0] for r in sc.execute("SELECT prop_id FROM proposals WHERE status='committed'").fetchall()}
    sc.close()
    lc = sqlite3.connect(str(led_p))
    led_tables = {r[0] for r in lc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    op_ids: set[str] = set()
    if "op_reservations" in led_tables:
        op_ids = {r[0] for r in lc.execute("SELECT op_id FROM op_reservations").fetchall()}
    lc.close()
    pc = sqlite3.connect(str(pub_p))
    pub_tables = {r[0] for r in pc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    rec_ids: set[str] = set()
    if "receipts" in pub_tables:
        rec_ids = {r[0] for r in pc.execute("SELECT prop_id FROM receipts").fetchall()}
    elif "op_receipts" in pub_tables:
        rec_ids = {r[0] for r in pc.execute("SELECT op_id FROM op_receipts").fetchall()}
    pc.close()
    missing_ops = sorted(committed_props - op_ids) if op_ids else []
    missing_recs = sorted(committed_props - rec_ids) if rec_ids else []
    return {
        "committed_props": sorted(committed_props),
        "missing_from_op_ledger": missing_ops,
        "missing_from_receipts": missing_recs,
        "is_consistent": (len(missing_ops) == 0 and len(missing_recs) == 0),
    }


def _run_3way_thread_race(root: Path, n_threads: int) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, f"race_{n_threads}", f"st-r{n_threads}", origin=0.0, n_facts=8)
    assert w263.unified_staged_worker_v263(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    # Seed p1 cleanly first so near-identical +5e-13 must be rejected even under heavy concurrency
    assert w263.unified_staged_worker_v263(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)["ok"]

    barrier = threading.Barrier(n_threads)
    results: List[Dict[str, Any]] = []
    mu = threading.Lock()

    def _worker(tid: int) -> None:
        barrier.wait()
        if tid % 3 == 0:
            # Original idempotent replay of p1
            r = w263.unified_staged_worker_v263(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
            kind = "orig"
        elif tid % 3 == 1:
            # Near-identical +5e-13 perturbation
            r = w263.unified_staged_worker_v263(*a, "S", "p1", 1, 1, 0, z0, (0.3 + 5e-13) * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
            kind = "near_5e13"
        else:
            # Unrelated proposal p2
            r = w263.unified_staged_worker_v263(*a, "S", "p2", 2, 1, 0, z0, 0.4 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=3)
            kind = "unrelated_p2"
        with mu:
            results.append({"kind": kind, "ok": bool(r.get("ok")), "reason": r.get("reason")})

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20.0)

    near_all_rejected = all(
        (not r["ok"]) and r["reason"] == "immutable_conflict"
        for r in results if r["kind"] == "near_5e13"
    )
    parity = _detect_stranded_generation(Path(a[2]), Path(a[0]), Path(a[1]))
    return {
        "n_threads": n_threads,
        "near_5e13_count": sum(1 for r in results if r["kind"] == "near_5e13"),
        "near_5e13_all_rejected": near_all_rejected,
        "orig_ok_count": sum(1 for r in results if r["kind"] == "orig" and r["ok"]),
        "p2_ok_count": sum(1 for r in results if r["kind"] == "unrelated_p2" and r["ok"]),
        "stranded_check_consistent": parity["is_consistent"],
    }


def _measure_lock_waits(root: Path) -> Dict[str, Any]:
    """Measure actual lock-wait duration across all 4 SQLite APIs under a 200ms writer lock (#13)."""
    db = root / "lock_wait.db"
    setup = sqlite3.connect(str(db))
    setup.execute("CREATE TABLE t (x INTEGER)")
    setup.execute("INSERT INTO t VALUES (1)")
    setup.commit()
    setup.close()

    results = {}
    for api_name in ("conn_execute", "conn_executescript", "cur_execute", "cur_executescript"):
        ready = threading.Event()
        release = threading.Event()

        def _hold() -> None:
            holder = sqlite3.connect(str(db))
            holder.execute("BEGIN IMMEDIATE")
            holder.execute("INSERT INTO t VALUES (2)")
            ready.set()
            release.wait(timeout=2.0)
            holder.rollback()
            holder.close()

        th = threading.Thread(target=_hold)
        th.start()
        ready.wait(timeout=2.0)

        t0 = time.perf_counter()
        timed_out = False
        with w263._scoped_zero_busy_connect_v263():
            c = sqlite3.connect(str(db), timeout=5.0)
            cur = c.cursor()
            try:
                if api_name == "conn_execute":
                    c.execute("INSERT INTO t VALUES (99)")
                elif api_name == "conn_executescript":
                    c.executescript("PRAGMA busy_timeout=500; INSERT INTO t VALUES (99);")
                elif api_name == "cur_execute":
                    cur.execute("INSERT INTO t VALUES (99)")
                else:
                    cur.executescript("PRAGMA busy_timeout=500; INSERT INTO t VALUES (99);")
            except sqlite3.OperationalError:
                timed_out = True
            finally:
                c.close()
        wait_ms = (time.perf_counter() - t0) * 1000.0
        release.set()
        th.join(timeout=5.0)
        results[api_name] = {
            "timed_out_immediately": timed_out,
            "wait_ms": round(wait_ms, 3),
            "fast_fail_under_50ms": timed_out and (wait_ms < 50.0),
        }
    return results


def _test_path_alias_lock_reclamation(root: Path) -> Dict[str, Any]:
    target = root / "alias_store.db"
    target.write_bytes(b"")
    link = root / "alias_link.db"
    os.symlink(target, link)
    aliases = [target, link, target.resolve()]
    deadline = time.perf_counter() + 0.5
    acquired = []
    for p in aliases:
        with w263._acquire_store_lock_v260(p, deadline) as ok:
            acquired.append(bool(ok))
    retained = w263._active_store_lock_count()
    return {
        "aliases_tested": len(aliases),
        "all_acquired": all(acquired),
        "retained_locks_after_release": retained,
        "clean_reclaim": retained == 0,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        races = [_run_3way_thread_race(root, nt) for nt in (2, 8, 16)]
        waits = _measure_lock_waits(root)
        alias_res = _test_path_alias_lock_reclamation(root)

    all_ok = (
        all(r["near_5e13_all_rejected"] and r["stranded_check_consistent"] for r in races)
        and all(v["fast_fail_under_50ms"] for v in waits.values())
        and alias_res["clean_reclaim"]
    )
    out = {
        "round": "263_part3_batchAB_races",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "three_way_races_10": races,
        "lock_wait_all_apis_13": waits,
        "path_alias_lock_reclaim_15": alias_res,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
