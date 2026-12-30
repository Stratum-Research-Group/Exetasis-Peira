#!/usr/bin/env python3
"""
research_round238_phaseA.py — Round 238 Phase A (#1, #2 from review 6dd414f)
referencing frozen `round238_worker.py`.
Verifies:
  1. #1 Real SQLite competing write lock contention with 25ms budget:
        - Holds a genuine `BEGIN IMMEDIATE` transaction in a separate
          SQLite connection.
        - Calls `reconcile_and_isolate_receipts_v238(..., lock_timeout_s=0.025)`
          and requires structured `ok=False, reason='sqlite_lock_timeout'`
          (NO uncaught OperationalError!) with elapsed < 100ms!
  2. #1/#2 Real SQLite contention during `recover_and_reconcile_v238` with
        100ms budget on an already-clean store (`idempotent_noop=True`):
        - Requires structured `ok=False, reason='sqlite_lock_timeout',
          mutated=False, outcome='unchanged'` (never `mutated=True`!).
  3. Clean uncontended recovery leaves both ledgers identical.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round238_worker as w238
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round238_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "r238", "st-r238", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        r1 = w238.unified_staged_worker_v238(*a, "S", "g1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r1["ok"] is True

        # Hold a genuine competing SQLite write transaction!
        holder = sqlite3.connect(str(stg_p), isolation_level=None)
        holder.execute("BEGIN IMMEDIATE")
        holder.execute("UPDATE store_meta SET value=value WHERE key='ckpt_version'")
        try:
            # #1: 25ms budget against genuine SQLite lock
            t1 = time.perf_counter()
            r25 = w238.reconcile_and_isolate_receipts_v238(stg_p, ck_p=ck_p, lock_timeout_s=0.025)
            ms25 = (time.perf_counter() - t1) * 1000.0

            # #1/#2: 100ms budget recovery on clean store (idempotent_noop=True)
            t2 = time.perf_counter()
            r100 = w238.recover_and_reconcile_v238(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=0.100)
            ms100 = (time.perf_counter() - t2) * 1000.0
        finally:
            holder.execute("ROLLBACK")
            holder.close()

        # Uncontended recovery succeeds & keeps ledgers synchronized
        r_clean = w238.recover_and_reconcile_v238(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)

    fix1_25_ok = bool(r25.get("ok") is False and r25.get("reason") == "sqlite_lock_timeout" and ms25 < 100.0)
    fix2_100_ok = bool(
        r100.get("ok") is False
        and r100.get("reason") == "sqlite_lock_timeout"
        and r100.get("mutated") is False
        and r100.get("outcome") == "unchanged"
        and ms100 < 250.0
    )
    clean_ok = bool(r_clean.get("ok") is True and r_clean.get("ledger_sync", {}).get("ok") is True)
    all_ok = bool(fix1_25_ok and fix2_100_ok and clean_ok)

    payload: Dict[str, Any] = {
        "round": "238_phaseA",
        "commit": _git_head(),
        "review_commit": "6dd414f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round238_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "sqlite_25ms": {"ok": r25.get("ok"), "reason": r25.get("reason"), "elapsed_ms": round(ms25, 2), "pass": fix1_25_ok},
        "recovery_100ms_noop": {
            "ok": r100.get("ok"),
            "reason": r100.get("reason"),
            "mutated": r100.get("mutated"),
            "outcome": r100.get("outcome"),
            "elapsed_ms": round(ms100, 2),
            "pass": fix2_100_ok,
        },
        "clean_recovery_ok": clean_ok,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R238 PhaseA ok={all_ok} 25ms={ms25:.1f}ms({r25.get('reason')}) 100ms={ms100:.1f}ms(mut={r100.get('mutated')},out={r100.get('outcome')}) clean={clean_ok}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
