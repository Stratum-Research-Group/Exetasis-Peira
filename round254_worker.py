#!/usr/bin/env python3
"""
round254_worker.py — Round 254 versioned worker (item #6 from review 2844ff1).
Leaves frozen `round241_worker.py` (`11382e622462...`) completely untouched.

Enforces a single monotonic remaining-time budget across SQLite `BEGIN IMMEDIATE`,
statement execution, and `COMMIT` retries using `timeout=0.0`, `PRAGMA busy_timeout=0`,
and bounded `min(0.002, remaining)` sleeps (eliminating `busy_timeout` overshoot).
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, TypeVar

from round241_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _read_store_meta_rw,
    publish_membership_snapshot_v179,
    reconcile_and_isolate_receipts_v241,
    recover_and_reconcile_v241,
    unified_staged_worker_v241,
    update_eligibility_atomic_v166,
)

T = TypeVar("T")


def _is_lock_err(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return ("locked" in msg) or ("busy" in msg)


def bounded_sqlite_tx_v254(
    db_p: Path,
    deadline: float,
    fn: Callable[[sqlite3.Connection], T],
    poll_s: float = 0.002,
) -> Dict[str, Any]:
    """Execute `fn(conn)` inside a single monotonic-deadline bounded IMMEDIATE tx.

    Uses `timeout=0.0` + `PRAGMA busy_timeout=0` so SQLite never sleeps past
    `deadline`. Retries both `BEGIN IMMEDIATE` and `COMMIT` until `deadline`.
    """
    t_start = time.monotonic()
    conn = sqlite3.connect(str(db_p), timeout=0.0, isolation_level=None)
    in_tx = False
    result: Any = None
    ran_fn = False
    try:
        conn.execute("PRAGMA busy_timeout=0")
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                if in_tx:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "committed": False,
                    "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 3),
                }
            try:
                if not in_tx:
                    conn.execute("BEGIN IMMEDIATE")
                    in_tx = True
                if not ran_fn:
                    result = fn(conn)
                    ran_fn = True
                conn.execute("COMMIT")
                in_tx = False
                return {
                    "ok": True,
                    "reason": "committed",
                    "committed": True,
                    "result": result,
                    "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 3),
                }
            except sqlite3.OperationalError as exc:
                if not _is_lock_err(exc):
                    if in_tx:
                        try:
                            conn.execute("ROLLBACK")
                        except Exception:
                            pass
                    raise
                rem_after = deadline - time.monotonic()
                if rem_after <= 0.0:
                    if in_tx:
                        try:
                            conn.execute("ROLLBACK")
                        except Exception:
                            pass
                    return {
                        "ok": False,
                        "reason": "sqlite_lock_timeout",
                        "committed": False,
                        "elapsed_ms": round((time.monotonic() - t_start) * 1000.0, 3),
                    }
                time.sleep(min(poll_s, rem_after))
    finally:
        if in_tx:
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
        conn.close()


def _probe_db_write_admission_v254(db_p: Path, deadline: float) -> Dict[str, Any]:
    """Non-mutating IMMEDIATE lock admission probe bounded strictly by `deadline`."""
    if not db_p.exists():
        return {"ok": True, "reason": "not_created"}
    t_start = time.monotonic()
    conn = sqlite3.connect(str(db_p), timeout=0.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=0")
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return {"ok": False, "reason": "sqlite_lock_timeout", "elapsed_ms": (time.monotonic() - t_start) * 1000.0}
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("ROLLBACK")
                return {"ok": True, "reason": "admitted", "elapsed_ms": (time.monotonic() - t_start) * 1000.0}
            except sqlite3.OperationalError as exc:
                if not _is_lock_err(exc):
                    raise
                rem_after = deadline - time.monotonic()
                if rem_after <= 0.0:
                    return {"ok": False, "reason": "sqlite_lock_timeout", "elapsed_ms": (time.monotonic() - t_start) * 1000.0}
                time.sleep(min(0.002, rem_after))
    finally:
        conn.close()


def unified_staged_worker_v254(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Deadline-hardened wrapper around frozen `unified_staged_worker_v241`."""
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    for idx in (0, 1, 2):
        if len(args) > idx:
            adm = _probe_db_write_admission_v254(Path(args[idx]), deadline)
            if not adm["ok"]:
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "committed": False,
                    "mutated": False,
                    "outcome": "timeout_before_mutation",
                }
    rem_s = max(0.0, deadline - time.monotonic())
    if rem_s <= 0.0:
        return {
            "ok": False,
            "reason": "sqlite_lock_timeout",
            "committed": False,
            "mutated": False,
            "outcome": "timeout_before_mutation",
        }
    return unified_staged_worker_v241(
        *args, lock_timeout_s=rem_s, ckpt_version=ckpt_version, **kwargs
    )
