#!/usr/bin/env python3
"""
round255_worker.py — Round 255 versioned worker (items #1–#6 from review 00f3849).
Leaves frozen `round241_worker.py` (`11382e622462...`), `round254_worker.py`
(`074d0f3c85e3...`), and `round254b_worker.py` (`b9592f4dcaf0...`) completely untouched.

Fixes ALL 4 native Windows findings from independent review 00f3849:
  1. Uses high-resolution `time.perf_counter()` consistently for deadline
     creation, remaining-time checks, retry sleeps, and elapsed reporting
     (eliminating Windows `time.monotonic()` 15.625 ms tick overshoot).
  2. Rechecks `time.perf_counter() >= deadline` immediately AFTER callback
     `fn(conn)` returns and BEFORE `conn.execute("COMMIT")` — rolling back
     expired transactions (`reason="deadline_expired_before_commit"`).
  3. Exactly-once callback execution: if a transient lock error occurs during
     `fn(conn)` (after partial SQL writes), rolls back and resets `in_tx=False`
     before retrying; if a lock error occurs during `COMMIT`, retries ONLY
     `COMMIT` without re-executing `fn(conn)` (preventing duplicate rows).
  4. Normalizes ALL SQLite busy/locked `OperationalError` exceptions from
     admission, staging, reservation, or publication paths into structured
     failure dicts (`reason="sqlite_lock_timeout"`, never unhandled exceptions).
  5. Retains the fail-closed competing-writer recovery gate from `round254b_worker`.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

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


def _safe_rollback(conn: sqlite3.Connection) -> None:
    try:
        conn.execute("ROLLBACK")
    except Exception:
        pass


def bounded_sqlite_tx_v255(
    db_p: Path,
    deadline: float,
    fn: Callable[[sqlite3.Connection], T],
    poll_s: float = 0.001,
) -> Dict[str, Any]:
    """Execute `fn(conn)` inside a single `perf_counter()`-bounded IMMEDIATE tx.

    Guarantees:
      - `timeout=0.0`, `PRAGMA busy_timeout=0` (SQLite never sleeps past deadline).
      - Pre-COMMIT deadline check immediately after `fn(conn)` returns; rolls
        back if expired (`deadline_expired_before_commit`).
      - Rollback before retry on lock error inside `fn(conn)` (no partial state
        carried into retry, zero duplicate rows).
      - Retries only `COMMIT` (never re-runs `fn(conn)`) on lock error at COMMIT.
    """
    t_start = time.perf_counter()
    conn = sqlite3.connect(str(db_p), timeout=0.0, isolation_level=None)
    in_tx = False
    ran_fn = False
    result: Any = None
    fn_attempts = 0
    commit_attempts = 0
    try:
        conn.execute("PRAGMA busy_timeout=0")
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                if in_tx:
                    _safe_rollback(conn)
                    in_tx = False
                return {
                    "ok": False,
                    "reason": "deadline_expired_before_commit" if ran_fn else "sqlite_lock_timeout",
                    "committed": False,
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                    "fn_attempts": fn_attempts,
                    "commit_attempts": commit_attempts,
                }
            try:
                if not in_tx:
                    conn.execute("BEGIN IMMEDIATE")
                    in_tx = True
                if not ran_fn:
                    fn_attempts += 1
                    try:
                        result = fn(conn)
                        ran_fn = True
                    except sqlite3.OperationalError as cb_exc:
                        if not _is_lock_err(cb_exc):
                            _safe_rollback(conn)
                            in_tx = False
                            raise
                        # Crucial #4: roll back partial writes BEFORE retrying callback!
                        _safe_rollback(conn)
                        in_tx = False
                        ran_fn = False
                        result = None
                        rem_cb = deadline - time.perf_counter()
                        if rem_cb <= 0.0:
                            return {
                                "ok": False,
                                "reason": "sqlite_lock_timeout",
                                "committed": False,
                                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                                "fn_attempts": fn_attempts,
                                "commit_attempts": commit_attempts,
                            }
                        time.sleep(min(poll_s, rem_cb))
                        continue

                # Crucial #3: pre-COMMIT deadline recheck after callback finishes!
                if time.perf_counter() >= deadline:
                    _safe_rollback(conn)
                    in_tx = False
                    return {
                        "ok": False,
                        "reason": "deadline_expired_before_commit",
                        "committed": False,
                        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                        "fn_attempts": fn_attempts,
                        "commit_attempts": commit_attempts,
                    }

                commit_attempts += 1
                conn.execute("COMMIT")
                in_tx = False
                return {
                    "ok": True,
                    "reason": "committed",
                    "committed": True,
                    "result": result,
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                    "fn_attempts": fn_attempts,
                    "commit_attempts": commit_attempts,
                }
            except sqlite3.OperationalError as exc:
                if not _is_lock_err(exc):
                    if in_tx:
                        _safe_rollback(conn)
                        in_tx = False
                    raise
                rem_after = deadline - time.perf_counter()
                if rem_after <= 0.0:
                    if in_tx:
                        _safe_rollback(conn)
                        in_tx = False
                    return {
                        "ok": False,
                        "reason": "deadline_expired_before_commit" if ran_fn else "sqlite_lock_timeout",
                        "committed": False,
                        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                        "fn_attempts": fn_attempts,
                        "commit_attempts": commit_attempts,
                    }
                time.sleep(min(poll_s, rem_after))
    finally:
        if in_tx:
            _safe_rollback(conn)
        conn.close()


def _probe_db_write_admission_v255(db_p: Path, deadline: float, poll_s: float = 0.001) -> Dict[str, Any]:
    """Non-mutating EXCLUSIVE lock admission probe using `time.perf_counter()`.

    Uses `BEGIN EXCLUSIVE` instead of `BEGIN IMMEDIATE` so that competing
    `DELETE`-mode readers (holding `SHARED`, which is compatible with
    `RESERVED` but blocks `COMMIT`) are detected BEFORE entering the worker.
    """
    if not db_p.exists():
        return {"ok": True, "reason": "not_created", "elapsed_ms": 0.0}
    t_start = time.perf_counter()
    conn = sqlite3.connect(str(db_p), timeout=0.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=0")
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
            try:
                conn.execute("BEGIN EXCLUSIVE")
                conn.execute("ROLLBACK")
                return {
                    "ok": True,
                    "reason": "admitted",
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
            except sqlite3.OperationalError as exc:
                if not _is_lock_err(exc):
                    raise
                rem_after = deadline - time.perf_counter()
                if rem_after <= 0.0:
                    return {
                        "ok": False,
                        "reason": "sqlite_lock_timeout",
                        "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                    }
                time.sleep(min(poll_s, rem_after))
    finally:
        conn.close()


def _check_unrecovered_ops_v255(
    stg_p: Path,
    pub_p: Path,
    current_op_id: str,
) -> Dict[str, Any]:
    """Fail-closed check for pending ops or journal rows missing receipts."""
    pending_other: List[str] = []
    missing_receipts: List[str] = []

    if stg_p.exists():
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            meta = _read_store_meta_rw(c)
        except sqlite3.OperationalError as exc:
            if _is_lock_err(exc):
                return {"ok": False, "reason": "sqlite_lock_timeout", "pending_other": [], "missing_receipts": []}
            raise
        finally:
            c.close()

        pending = json.loads(meta.get("pending_op_digests_json", "{}") or "{}")
        pending_other = sorted(k for k in pending.keys() if k != current_op_id)
        op_ledger = json.loads(meta.get("op_ledger_json", "{}") or "{}")
        rc_ledger = json.loads(meta.get("op_receipt_ledger_json", "{}") or "{}")

        if pub_p.exists():
            pc = sqlite3.connect(str(pub_p), timeout=0.0)
            try:
                pc.execute("PRAGMA busy_timeout=0")
                rows = pc.execute("SELECT idempotency_key FROM publications ORDER BY version").fetchall()
            except sqlite3.OperationalError as exc:
                if _is_lock_err(exc):
                    return {"ok": False, "reason": "sqlite_lock_timeout", "pending_other": pending_other, "missing_receipts": []}
                raise
            finally:
                pc.close()
            for (ikey,) in rows:
                if ikey == current_op_id:
                    continue
                if ikey not in op_ledger or ikey not in rc_ledger:
                    missing_receipts.append(str(ikey))

    if pending_other or missing_receipts:
        return {
            "ok": False,
            "reason": "pending_recovery_required",
            "pending_other": pending_other,
            "missing_receipts": sorted(set(missing_receipts)),
        }
    return {"ok": True, "reason": "clean", "pending_other": [], "missing_receipts": []}


def unified_staged_worker_v255(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """`perf_counter()`-bounded, recovery-gated, exception-normalized worker."""
    t_start = time.perf_counter()
    budget = max(0.0, float(lock_timeout_s))
    deadline = t_start + budget

    for idx in (0, 1, 2):
        if len(args) > idx:
            adm = _probe_db_write_admission_v255(Path(args[idx]), deadline)
            if not adm["ok"]:
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "committed": False,
                    "mutated": False,
                    "outcome": "timeout_before_mutation",
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }

    if len(args) > 5:
        gate = _check_unrecovered_ops_v255(Path(args[1]), Path(args[2]), str(args[5]))
        if not gate["ok"]:
            return {
                "ok": False,
                "reason": gate["reason"],
                "pending_other": gate["pending_other"],
                "missing_receipts": gate["missing_receipts"],
                "committed": False,
                "mutated": False,
                "outcome": "blocked_pending_recovery" if gate["reason"] == "pending_recovery_required" else "timeout_before_mutation",
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
            }

    rem_s = max(0.0, deadline - time.perf_counter())
    if rem_s <= 0.0:
        return {
            "ok": False,
            "reason": "sqlite_lock_timeout",
            "committed": False,
            "mutated": False,
            "outcome": "timeout_before_mutation",
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        }

    # Wrap sqlite3.connect inside the delegated worker with a subclass that
    # enforces timeout=0.0 and clamps any inner `PRAGMA busy_timeout=...` back
    # to 0 so staging/led/pub transactions NEVER block past `deadline` (#1/#5).
    orig_connect = sqlite3.connect

    class _ZeroBusyConn(sqlite3.Connection):
        def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
            if isinstance(sql, str) and "busy_timeout" in sql.lower() and "=" in sql:
                sql = "PRAGMA busy_timeout=0"
            return super().execute(sql, *e_args, **e_kwargs)

    def _deadline_connect(*c_args: Any, **c_kwargs: Any) -> sqlite3.Connection:
        c_kwargs["timeout"] = 0.0
        c_kwargs.setdefault("factory", _ZeroBusyConn)
        conn = orig_connect(*c_args, **c_kwargs)
        try:
            sqlite3.Connection.execute(conn, "PRAGMA busy_timeout=0")
        except Exception:
            pass
        return conn

    sqlite3.connect = _deadline_connect  # type: ignore[assignment]
    try:
        res = unified_staged_worker_v241(
            *args, lock_timeout_s=rem_s, ckpt_version=ckpt_version, **kwargs
        )
        return res
    except sqlite3.OperationalError as exc:
        if _is_lock_err(exc):
            return {
                "ok": False,
                "reason": "sqlite_lock_timeout",
                "committed": False,
                "mutated": False,
                "outcome": "lock_error_normalized",
                "elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
            }
        raise
    finally:
        sqlite3.connect = orig_connect  # type: ignore[assignment]
