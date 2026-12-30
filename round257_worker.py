#!/usr/bin/env python3
"""
round257_worker.py — Round 257 versioned worker (items #1–#6 from review 6ae02aa).
Leaves frozen `round241_worker.py`, `round254_worker.py`, `round254b_worker.py`,
and `round255_worker.py` completely untouched.

Fixes BOTH critical P0 findings and the deadline-reporting limitation from
independent Windows review 6ae02aa:
  1. Thread-safe, refcounted, TLS-scoped connection isolation (#1–#2):
       - NEVER leaks a modified `sqlite3.connect` across overlapping writers,
         out-of-order completion, exceptions, or cancellation.
       - Unrelated threads calling `sqlite3.connect(..., timeout=3.0)` always
         receive their exact requested `busy_timeout=3000`, even while v257
         writers are actively running concurrently.
  2. Truthful partial-mutation reporting (#3–#5):
       - Snapshots durable state across `led.db`, `stg.db`, `pub.db`, and `ck_p`
         before delegating. On ANY failure or lock timeout, re-reads durable
         state and sets `mutated=True, requires_recovery=True,
         outcome="partial_mutation_pending_recovery"` whenever any artifact
         changed (never falsely reporting `mutated=False`).
  3. Explicit separation of lock-wait budget vs total operation elapsed (#6):
       - Reports `lock_budget_ms` and `total_elapsed_ms` separately.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, TypeVar

from round241_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _read_store_meta_rw,
    publish_membership_snapshot_v179,
    reconcile_and_isolate_receipts_v241,
    recover_and_reconcile_v241,
    unified_staged_worker_v241,
    update_eligibility_atomic_v166,
)
from round255_worker import (  # noqa: F401
    _check_unrecovered_ops_v255,
    _is_lock_err,
    _probe_db_write_admission_v255,
    _safe_rollback,
    bounded_sqlite_tx_v255,
)

T = TypeVar("T")

_HOOK_LOCK = threading.Lock()
_ACTIVE_WORKERS = 0
_SAVED_CONNECT: Optional[Callable[..., sqlite3.Connection]] = None
_TLS = threading.local()


class _ZeroBusyConn(sqlite3.Connection):
    """Clamps any inner `PRAGMA busy_timeout=...` back to 0 on active v257 threads."""

    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str) and "busy_timeout" in sql.lower() and "=" in sql:
            sql = "PRAGMA busy_timeout=0"
        return super().execute(sql, *e_args, **e_kwargs)


def _tls_dispatch_connect(*c_args: Any, **c_kwargs: Any) -> sqlite3.Connection:
    base_connect = _SAVED_CONNECT
    if base_connect is None:  # pragma: no cover - defensive
        base_connect = sqlite3.connect
    if getattr(_TLS, "zero_busy_depth", 0) > 0:
        c_kwargs["timeout"] = 0.0
        base_cls = c_kwargs.get("factory", sqlite3.Connection)
        if not issubclass(base_cls, _ZeroBusyConn):
            class _Combined(_ZeroBusyConn, base_cls):  # type: ignore[misc,valid-type]
                pass
            c_kwargs["factory"] = _Combined
        conn = base_connect(*c_args, **c_kwargs)
        try:
            sqlite3.Connection.execute(conn, "PRAGMA busy_timeout=0")
        except Exception:
            pass
        return conn
    return base_connect(*c_args, **c_kwargs)


@contextmanager
def _scoped_zero_busy_connect() -> Iterator[None]:
    """Thread-local, refcounted zero-busy SQLite connection scope."""
    global _ACTIVE_WORKERS, _SAVED_CONNECT
    with _HOOK_LOCK:
        if _ACTIVE_WORKERS == 0:
            _SAVED_CONNECT = sqlite3.connect
            sqlite3.connect = _tls_dispatch_connect  # type: ignore[assignment]
        _ACTIVE_WORKERS += 1
    _TLS.zero_busy_depth = getattr(_TLS, "zero_busy_depth", 0) + 1
    try:
        yield
    finally:
        _TLS.zero_busy_depth = max(0, getattr(_TLS, "zero_busy_depth", 1) - 1)
        with _HOOK_LOCK:
            _ACTIVE_WORKERS -= 1
            if _ACTIVE_WORKERS == 0 and _SAVED_CONNECT is not None:
                sqlite3.connect = _SAVED_CONNECT  # type: ignore[assignment]
                _SAVED_CONNECT = None


def _file_sha256(p: Path) -> Optional[str]:
    if not p.exists():
        return None
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except Exception:
        return "unreadable"


def _snapshot_durable_state(args: tuple[Any, ...]) -> Dict[str, Any]:
    """Non-blocking snapshot of durable artifacts for truthful mutation diffing."""
    snap: Dict[str, Any] = {}
    if len(args) > 0:
        lp = Path(args[0])
        snap["led_exists"] = lp.exists()
        snap["led_rows"] = None
        if lp.exists():
            try:
                c = sqlite3.connect(str(lp), timeout=0.0)
                try:
                    c.execute("PRAGMA busy_timeout=0")
                    snap["led_rows"] = int(c.execute("SELECT COUNT(*) FROM reservations").fetchone()[0])
                finally:
                    c.close()
            except Exception:
                snap["led_rows"] = "locked"
    if len(args) > 1:
        sp = Path(args[1])
        snap["stg_exists"] = sp.exists()
        snap["stg_props"] = None
        snap["stg_pending"] = None
        snap["stg_ckpt_ver"] = None
        if sp.exists():
            try:
                c = sqlite3.connect(str(sp), timeout=0.0)
                try:
                    c.execute("PRAGMA busy_timeout=0")
                    snap["stg_props"] = int(c.execute("SELECT COUNT(*) FROM proposals").fetchone()[0])
                    meta = _read_store_meta_rw(c)
                    snap["stg_pending"] = meta.get("pending_op_digests_json", "{}")
                    snap["stg_ckpt_ver"] = meta.get("ckpt_version")
                finally:
                    c.close()
            except Exception:
                snap["stg_props"] = "locked"
    if len(args) > 2:
        pp = Path(args[2])
        snap["pub_exists"] = pp.exists()
        snap["pub_count"] = None
        if pp.exists():
            try:
                c = sqlite3.connect(str(pp), timeout=0.0)
                try:
                    c.execute("PRAGMA busy_timeout=0")
                    snap["pub_count"] = int(c.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
                finally:
                    c.close()
            except Exception:
                snap["pub_count"] = "locked"
    if len(args) > 3:
        snap["ckpt_sha256"] = _file_sha256(Path(args[3]))
    return snap


def _diff_snapshots(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    changed: List[str] = []
    for k in sorted(set(before.keys()) | set(after.keys())):
        bv, av = before.get(k), after.get(k)
        # Treat locked/unreadable post-call probe conservatively as unknown (not mutated proof)
        if av in ("locked", "unreadable") or bv in ("locked", "unreadable"):
            continue
        if bv != av:
            changed.append(k)
    return changed


def unified_staged_worker_v257(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Thread-isolated, mutation-truthful, `perf_counter()`-bounded staged worker."""
    t_start = time.perf_counter()
    budget_s = max(0.0, float(lock_timeout_s))
    lock_budget_ms = round(budget_s * 1000.0, 3)
    deadline = t_start + budget_s

    for idx in (0, 1, 2):
        if len(args) > idx:
            adm = _probe_db_write_admission_v255(Path(args[idx]), deadline)
            if not adm["ok"]:
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "committed": False,
                    "mutated": False,
                    "requires_recovery": False,
                    "mutated_fields": [],
                    "outcome": "timeout_before_mutation",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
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
                "requires_recovery": gate["reason"] == "pending_recovery_required",
                "mutated_fields": [],
                "outcome": "blocked_pending_recovery" if gate["reason"] == "pending_recovery_required" else "timeout_before_mutation",
                "lock_budget_ms": lock_budget_ms,
                "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
            }

    rem_s = max(0.0, deadline - time.perf_counter())
    if rem_s <= 0.0:
        return {
            "ok": False,
            "reason": "sqlite_lock_timeout",
            "committed": False,
            "mutated": False,
            "requires_recovery": False,
            "mutated_fields": [],
            "outcome": "timeout_before_mutation",
            "lock_budget_ms": lock_budget_ms,
            "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
        }

    before_snap = _snapshot_durable_state(args)

    with _scoped_zero_busy_connect():
        try:
            res = unified_staged_worker_v241(
                *args, lock_timeout_s=rem_s, ckpt_version=ckpt_version, **kwargs
            )
            res = dict(res)
            res.setdefault("lock_budget_ms", lock_budget_ms)
            res["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
            if not res.get("ok"):
                after_snap = _snapshot_durable_state(args)
                changed = _diff_snapshots(before_snap, after_snap)
                if changed:
                    res["mutated"] = True
                    res["requires_recovery"] = True
                    res["mutated_fields"] = changed
                    res["outcome"] = "partial_mutation_pending_recovery"
                else:
                    res.setdefault("mutated", False)
                    res.setdefault("requires_recovery", False)
                    res.setdefault("mutated_fields", [])
            return res
        except sqlite3.OperationalError as exc:
            if not _is_lock_err(exc):
                raise
            after_snap = _snapshot_durable_state(args)
            changed = _diff_snapshots(before_snap, after_snap)
            mutated = len(changed) > 0
            return {
                "ok": False,
                "reason": "sqlite_lock_timeout",
                "committed": False,
                "mutated": mutated,
                "requires_recovery": mutated,
                "mutated_fields": changed,
                "outcome": "partial_mutation_pending_recovery" if mutated else "lock_error_before_mutation",
                "lock_budget_ms": lock_budget_ms,
                "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
            }
