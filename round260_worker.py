#!/usr/bin/env python3
"""
round260_worker.py — Round 260 versioned worker (items #1–#6 from review 0753a84).
Leaves ALL prior workers (`round241_worker.py` through `round258_worker.py`) untouched.

Fixes ALL 4 worker-side findings from independent native Windows review 0753a84:
  1. Immutable pending-operation ownership (#1–#2):
       - Snapshots the full `pending_op_digests_json` dict before delegation.
       - If a conflicting retry / failed op removes or mutates an existing
         pending digest in `stg.db`, restores the original entry atomically.
       - `_check_unrecovered_ops_v260` ALSO checks `proposals.status='pending_apply'`
         so unresolved proposals still block competing ops even if the pending
         digest dict is missing entries.
  2. Structured `OSError` / `ENOSPC` storage-exhaustion handling (#3):
       - Catches `OSError` (including `errno=28`), restores lost pending digests,
         computes op-specific mutation evidence, and returns a structured dict
         with `errno`, `mutated`, `requires_recovery`, and `recovery_action`.
  3. SQLite timeout consistency (#5):
       - Handles direct `PRAGMA busy_timeout=<n>`, parenthesized
         `PRAGMA busy_timeout(<n>)`, `cursor.execute(...)`, AND
         `executescript(...)` while preserving ordinary SQL string literals.
  4. Refcounted store-lock lifecycle reclamation (#6):
       - Deletes inactive entries from `_STORE_LOCKS` immediately when
         `refcount == 0`, keeping idle map size at `0` after 10,000 lifetimes
         while preserving strict serialization for concurrent waiters.
"""
from __future__ import annotations

import errno
import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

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
    _is_lock_err,
    _probe_db_write_admission_v255,
    bounded_sqlite_tx_v255,
)
from round258_worker import (  # noqa: F401
    _diff_op_snapshots,
    _snapshot_op_state_v258,
)

# Matches actual PRAGMA [schema.]busy_timeout = <int> OR PRAGMA [schema.]busy_timeout(<int>)
_PRAGMA_BUSY_EQ_OR_PAREN_RE = re.compile(
    r"^\s*PRAGMA\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?busy_timeout\s*(?:=\s*-?\d+|\(\s*-?\d+\s*\))\s*;?\s*$",
    re.IGNORECASE,
)

# For executescript: only rewrite standalone semicolon-delimited PRAGMA statements.
_SCRIPT_PRAGMA_BUSY_RE = re.compile(
    r"(^|;)\s*PRAGMA\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?busy_timeout\s*(?:=\s*-?\d+|\(\s*-?\d+\s*\))\s*(?=;|$)",
    re.IGNORECASE,
)


def _clamp_pragma_sql(sql: str) -> str:
    if _PRAGMA_BUSY_EQ_OR_PAREN_RE.match(sql):
        return "PRAGMA busy_timeout=0"
    return sql


def _clamp_pragma_script(script: str) -> str:
    # Split safely on lines outside string literals; fast & conservative for PRAGMA lines.
    out_parts: List[str] = []
    for line in script.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and stripped.upper().startswith("PRAGMA"):
            out_parts.append(_SCRIPT_PRAGMA_BUSY_RE.sub(r"\1 PRAGMA busy_timeout=0", line))
        else:
            out_parts.append(line)
    return "".join(out_parts)


_HOOK_LOCK = threading.Lock()
_ACTIVE_WORKERS = 0
_SAVED_CONNECT: Optional[Callable[..., sqlite3.Connection]] = None
_TLS = threading.local()

_STORE_LOCKS_GUARD = threading.Lock()
_STORE_LOCKS: Dict[str, List[Any]] = {}  # key -> [threading.Lock, refcount]


def _active_store_lock_count() -> int:
    with _STORE_LOCKS_GUARD:
        return len(_STORE_LOCKS)


@contextmanager
def _acquire_store_lock_v260(stg_p: Path, deadline: float) -> Iterator[bool]:
    key = str(stg_p.resolve())
    with _STORE_LOCKS_GUARD:
        entry = _STORE_LOCKS.get(key)
        if entry is None:
            entry = [threading.Lock(), 0]
            _STORE_LOCKS[key] = entry
        entry[1] += 1
        lk: threading.Lock = entry[0]
    acquired = False
    try:
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                break
            if lk.acquire(timeout=min(0.002, rem)):
                acquired = True
                break
        yield acquired
    finally:
        if acquired:
            lk.release()
        with _STORE_LOCKS_GUARD:
            cur = _STORE_LOCKS.get(key)
            if cur is not None:
                cur[1] -= 1
                if cur[1] <= 0:
                    del _STORE_LOCKS[key]


class _StrictZeroBusyCursor(sqlite3.Cursor):
    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return super().execute(sql, *e_args, **e_kwargs)


class _StrictZeroBusyConn(sqlite3.Connection):
    """Clamps direct, parenthesized, cursor, and executescript busy_timeout PRAGMAs."""

    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return super().execute(sql, *e_args, **e_kwargs)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql_script, str):
            sql_script = _clamp_pragma_script(sql_script)
        return super().executescript(sql_script)

    def cursor(self, factory: Any = None) -> sqlite3.Cursor:  # type: ignore[override]
        if factory is None:
            return super().cursor(_StrictZeroBusyCursor)
        return super().cursor(factory)


def _tls_dispatch_connect(*c_args: Any, **c_kwargs: Any) -> sqlite3.Connection:
    base_connect = _SAVED_CONNECT
    if base_connect is None:  # pragma: no cover
        base_connect = sqlite3.connect
    if getattr(_TLS, "zero_busy_depth", 0) > 0:
        c_kwargs["timeout"] = 0.0
        base_cls = c_kwargs.get("factory", sqlite3.Connection)
        if not issubclass(base_cls, _StrictZeroBusyConn):
            class _Combined(_StrictZeroBusyConn, base_cls):  # type: ignore[misc,valid-type]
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


def _read_pending_dict(stg_p: Path) -> Optional[Dict[str, Any]]:
    if not stg_p.exists():
        return None
    try:
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            meta = _read_store_meta_rw(c)
            return json.loads(meta.get("pending_op_digests_json", "{}") or "{}")
        finally:
            c.close()
    except Exception:
        return None


def _restore_lost_pending_entries(stg_p: Path, before_pending: Optional[Dict[str, Any]]) -> List[str]:
    """If a failed/conflicting retry deleted or altered an existing pending digest, restore it."""
    if not before_pending or not stg_p.exists():
        return []
    try:
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            meta = _read_store_meta_rw(c)
            cur = json.loads(meta.get("pending_op_digests_json", "{}") or "{}")
            restored: List[str] = []
            for k, v in before_pending.items():
                if cur.get(k) != v:
                    cur[k] = v
                    restored.append(str(k))
            if restored:
                c.execute(
                    "INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)",
                    (json.dumps(cur, sort_keys=True),),
                )
                c.commit()
            return sorted(restored)
        finally:
            c.close()
    except Exception:
        return []


def _check_unrecovered_ops_v260(
    stg_p: Path,
    pub_p: Path,
    current_prop_id: str,
    current_session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Checks `pending_op_digests_json`, `proposals.status='pending_apply'`, AND missing receipts."""
    pending_other: List[str] = []
    missing_receipts: List[str] = []
    pending_apply_other: List[str] = []

    if stg_p.exists():
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            meta = _read_store_meta_rw(c)
            try:
                pa_rows = c.execute("SELECT prop_id FROM proposals WHERE status='pending_apply'").fetchall()
            except sqlite3.OperationalError as t_exc:
                if "no such table" in str(t_exc).lower():
                    pa_rows = []
                else:
                    raise
        except sqlite3.OperationalError as exc:
            if _is_lock_err(exc):
                return {"ok": False, "reason": "sqlite_lock_timeout", "pending_other": [], "missing_receipts": [], "pending_apply_other": []}
            raise
        finally:
            c.close()

        pending = json.loads(meta.get("pending_op_digests_json", "{}") or "{}")
        pending_other = sorted(k for k in pending.keys() if k != current_prop_id)
        pending_apply_other = sorted(str(r[0]) for r in pa_rows if str(r[0]) != current_prop_id)
        op_ledger = json.loads(meta.get("op_ledger_json", "{}") or "{}")
        rc_ledger = json.loads(meta.get("op_receipt_ledger_json", "{}") or "{}")

        if pub_p.exists():
            pc = sqlite3.connect(str(pub_p), timeout=0.0)
            try:
                pc.execute("PRAGMA busy_timeout=0")
                rows = pc.execute("SELECT idempotency_key FROM publications ORDER BY version").fetchall()
            except sqlite3.OperationalError as exc:
                if _is_lock_err(exc):
                    return {"ok": False, "reason": "sqlite_lock_timeout", "pending_other": pending_other, "missing_receipts": [], "pending_apply_other": pending_apply_other}
                raise
            finally:
                pc.close()
            for (ikey,) in rows:
                if ikey == current_prop_id:
                    continue
                if ikey not in op_ledger or ikey not in rc_ledger:
                    missing_receipts.append(str(ikey))

    if pending_other or pending_apply_other or missing_receipts:
        return {
            "ok": False,
            "reason": "pending_recovery_required",
            "checked_prop_id": current_prop_id,
            "checked_session_id": current_session_id,
            "pending_other": sorted(set(pending_other) | set(pending_apply_other)),
            "pending_apply_other": pending_apply_other,
            "missing_receipts": sorted(set(missing_receipts)),
        }
    return {
        "ok": True,
        "reason": "clean",
        "checked_prop_id": current_prop_id,
        "checked_session_id": current_session_id,
        "pending_other": [],
        "pending_apply_other": [],
        "missing_receipts": [],
    }


def unified_staged_worker_v260(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Round 260 worker: immutable pending digests, structured OSError, strict PRAGMAs, reclaimed locks."""
    t_start = time.perf_counter()
    budget_s = max(0.0, float(lock_timeout_s))
    lock_budget_ms = round(budget_s * 1000.0, 3)
    deadline = t_start + budget_s

    session_id = str(args[5]) if len(args) > 5 else None
    prop_id = str(args[6]) if len(args) > 6 else None
    stg_p = Path(args[1]) if len(args) > 1 else None

    def _run_inner() -> Dict[str, Any]:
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

        if len(args) > 6:
            gate = _check_unrecovered_ops_v260(Path(args[1]), Path(args[2]), str(args[6]), session_id)
            if not gate["ok"]:
                return {
                    "ok": False,
                    "reason": gate["reason"],
                    "checked_prop_id": gate.get("checked_prop_id"),
                    "pending_other": gate["pending_other"],
                    "pending_apply_other": gate["pending_apply_other"],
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

        before_snap = _snapshot_op_state_v258(args, prop_id)
        before_pending = _read_pending_dict(stg_p) if stg_p is not None else None

        with _scoped_zero_busy_connect():
            try:
                res = unified_staged_worker_v241(
                    *args, lock_timeout_s=rem_s, ckpt_version=ckpt_version, **kwargs
                )
                res = dict(res)
                res.setdefault("lock_budget_ms", lock_budget_ms)
                res["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                if not res.get("ok"):
                    restored = _restore_lost_pending_entries(stg_p, before_pending) if stg_p is not None else []
                    if restored:
                        res["restored_pending_digests"] = restored
                    after_snap = _snapshot_op_state_v258(args, prop_id)
                    changed = _diff_op_snapshots(before_snap, after_snap)
                    if changed:
                        res["mutated"] = True
                        res["requires_recovery"] = True
                        res["mutated_fields"] = changed
                        res["outcome"] = "partial_mutation_pending_recovery"
                    else:
                        res["mutated"] = False
                        res["requires_recovery"] = False
                        res["mutated_fields"] = []
                return res
            except sqlite3.OperationalError as exc:
                if not _is_lock_err(exc):
                    raise
                restored = _restore_lost_pending_entries(stg_p, before_pending) if stg_p is not None else []
                after_snap = _snapshot_op_state_v258(args, prop_id)
                changed = _diff_op_snapshots(before_snap, after_snap)
                mutated = len(changed) > 0
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "committed": False,
                    "mutated": mutated,
                    "requires_recovery": mutated,
                    "mutated_fields": changed,
                    "restored_pending_digests": restored,
                    "outcome": "partial_mutation_pending_recovery" if mutated else "lock_error_before_mutation",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
            except ValueError as exc:
                msg = str(exc).lower()
                if not any(t in msg for t in ("immutable", "mismatch", "conflict")):
                    _restore_lost_pending_entries(stg_p, before_pending) if stg_p is not None else []
                    raise
                restored = _restore_lost_pending_entries(stg_p, before_pending) if stg_p is not None else []
                after_snap = _snapshot_op_state_v258(args, prop_id)
                changed = _diff_op_snapshots(before_snap, after_snap)
                mutated = len(changed) > 0
                return {
                    "ok": False,
                    "reason": "immutable_conflict",
                    "error": str(exc),
                    "committed": False,
                    "mutated": mutated,
                    "requires_recovery": mutated or bool(before_pending),
                    "mutated_fields": changed,
                    "restored_pending_digests": restored,
                    "outcome": "conflict_rejected_pending_preserved",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
            except OSError as exc:
                restored = _restore_lost_pending_entries(stg_p, before_pending) if stg_p is not None else []
                after_snap = _snapshot_op_state_v258(args, prop_id)
                changed = _diff_op_snapshots(before_snap, after_snap)
                mutated = len(changed) > 0
                is_enospc = (exc.errno == errno.ENOSPC)
                return {
                    "ok": False,
                    "reason": "storage_exhausted" if is_enospc else "os_error",
                    "errno": exc.errno,
                    "error": str(exc),
                    "committed": False,
                    "mutated": mutated,
                    "requires_recovery": mutated,
                    "mutated_fields": changed,
                    "restored_pending_digests": restored,
                    "outcome": ("storage_exhausted_pending_recovery" if mutated else "storage_exhausted_before_mutation") if is_enospc else ("os_error_pending_recovery" if mutated else "os_error_before_mutation"),
                    "recovery_action": "run_recover_and_reconcile_v241_then_retry_original_op" if mutated else "free_space_and_retry",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }

    if stg_p is None:
        return _run_inner()

    with _acquire_store_lock_v260(stg_p, deadline) as acquired:
        if not acquired:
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
        return _run_inner()
