#!/usr/bin/env python3
"""
round258_worker.py — Round 258 versioned worker (items #1–#7 from review 1ec9996).
Leaves ALL prior workers (`round241_worker.py`, `round254_worker.py`,
`round254b_worker.py`, `round255_worker.py`, `round257_worker.py`) untouched.

Fixes ALL 3 worker-side P0 defects from independent native Windows review 1ec9996:
  1. Correct `prop_id` binding (#1–#2): reads `args[6]` (`prop_id`), NOT
     `args[5]` (`session_id`), when checking `pending_op_digests_json` and
     missing journal receipts — so retrying a pending op is no longer blocked
     by itself, while unrelated pending ops still fail closed.
  2. Operation-specific mutation attribution (#5–#6): snapshots ONLY the
     calling operation's own durable footprint (`res_exists`, `prop_status`,
     `pending_digest`, `pub_exists`, `op_ledger_has`, `rc_ledger_has`).
     When a competing writer wins a 2/8/32-writer race, losing writers
     truthfully report `mutated=False, requires_recovery=False`.
  3. Strict anchored regex for `PRAGMA busy_timeout=<int>` (#7): eliminates
     substring-based SQL rewriting so legitimate INSERT/UPDATE text containing
     `"busy_timeout="` is never altered.
  4. Distinguishes unresolved pending ops from clean no-ops (#3–#4) and
     retains refcounted TLS-scoped zero-busy connection isolation.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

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

_PRAGMA_BUSY_RE = re.compile(
    r"^\s*PRAGMA\s+(?:[A-Za-z_][A-Za-z0-9_]*\.)?busy_timeout\s*=\s*-?\d+\s*;?\s*$",
    re.IGNORECASE,
)

_HOOK_LOCK = threading.Lock()
_ACTIVE_WORKERS = 0
_SAVED_CONNECT: Optional[Callable[..., sqlite3.Connection]] = None
_TLS = threading.local()
_STORE_LOCKS_GUARD = threading.Lock()
_STORE_LOCKS: Dict[str, threading.Lock] = {}


def _get_store_lock(stg_p: Path) -> threading.Lock:
    key = str(stg_p.resolve())
    with _STORE_LOCKS_GUARD:
        lk = _STORE_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _STORE_LOCKS[key] = lk
        return lk


def _acquire_lock_until(lk: threading.Lock, deadline: float) -> bool:
    while True:
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            return False
        if lk.acquire(timeout=min(0.002, rem)):
            return True


class _StrictZeroBusyConn(sqlite3.Connection):
    """Rewrites ONLY actual `PRAGMA [schema.]busy_timeout=<int>` statements."""

    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str) and _PRAGMA_BUSY_RE.match(sql):
            sql = "PRAGMA busy_timeout=0"
        return super().execute(sql, *e_args, **e_kwargs)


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


def _check_unrecovered_ops_v258(
    stg_p: Path,
    pub_p: Path,
    current_prop_id: str,
    current_session_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed check keyed strictly by `prop_id` (`args[6]`), never `session_id`."""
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
        pending_other = sorted(k for k in pending.keys() if k != current_prop_id)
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
                if ikey == current_prop_id:
                    continue
                if ikey not in op_ledger or ikey not in rc_ledger:
                    missing_receipts.append(str(ikey))

    if pending_other or missing_receipts:
        return {
            "ok": False,
            "reason": "pending_recovery_required",
            "checked_prop_id": current_prop_id,
            "checked_session_id": current_session_id,
            "pending_other": pending_other,
            "missing_receipts": sorted(set(missing_receipts)),
        }
    return {
        "ok": True,
        "reason": "clean",
        "checked_prop_id": current_prop_id,
        "checked_session_id": current_session_id,
        "pending_other": [],
        "missing_receipts": [],
    }


def _snapshot_op_state_v258(args: tuple[Any, ...], prop_id: Optional[str]) -> Dict[str, Any]:
    """Operation-specific durable state snapshot for truthful attribution."""
    snap: Dict[str, Any] = {
        "res_exists": None,
        "prop_exists": None,
        "prop_status": None,
        "pending_digest": None,
        "op_ledger_has": None,
        "rc_ledger_has": None,
        "pub_exists": None,
    }
    if prop_id is None:
        return snap

    if len(args) > 0 and Path(args[0]).exists():
        try:
            c = sqlite3.connect(str(args[0]), timeout=0.0)
            try:
                c.execute("PRAGMA busy_timeout=0")
                row = c.execute("SELECT 1 FROM reservations WHERE decision_id=? LIMIT 1", (prop_id,)).fetchone()
                snap["res_exists"] = bool(row is not None)
            finally:
                c.close()
        except Exception:
            snap["res_exists"] = "locked"

    if len(args) > 1 and Path(args[1]).exists():
        try:
            c = sqlite3.connect(str(args[1]), timeout=0.0)
            try:
                c.execute("PRAGMA busy_timeout=0")
                prow = c.execute("SELECT status FROM proposals WHERE prop_id=? LIMIT 1", (prop_id,)).fetchone()
                snap["prop_exists"] = bool(prow is not None)
                snap["prop_status"] = str(prow[0]) if prow is not None else None
                meta = _read_store_meta_rw(c)
                pending = json.loads(meta.get("pending_op_digests_json", "{}") or "{}")
                snap["pending_digest"] = pending.get(prop_id)
                op_l = json.loads(meta.get("op_ledger_json", "{}") or "{}")
                rc_l = json.loads(meta.get("op_receipt_ledger_json", "{}") or "{}")
                snap["op_ledger_has"] = (prop_id in op_l)
                snap["rc_ledger_has"] = (prop_id in rc_l)
            finally:
                c.close()
        except Exception:
            snap["prop_exists"] = "locked"

    if len(args) > 2 and Path(args[2]).exists():
        try:
            c = sqlite3.connect(str(args[2]), timeout=0.0)
            try:
                c.execute("PRAGMA busy_timeout=0")
                row = c.execute("SELECT 1 FROM publications WHERE idempotency_key=? LIMIT 1", (prop_id,)).fetchone()
                snap["pub_exists"] = bool(row is not None)
            finally:
                c.close()
        except Exception:
            snap["pub_exists"] = "locked"

    return snap


def _diff_op_snapshots(before: Dict[str, Any], after: Dict[str, Any]) -> List[str]:
    changed: List[str] = []
    for k in sorted(set(before.keys()) | set(after.keys())):
        bv, av = before.get(k), after.get(k)
        if av in ("locked", "unreadable") or bv in ("locked", "unreadable"):
            continue
        if bv != av:
            changed.append(k)
    return changed


def unified_staged_worker_v258(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Fixed `prop_id` gate, op-specific mutation attribution, strict pragma regex."""
    t_start = time.perf_counter()
    budget_s = max(0.0, float(lock_timeout_s))
    lock_budget_ms = round(budget_s * 1000.0, 3)
    deadline = t_start + budget_s

    session_id = str(args[5]) if len(args) > 5 else None
    prop_id = str(args[6]) if len(args) > 6 else None

    # Serialize admission gate + op-specific snapshot + inner worker per store
    # so concurrent writers never observe another writer's in-flight pending
    # digest or pollute their own op snapshot (#5–#6).
    store_lk = _get_store_lock(Path(args[1])) if len(args) > 1 else None
    acquired = False
    if store_lk is not None:
        acquired = _acquire_lock_until(store_lk, deadline)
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

    try:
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
            gate = _check_unrecovered_ops_v258(Path(args[1]), Path(args[2]), str(args[6]), session_id)
            if not gate["ok"]:
                return {
                    "ok": False,
                    "reason": gate["reason"],
                    "checked_prop_id": gate.get("checked_prop_id"),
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

        before_snap = _snapshot_op_state_v258(args, prop_id)

        with _scoped_zero_busy_connect():
            try:
                res = unified_staged_worker_v241(
                    *args, lock_timeout_s=rem_s, ckpt_version=ckpt_version, **kwargs
                )
                res = dict(res)
                res.setdefault("lock_budget_ms", lock_budget_ms)
                res["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                if not res.get("ok"):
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
                    "outcome": "partial_mutation_pending_recovery" if mutated else "lock_error_before_mutation",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
    finally:
        if acquired and store_lk is not None:
            store_lk.release()
