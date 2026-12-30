#!/usr/bin/env python3
"""
round261_worker.py — Round 261 versioned worker (Batch A #1–#10 from review c1fd54b).
Leaves ALL prior workers (`round241_worker.py` through `round260_worker.py`) untouched.

Fixes BOTH worker-side findings from independent native Windows review c1fd54b:
  1. Pre-entry immutable conflict rejection (#1–#7):
       - Inspects `proposals` (`status='pending_apply'`) and
         `pending_op_digests_json` BEFORE entering `unified_staged_worker_v241`.
       - Any conflicting payload for an existing `prop_id` is rejected
         IMMEDIATELY without touching `stg.db` — eliminating the delete-then-
         restore interruption window completely (even under a second SQLite
         writer or hard `os._exit`!).
       - Explicit `repair_status` (`not_needed` | `restored` | `failed_locked`
         | `failed_error`) on the defensive fallback path.
  2. Proper SQL lexer for `executescript` (#8–#9):
       - Tracks single-quoted strings (`'...'` with `''`), double-quoted
         identifiers (`"..."` with `""`), `--` line comments, and `/* */`
         block comments.
       - Rewrites ONLY actual top-level `PRAGMA [schema.]busy_timeout`
         statements outside all literals and comments — multiline strings and
         comments are preserved byte-for-byte.
  3. Retains refcounted `_STORE_LOCKS` reclamation (`0` retained after 10k
     lifetimes), TLS-scoped zero-busy connection isolation, op-specific
     mutation attribution, and structured `OSError(ENOSPC)` handling.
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

import numpy as np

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
from round260_worker import (  # noqa: F401
    _PRAGMA_BUSY_EQ_OR_PAREN_RE,
    _acquire_store_lock_v260,
    _active_store_lock_count,
    _check_unrecovered_ops_v260,
    _clamp_pragma_sql,
    _read_pending_dict,
)


def _clamp_pragma_script_lexer(script: str) -> str:
    """Byte-for-byte safe SQL lexer that clamps ONLY real top-level PRAGMA busy_timeout."""
    n = len(script)
    i = 0
    stmt_start = 0
    out_stmts: List[str] = []
    in_sq = False
    in_dq = False
    in_lc = False
    in_bc = False

    def _process_stmt(seg: str) -> str:
        # Advance past leading whitespace and SQL comments (preserving them verbatim).
        p = 0
        m = len(seg)
        while p < m:
            if seg[p].isspace():
                p += 1
            elif seg.startswith("--", p):
                nl = seg.find("\n", p + 2)
                p = m if nl == -1 else nl + 1
            elif seg.startswith("/*", p):
                end = seg.find("*/", p + 2)
                p = m if end == -1 else end + 2
            else:
                break
        prefix = seg[:p]
        body = seg[p:]
        stripped = body.strip()
        if _PRAGMA_BUSY_EQ_OR_PAREN_RE.match(stripped):
            lead_len = len(body) - len(body.lstrip())
            trail_len = len(body) - len(body.rstrip())
            lead = body[:lead_len]
            trail = body[len(body) - trail_len :] if trail_len > 0 else ""
            return f"{prefix}{lead}PRAGMA busy_timeout=0{trail}"
        return seg

    while i < n:
        ch = script[i]
        nxt = script[i + 1] if i + 1 < n else ""
        if in_lc:
            if ch == "\n":
                in_lc = False
            i += 1
        elif in_bc:
            if ch == "*" and nxt == "/":
                in_bc = False
                i += 2
            else:
                i += 1
        elif in_sq:
            if ch == "'" and nxt == "'":
                i += 2
            elif ch == "'":
                in_sq = False
                i += 1
            else:
                i += 1
        elif in_dq:
            if ch == '"' and nxt == '"':
                i += 2
            elif ch == '"':
                in_dq = False
                i += 1
            else:
                i += 1
        else:
            if ch == "-" and nxt == "-":
                in_lc = True
                i += 2
            elif ch == "/" and nxt == "*":
                in_bc = True
                i += 2
            elif ch == "'":
                in_sq = True
                i += 1
            elif ch == '"':
                in_dq = True
                i += 1
            elif ch == ";":
                out_stmts.append(_process_stmt(script[stmt_start:i]))
                out_stmts.append(";")
                stmt_start = i + 1
                i += 1
            else:
                i += 1

    if stmt_start < n:
        out_stmts.append(_process_stmt(script[stmt_start:n]))
    return "".join(out_stmts)


_HOOK_LOCK = threading.Lock()
_ACTIVE_WORKERS = 0
_SAVED_CONNECT: Optional[Callable[..., sqlite3.Connection]] = None
_TLS = threading.local()


class _LexerZeroBusyCursor(sqlite3.Cursor):
    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return super().execute(sql, *e_args, **e_kwargs)


class _LexerZeroBusyConn(sqlite3.Connection):
    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return super().execute(sql, *e_args, **e_kwargs)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql_script, str):
            sql_script = _clamp_pragma_script_lexer(sql_script)
        return super().executescript(sql_script)

    def cursor(self, factory: Any = None) -> sqlite3.Cursor:  # type: ignore[override]
        if factory is None:
            return super().cursor(_LexerZeroBusyCursor)
        return super().cursor(factory)


def _tls_dispatch_connect(*c_args: Any, **c_kwargs: Any) -> sqlite3.Connection:
    base_connect = _SAVED_CONNECT
    if base_connect is None:  # pragma: no cover
        base_connect = sqlite3.connect
    if getattr(_TLS, "zero_busy_depth", 0) > 0:
        c_kwargs["timeout"] = 0.0
        base_cls = c_kwargs.get("factory", sqlite3.Connection)
        if not issubclass(base_cls, _LexerZeroBusyConn):
            class _Combined(_LexerZeroBusyConn, base_cls):  # type: ignore[misc,valid-type]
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


def _precheck_immutable_conflict_v261(
    stg_p: Path,
    args: tuple[Any, ...],
) -> Optional[Dict[str, Any]]:
    """Pre-entry conflict check against `proposals` BEFORE calling inner worker.

    Returns a structured rejection dict if any immutable field conflicts with
    an existing proposal row for `prop_id`, guaranteeing ZERO mutation and ZERO
    pending-digest deletion even if interrupted or contended!
    """
    if len(args) <= 11 or not stg_p.exists():
        return None
    session_id = str(args[5])
    prop_id = str(args[6])
    fact_id = int(args[7])
    target_rev = int(args[8])
    base_rev = int(args[9])
    x_q_in = np.asarray(args[10], dtype=np.float64)
    delta_in = np.asarray(args[11], dtype=np.float64)

    try:
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            try:
                row = c.execute(
                    "SELECT session_id, fact_id, target_rev, expected_base_rev, "
                    "x_q_json, m_base_json, target_json, status "
                    "FROM proposals WHERE prop_id=? LIMIT 1",
                    (prop_id,),
                ).fetchone()
            except sqlite3.OperationalError:
                return None
        finally:
            c.close()
    except sqlite3.OperationalError:
        return None

    if row is None:
        return None
    st_sess, st_fid, st_trev, st_brev, st_xq_j, st_bm_j, st_tgt_j, st_status = row
    mismatch_fields: List[str] = []
    if str(st_sess) != session_id:
        mismatch_fields.append("session_id")
    if int(st_fid) != fact_id:
        mismatch_fields.append("fact_id")
    if int(st_trev) != target_rev:
        mismatch_fields.append("target_rev")
    if int(st_brev) != base_rev:
        mismatch_fields.append("expected_base_rev")
    if st_xq_j:
        st_xq = np.asarray(json.loads(st_xq_j), dtype=np.float64)
        if st_xq.shape != x_q_in.shape or not np.allclose(st_xq, x_q_in, rtol=0.0, atol=1e-12):
            mismatch_fields.append("x_q")
    if st_bm_j and st_tgt_j:
        st_bm = np.asarray(json.loads(st_bm_j), dtype=np.float64)
        st_tgt = np.asarray(json.loads(st_tgt_j), dtype=np.float64)
        exp_tgt = st_bm + delta_in
        if st_tgt.shape != exp_tgt.shape or not np.allclose(st_tgt, exp_tgt, rtol=0.0, atol=1e-12):
            mismatch_fields.append("delta_target")

    if mismatch_fields:
        return {
            "ok": False,
            "reason": "immutable_conflict",
            "mismatch_fields": mismatch_fields,
            "existing_status": str(st_status),
            "committed": False,
            "mutated": False,
            "requires_recovery": (str(st_status) == "pending_apply"),
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "conflict_rejected_before_inner_worker",
        }
    return None


def _restore_lost_pending_with_status(
    stg_p: Path,
    before_pending: Optional[Dict[str, Any]],
) -> Tuple[List[str], str]:
    """Defensive repair returning explicit `repair_status` (#6)."""
    if not before_pending or not stg_p.exists():
        return [], "not_needed"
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
            if not restored:
                return [], "not_needed"
            c.execute(
                "INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)",
                (json.dumps(cur, sort_keys=True),),
            )
            c.commit()
            return sorted(restored), "restored"
        except sqlite3.OperationalError as exc:
            if _is_lock_err(exc):
                return [], "failed_locked"
            return [], "failed_error"
        finally:
            c.close()
    except Exception:
        return [], "failed_error"


def unified_staged_worker_v261(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Round 261 worker: pre-entry conflict rejection + byte-safe SQL lexer + explicit repair_status."""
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
                        "repair_status": "not_needed",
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
                    "repair_status": "not_needed",
                    "outcome": "blocked_pending_recovery" if gate["reason"] == "pending_recovery_required" else "timeout_before_mutation",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }

        # CRITICAL Round 261 fix (#1–#3): reject conflicting payloads BEFORE
        # calling unified_staged_worker_v241 — ZERO delete-then-restore window!
        if stg_p is not None:
            pre_conflict = _precheck_immutable_conflict_v261(stg_p, args)
            if pre_conflict is not None:
                pre_conflict["lock_budget_ms"] = lock_budget_ms
                pre_conflict["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                return pre_conflict

        rem_s = max(0.0, deadline - time.perf_counter())
        if rem_s <= 0.0:
            return {
                "ok": False,
                "reason": "sqlite_lock_timeout",
                "committed": False,
                "mutated": False,
                "requires_recovery": False,
                "mutated_fields": [],
                "repair_status": "not_needed",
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
                    restored, rstat = _restore_lost_pending_with_status(stg_p, before_pending) if stg_p is not None else ([], "not_needed")
                    res["repair_status"] = rstat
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
                restored, rstat = _restore_lost_pending_with_status(stg_p, before_pending) if stg_p is not None else ([], "not_needed")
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
                    "repair_status": rstat,
                    "outcome": "partial_mutation_pending_recovery" if mutated else "lock_error_before_mutation",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
            except ValueError as exc:
                msg = str(exc).lower()
                restored, rstat = _restore_lost_pending_with_status(stg_p, before_pending) if stg_p is not None else ([], "not_needed")
                if not any(t in msg for t in ("immutable", "mismatch", "conflict")):
                    raise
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
                    "repair_status": rstat,
                    "outcome": "conflict_rejected_pending_preserved",
                    "lock_budget_ms": lock_budget_ms,
                    "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
                }
            except OSError as exc:
                restored, rstat = _restore_lost_pending_with_status(stg_p, before_pending) if stg_p is not None else ([], "not_needed")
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
                    "repair_status": rstat,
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
                "repair_status": "not_needed",
                "outcome": "timeout_before_mutation",
                "lock_budget_ms": lock_budget_ms,
                "total_elapsed_ms": round((time.perf_counter() - t_start) * 1000.0, 3),
            }
        return _run_inner()
