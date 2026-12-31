#!/usr/bin/env python3
"""
round264_worker.py — Round 264 versioned worker (Batch A & B from Windows review 9866f1d).
Leaves ALL prior workers (`round241_worker.py` through `round263_worker.py`) untouched.

Fixes ALL FIVE defects reproduced on native Windows in review 9866f1d:
  1. Authoritative dimension validation BEFORE any durable pending intent (#1–#4):
       - Extracts authoritative vector dimension `dim` from `X_arr`/`Y_arr` and
         `proposals`, rejecting broadcastable (length 1), undersized, and
         oversized `x_q` or `delta` vectors pre-entry with ZERO durable mutation
         and allowing subsequent valid writes to commit immediately.
  2. Authoritative stranded-generation detector (#11–#14):
       - `detect_stranded_generation_v264` reads the ACTUAL authoritative
         `stg.db:store_meta` keys `op_ledger_json` and `op_receipt_ledger_json`,
         reconciles them against `proposals WHERE status='committed'`, fails
         closed on missing/empty/malformed ledgers, AND verifies receipt content
         equality (`op_ledger_json[pid] == op_receipt_ledger_json[pid]`).
  3. Malformed / empty stored proposal JSON handling (#7–#8):
       - Rejects `None`, empty `""`, whitespace-only, and invalid JSON in
         `x_q_json`, `m_base_json`, `target_json` with structured
         `reason="malformed_proposal_record"` (NO unhandled `JSONDecodeError`).
  4. SQLite connection-shortcut cursor wrapping (#16–#17):
       - `_LexerZeroBusyConnV264.execute`, `executemany`, and `executescript`
         all execute via `self.cursor(_LexerZeroBusyCursorV264)` so EVERY
         cursor returned by connection shortcuts clamps `PRAGMA busy_timeout=0`.
  5. Exact IEEE-754 byte identity (#5–#6):
       - Compares `arr.tobytes()` (distinguishing `+0.0` vs `-0.0` and every
         adjacent representable `float64`) plus `np.array_equal`.
"""
from __future__ import annotations

import errno
import json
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
    _acquire_store_lock_v260,
    _active_store_lock_count,
    _check_unrecovered_ops_v260,
    _clamp_pragma_sql,
    _read_pending_dict,
)
from round261_worker import (  # noqa: F401
    _clamp_pragma_script_lexer,
    _restore_lost_pending_with_status,
)
from round263_worker import (  # noqa: F401
    _is_nonneg_int,
    _is_strict_int,
    validate_availability_v263,
)


def _exact_f64_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Zero-tolerance IEEE-754 equality (including signed zero distinction)."""
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def _parse_stored_vec(raw_json: Any, expected_dim: Optional[int], field_name: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    if not isinstance(raw_json, str) or not raw_json.strip():
        return None, f"empty_stored_{field_name}"
    try:
        parsed = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, f"invalid_json_{field_name}"
    if not isinstance(parsed, list) or len(parsed) == 0:
        return None, f"invalid_shape_stored_{field_name}"
    try:
        arr = np.asarray(parsed, dtype=np.float64)
    except (TypeError, ValueError):
        return None, f"non_numeric_stored_{field_name}"
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        return None, f"nonfinite_stored_{field_name}"
    if expected_dim is not None and arr.shape[0] != expected_dim:
        return None, f"dimension_mismatch_stored_{field_name}"
    return arr, None


def _authoritative_dim_from_args(args: tuple[Any, ...]) -> Optional[int]:
    """Extract authoritative vector dimension from X_arr (args[12]) / Y_arr (args[13])."""
    for idx in (12, 13):
        if len(args) > idx:
            try:
                arr = np.asarray(args[idx], dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] > 0:
                    return int(arr.shape[1])
            except Exception:
                continue
    return None


def _precheck_immutable_and_dim_v264(
    stg_p: Path,
    args: tuple[Any, ...],
) -> Optional[Dict[str, Any]]:
    """Authoritative dimension validation + zero-tolerance identity check BEFORE inner worker entry."""
    if len(args) <= 11:
        return None

    raw_fid, raw_trev, raw_brev = args[7], args[8], args[9]
    for nm, val in (("fact_id", raw_fid), ("target_rev", raw_trev), ("expected_base_rev", raw_brev)):
        if not _is_strict_int(val):
            return {
                "ok": False,
                "reason": "invalid_input_type",
                "field": nm,
                "committed": False,
                "mutated": False,
                "requires_recovery": False,
                "mutated_fields": [],
                "repair_status": "not_needed",
                "outcome": "invalid_input_rejected_before_inner_worker",
            }

    auth_dim = _authoritative_dim_from_args(args)

    def _validate_in(v: Any, nm: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
        try:
            arr = np.asarray(v, dtype=np.float64)
        except Exception:
            return None, f"malformed_vector_{nm}"
        if arr.ndim != 1 or arr.size == 0:
            return None, f"invalid_shape_{nm}"
        if not np.all(np.isfinite(arr)):
            return None, f"nonfinite_vector_{nm}"
        if auth_dim is not None and arr.shape[0] != auth_dim:
            return None, f"invalid_vector_dimension_{nm}"
        return arr, None

    x_q_in, err_q = _validate_in(args[10], "x_q")
    if err_q is not None or x_q_in is None:
        return {
            "ok": False,
            "reason": err_q or "invalid_x_q",
            "expected_dim": auth_dim,
            "committed": False,
            "mutated": False,
            "requires_recovery": False,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "invalid_input_rejected_before_inner_worker",
        }
    delta_in, err_d = _validate_in(args[11], "delta")
    if err_d is not None or delta_in is None:
        return {
            "ok": False,
            "reason": err_d or "invalid_delta",
            "expected_dim": auth_dim,
            "committed": False,
            "mutated": False,
            "requires_recovery": False,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "invalid_input_rejected_before_inner_worker",
        }

    # Even if X_arr/Y_arr were absent, x_q and delta must have identical lengths
    if x_q_in.shape != delta_in.shape:
        return {
            "ok": False,
            "reason": "invalid_vector_dimension_mismatch",
            "committed": False,
            "mutated": False,
            "requires_recovery": False,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "invalid_input_rejected_before_inner_worker",
        }

    if not stg_p.exists():
        return None

    session_id = str(args[5])
    prop_id = str(args[6])
    fact_id = int(raw_fid)
    target_rev = int(raw_trev)
    base_rev = int(raw_brev)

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
            except sqlite3.OperationalError as exc:
                if _is_lock_err(exc):
                    return {
                        "ok": False,
                        "reason": "sqlite_lock_timeout",
                        "committed": False,
                        "mutated": False,
                        "requires_recovery": False,
                        "mutated_fields": [],
                        "repair_status": "not_needed",
                        "outcome": "proposal_table_locked",
                    }
                return None
        finally:
            c.close()
    except sqlite3.OperationalError as exc:
        if _is_lock_err(exc):
            return {
                "ok": False,
                "reason": "sqlite_lock_timeout",
                "committed": False,
                "mutated": False,
                "requires_recovery": False,
                "mutated_fields": [],
                "repair_status": "not_needed",
                "outcome": "proposal_db_locked",
            }
        return {
            "ok": False,
            "reason": "unreadable_proposal_record",
            "committed": False,
            "mutated": False,
            "requires_recovery": True,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "proposal_db_unreadable",
        }

    if row is None:
        return None

    st_sess, st_fid, st_trev, st_brev, st_xq_j, st_bm_j, st_tgt_j, st_status = row
    if not (_is_strict_int(st_fid) and _is_strict_int(st_trev) and _is_strict_int(st_brev)):
        return {
            "ok": False,
            "reason": "malformed_proposal_record",
            "detail": "non_integral_stored_revision",
            "existing_status": str(st_status),
            "committed": False,
            "mutated": False,
            "requires_recovery": True,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "malformed_proposal_rejected",
        }

    st_xq, e1 = _parse_stored_vec(st_xq_j, auth_dim, "x_q_json")
    st_bm, e2 = _parse_stored_vec(st_bm_j, auth_dim, "m_base_json")
    st_tgt, e3 = _parse_stored_vec(st_tgt_j, auth_dim, "target_json")
    for err in (e1, e2, e3):
        if err is not None:
            return {
                "ok": False,
                "reason": "malformed_proposal_record",
                "detail": err,
                "existing_status": str(st_status),
                "committed": False,
                "mutated": False,
                "requires_recovery": True,
                "mutated_fields": [],
                "repair_status": "not_needed",
                "outcome": "malformed_proposal_rejected",
            }
    assert st_xq is not None and st_bm is not None and st_tgt is not None

    mismatch_fields: List[str] = []
    if str(st_sess) != session_id:
        mismatch_fields.append("session_id")
    if int(st_fid) != fact_id:
        mismatch_fields.append("fact_id")
    if int(st_trev) != target_rev:
        mismatch_fields.append("target_rev")
    if int(st_brev) != base_rev:
        mismatch_fields.append("expected_base_rev")
    if not _exact_f64_equal(st_xq, x_q_in):
        mismatch_fields.append("x_q")
    exp_tgt = st_bm + delta_in
    if not _exact_f64_equal(st_tgt, exp_tgt):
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


def detect_stranded_generation_v264(stg_p: Path) -> Dict[str, Any]:
    """Authoritative stranded-generation & receipt-content parity detector (#11–#14).

    Reads ACTUAL `stg.db:store_meta` keys `op_ledger_json` and
    `op_receipt_ledger_json` and reconciles against `proposals WHERE status='committed'`.
    FAILS CLOSED on missing, empty, unreadable, or divergent ledgers!
    """
    if not stg_p.exists():
        return {"is_consistent": False, "reason": "stg_db_missing"}
    try:
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "proposals" not in tables or "store_meta" not in tables:
                return {"is_consistent": False, "reason": "missing_authoritative_tables"}
            committed = sorted(
                str(r[0]) for r in c.execute("SELECT prop_id FROM proposals WHERE status='committed'").fetchall()
            )
            sm = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
        finally:
            c.close()
    except Exception as exc:
        return {"is_consistent": False, "reason": "unreadable_stg_db", "error": str(exc)}

    raw_op = sm.get("op_ledger_json")
    raw_rec = sm.get("op_receipt_ledger_json")
    if raw_op is None:
        return {"is_consistent": False, "reason": "missing_op_ledger_json", "committed_props": committed}
    if raw_rec is None:
        return {"is_consistent": False, "reason": "missing_op_receipt_ledger_json", "committed_props": committed}
    try:
        op_led = json.loads(raw_op)
        rec_led = json.loads(raw_rec)
    except Exception:
        return {"is_consistent": False, "reason": "malformed_ledger_json", "committed_props": committed}
    if not isinstance(op_led, dict) or not isinstance(rec_led, dict):
        return {"is_consistent": False, "reason": "invalid_ledger_type", "committed_props": committed}

    missing_ops = [pid for pid in committed if pid not in op_led]
    missing_recs = [pid for pid in committed if pid not in rec_led]
    content_mismatch = [
        pid for pid in committed
        if pid in op_led and pid in rec_led and op_led[pid] != rec_led[pid]
    ]
    is_ok = (len(missing_ops) == 0 and len(missing_recs) == 0 and len(content_mismatch) == 0)
    return {
        "is_consistent": is_ok,
        "reason": "ok" if is_ok else "ledger_parity_failure",
        "committed_props": committed,
        "missing_from_op_ledger": missing_ops,
        "missing_from_receipt_ledger": missing_recs,
        "receipt_content_mismatches": content_mismatch,
    }


_HOOK_LOCK = threading.Lock()
_ACTIVE_WORKERS = 0
_SAVED_CONNECT: Optional[Callable[..., sqlite3.Connection]] = None
_TLS = threading.local()


class _LexerZeroBusyCursorV264(sqlite3.Cursor):
    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return super().execute(sql, *e_args, **e_kwargs)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql_script, str):
            sql_script = _clamp_pragma_script_lexer(sql_script)
        return super().executescript(sql_script)


class _LexerZeroBusyConnV264(sqlite3.Connection):
    """Wraps ALL shortcut methods so returned cursors are ALWAYS `_LexerZeroBusyCursorV264` (#16)."""

    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        cur = self.cursor(_LexerZeroBusyCursorV264)
        return cur.execute(sql, *e_args, **e_kwargs)

    def executemany(self, sql: str, seq_of_parameters: Any) -> sqlite3.Cursor:  # type: ignore[override]
        cur = self.cursor(_LexerZeroBusyCursorV264)
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return cur.executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:  # type: ignore[override]
        cur = self.cursor(_LexerZeroBusyCursorV264)
        return cur.executescript(sql_script)

    def cursor(self, factory: Any = None) -> sqlite3.Cursor:  # type: ignore[override]
        if factory is None:
            return super().cursor(_LexerZeroBusyCursorV264)
        return super().cursor(factory)


def _tls_dispatch_connect_v264(*c_args: Any, **c_kwargs: Any) -> sqlite3.Connection:
    base_connect = _SAVED_CONNECT
    if base_connect is None:  # pragma: no cover
        base_connect = sqlite3.connect
    if getattr(_TLS, "zero_busy_depth", 0) > 0:
        c_kwargs["timeout"] = 0.0
        base_cls = c_kwargs.get("factory", sqlite3.Connection)
        if not issubclass(base_cls, _LexerZeroBusyConnV264):
            class _Combined(_LexerZeroBusyConnV264, base_cls):  # type: ignore[misc,valid-type]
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
def _scoped_zero_busy_connect_v264() -> Iterator[None]:
    global _ACTIVE_WORKERS, _SAVED_CONNECT
    with _HOOK_LOCK:
        if _ACTIVE_WORKERS == 0:
            _SAVED_CONNECT = sqlite3.connect
            sqlite3.connect = _tls_dispatch_connect_v264  # type: ignore[assignment]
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


def unified_staged_worker_v264(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Round 264 worker: authoritative dim validation, malformed JSON safety, shortcut cursor clamp."""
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

        if stg_p is not None:
            pre_chk = _precheck_immutable_and_dim_v264(stg_p, args)
            if pre_chk is not None:
                pre_chk["lock_budget_ms"] = lock_budget_ms
                pre_chk["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                return pre_chk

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

        with _scoped_zero_busy_connect_v264():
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
