#!/usr/bin/env python3
"""
round263_worker.py — Round 263 versioned worker (Batch A #1–#10 & Batch B #11, #16–#17 from review 2f25116).
Leaves ALL prior workers (`round241_worker.py` through `round261_worker.py`) untouched.

Fixes ALL THREE P0 engineering bugs reproduced on native Windows in review 2f25116:
  1. Exact zero-tolerance immutable operation identity (#1–#5, #9):
       - Replaces `np.allclose(..., atol=1e-12)` in the pre-entry conflict check
         with EXACT `np.array_equal` IEEE-754 equality (zero tolerance!), so
         1-ULP, `5e-13`, `1e-12`, and `2e-12` perturbations are ALL rejected
         before entering `unified_staged_worker_v241` — eliminating the
         stranded-generation / missing-receipt corruption completely!
       - Rejects malformed vector shapes, non-finite values, broadcasting
         mismatches, and non-integral/bool revisions BEFORE mutation.
       - Distinguishes missing proposals (`None`) from locked, malformed, and
         unreadable proposal records.
  2. Cursor-level `executescript` timeout clamping (#11–#12):
       - Overrides `executescript` on `_LexerZeroBusyCursorV263` using the
         byte-for-byte safe SQL lexer `_clamp_pragma_script_lexer`.
  3. Strict availability & service-contract validator (#16–#17):
       - `validate_availability_v263` rejects booleans, floats, negative counts,
         impossible conservation (`emitted + refused != total`), negative
         disclosure/mismatch counts, and non-finite / out-of-range thresholds
         (`NaN`, `inf`, `<0`, `>100`).
"""
from __future__ import annotations

import errno
import json
import math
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


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def _is_nonneg_int(v: Any) -> bool:
    return _is_strict_int(v) and int(v) >= 0


def validate_availability_v263(
    total: Any,
    emitted: Any,
    refused: Any,
    disclosures: Any = 0,
    mismatches: Any = 0,
    min_availability_pct: Any = 95.0,
) -> Dict[str, Any]:
    """Strict availability validator rejecting bools, negatives, NaN, and bad accounting."""
    for name, val in (
        ("total", total),
        ("emitted", emitted),
        ("refused", refused),
        ("disclosures", disclosures),
        ("mismatches", mismatches),
    ):
        if not _is_nonneg_int(val):
            return {"valid": False, "reason": f"invalid_count_{name}"}

    if (
        isinstance(min_availability_pct, bool)
        or not isinstance(min_availability_pct, (int, float))
        or not math.isfinite(float(min_availability_pct))
        or not (0.0 <= float(min_availability_pct) <= 100.0)
    ):
        return {"valid": False, "reason": "invalid_min_availability_threshold"}

    t_i, e_i, r_i, d_i, m_i = int(total), int(emitted), int(refused), int(disclosures), int(mismatches)
    if t_i <= 0:
        return {"valid": False, "reason": "zero_total_requests"}
    if e_i + r_i != t_i:
        return {"valid": False, "reason": "count_conservation_mismatch"}
    if d_i > 0:
        return {"valid": False, "reason": "nonzero_disclosures"}
    if m_i > 0:
        return {"valid": False, "reason": "nonzero_mismatches"}

    avail_pct = 100.0 * e_i / t_i
    if avail_pct < float(min_availability_pct):
        return {
            "valid": False,
            "reason": "below_min_availability",
            "availability_pct": round(avail_pct, 4),
            "min_availability_pct": float(min_availability_pct),
        }
    return {
        "valid": True,
        "reason": "ok",
        "availability_pct": round(avail_pct, 4),
        "min_availability_pct": float(min_availability_pct),
    }


def _validate_vector_input(v: Any, name: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
    try:
        arr = np.asarray(v, dtype=np.float64)
    except Exception:
        return None, f"malformed_vector_{name}"
    if arr.ndim != 1 or arr.size == 0:
        return None, f"invalid_shape_{name}"
    if not np.all(np.isfinite(arr)):
        return None, f"nonfinite_vector_{name}"
    return arr, None


def _precheck_immutable_conflict_v263(
    stg_p: Path,
    args: tuple[Any, ...],
) -> Optional[Dict[str, Any]]:
    """EXACT zero-tolerance immutable operation identity check BEFORE inner worker entry."""
    if len(args) <= 11:
        return None

    # Validate incoming revision types and vectors before touching any DB (#4).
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
    x_q_in, err_q = _validate_vector_input(args[10], "x_q")
    if err_q is not None or x_q_in is None:
        return {
            "ok": False,
            "reason": err_q or "invalid_x_q",
            "committed": False,
            "mutated": False,
            "requires_recovery": False,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "invalid_input_rejected_before_inner_worker",
        }
    delta_in, err_d = _validate_vector_input(args[11], "delta")
    if err_d is not None or delta_in is None:
        return {
            "ok": False,
            "reason": err_d or "invalid_delta",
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
                return None  # table does not exist yet on fresh DB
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
    mismatch_fields: List[str] = []
    if str(st_sess) != session_id:
        mismatch_fields.append("session_id")
    if int(st_fid) != fact_id:
        mismatch_fields.append("fact_id")
    if int(st_trev) != target_rev:
        mismatch_fields.append("target_rev")
    if int(st_brev) != base_rev:
        mismatch_fields.append("expected_base_rev")

    try:
        if st_xq_j:
            st_xq = np.asarray(json.loads(st_xq_j), dtype=np.float64)
            # EXACT ZERO-TOLERANCE IEEE-754 EQUALITY (fixes 5e-13 bypass!)
            if st_xq.shape != x_q_in.shape or not np.array_equal(st_xq, x_q_in):
                mismatch_fields.append("x_q")
        if st_bm_j and st_tgt_j:
            st_bm = np.asarray(json.loads(st_bm_j), dtype=np.float64)
            st_tgt = np.asarray(json.loads(st_tgt_j), dtype=np.float64)
            if st_bm.shape != delta_in.shape:
                mismatch_fields.append("delta_shape")
            else:
                exp_tgt = st_bm + delta_in
                if st_tgt.shape != exp_tgt.shape or not np.array_equal(st_tgt, exp_tgt):
                    mismatch_fields.append("delta_target")
    except (ValueError, TypeError, json.JSONDecodeError):
        return {
            "ok": False,
            "reason": "malformed_proposal_record",
            "existing_status": str(st_status),
            "committed": False,
            "mutated": False,
            "requires_recovery": True,
            "mutated_fields": [],
            "repair_status": "not_needed",
            "outcome": "malformed_proposal_rejected",
        }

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


_HOOK_LOCK = threading.Lock()
_ACTIVE_WORKERS = 0
_SAVED_CONNECT: Optional[Callable[..., sqlite3.Connection]] = None
_TLS = threading.local()


class _LexerZeroBusyCursorV263(sqlite3.Cursor):
    def execute(self, sql: str, *e_args: Any, **e_kwargs: Any) -> sqlite3.Cursor:  # type: ignore[override]
        if isinstance(sql, str):
            sql = _clamp_pragma_sql(sql)
        return super().execute(sql, *e_args, **e_kwargs)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:  # type: ignore[override]
        # CRITICAL Round 263 fix (#11): clamp cursor-level executescript too!
        if isinstance(sql_script, str):
            sql_script = _clamp_pragma_script_lexer(sql_script)
        return super().executescript(sql_script)


class _LexerZeroBusyConnV263(sqlite3.Connection):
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
            return super().cursor(_LexerZeroBusyCursorV263)
        return super().cursor(factory)


def _tls_dispatch_connect_v263(*c_args: Any, **c_kwargs: Any) -> sqlite3.Connection:
    base_connect = _SAVED_CONNECT
    if base_connect is None:  # pragma: no cover
        base_connect = sqlite3.connect
    if getattr(_TLS, "zero_busy_depth", 0) > 0:
        c_kwargs["timeout"] = 0.0
        base_cls = c_kwargs.get("factory", sqlite3.Connection)
        if not issubclass(base_cls, _LexerZeroBusyConnV263):
            class _Combined(_LexerZeroBusyConnV263, base_cls):  # type: ignore[misc,valid-type]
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
def _scoped_zero_busy_connect_v263() -> Iterator[None]:
    global _ACTIVE_WORKERS, _SAVED_CONNECT
    with _HOOK_LOCK:
        if _ACTIVE_WORKERS == 0:
            _SAVED_CONNECT = sqlite3.connect
            sqlite3.connect = _tls_dispatch_connect_v263  # type: ignore[assignment]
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


def unified_staged_worker_v263(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Round 263 worker: zero-tolerance identity + cursor executescript clamping."""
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
            pre_conflict = _precheck_immutable_conflict_v263(stg_p, args)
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

        with _scoped_zero_busy_connect_v263():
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
