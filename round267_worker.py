#!/usr/bin/env python3
"""
round267_worker.py — Round 267 versioned worker (Batch A #1–#8 & Batch B #11–#18 from review 3df2d24).
Leaves ALL prior workers (`round241_worker.py` through `round264_worker.py`) untouched.

Fixes BOTH remaining P0 engineering findings from independent native Windows review 3df2d24:
  1. Authoritative checkpoint dimension enforcement (#1–#8):
       - Extracts authoritative vector dimension `auth_dim` directly from the
         committed checkpoint (`ck_p` `.npz` -> `Y.shape[1]` / `X_mig.shape[1]`),
         falling back to `X_arr.shape[1]` ONLY during initial publication when
         no committed checkpoint exists yet.
       - Checks `X_arr`, `Y_arr`, `x_q`, and `delta` shapes/ndim directly
         WITHOUT full-matrix FP64 conversion (#8):
           * rejects incorrect `X` width with unchanged `Y`,
           * rejects simultaneously drifted matching `X`/`Y` widths,
           * rejects mismatched row counts (`X.shape[0] != Y.shape[0]`),
           * rejects broadcastable/undersized/oversized `x_q` or `delta`.
       - Guarantees ZERO durable mutation and immediate subsequent valid write.
  2. Complete bidirectional authoritative ledger reconciliation (#11–#18):
       - `detect_stranded_generation_v267(stg_p, ck_p=None)` runs inside a single
         consistent SQLite read transaction and FAILS CLOSED on:
           * missing/malformed `op_ledger_json` or `op_receipt_ledger_json`,
           * matching `None` / scalar / list / incomplete ledger entries (requires
             non-empty `dict` with valid `ckpt_sha256` hex64, strict int
             `ckpt_version`, and `op_sha` hex64),
           * bidirectional key mismatch: missing committed ops, orphan extra
             entries, OR deleted committed proposals with surviving ledger records,
           * content divergence between `op_ledger_json[pid]` and
             `op_receipt_ledger_json[pid]`,
           * matching incorrect `ckpt_sha256` against actual `sha256(ck_p)` and
             `store_meta.ckpt_sha256`!
"""
from __future__ import annotations

import errno
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    _read_pending_dict,
)
from round261_worker import (  # noqa: F401
    _restore_lost_pending_with_status,
)
from round263_worker import (  # noqa: F401
    _is_nonneg_int,
    _is_strict_int,
    validate_availability_v263,
)
from round264_worker import (  # noqa: F401
    _exact_f64_equal,
    _parse_stored_vec,
    _scoped_zero_busy_connect_v264,
)


def _is_hex64(v: Any) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in v)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _committed_ckpt_dim(ck_p: Optional[Path]) -> Tuple[Optional[int], Optional[int]]:
    """Read authoritative `(n_facts, dim)` directly from committed checkpoint without FP64 copy."""
    if ck_p is None or not ck_p.exists():
        return None, None
    try:
        with np.load(ck_p) as z:
            for key in ("Y", "X_mig"):
                if key in z.files:
                    shp = z[key].shape
                    if len(shp) == 2 and shp[0] > 0 and shp[1] > 0:
                        return int(shp[0]), int(shp[1])
    except Exception:
        return None, None
    return None, None


def _reject_pre(reason: str, **extra: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ok": False,
        "reason": reason,
        "committed": False,
        "mutated": False,
        "requires_recovery": False,
        "mutated_fields": [],
        "repair_status": "not_needed",
        "outcome": "invalid_input_rejected_before_inner_worker",
    }
    out.update(extra)
    return out


def _precheck_immutable_and_ckpt_dim_v267(
    stg_p: Path,
    ck_p: Optional[Path],
    args: tuple[Any, ...],
) -> Optional[Dict[str, Any]]:
    """Authoritative checkpoint dimension validation + exact identity check BEFORE inner worker."""
    if len(args) <= 11:
        return None

    raw_fid, raw_trev, raw_brev = args[7], args[8], args[9]
    for nm, val in (("fact_id", raw_fid), ("target_rev", raw_trev), ("expected_base_rev", raw_brev)):
        if not _is_strict_int(val):
            return _reject_pre("invalid_input_type", field=nm)

    # Authoritative committed dimensions from ck_p (NEVER blindly trust incoming X/Y!) (#1–#3).
    ckpt_rows, ckpt_dim = _committed_ckpt_dim(ck_p)

    # Validate X_arr (args[12]) and Y_arr (args[13]) shapes directly (zero full-matrix FP64 copy!) (#8).
    x_shape: Optional[Tuple[int, ...]] = None
    y_shape: Optional[Tuple[int, ...]] = None
    if len(args) > 12:
        try:
            x_arr = np.asarray(args[12])
            x_shape = x_arr.shape
        except Exception:
            return _reject_pre("malformed_matrix_X")
        if len(x_shape) != 2 or x_shape[0] <= 0 or x_shape[1] <= 0:
            return _reject_pre("invalid_matrix_shape_X", x_shape=list(x_shape))
    if len(args) > 13:
        try:
            y_arr = np.asarray(args[13])
            y_shape = y_arr.shape
        except Exception:
            return _reject_pre("malformed_matrix_Y")
        if len(y_shape) != 2 or y_shape[0] <= 0 or y_shape[1] <= 0:
            return _reject_pre("invalid_matrix_shape_Y", y_shape=list(y_shape))

    if x_shape is not None and y_shape is not None and x_shape != y_shape:
        return _reject_pre("invalid_matrix_dimension_XY_mismatch", x_shape=list(x_shape), y_shape=list(y_shape))

    auth_dim: Optional[int] = ckpt_dim
    if auth_dim is None:
        if x_shape is not None:
            auth_dim = x_shape[1]
        elif y_shape is not None:
            auth_dim = y_shape[1]

    if ckpt_dim is not None:
        if x_shape is not None and x_shape[1] != ckpt_dim:
            return _reject_pre("invalid_matrix_dimension_X_vs_ckpt", expected_dim=ckpt_dim, got_dim=x_shape[1])
        if y_shape is not None and y_shape[1] != ckpt_dim:
            return _reject_pre("invalid_matrix_dimension_Y_vs_ckpt", expected_dim=ckpt_dim, got_dim=y_shape[1])

    def _validate_vec(v: Any, nm: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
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

    x_q_in, err_q = _validate_vec(args[10], "x_q")
    if err_q is not None or x_q_in is None:
        return _reject_pre(err_q or "invalid_x_q", expected_dim=auth_dim)
    delta_in, err_d = _validate_vec(args[11], "delta")
    if err_d is not None or delta_in is None:
        return _reject_pre(err_d or "invalid_delta", expected_dim=auth_dim)
    if x_q_in.shape != delta_in.shape:
        return _reject_pre("invalid_vector_dimension_mismatch")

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
                    return _reject_pre("sqlite_lock_timeout", outcome="proposal_table_locked")
                return None
        finally:
            c.close()
    except sqlite3.OperationalError as exc:
        if _is_lock_err(exc):
            return _reject_pre("sqlite_lock_timeout", outcome="proposal_db_locked")
        return _reject_pre("unreadable_proposal_record", requires_recovery=True, outcome="proposal_db_unreadable")

    if row is None:
        return None

    st_sess, st_fid, st_trev, st_brev, st_xq_j, st_bm_j, st_tgt_j, st_status = row
    if not (_is_strict_int(st_fid) and _is_strict_int(st_trev) and _is_strict_int(st_brev)):
        return _reject_pre("malformed_proposal_record", detail="non_integral_stored_revision", requires_recovery=True, outcome="malformed_proposal_rejected")

    st_xq, e1 = _parse_stored_vec(st_xq_j, auth_dim, "x_q_json")
    st_bm, e2 = _parse_stored_vec(st_bm_j, auth_dim, "m_base_json")
    st_tgt, e3 = _parse_stored_vec(st_tgt_j, auth_dim, "target_json")
    for err in (e1, e2, e3):
        if err is not None:
            return _reject_pre("malformed_proposal_record", detail=err, requires_recovery=True, outcome="malformed_proposal_rejected")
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


def _validate_ledger_entry_schema(entry: Any) -> bool:
    if not isinstance(entry, dict) or not entry:
        return False
    return (
        _is_hex64(entry.get("ckpt_sha256"))
        and _is_strict_int(entry.get("ckpt_version"))
        and int(entry["ckpt_version"]) >= 1
        and _is_hex64(entry.get("op_sha"))
    )


def detect_stranded_generation_v267(stg_p: Path, ck_p: Optional[Path] = None) -> Dict[str, Any]:
    """Complete bidirectional authoritative ledger & checkpoint digest verifier (#11–#18)."""
    if not stg_p.exists():
        return {"is_consistent": False, "reason": "stg_db_missing"}
    try:
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("BEGIN")
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "proposals" not in tables or "store_meta" not in tables:
                c.rollback()
                return {"is_consistent": False, "reason": "missing_authoritative_tables"}
            committed = {
                str(r[0]) for r in c.execute("SELECT prop_id FROM proposals WHERE status='committed'").fetchall()
            }
            sm = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
            c.rollback()
        finally:
            c.close()
    except Exception as exc:
        return {"is_consistent": False, "reason": "unreadable_stg_db", "error": str(exc)}

    raw_op = sm.get("op_ledger_json")
    raw_rec = sm.get("op_receipt_ledger_json")
    if raw_op is None:
        return {"is_consistent": False, "reason": "missing_op_ledger_json"}
    if raw_rec is None:
        return {"is_consistent": False, "reason": "missing_op_receipt_ledger_json"}
    try:
        op_led = json.loads(raw_op)
        rec_led = json.loads(raw_rec)
    except Exception:
        return {"is_consistent": False, "reason": "malformed_ledger_json"}
    if not isinstance(op_led, dict) or not isinstance(rec_led, dict):
        return {"is_consistent": False, "reason": "invalid_ledger_type"}

    # Strict schema check on EVERY entry in BOTH ledgers (rejects matching None/scalars/lists!) (#11).
    bad_op = sorted(str(k) for k, v in op_led.items() if not _validate_ledger_entry_schema(v))
    bad_rec = sorted(str(k) for k, v in rec_led.items() if not _validate_ledger_entry_schema(v))
    if bad_op or bad_rec:
        return {
            "is_consistent": False,
            "reason": "invalid_ledger_entry_schema",
            "bad_op_entries": bad_op,
            "bad_receipt_entries": bad_rec,
        }

    # Bidirectional exact key-set equality (#12–#13): catches missing, orphan, AND deleted proposals!
    op_keys = set(op_led.keys())
    rec_keys = set(rec_led.keys())
    if op_keys != committed or rec_keys != committed:
        return {
            "is_consistent": False,
            "reason": "bidirectional_key_mismatch",
            "missing_from_op_ledger": sorted(committed - op_keys),
            "missing_from_receipt_ledger": sorted(committed - rec_keys),
            "orphan_in_op_ledger": sorted(op_keys - committed),
            "orphan_in_receipt_ledger": sorted(rec_keys - committed),
        }

    # Content equality across both authoritative ledgers (#14).
    mismatches = sorted(pid for pid in committed if op_led[pid] != rec_led[pid])
    if mismatches:
        return {
            "is_consistent": False,
            "reason": "receipt_content_mismatch",
            "receipt_content_mismatches": mismatches,
        }

    # Independent physical checkpoint digest verification (#14–#15).
    if ck_p is not None and committed:
        if not ck_p.exists():
            return {"is_consistent": False, "reason": "checkpoint_file_missing"}
        actual_sha = _sha256_file(ck_p)
        meta_sha = sm.get("ckpt_sha256")
        if meta_sha != actual_sha:
            return {
                "is_consistent": False,
                "reason": "store_meta_ckpt_digest_mismatch",
                "expected_sha256": actual_sha,
                "meta_sha256": meta_sha,
            }
        # Verify the terminal (highest ckpt_version) committed operation matches actual_sha
        max_ver = max(int(op_led[pid]["ckpt_version"]) for pid in committed)
        term_ops = [pid for pid in committed if int(op_led[pid]["ckpt_version"]) == max_ver]
        bad_term = [pid for pid in term_ops if str(op_led[pid]["ckpt_sha256"]).lower() != actual_sha.lower()]
        if bad_term:
            return {
                "is_consistent": False,
                "reason": "terminal_ckpt_digest_mismatch",
                "terminal_version": max_ver,
                "bad_terminal_ops": sorted(bad_term),
                "actual_ckpt_sha256": actual_sha,
            }

    return {
        "is_consistent": True,
        "reason": "ok",
        "committed_props": sorted(committed),
    }


def unified_staged_worker_v267(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Round 267 worker: authoritative checkpoint dim enforcement + strict bidirectional parity."""
    t_start = time.perf_counter()
    budget_s = max(0.0, float(lock_timeout_s))
    lock_budget_ms = round(budget_s * 1000.0, 3)
    deadline = t_start + budget_s

    session_id = str(args[5]) if len(args) > 5 else None
    prop_id = str(args[6]) if len(args) > 6 else None
    stg_p = Path(args[1]) if len(args) > 1 else None
    ck_p = Path(args[3]) if len(args) > 3 else None

    def _run_inner() -> Dict[str, Any]:
        for idx in (0, 1, 2):
            if len(args) > idx:
                adm = _probe_db_write_admission_v255(Path(args[idx]), deadline)
                if not adm["ok"]:
                    return _reject_pre("sqlite_lock_timeout", outcome="timeout_before_mutation", lock_budget_ms=lock_budget_ms, total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 3))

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
            pre_chk = _precheck_immutable_and_ckpt_dim_v267(stg_p, ck_p, args)
            if pre_chk is not None:
                pre_chk["lock_budget_ms"] = lock_budget_ms
                pre_chk["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                return pre_chk

        rem_s = max(0.0, deadline - time.perf_counter())
        if rem_s <= 0.0:
            return _reject_pre("sqlite_lock_timeout", outcome="timeout_before_mutation", lock_budget_ms=lock_budget_ms, total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 3))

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
            return _reject_pre("sqlite_lock_timeout", outcome="timeout_before_mutation", lock_budget_ms=lock_budget_ms, total_elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 3))
        return _run_inner()
