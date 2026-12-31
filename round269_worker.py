#!/usr/bin/env python3
"""
round269_worker.py — Round 269 versioned worker (Batch A #1–#4 & Batch B #11–#18 from review 08480ce).
Leaves ALL prior workers (`round241_worker.py` through `round267_worker.py`) untouched.

Fixes BOTH P0 groups identified in independent native Windows review 08480ce:
  1. Critical checkpoint admission (#1–#4):
       - Distinguishes initial publication (no committed `ckpt_version >= 1` in
         `store_meta`) from missing, truncated, or corrupted committed checkpoints.
       - When `store_meta.ckpt_version >= 1`, `ck_p` MUST exist, parse as a valid
         `.npz` containing required arrays (`Y`, `X_mig`, `version`), match
         `store_meta.ckpt_sha256`, and match `store_meta.ckpt_version` BEFORE any
         durable mutation can occur!
  2. Complete historical durability & vanished-history verification (#11–#18):
       - `detect_stranded_generation_v269(stg_p, ck_p)` requires physical `ck_p`,
         reads `store_meta` inside a single consistent SQLite read transaction,
         and FAILS CLOSED on:
           * vanished history (empty `committed` / ledgers when `ckpt_version >= 1`),
           * generation gaps or duplicate version ownership (`versions != 1..N`),
           * terminal version mismatch vs `store_meta.ckpt_version` and `ck['version']`,
           * historical `op_sha` / `ckpt_sha256` mismatch vs `op_generation_bindings_json`,
           * missing/null/malformed ledger records, orphans, deleted proposals, or
             physical checkpoint digest mismatch.
"""
from __future__ import annotations

import errno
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
from round267_worker import (  # noqa: F401
    _is_hex64,
    _precheck_immutable_and_ckpt_dim_v267,
    _reject_pre,
    _sha256_file,
    _validate_ledger_entry_schema,
)


def _check_committed_checkpoint_authority(stg_p: Path, ck_p: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Distinguish initial publication from missing/truncated/corrupt committed checkpoint (#1–#4)."""
    if not stg_p.exists():
        return None
    try:
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            tbls = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "store_meta" not in tbls:
                return None
            sm = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
        finally:
            c.close()
    except sqlite3.OperationalError as exc:
        if _is_lock_err(exc):
            return _reject_pre("sqlite_lock_timeout", outcome="store_meta_locked")
        return _reject_pre("unreadable_store_meta", requires_recovery=True)

    raw_ver = sm.get("ckpt_version")
    if raw_ver is None:
        return None  # Initial publication before any committed generation
    try:
        meta_ver = int(raw_ver)
    except Exception:
        return _reject_pre("corrupt_meta_ckpt_version", requires_recovery=True)
    if meta_ver <= 0:
        return None  # Initial publication

    if ck_p is None or not ck_p.exists():
        return _reject_pre("committed_checkpoint_missing", expected_version=meta_ver, requires_recovery=True)

    meta_sha = sm.get("ckpt_sha256")
    actual_sha = _sha256_file(ck_p)
    if not _is_hex64(meta_sha) or str(meta_sha).lower() != actual_sha.lower():
        return _reject_pre("committed_checkpoint_digest_mismatch", expected_sha=meta_sha, actual_sha=actual_sha, requires_recovery=True)

    try:
        with np.load(ck_p) as z:
            for req in ("Y", "X_mig", "version"):
                if req not in z.files:
                    return _reject_pre("committed_checkpoint_missing_array", missing_array=req, requires_recovery=True)
            if z["Y"].ndim != 2 or z["X_mig"].ndim != 2 or z["Y"].shape != z["X_mig"].shape:
                return _reject_pre("committed_checkpoint_array_mismatch", requires_recovery=True)
            ck_ver = int(np.asarray(z["version"]).reshape(-1)[0])
            if ck_ver != meta_ver:
                return _reject_pre("committed_checkpoint_version_mismatch", expected_version=meta_ver, got_version=ck_ver, requires_recovery=True)
    except Exception as exc:
        return _reject_pre("committed_checkpoint_truncated_or_corrupt", error=str(exc), requires_recovery=True)

    return None


def detect_stranded_generation_v269(
    stg_p: Path,
    ck_p: Optional[Path],
) -> Dict[str, Any]:
    """Complete historical durability, continuity & vanished-history verifier (#11–#18)."""
    if ck_p is None:
        return {"is_consistent": False, "reason": "missing_physical_checkpoint_arg"}
    if not stg_p.exists():
        return {"is_consistent": False, "reason": "stg_db_missing"}
    if not ck_p.exists():
        return {"is_consistent": False, "reason": "checkpoint_file_missing"}

    actual_sha = _sha256_file(ck_p)
    try:
        with np.load(ck_p) as z:
            if "version" not in z.files or "Y" not in z.files or "X_mig" not in z.files:
                return {"is_consistent": False, "reason": "checkpoint_missing_required_arrays"}
            ck_ver = int(np.asarray(z["version"]).reshape(-1)[0])
    except Exception as exc:
        return {"is_consistent": False, "reason": "checkpoint_truncated_or_corrupt", "error": str(exc)}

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

    # Check meta version & physical checkpoint parity (#13, #18)
    raw_mv = sm.get("ckpt_version")
    if raw_mv is None:
        return {"is_consistent": False, "reason": "missing_meta_ckpt_version"}
    try:
        meta_ver = int(raw_mv)
    except Exception:
        return {"is_consistent": False, "reason": "corrupt_meta_ckpt_version"}
    if meta_ver != ck_ver:
        return {"is_consistent": False, "reason": "terminal_version_mismatch_ckpt_vs_meta", "meta_ver": meta_ver, "ckpt_ver": ck_ver}
    if sm.get("ckpt_sha256") != actual_sha:
        return {"is_consistent": False, "reason": "store_meta_ckpt_digest_mismatch"}

    raw_op = sm.get("op_ledger_json")
    raw_rec = sm.get("op_receipt_ledger_json")
    if raw_op is None or raw_rec is None:
        return {"is_consistent": False, "reason": "missing_authoritative_ledger"}
    try:
        op_led = json.loads(raw_op)
        rec_led = json.loads(raw_rec)
    except Exception:
        return {"is_consistent": False, "reason": "malformed_ledger_json"}
    if not isinstance(op_led, dict) or not isinstance(rec_led, dict):
        return {"is_consistent": False, "reason": "invalid_ledger_type"}

    # Vanished-history detection (#15): if durable generation >= 1 exists, history cannot be empty!
    if meta_ver >= 1 and (not committed or not op_led or not rec_led):
        return {
            "is_consistent": False,
            "reason": "vanished_history_with_durable_generation",
            "meta_ver": meta_ver,
            "committed_count": len(committed),
            "op_ledger_count": len(op_led),
            "receipt_ledger_count": len(rec_led),
        }

    bad_op = sorted(str(k) for k, v in op_led.items() if not _validate_ledger_entry_schema(v))
    bad_rec = sorted(str(k) for k, v in rec_led.items() if not _validate_ledger_entry_schema(v))
    if bad_op or bad_rec:
        return {"is_consistent": False, "reason": "invalid_ledger_entry_schema", "bad_op": bad_op, "bad_rec": bad_rec}

    op_keys = set(op_led.keys())
    rec_keys = set(rec_led.keys())
    if op_keys != committed or rec_keys != committed:
        return {
            "is_consistent": False,
            "reason": "bidirectional_key_mismatch",
            "missing_op": sorted(committed - op_keys),
            "missing_rec": sorted(committed - rec_keys),
            "orphan_op": sorted(op_keys - committed),
            "orphan_rec": sorted(rec_keys - committed),
        }

    # Content equality across both authoritative ledgers (#12, #14)
    mismatches = sorted(pid for pid in committed if op_led[pid] != rec_led[pid])
    if mismatches:
        return {"is_consistent": False, "reason": "receipt_content_mismatch", "mismatches": mismatches}

    # Generation continuity & duplicate version ownership check (#16)
    vers = [int(op_led[pid]["ckpt_version"]) for pid in committed]
    if len(vers) != len(set(vers)):
        return {"is_consistent": False, "reason": "duplicate_version_ownership", "versions": sorted(vers)}
    if meta_ver >= 1 and sorted(vers) != list(range(1, meta_ver + 1)):
        return {"is_consistent": False, "reason": "non_contiguous_generation_history", "expected_max": meta_ver, "versions": sorted(vers)}

    # Terminal digest ownership check (#13)
    if meta_ver >= 1:
        term_ops = [pid for pid in committed if int(op_led[pid]["ckpt_version"]) == meta_ver]
        if len(term_ops) != 1 or str(op_led[term_ops[0]]["ckpt_sha256"]).lower() != actual_sha.lower():
            return {"is_consistent": False, "reason": "terminal_ckpt_digest_mismatch", "terminal_ops": term_ops}

    # Cross-check against op_generation_bindings_json keyed by str(ckpt_version) (#11–#12, #14)
    raw_bind = sm.get("op_generation_bindings_json")
    if raw_bind:
        try:
            bindings = json.loads(raw_bind)
            if not isinstance(bindings, dict):
                return {"is_consistent": False, "reason": "malformed_bindings_json"}
            for pid in committed:
                ver_key = str(int(op_led[pid]["ckpt_version"]))
                if ver_key in bindings:
                    b = bindings[ver_key]
                    if not isinstance(b, dict):
                        return {"is_consistent": False, "reason": "malformed_binding_entry", "version": ver_key}
                    if "op_id" in b and str(b["op_id"]) != pid:
                        return {"is_consistent": False, "reason": "binding_op_id_mismatch", "version": ver_key, "prop_id": pid}
                    if "intended_gen" in b and int(b["intended_gen"]) != int(op_led[pid]["ckpt_version"]):
                        return {"is_consistent": False, "reason": "binding_version_mismatch", "prop_id": pid}
                    if "op_sha" in b and str(b["op_sha"]) != str(op_led[pid]["op_sha"]):
                        return {"is_consistent": False, "reason": "binding_op_sha_mismatch", "prop_id": pid}
                    if "ckpt_sha256" in b and str(b["ckpt_sha256"]) != str(op_led[pid]["ckpt_sha256"]):
                        return {"is_consistent": False, "reason": "binding_ckpt_sha_mismatch", "prop_id": pid}
        except Exception:
            return {"is_consistent": False, "reason": "malformed_bindings_json"}

    return {"is_consistent": True, "reason": "ok", "committed_props": sorted(committed), "terminal_version": meta_ver}


def unified_staged_worker_v269(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Round 269 worker: strict committed-checkpoint authority + v267 dimension/identity checks."""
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

        # CRITICAL Round 269 fix (#1–#4): reject missing/truncated/corrupt committed checkpoint BEFORE mutation!
        if stg_p is not None:
            ck_err = _check_committed_checkpoint_authority(stg_p, ck_p)
            if ck_err is not None:
                ck_err["lock_budget_ms"] = lock_budget_ms
                ck_err["total_elapsed_ms"] = round((time.perf_counter() - t_start) * 1000.0, 3)
                return ck_err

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
