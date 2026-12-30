#!/usr/bin/env python3
"""
round238_worker.py — Round 238 FROZEN worker (P0 fixes from review 6dd414f).
NEVER edit after Phase A runs so ALL Round 238 manifests share ONE SHA-256!

Fixes BOTH engineering issues from independent review 6dd414f:
  1. #1 SQLite cumulative deadline enforcement:
       Removes the `max(0.1, budget)` floor in `reconcile_and_isolate_receipts_v238`,
       passes exact remaining `max(0.0, rem)` plus `PRAGMA busy_timeout`, and
       catches `sqlite3.OperationalError` to return structured `lock_timeout` /
       `sqlite_operational_error` responses (never uncaught exceptions).
  2. #2 Truthful mutation classification in `recover_and_reconcile_v238`:
       When recovery returned `idempotent_noop=True` (no tracked durable state
       changed) and subsequent ledger sync fails/times out, returns
       `mutated=False, outcome="unchanged"` instead of `mutated=True`.
"""
from __future__ import annotations

import inspect
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

import round181_worker as _r181
from round237_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _HEX64_RE,
    _LocalOSProxy,
    _ORIG_OS_REPLACE,
    _clear_pending_op_digest,
    _empty_refusal,
    _file_sha256,
    _get_thread_handlers,
    _is_strict_nonneg_int_list,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _reconcile_receipts_in_txn,
    _select_global_id_tiesafe_v227,
    _verify_durable_receipt,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v237,
    update_eligibility_atomic_v166,
    validate_response_oracle_v237,
)

if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]

_REC_SIG = inspect.signature(recover_and_reconcile_v225)


def reconcile_and_isolate_receipts_v238(
    stg_p: Path | str,
    ck_p: Optional[Path | str] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """#1 Strict cumulative deadline with zero 100ms floor & structured OperationalError."""
    sp = Path(stg_p)
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    lock_target = Path(ck_p) if ck_p is not None else Path(str(sp) + ".ckpt")
    lock_cm = cross_process_and_local_lock_deadline_v206(lock_target, deadline=deadline, budget_ms=budget * 1000.0)
    try:
        lock_cm.__enter__()
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "mutated": False, "outcome": "unchanged"}
    try:
        rem = max(0.0, deadline - time.monotonic())
        busy_ms = int(rem * 1000.0)
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(sp), timeout=rem, isolation_level=None)
            conn.execute(f"PRAGMA busy_timeout = {busy_ms}")
            conn.execute("BEGIN IMMEDIATE")
            res = _reconcile_receipts_in_txn(conn)
            conn.execute("COMMIT")
            return {
                "ok": True,
                "preserved": res["preserved"],
                "quarantined": res["quarantined"],
                "unified_count": len(res["unified"]),
                "mutated": bool(res["quarantined"] > 0),
                "outcome": "reconciled",
            }
        except sqlite3.OperationalError as exc:
            if conn is not None and conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            msg = str(exc)
            low = msg.lower()
            reason = "sqlite_lock_timeout" if ("locked" in low or "busy" in low) else "sqlite_operational_error"
            return {"ok": False, "reason": reason, "error": msg, "mutated": False, "outcome": "unchanged"}
        finally:
            if conn is not None:
                conn.close()
    finally:
        lock_cm.__exit__(None, None, None)


def recover_and_reconcile_v238(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """#1/#2 Normalized args, true ck_p lock, single cumulative deadline, truthful mutation."""
    bound = _REC_SIG.bind(*args, **kwargs)
    bound.apply_defaults()
    stg_p = Path(bound.arguments["stg_p"])
    ck_p = Path(bound.arguments["ck_p"])
    budget = max(0.0, float(bound.arguments["lock_timeout_s"]))
    deadline = time.monotonic() + budget

    out = recover_and_reconcile_v225(*args, **kwargs)
    if isinstance(out, dict) and out.get("ok"):
        rem = max(0.0, deadline - time.monotonic())
        sync = reconcile_and_isolate_receipts_v238(stg_p, ck_p=ck_p, lock_timeout_s=rem)
        out["ledger_sync"] = sync
        if not sync.get("ok"):
            is_noop = bool(out.get("idempotent_noop"))
            did_mutate = False if is_noop else bool(out.get("mutated", False))
            out["ok"] = False
            out["reason"] = str(sync.get("reason") or "ledger_sync_failed")
            out["committed"] = False
            out["mutated"] = did_mutate
            out["outcome"] = "pending" if did_mutate else "unchanged"
    return out


unified_staged_worker_v238 = unified_staged_worker_v237
validate_response_oracle_v238 = validate_response_oracle_v237
