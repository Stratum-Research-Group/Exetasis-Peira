#!/usr/bin/env python3
"""
round239_worker.py — Round 239 FROZEN worker (P0 fixes from review f41b639).
NEVER edit after Phase A runs so ALL Round 239 manifests share ONE SHA-256!

Fixes BOTH remaining correctness defects from independent review f41b639:
  1. #1/#2 Complete SQLite deadline propagation:
       Probes SQLite write availability with `timeout=rem` and
       `PRAGMA busy_timeout` BEFORE calling inherited `recover_and_reconcile_v225`,
       so an exclusive SQLite lock NEVER blocks beyond the caller's deadline.
       Returns structured `sqlite_lock_timeout` with `mutated=False`.
  2. #3 Accurate mutation reporting on receipt migration/import:
       Compares exact `(op_ledger_json, op_receipt_ledger_json,
       quarantined_receipts_json)` blobs before and after reconciliation.
       Reports `mutated=True, idempotent_noop=False` whenever ANY canonical
       import, mirror repair, or quarantine occurs, and `mutated=False,
       idempotent_noop=True` on a genuine second noop.
"""
from __future__ import annotations

import inspect
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

import round181_worker as _r181
from round238_worker import (  # noqa: F401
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
    _select_global_id_tiesafe_v227,
    _verify_durable_receipt,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v238,
    update_eligibility_atomic_v166,
    validate_response_oracle_v238,
)

if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]

_REC_SIG = inspect.signature(recover_and_reconcile_v225)


def _probe_sqlite_write_deadline(sp: Path, rem: float) -> Optional[Dict[str, Any]]:
    """Pre-flight SQLite write-lock probe strictly bounded by `rem` seconds."""
    if not sp.exists():
        return None
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(sp), timeout=max(0.0, rem), isolation_level=None)
        conn.execute(f"PRAGMA busy_timeout = {int(max(0.0, rem) * 1000.0)}")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ROLLBACK")
        return None
    except sqlite3.OperationalError as exc:
        msg = str(exc)
        low = msg.lower()
        reason = "sqlite_lock_timeout" if ("locked" in low or "busy" in low) else "sqlite_operational_error"
        return {"ok": False, "reason": reason, "error": msg, "committed": False, "mutated": False, "outcome": "unchanged"}
    finally:
        if conn is not None:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            conn.close()


def _reconcile_receipts_diff_in_txn(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Reconciles ledgers and returns exact `changed` flag across all 3 meta keys."""
    sm = _read_store_meta_rw(conn)
    cur_ver = int(sm["ckpt_version"]) if "ckpt_version" in sm else 0
    old_a = sm.get("op_ledger_json", "{}")
    old_b = sm.get("op_receipt_ledger_json", "{}")
    old_q = sm.get("quarantined_receipts_json", "{}")

    led_a: Dict[str, Any] = json.loads(old_a)
    led_b: Dict[str, Any] = json.loads(old_b)
    quarantined: Dict[str, Any] = json.loads(old_q)
    unified: Dict[str, Any] = {}
    preserved = 0
    isolated = 0

    for pid in sorted(set(led_a.keys()) | set(led_b.keys())):
        ra, rb = led_a.get(pid), led_b.get(pid)
        if ra is not None and rb is not None and ra != rb:
            quarantined[pid] = {"reason": "receipt_ledger_divergence", "op_ledger": ra, "op_receipt_ledger": rb}
            isolated += 1
            continue
        cand = ra if ra is not None else rb
        ok_ev, reason = _verify_durable_receipt(conn, pid, cand, cur_ver)
        if not ok_ev:
            quarantined[pid] = {"reason": reason, "entry": cand}
            isolated += 1
            continue
        unified[pid] = cand
        preserved += 1

    new_blob = json.dumps(unified, sort_keys=True)
    new_q = json.dumps(quarantined, sort_keys=True)
    changed = bool(new_blob != old_a or new_blob != old_b or new_q != old_q)
    if changed:
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (new_blob,))
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (new_blob,))
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('quarantined_receipts_json', ?)", (new_q,))
    return {"unified": unified, "preserved": preserved, "quarantined": isolated, "changed": changed}


def reconcile_and_isolate_receipts_v239(
    stg_p: Path | str,
    ck_p: Optional[Path | str] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """#3 Exact diff-based mutation reporting + #1 strict SQLite deadline."""
    sp = Path(stg_p)
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    lock_target = Path(ck_p) if ck_p is not None else Path(str(sp) + ".ckpt")
    lock_cm = cross_process_and_local_lock_deadline_v206(lock_target, deadline=deadline, budget_ms=budget * 1000.0)
    try:
        lock_cm.__enter__()
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "mutated": False, "idempotent_noop": False, "outcome": "unchanged"}
    try:
        rem = max(0.0, deadline - time.monotonic())
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(sp), timeout=rem, isolation_level=None)
            conn.execute(f"PRAGMA busy_timeout = {int(rem * 1000.0)}")
            conn.execute("BEGIN IMMEDIATE")
            res = _reconcile_receipts_diff_in_txn(conn)
            conn.execute("COMMIT")
            changed = bool(res["changed"])
            return {
                "ok": True,
                "preserved": res["preserved"],
                "quarantined": res["quarantined"],
                "unified_count": len(res["unified"]),
                "mutated": changed,
                "idempotent_noop": (not changed),
                "outcome": "reconciled" if changed else "unchanged",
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
            return {"ok": False, "reason": reason, "error": msg, "mutated": False, "idempotent_noop": False, "outcome": "unchanged"}
        finally:
            if conn is not None:
                conn.close()
    finally:
        lock_cm.__exit__(None, None, None)


def recover_and_reconcile_v239(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """#1/#2/#3 Pre-flight SQLite deadline probe + exact diff mutation propagation."""
    bound = _REC_SIG.bind(*args, **kwargs)
    bound.apply_defaults()
    stg_p = Path(bound.arguments["stg_p"])
    ck_p = Path(bound.arguments["ck_p"])
    budget = max(0.0, float(bound.arguments["lock_timeout_s"]))
    deadline = time.monotonic() + budget

    # #1 Pre-flight SQLite write-lock check strictly bounded by caller deadline!
    probe_err = _probe_sqlite_write_deadline(stg_p, max(0.0, deadline - time.monotonic()))
    if probe_err is not None:
        return probe_err

    rem_rec = max(0.0, deadline - time.monotonic())
    call_kw = dict(bound.arguments)
    call_kw["lock_timeout_s"] = rem_rec
    out = recover_and_reconcile_v225(**call_kw)
    if isinstance(out, dict) and out.get("ok"):
        rem_sync = max(0.0, deadline - time.monotonic())
        sync = reconcile_and_isolate_receipts_v239(stg_p, ck_p=ck_p, lock_timeout_s=rem_sync)
        out["ledger_sync"] = sync
        if not sync.get("ok"):
            is_noop = bool(out.get("idempotent_noop"))
            did_mutate = False if is_noop else bool(out.get("mutated", False))
            out["ok"] = False
            out["reason"] = str(sync.get("reason") or "ledger_sync_failed")
            out["committed"] = False
            out["mutated"] = did_mutate
            out["outcome"] = "pending" if did_mutate else "unchanged"
        elif sync.get("mutated"):
            # #3 Propagate durable migration/repair mutation truthfully!
            out["mutated"] = True
            out["idempotent_noop"] = False
            out["outcome"] = "reconciled"
    return out


unified_staged_worker_v239 = unified_staged_worker_v238
validate_response_oracle_v239 = validate_response_oracle_v238
