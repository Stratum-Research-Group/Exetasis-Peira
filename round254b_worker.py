#!/usr/bin/env python3
"""
round254b_worker.py — Round 254b versioned worker.
Leaves frozen `round241_worker.py` (`11382e622462...`) AND `round254_worker.py`
(`074d0f3c85e3...`) completely untouched.

Fixes the P0 competing-writer defect discovered in Round 254 Part 2:
  - When a prior writer crashed immediately after `pub.db` COMMIT (leaving
    `pending_op_digests_json` non-empty or a committed `publications` row
    missing from `op_ledger_json` / `op_receipt_ledger_json`), `round241_worker`
    and `round254_worker` allowed a competing writer to commit the next
    generation, permanently orphaning the crashed op's receipt.
  - `unified_staged_worker_v254b` enforces the same monotonic deadline admission
    probe as `v254` AND fails closed with `reason="pending_recovery_required"`
    whenever another op is pending or missing a durable receipt.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from round241_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _read_store_meta_rw,
    publish_membership_snapshot_v179,
    reconcile_and_isolate_receipts_v241,
    recover_and_reconcile_v241,
    unified_staged_worker_v241,
    update_eligibility_atomic_v166,
)
from round254_worker import (  # noqa: F401
    _probe_db_write_admission_v254,
    bounded_sqlite_tx_v254,
)


def _check_unrecovered_ops_v254b(
    stg_p: Path,
    pub_p: Path,
    current_op_id: str,
) -> Dict[str, Any]:
    """Fail-closed check for pending ops or journal rows missing receipts."""
    pending_other: List[str] = []
    missing_receipts: List[str] = []

    if stg_p.exists():
        c = sqlite3.connect(str(stg_p), timeout=0.0)
        try:
            c.execute("PRAGMA busy_timeout=0")
            meta = _read_store_meta_rw(c)
        except sqlite3.OperationalError:
            return {"ok": False, "reason": "sqlite_lock_timeout", "pending_other": [], "missing_receipts": []}
        finally:
            c.close()

        pending = json.loads(meta.get("pending_op_digests_json", "{}") or "{}")
        pending_other = sorted(k for k in pending.keys() if k != current_op_id)
        op_ledger = json.loads(meta.get("op_ledger_json", "{}") or "{}")
        rc_ledger = json.loads(meta.get("op_receipt_ledger_json", "{}") or "{}")

        if pub_p.exists():
            pc = sqlite3.connect(str(pub_p), timeout=0.0)
            try:
                pc.execute("PRAGMA busy_timeout=0")
                rows = pc.execute("SELECT idempotency_key FROM publications ORDER BY version").fetchall()
            except sqlite3.OperationalError:
                return {"ok": False, "reason": "sqlite_lock_timeout", "pending_other": pending_other, "missing_receipts": []}
            finally:
                pc.close()
            for (ikey,) in rows:
                if ikey == current_op_id:
                    continue
                if ikey not in op_ledger or ikey not in rc_ledger:
                    missing_receipts.append(str(ikey))

    if pending_other or missing_receipts:
        return {
            "ok": False,
            "reason": "pending_recovery_required",
            "pending_other": pending_other,
            "missing_receipts": sorted(set(missing_receipts)),
        }
    return {"ok": True, "reason": "clean", "pending_other": [], "missing_receipts": []}


def unified_staged_worker_v254b(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Deadline-hardened + recovery-gated wrapper around frozen `unified_staged_worker_v241`."""
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    for idx in (0, 1, 2):
        if len(args) > idx:
            adm = _probe_db_write_admission_v254(Path(args[idx]), deadline)
            if not adm["ok"]:
                return {
                    "ok": False,
                    "reason": "sqlite_lock_timeout",
                    "committed": False,
                    "mutated": False,
                    "outcome": "timeout_before_mutation",
                }
    if len(args) > 5:
        gate = _check_unrecovered_ops_v254b(Path(args[1]), Path(args[2]), str(args[5]))
        if not gate["ok"]:
            return {
                "ok": False,
                "reason": gate["reason"],
                "pending_other": gate["pending_other"],
                "missing_receipts": gate["missing_receipts"],
                "committed": False,
                "mutated": False,
                "outcome": "blocked_pending_recovery",
            }
    rem_s = max(0.0, deadline - time.monotonic())
    if rem_s <= 0.0:
        return {
            "ok": False,
            "reason": "sqlite_lock_timeout",
            "committed": False,
            "mutated": False,
            "outcome": "timeout_before_mutation",
        }
    return unified_staged_worker_v241(
        *args, lock_timeout_s=rem_s, ckpt_version=ckpt_version, **kwargs
    )
