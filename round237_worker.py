#!/usr/bin/env python3
"""
round237_worker.py — Round 237 FROZEN worker (P0 fixes from review 95da8ec).
NEVER edit after Phase A runs so ALL Round 237 manifests share ONE SHA-256!

Fixes ALL THREE critical recovery synchronization defects from review 95da8ec:
  1. #1 Recovery argument normalization:
       Binds args/kwargs via `inspect.signature(recover_and_reconcile_v225)`
       so positional, mixed, and keyword-based calls behave identically and
       NEVER silently skip ledger synchronization.
  2. #2 Unified checkpoint lock identity:
       Uses `bound.arguments["ck_p"]` (`idx.npz`) — NOT `args[2]` (`pub.db`)!
       Publication, migration, and recovery now ALL lock the exact same path.
  3. #3 Single cumulative deadline & truthful failure propagation:
       Passes remaining budget `max(0.0, deadline - time.monotonic())` to
       `reconcile_and_isolate_receipts_v236` and propagates `ok=False`,
       `reason=sync["reason"]`, `mutated=True`, `outcome="pending"` whenever
       synchronization fails or times out.
"""
from __future__ import annotations

import inspect
import os
import time
from pathlib import Path
from typing import Any, Dict

import round181_worker as _r181
from round236_worker import (  # noqa: F401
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
    reconcile_and_isolate_receipts_v236,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v236,
    update_eligibility_atomic_v166,
    validate_response_oracle_v236,
)

if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]

_REC_SIG = inspect.signature(recover_and_reconcile_v225)


def recover_and_reconcile_v237(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    """#1/#2/#3 Normalized args, true ck_p lock target, single cumulative deadline."""
    bound = _REC_SIG.bind(*args, **kwargs)
    bound.apply_defaults()
    stg_p = Path(bound.arguments["stg_p"])
    ck_p = Path(bound.arguments["ck_p"])
    budget = max(0.0, float(bound.arguments["lock_timeout_s"]))
    deadline = time.monotonic() + budget

    out = recover_and_reconcile_v225(*args, **kwargs)
    if isinstance(out, dict) and out.get("ok"):
        rem = max(0.0, deadline - time.monotonic())
        sync = reconcile_and_isolate_receipts_v236(stg_p, ck_p=ck_p, lock_timeout_s=rem)
        out["ledger_sync"] = sync
        if not sync.get("ok"):
            out["ok"] = False
            out["reason"] = str(sync.get("reason") or "ledger_sync_failed")
            out["committed"] = False
            out["mutated"] = True
            out["outcome"] = "pending"
    return out


unified_staged_worker_v237 = unified_staged_worker_v236
reconcile_and_isolate_receipts_v237 = reconcile_and_isolate_receipts_v236
validate_response_oracle_v237 = validate_response_oracle_v236
