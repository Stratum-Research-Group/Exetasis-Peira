#!/usr/bin/env python3
"""
round194_worker.py — Round 194 fixes (review commit b6cf49c):
  - #1 Request-specific snapshot validity (`validate_request_specific_v194`):
       Prevents substituting an earlier allowlisted response `(1, 1, 1)` when
       `(req_gen=2, req_mv=2, req_min_ar=2)` was requested! Explicitly checks:
         * `int(raw_gen) == int(req_gen)`
         * `int(raw_mv) == int(req_mv)`
         * `int(raw_ar) >= int(req_min_ar)` AND `int(raw_ar) == int(exp_exact_ar)`
         * exact raw types & exact `act`, `dor`, `comb`, `revs`, `store_id`.
  - #2 Exact completion & refusal reconciliation (`evaluate_concurrent_v194`):
       Enforces non-negative strict-int counts, exact request-ID set equality
       `set(seen_request_ids) == set(range(total_scheduled))`, exact total
       `served_ok + transient_refusals_ok + expected_refusals_ok + unexpected_refusals + oracle_errors == total_scheduled`,
       and explicit `min_availability` check.
  - #4 Partial memory-mapping accounting (`unique_backing_bytes_v194`):
       Tracks BOTH:
         * `unique_owner_bytes`: deduplicated owning-allocation bytes (including
           `mmap.size()`, `bytearray`, `memoryview`, `ndarray.base`).
         * `unique_memmap_span_bytes`: offset-aware merged `[offset, offset + nbytes)`
           byte intervals per underlying `mmap` object so partial `np.memmap`
           mappings never over-count the whole file or double-count overlapping views.
"""
from __future__ import annotations

import mmap
from typing import Any, Dict, List, Tuple

import numpy as np

from round193_worker import (  # noqa: F401
    AuthBoundCompactCacheV186,
    _find_true_owner_v193,
    _is_strict_int,
    _is_strict_str,
    _owner_size_v193,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_raw_response_v193,
)


def validate_request_specific_v194(
    raw_act: Any,
    raw_dor: Any,
    raw_comb: Any,
    raw_gen: Any,
    raw_ar: Any,
    raw_mv: Any,
    raw_revs: Any,
    raw_store_id: Any,
    raw_reason: Any,
    req_gen: int,
    req_mv: int,
    req_min_ar: int,
    exp_act: List[int],
    exp_dor: List[int],
    exp_comb: List[int],
    exp_revs: List[int],
    exp_store_id: str,
    exp_exact_ar: int,
    revoked_ids: set[int] | None = None,
) -> Dict[str, Any]:
    errors: List[str] = []
    if not _is_strict_int(raw_gen):
        errors.append("gen_type_invalid")
    elif int(raw_gen) != int(req_gen):
        errors.append("substituted_stale_or_wrong_gen")

    if not _is_strict_int(raw_mv):
        errors.append("mv_type_invalid")
    elif int(raw_mv) != int(req_mv):
        errors.append("substituted_stale_or_wrong_mv")

    if not _is_strict_int(raw_ar):
        errors.append("ar_type_invalid")
    elif int(raw_ar) < int(req_min_ar):
        errors.append("substituted_stale_auth_rev_below_req_floor")

    base = validate_raw_response_v193(
        raw_act, raw_dor, raw_comb, raw_gen, raw_ar, raw_mv, raw_revs, raw_store_id, raw_reason,
        exp_act=exp_act, exp_dor=exp_dor, exp_comb=exp_comb, exp_revs=exp_revs,
        exp_store_id=exp_store_id, exp_gen=req_gen, exp_exact_ar=exp_exact_ar, exp_mv=req_mv,
        revoked_ids=revoked_ids,
    )
    for e in base["errors"]:
        if e not in errors:
            errors.append(e)
    return {"passed": len(errors) == 0, "errors": errors}


def evaluate_concurrent_v194(
    total_scheduled: int,
    served_ok: int,
    transient_refusals_ok: int,
    expected_refusals_ok: int,
    unexpected_refusals: int,
    oracle_errors: int,
    disclosures: int,
    required_served: int,
    expected_refusals: int = 0,
    min_availability: float = 0.99,
    seen_request_ids: List[int] | None = None,
) -> Dict[str, Any]:
    for val in (
        total_scheduled, served_ok, transient_refusals_ok, expected_refusals_ok,
        unexpected_refusals, oracle_errors, disclosures, required_served, expected_refusals,
    ):
        if not _is_strict_int(val) or int(val) < 0:
            return {"passed": False, "reason": "invalid_negative_or_nonint_counts"}

    req_id_ok = (
        seen_request_ids is not None
        and len(seen_request_ids) == total_scheduled
        and len(set(seen_request_ids)) == total_scheduled
        and set(seen_request_ids) == set(range(total_scheduled))
    )
    accounted = served_ok + transient_refusals_ok + expected_refusals_ok + unexpected_refusals + oracle_errors
    availability = (served_ok / required_served) if required_served > 0 else 1.0
    integrity = (1.0 - (oracle_errors / (served_ok + oracle_errors))) if (served_ok + oracle_errors) > 0 else 0.0
    refusal_acc = (expected_refusals_ok / expected_refusals) if expected_refusals > 0 else 1.0
    ok = (
        accounted == total_scheduled
        and req_id_ok
        and oracle_errors == 0
        and disclosures == 0
        and (served_ok > 0 if required_served > 0 else True)
        and availability >= min_availability
        and refusal_acc == 1.0
        and (required_served + expected_refusals == total_scheduled)
    )
    return {
        "total_scheduled": total_scheduled,
        "accounted": accounted,
        "req_id_reconciled": req_id_ok,
        "served_ok": served_ok,
        "transient_refusals_ok": transient_refusals_ok,
        "expected_refusals_ok": expected_refusals_ok,
        "unexpected_refusals": unexpected_refusals,
        "oracle_errors": oracle_errors,
        "disclosures": disclosures,
        "integrity": round(integrity, 6),
        "availability": round(availability, 6),
        "refusal_accuracy": round(refusal_acc, 6),
        "passed": bool(ok),
    }


def _merge_intervals(intervals: List[Tuple[int, int]]) -> int:
    if not intervals:
        return 0
    intervals.sort()
    total = 0
    cs, ce = intervals[0]
    for s, e in intervals[1:]:
        if s <= ce:
            if e > ce:
                ce = e
        else:
            total += ce - cs
            cs, ce = s, e
    total += ce - cs
    return int(total)


def accounting_report_v194(root_obj: Any) -> Dict[str, int]:
    """
    Returns both:
      - `unique_owner_bytes`: deduplicated owning allocation sizes.
      - `unique_memmap_span_bytes`: offset-aware merged `[offset, offset+nbytes)`
        intervals per `mmap` object for partial `np.memmap` views.
    """
    seen_obj: set[int] = set()
    seen_owners: set[int] = set()
    owner_bytes = 0
    mmap_spans: Dict[int, List[Tuple[int, int]]] = {}

    def walk(obj: Any) -> None:
        nonlocal owner_bytes
        oid = id(obj)
        if oid in seen_obj:
            return
        seen_obj.add(oid)
        if isinstance(obj, np.memmap):
            mm = obj._mmap
            if mm is not None:
                mid = id(mm)
                off = int(getattr(obj, "offset", 0))
                mmap_spans.setdefault(mid, []).append((off, off + int(obj.nbytes)))
                if mid not in seen_owners:
                    seen_owners.add(mid)
                    owner_bytes += int(mm.size())
                return
        if isinstance(obj, (np.ndarray, memoryview, bytearray, mmap.mmap)):
            owner = _find_true_owner_v193(obj)
            bid = id(owner)
            if isinstance(owner, mmap.mmap):
                if isinstance(obj, mmap.mmap):
                    mmap_spans.setdefault(bid, []).append((0, int(owner.size())))
                else:
                    mmap_spans.setdefault(bid, []).append((0, int(obj.nbytes)))
            if bid not in seen_owners:
                seen_owners.add(bid)
                owner_bytes += _owner_size_v193(owner)
            return
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
            return
        if isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
            return
        for slot in getattr(type(obj), "__slots__", ()):
            if hasattr(obj, slot):
                walk(getattr(obj, slot))
        if hasattr(obj, "__dict__"):
            for v in obj.__dict__.values():
                walk(v)

    walk(root_obj)
    span_bytes = sum(_merge_intervals(ivs) for ivs in mmap_spans.values())
    return {
        "unique_owner_bytes": int(owner_bytes),
        "unique_memmap_span_bytes": int(span_bytes),
    }


def unique_backing_bytes_v194(root_obj: Any) -> int:
    return accounting_report_v194(root_obj)["unique_owner_bytes"]


class AuthBoundCompactCacheV194(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v194(self)
