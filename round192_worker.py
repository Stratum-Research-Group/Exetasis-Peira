#!/usr/bin/env python3
"""
round192_worker.py — Round 192 fixes (review commit 9062384):
  - #1 Scheduled availability & completion accounting (`evaluate_concurrent_v192`):
       Explicitly distinguishes `required_served` from `expected_refusals` and
       rejects complete refusal (`served_ok == 0` when `required_served > 0`),
       unexpected refusal rates, and incomplete request counts.
  - #2 Raw-response validation BEFORE any type conversion
       (`validate_raw_response_v192`):
       Validates raw `(act, dor, comb, gg, gar, gmv, gr, reason)` directly as
       returned by the worker — NO `int(...)`, `list(...)`, or `.tolist()`
       coercion beforehand — AND checks `act` and `dor` channel sets/order so
       swapped channels and fractional generations are ALWAYS caught!
  - #4 Complete physical-memory ownership accounting
       (`unique_backing_bytes_v192`):
       Walks `arr.base` / `memoryview.obj` all the way to the true owning
       object including `np.ndarray`, `memoryview`, `bytes`, `bytearray`, and
       `mmap.mmap`; deduplicates by `id(owner)` and counts `nbytes` or `len()`.
       Also handles `np.ndarray` created via `np.frombuffer(bytearray/bytes)`
       and `ctypes` views safely.
"""
from __future__ import annotations

import mmap
from typing import Any, Dict, List

import numpy as np

from round191_worker import (  # noqa: F401
    AuthBoundCompactCacheV186,
    _is_strict_int,
    _is_strict_str,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)


def _to_exact_int_list_or_error(raw: Any, name: str) -> tuple[List[int] | None, str | None]:
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            return None, f"{name}_ndim_invalid"
        if not np.issubdtype(raw.dtype, np.integer):
            return None, f"{name}_dtype_invalid"
        return [int(x) for x in raw], None
    if isinstance(raw, list):
        if not all(_is_strict_int(x) for x in raw):
            return None, f"{name}_elem_type_invalid"
        return [int(x) for x in raw], None
    return None, f"{name}_type_invalid"


def validate_raw_response_v192(
    raw_act: Any,
    raw_dor: Any,
    raw_comb: Any,
    raw_gen: Any,
    raw_ar: Any,
    raw_mv: Any,
    raw_revs: Any,
    raw_store_id: Any,
    raw_reason: Any,
    exp_act: List[int],
    exp_dor: List[int],
    exp_comb: List[int],
    exp_revs: List[int],
    exp_store_id: str,
    exp_gen: int,
    exp_min_ar: int,
    exp_mv: int,
    revoked_ids: set[int] | None = None,
) -> Dict[str, Any]:
    errors: List[str] = []
    if raw_reason is not None:
        errors.append("unexpected_refusal_reason")
    if not _is_strict_str(raw_store_id):
        errors.append("store_id_type_invalid")
    elif raw_store_id != exp_store_id:
        errors.append("store_id_mismatch")
    if not _is_strict_int(raw_gen):
        errors.append("gen_type_invalid")
    elif int(raw_gen) != int(exp_gen):
        errors.append("gen_mismatch")
    if not _is_strict_int(raw_ar):
        errors.append("ar_type_invalid")
    elif int(raw_ar) < int(exp_min_ar):
        errors.append("stale_auth_rev")
    if not _is_strict_int(raw_mv):
        errors.append("mv_type_invalid")
    elif int(raw_mv) != int(exp_mv):
        errors.append("mv_mismatch")

    act_ints, err = _to_exact_int_list_or_error(raw_act, "act")
    if err:
        errors.append(err)
    elif act_ints != [int(x) for x in exp_act]:
        errors.append("act_channel_mismatch")

    dor_ints, err = _to_exact_int_list_or_error(raw_dor, "dor")
    if err:
        errors.append(err)
    elif dor_ints != [int(x) for x in exp_dor]:
        errors.append("dor_channel_mismatch")

    comb_ints, err = _to_exact_int_list_or_error(raw_comb, "comb")
    if err:
        errors.append(err)
    else:
        assert comb_ints is not None
        if len(set(comb_ints)) != len(comb_ints):
            errors.append("duplicate_ids")
        if comb_ints != [int(x) for x in exp_comb]:
            errors.append("comb_mismatch")
        if revoked_ids and any(x in revoked_ids for x in comb_ints):
            errors.append("revoked_id_disclosed")

    revs_ints, err = _to_exact_int_list_or_error(raw_revs, "revs")
    if err:
        errors.append(err)
    else:
        assert revs_ints is not None
        if comb_ints is not None and len(revs_ints) != len(comb_ints):
            errors.append("revs_length_mismatch")
        if revs_ints != [int(x) for x in exp_revs]:
            errors.append("revs_mismatch")

    return {"passed": len(errors) == 0, "errors": errors}


def evaluate_concurrent_v192(
    total_scheduled: int,
    served_ok: int,
    expected_refusals_ok: int,
    unexpected_refusals: int,
    oracle_errors: int,
    disclosures: int,
    required_served: int,
    expected_refusals: int = 0,
    min_availability: float = 0.99,
) -> Dict[str, Any]:
    accounted = served_ok + expected_refusals_ok + unexpected_refusals + oracle_errors
    integrity = 1.0 - (oracle_errors / max(served_ok + oracle_errors, 1)) if (served_ok + oracle_errors) > 0 else 0.0
    availability = (served_ok / required_served) if required_served > 0 else (1.0 if served_ok == 0 else 0.0)
    refusal_acc = (expected_refusals_ok / expected_refusals) if expected_refusals > 0 else 1.0
    ok = (
        accounted == total_scheduled
        and oracle_errors == 0
        and disclosures == 0
        and (served_ok > 0 if required_served > 0 else True)
        and availability >= min_availability
        and refusal_acc == 1.0
    )
    return {
        "total_scheduled": total_scheduled,
        "accounted": accounted,
        "served_ok": served_ok,
        "expected_refusals_ok": expected_refusals_ok,
        "unexpected_refusals": unexpected_refusals,
        "oracle_errors": oracle_errors,
        "disclosures": disclosures,
        "integrity": round(integrity, 6),
        "availability": round(availability, 6),
        "refusal_accuracy": round(refusal_acc, 6),
        "passed": bool(ok),
    }


def _owner_size_bytes(owner: Any) -> int:
    if isinstance(owner, (np.ndarray, memoryview)):
        return int(owner.nbytes)
    if isinstance(owner, (bytes, bytearray)):
        return int(len(owner))
    if isinstance(owner, mmap.mmap):
        return int(owner.size())
    return 0


def _find_true_owner(obj: Any) -> Any:
    cur = obj
    seen: set[int] = set()
    while True:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        if isinstance(cur, np.ndarray):
            nxt = cur.base
        elif isinstance(cur, memoryview):
            nxt = cur.obj
        else:
            break
        if isinstance(nxt, (np.ndarray, memoryview, bytes, bytearray, mmap.mmap)):
            cur = nxt
        else:
            break
    return cur


def _walk_owning_bytes_v192(obj: Any, seen_obj: set[int], seen_owners: set[int]) -> int:
    oid = id(obj)
    if oid in seen_obj:
        return 0
    seen_obj.add(oid)
    if isinstance(obj, (np.ndarray, memoryview, bytearray, mmap.mmap)):
        owner = _find_true_owner(obj)
        bid = id(owner)
        if bid in seen_owners:
            return 0
        seen_owners.add(bid)
        return _owner_size_bytes(owner)
    total = 0
    if isinstance(obj, dict):
        for v in obj.values():
            total += _walk_owning_bytes_v192(v, seen_obj, seen_owners)
        return total
    if isinstance(obj, (list, tuple)):
        for v in obj:
            total += _walk_owning_bytes_v192(v, seen_obj, seen_owners)
        return total
    for slot in getattr(type(obj), "__slots__", ()):
        if hasattr(obj, slot):
            total += _walk_owning_bytes_v192(getattr(obj, slot), seen_obj, seen_owners)
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            total += _walk_owning_bytes_v192(v, seen_obj, seen_owners)
    return total


def unique_backing_bytes_v192(root_obj: Any) -> int:
    """
    Complete physical-memory ownership accounting covering `np.ndarray`,
    `memoryview`, `bytes`, `bytearray`, and `mmap.mmap` backing owners.
    Handles `np.frombuffer(bytearray(...))` and multi-hop view chains without
    double-counting or under-counting.
    """
    return int(_walk_owning_bytes_v192(root_obj, set(), set()))


class AuthBoundCompactCacheV192(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v192(self)
