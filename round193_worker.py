#!/usr/bin/env python3
"""
round193_worker.py — Round 193 fixes (review commit 46c427f):
  - #1 Exact request-ID reconciliation & availability (`evaluate_concurrent_v193`):
       * Rejects negative, boolean, or non-integer counts (catches impossible
         `101 successes and -1 refusals from 100 scheduled requests`).
       * Optionally verifies exact request-ID set reconciliation:
         `len(seen_ids) == total_scheduled` and `set(seen_ids) == set(expected_ids)`.
  - #2 Independent exact authorization snapshot validation
       (`validate_raw_response_v193`):
       * Enforces EXACT `int(raw_ar) == int(exp_exact_ar)` (rejects `+1000`
         spoofed auth revisions that slipped past `>= exp_min_ar`!).
       * Still validates raw worker outputs directly with NO coercion beforehand
         and checks `act`, `dor`, `comb`, `revs`, `store_id`, `gen`, `mv`, `reason`.
  - #4 Complete `mmap` & backing-memory ownership accounting
       (`unique_backing_bytes_v193`):
       * Explicitly unwraps `np.memmap`, `mmap.mmap`, `np.frombuffer(mm)`,
         `memoryview`, `bytearray`, and `np.ndarray` chains to the true owning
         object (`_mmap` for `np.memmap`!). Deduplicates by `id(owner)` so
         `mm` + `np.frombuffer(mm)` + slices all count exact `mm.size()` once.
"""
from __future__ import annotations

import mmap
from typing import Any, Dict, List

import numpy as np

from round192_worker import (  # noqa: F401
    AuthBoundCompactCacheV186,
    _is_strict_int,
    _is_strict_str,
    _to_exact_int_list_or_error,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)


def validate_raw_response_v193(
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
    exp_exact_ar: int,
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
    elif int(raw_ar) != int(exp_exact_ar):
        errors.append("auth_rev_exact_mismatch")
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


def evaluate_concurrent_v193(
    total_scheduled: int,
    served_ok: int,
    expected_refusals_ok: int,
    unexpected_refusals: int,
    oracle_errors: int,
    disclosures: int,
    required_served: int,
    expected_refusals: int = 0,
    min_availability: float = 0.99,
    seen_request_ids: List[int] | None = None,
) -> Dict[str, Any]:
    counts_ok = True
    for val in (
        total_scheduled, served_ok, expected_refusals_ok,
        unexpected_refusals, oracle_errors, disclosures,
        required_served, expected_refusals,
    ):
        if not _is_strict_int(val) or int(val) < 0:
            counts_ok = False

    if not counts_ok:
        return {"passed": False, "reason": "invalid_negative_or_nonint_counts"}

    req_id_ok = True
    if seen_request_ids is not None:
        if len(seen_request_ids) != total_scheduled:
            req_id_ok = False
        elif len(set(seen_request_ids)) != total_scheduled:
            req_id_ok = False
        elif set(seen_request_ids) != set(range(total_scheduled)):
            req_id_ok = False

    accounted = served_ok + expected_refusals_ok + unexpected_refusals + oracle_errors
    integrity = (
        1.0 - (oracle_errors / (served_ok + oracle_errors))
        if (served_ok + oracle_errors) > 0
        else 0.0
    )
    availability = (served_ok / required_served) if required_served > 0 else (1.0 if served_ok == 0 else 0.0)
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
        "expected_refusals_ok": expected_refusals_ok,
        "unexpected_refusals": unexpected_refusals,
        "oracle_errors": oracle_errors,
        "disclosures": disclosures,
        "integrity": round(integrity, 6),
        "availability": round(availability, 6),
        "refusal_accuracy": round(refusal_acc, 6),
        "passed": bool(ok),
    }


def _owner_size_v193(owner: Any) -> int:
    if isinstance(owner, mmap.mmap):
        return int(owner.size())
    if isinstance(owner, np.memmap):
        if owner._mmap is not None:
            return int(owner._mmap.size())
        return int(owner.nbytes)
    if isinstance(owner, (np.ndarray, memoryview)):
        return int(owner.nbytes)
    if isinstance(owner, (bytes, bytearray)):
        return int(len(owner))
    return 0


def _find_true_owner_v193(obj: Any) -> Any:
    cur = obj
    seen: set[int] = set()
    while True:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        if isinstance(cur, np.memmap) and cur._mmap is not None:
            cur = cur._mmap
            continue
        if isinstance(cur, np.ndarray):
            nxt = cur.base
        elif isinstance(cur, memoryview):
            nxt = cur.obj
        else:
            break
        if isinstance(nxt, (np.memmap, np.ndarray, memoryview, bytes, bytearray, mmap.mmap)):
            cur = nxt
        else:
            break
    return cur


def _walk_owning_bytes_v193(obj: Any, seen_obj: set[int], seen_owners: set[int]) -> int:
    oid = id(obj)
    if oid in seen_obj:
        return 0
    seen_obj.add(oid)
    if isinstance(obj, (np.memmap, np.ndarray, memoryview, bytearray, mmap.mmap)):
        owner = _find_true_owner_v193(obj)
        bid = id(owner)
        if bid in seen_owners:
            return 0
        seen_owners.add(bid)
        return _owner_size_v193(owner)
    total = 0
    if isinstance(obj, dict):
        for v in obj.values():
            total += _walk_owning_bytes_v193(v, seen_obj, seen_owners)
        return total
    if isinstance(obj, (list, tuple)):
        for v in obj:
            total += _walk_owning_bytes_v193(v, seen_obj, seen_owners)
        return total
    for slot in getattr(type(obj), "__slots__", ()):
        if hasattr(obj, slot):
            total += _walk_owning_bytes_v193(getattr(obj, slot), seen_obj, seen_owners)
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            total += _walk_owning_bytes_v193(v, seen_obj, seen_owners)
    return total


def unique_backing_bytes_v193(root_obj: Any) -> int:
    return int(_walk_owning_bytes_v193(root_obj, set(), set()))


class AuthBoundCompactCacheV193(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v193(self)
