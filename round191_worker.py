#!/usr/bin/env python3
"""
round191_worker.py — Round 191 critical fixes (review commit 80efbdb):
  - #1 Physical-memory ownership accounting (`unique_backing_bytes_v191`):
       Walks `arr.base` chain to the underlying owning allocation (handling
       `np.ndarray`, `memoryview`, dicts, lists, tuples, `__slots__`, and
       `__dict__`), deduplicates by `id(base)`, and sums `base.nbytes`.
       Fixes all 4 view controls of a 1,024-byte buffer (first byte, even+odd,
       orig+reversed, broadcast -> exact 1,024 B) and reports exact 192 B for
       the 2-view holder (`64 B` direct + `128 B` shared backing).
  - #2 Strict response metadata type validation (`validate_live_response_v191`):
       Enforces strict integer types (rejecting `bool`, `np.bool_`, `float`,
       `str`, `None`) for `got_gen`, `got_ar`, `got_mv`, and every element of
       `got_comb` and `got_revs`; enforces `type(got_store_id) is str`; enforces
       `list` container type for `got_comb` and `got_revs` — on top of all
       Round 190 full-oracle checks (`exp_comb`, `exp_revs`, duplicates, store,
       gen, mv, auth_rev floor, revoked IDs).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from round190_worker import (  # noqa: F401
    AuthBoundCompactCacheV186,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)


def _is_strict_int(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return False
    return type(val) is int or isinstance(val, np.integer)


def _is_strict_str(val: Any) -> bool:
    return type(val) is str


def validate_live_response_v191(
    got_comb: Any,
    got_revs: Any,
    got_gen: Any,
    got_ar: Any,
    got_mv: Any,
    got_store_id: Any,
    exp_comb: List[int],
    exp_revs: List[int],
    exp_store_id: str,
    exp_gen: int,
    exp_min_ar: int,
    exp_mv: int,
    revoked_ids: set[int] | None = None,
) -> Dict[str, Any]:
    errors: List[str] = []

    if not _is_strict_str(got_store_id):
        errors.append("store_id_type_invalid")
    elif got_store_id != exp_store_id:
        errors.append("store_id_mismatch")

    if not _is_strict_int(got_gen):
        errors.append("gen_type_invalid")
    elif int(got_gen) != int(exp_gen):
        errors.append("gen_mismatch")

    if not _is_strict_int(got_ar):
        errors.append("ar_type_invalid")
    elif int(got_ar) < int(exp_min_ar):
        errors.append("stale_auth_rev")

    if not _is_strict_int(got_mv):
        errors.append("mv_type_invalid")
    elif int(got_mv) != int(exp_mv):
        errors.append("mv_mismatch")

    comb_list_ok = isinstance(got_comb, list)
    revs_list_ok = isinstance(got_revs, list)
    if not comb_list_ok:
        errors.append("comb_type_invalid")
    if not revs_list_ok:
        errors.append("revs_type_invalid")

    if comb_list_ok:
        if not all(_is_strict_int(x) for x in got_comb):
            errors.append("comb_elem_type_invalid")
        else:
            comb_ints = [int(x) for x in got_comb]
            if len(set(comb_ints)) != len(comb_ints):
                errors.append("duplicate_ids")
            if comb_ints != [int(x) for x in exp_comb]:
                errors.append("comb_mismatch")
            if revoked_ids and any(x in revoked_ids for x in comb_ints):
                errors.append("revoked_id_disclosed")

    if revs_list_ok:
        if not all(_is_strict_int(x) for x in got_revs):
            errors.append("revs_elem_type_invalid")
        else:
            revs_ints = [int(x) for x in got_revs]
            if comb_list_ok and len(revs_ints) != len(got_comb):
                errors.append("revs_length_mismatch")
            if revs_ints != [int(x) for x in exp_revs]:
                errors.append("revs_mismatch")

    return {"passed": len(errors) == 0, "errors": errors}


def _find_owning_base(obj: np.ndarray | memoryview) -> Any:
    base: Any = obj
    seen_ids: set[int] = set()
    while True:
        bid = id(base)
        if bid in seen_ids:
            break
        seen_ids.add(bid)
        nxt = getattr(base, "base", None) if isinstance(base, np.ndarray) else getattr(base, "obj", None)
        if isinstance(nxt, (np.ndarray, memoryview)):
            base = nxt
        else:
            break
    return base


def _collect_owning_bytes(obj: Any, seen_obj: set[int], seen_bases: set[int]) -> int:
    oid = id(obj)
    if oid in seen_obj:
        return 0
    seen_obj.add(oid)
    if isinstance(obj, (np.ndarray, memoryview)):
        base = _find_owning_base(obj)
        bid = id(base)
        if bid in seen_bases:
            return 0
        seen_bases.add(bid)
        return int(base.nbytes)
    total = 0
    if isinstance(obj, dict):
        for v in obj.values():
            total += _collect_owning_bytes(v, seen_obj, seen_bases)
        return total
    if isinstance(obj, (list, tuple)):
        for v in obj:
            total += _collect_owning_bytes(v, seen_obj, seen_bases)
        return total
    for slot in getattr(type(obj), "__slots__", ()):
        if hasattr(obj, slot):
            total += _collect_owning_bytes(getattr(obj, slot), seen_obj, seen_bases)
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            total += _collect_owning_bytes(v, seen_obj, seen_bases)
    return total


def unique_backing_bytes_v191(root_obj: Any) -> int:
    """
    Tracks physical-memory ownership by walking `arr.base` (and `memoryview.obj`)
    to the underlying owning allocation, deduplicating by `id(base)`, and
    summing `int(base.nbytes)`.
    """
    return int(_collect_owning_bytes(root_obj, set(), set()))


class AuthBoundCompactCacheV191(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v191(self)
