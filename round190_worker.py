#!/usr/bin/env python3
"""
round190_worker.py — Round 190 critical fixes:
  - #1 Full response oracle (`validate_live_response_v190`): requires exact
       `exp_comb` AND exact `exp_revs`, catching wrong revision values,
       reordered IDs after winner, truncated results, unexpected IDs, and
       duplicate IDs.
  - #2 Strict mask validation (`select_protected_score_merged_v190`): strictly
       rejects 1-element broadcasting, non-1D masks, wrong length, floats, and
       NaN (never coerces NaN to True!).
  - #3 Interval-merged raw-pointer physical-memory audit
       (`unique_backing_bytes_v190`): merges overlapping C memory address
       intervals `[arr.ctypes.data, arr.ctypes.data + arr.nbytes)` across ALL
       direct attributes and nested containers — never misses direct arrays and
       never double-counts views/slices sharing a backing buffer!
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from round189_worker import (  # noqa: F401
    AuthBoundCompactCacheV186,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v189,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)


def _validate_strict_bool_mask(mask: Any, expected_n: int, name: str) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    if int(arr.shape[0]) != int(expected_n):
        raise ValueError(f"{name} length {arr.shape[0]} != expected {expected_n} (no broadcasting)")
    if arr.dtype == np.bool_:
        return arr
    # Reject float (including NaN!), object, string, complex, etc.
    if np.issubdtype(arr.dtype, np.integer):
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{name} integer mask must contain only 0 or 1")
        return arr.astype(bool)
    raise ValueError(f"{name} must be bool or 0/1 integer dtype, got {arr.dtype}")


def select_protected_score_merged_v190(
    scores: np.ndarray,
    act_mask: Any,
    p: int,
    k: int = 10,
    eligible_mask: Any | None = None,
) -> List[int]:
    sc = np.asarray(scores, dtype=np.float64)
    if sc.ndim != 1:
        raise ValueError(f"scores must be 1D, got shape {sc.shape}")
    n = int(sc.shape[0])
    am = _validate_strict_bool_mask(act_mask, n, "act_mask")
    if eligible_mask is None:
        em = np.isfinite(sc)
    else:
        em = _validate_strict_bool_mask(eligible_mask, n, "eligible_mask") & np.isfinite(sc)
    return select_protected_score_merged_v189(sc, am, p=p, k=k, eligible_mask=em)


def validate_live_response_v190(
    got_comb: List[int],
    got_revs: List[int],
    got_gen: int,
    got_ar: int,
    got_mv: int,
    got_store_id: str,
    exp_comb: List[int],
    exp_revs: List[int],
    exp_store_id: str,
    exp_gen: int,
    exp_min_ar: int,
    exp_mv: int,
    revoked_ids: set[int] | None = None,
) -> Dict[str, Any]:
    errors: List[str] = []
    if len(set(got_comb)) != len(got_comb):
        errors.append("duplicate_ids")
    if len(got_revs) != len(got_comb):
        errors.append("revs_length_mismatch")
    if got_comb != exp_comb:
        errors.append("comb_mismatch")
    if got_revs != exp_revs:
        errors.append("revs_mismatch")
    if got_store_id != exp_store_id:
        errors.append("store_id_mismatch")
    if got_gen != exp_gen:
        errors.append("gen_mismatch")
    if got_mv != exp_mv:
        errors.append("mv_mismatch")
    if got_ar < exp_min_ar:
        errors.append("stale_auth_rev")
    if revoked_ids and any(int(x) in revoked_ids for x in got_comb):
        errors.append("revoked_id_disclosed")
    return {"passed": len(errors) == 0, "errors": errors}


def _collect_memory_intervals(obj: Any, seen_obj: set[int], out: List[Tuple[int, int]]) -> None:
    oid = id(obj)
    if oid in seen_obj:
        return
    seen_obj.add(oid)
    if isinstance(obj, np.ndarray):
        if obj.nbytes > 0:
            start = int(obj.ctypes.data)
            out.append((start, start + int(obj.nbytes)))
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_memory_intervals(v, seen_obj, out)
        return
    if isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_memory_intervals(v, seen_obj, out)
        return
    for slot in getattr(type(obj), "__slots__", ()):
        if hasattr(obj, slot):
            _collect_memory_intervals(getattr(obj, slot), seen_obj, out)
    if hasattr(obj, "__dict__"):
        for v in obj.__dict__.values():
            _collect_memory_intervals(v, seen_obj, out)


def unique_backing_bytes_v190(root_obj: Any) -> int:
    """
    Merges overlapping raw C memory intervals `[ptr, ptr + nbytes)` across ALL
    direct arrays, nested dicts/lists/tuples, and `__slots__` attributes.
    - Never misses direct `np.ndarray` attributes on `cache`.
    - Never double-counts two views/slices sharing one backing buffer.
    """
    seen_obj: set[int] = set()
    intervals: List[Tuple[int, int]] = []
    _collect_memory_intervals(root_obj, seen_obj, intervals)
    if not intervals:
        return 0
    intervals.sort()
    merged_bytes = 0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            merged_bytes += (cur_e - cur_s)
            cur_s, cur_e = s, e
    merged_bytes += (cur_e - cur_s)
    return int(merged_bytes)
