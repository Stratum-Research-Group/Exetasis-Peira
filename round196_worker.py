#!/usr/bin/env python3
"""
round196_worker.py — Round 196 fixes (review commit 69ed609):
  - #1 Request-specific refusal classification (`validate_refusal_for_request_v196`):
       Checks ALL channels empty, `gen==ar==mv==-1`, strict allowed reason, AND
       verifies the request was eligible for transient refusal (or matched its
       expected refusal class).
  - #2 Strict frozen-schedule enforcement (`evaluate_schedule_v196`):
       Validates every `(req_id, outcome)` record against a predeclared
       `expected_schedule[req_id] in {"must_serve", "may_transient", "must_refuse"}`.
  - #4 File-coordinate memory accounting (`accounting_report_v196`, wired into
       `AuthBoundCompactCacheV196`):
       * Uses `len(mm)` (actual mapped byte length) instead of `mm.size()`
         (whole file size) for partial `mmap.mmap` objects!
       * Uses `np.frombuffer(obj, dtype=np.uint8).__array_interface__["data"][0]`
         for READ-ONLY `memoryview`s (no bogus base-ptr fallback!).
       * Uses `root_memmap.offset + (ptr - root_memmap_ptr)` for exact file
         coordinates across independent mappings, disjoint read-only views,
         mixed `ndarray` aliases, and partial raw mappings.
"""
from __future__ import annotations

import mmap
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from round195_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV186,
    _find_true_owner_v193,
    _is_strict_int,
    _is_strict_str,
    _merge_intervals,
    _owner_size_v193,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_v195,
    validate_request_specific_v194,
)


def validate_refusal_for_request_v196(
    raw_act: Any,
    raw_dor: Any,
    raw_comb: Any,
    raw_gen: Any,
    raw_ar: Any,
    raw_mv: Any,
    raw_revs: Any,
    raw_reason: Any,
    request_class: str,
    allowed_reasons: frozenset[str] = ALLOWED_TRANSIENT_REASONS,
) -> Dict[str, Any]:
    base = validate_refusal_v195(
        raw_act, raw_dor, raw_comb, raw_gen, raw_ar, raw_mv, raw_revs, raw_reason,
        allowed_reasons=allowed_reasons,
    )
    errors = list(base["errors"])
    if request_class == "must_serve":
        errors.append("refusal_on_must_serve_request")
    elif request_class not in ("may_transient", "must_refuse"):
        errors.append("invalid_request_class")
    return {"passed": len(errors) == 0, "errors": errors}


def evaluate_schedule_v196(
    expected_schedule: Dict[int, str],
    records: Sequence[Tuple[int, str]],
    min_availability: float = 0.99,
) -> Dict[str, Any]:
    total = len(expected_schedule)
    seen: set[int] = set()
    served_ok = tr_ok = exp_ref_ok = unexp = errors = 0
    for req_id, tag in records:
        if not _is_strict_int(req_id) or int(req_id) in seen or int(req_id) not in expected_schedule:
            return {"passed": False, "reason": "invalid_or_duplicate_req_id"}
        rid = int(req_id)
        seen.add(rid)
        cls = expected_schedule[rid]
        if cls == "must_serve":
            if tag == "served_ok":
                served_ok += 1
            else:
                errors += 1
        elif cls == "must_refuse":
            if tag == "expected_refusal_ok":
                exp_ref_ok += 1
            else:
                errors += 1
        elif cls == "may_transient":
            if tag == "served_ok":
                served_ok += 1
            elif tag == "transient_refusal_ok":
                tr_ok += 1
            else:
                errors += 1
        else:
            unexp += 1

    if len(seen) != total:
        return {"passed": False, "reason": "missing_scheduled_req_ids"}

    req_served = sum(1 for c in expected_schedule.values() if c in ("must_serve", "may_transient"))
    avail = (served_ok / req_served) if req_served > 0 else 1.0
    ok = (errors == 0 and unexp == 0 and avail >= min_availability and (served_ok > 0 if req_served > 0 else True))
    return {
        "total_scheduled": total,
        "served_ok": served_ok,
        "transient_refusals_ok": tr_ok,
        "expected_refusals_ok": exp_ref_ok,
        "errors": errors,
        "availability": round(avail, 6),
        "passed": bool(ok),
    }


def _walk_to_mmap_root(obj: Any) -> Tuple[np.memmap | None, mmap.mmap | None]:
    """Finds the OUTERMOST/ROOT `np.memmap` (whose `.offset` is the real file offset) and `mmap.mmap`."""
    cur = obj
    root_mm_arr: np.memmap | None = None
    found_mm: mmap.mmap | None = None
    seen: set[int] = set()
    while True:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        if isinstance(cur, np.memmap):
            root_mm_arr = cur
            if cur._mmap is not None:
                found_mm = cur._mmap
        elif isinstance(cur, mmap.mmap):
            found_mm = cur
            break
        if isinstance(cur, np.ndarray):
            nxt = cur.base
        elif isinstance(cur, memoryview):
            nxt = cur.obj
        else:
            break
        if isinstance(nxt, (np.memmap, np.ndarray, memoryview, mmap.mmap)):
            cur = nxt
        else:
            break
    return root_mm_arr, found_mm


def _data_ptr(obj: np.ndarray | memoryview | mmap.mmap) -> int:
    if isinstance(obj, np.ndarray):
        return int(obj.__array_interface__["data"][0])
    # Works for BOTH writable AND read-only memoryviews and mmap.mmap!
    buf = np.frombuffer(obj, dtype=np.uint8, count=1)
    return int(buf.__array_interface__["data"][0])


def _file_span_for_obj(
    obj: np.ndarray | memoryview | mmap.mmap,
    root_mm_arr: np.memmap | None,
    mm: mmap.mmap,
) -> Tuple[int, int]:
    if isinstance(obj, mmap.mmap):
        return (0, int(len(obj)))
    # Base offset of the mmap inside the file (np.memmap.offset is exact for its own allocation)
    mm_file_off = int(getattr(root_mm_arr, "offset", 0)) if root_mm_arr is not None else 0
    mm_base_ptr = _data_ptr(root_mm_arr) if root_mm_arr is not None else _data_ptr(mm)

    if isinstance(obj, np.ndarray):
        if obj.size == 0:
            return (0, 0)
        start_ptr = _data_ptr(obj)
        min_off = 0
        max_off = int(obj.itemsize)
        for dim_len, stride in zip(obj.shape, obj.strides):
            if dim_len > 1:
                delta = (dim_len - 1) * stride
                if delta >= 0:
                    max_off += delta
                else:
                    min_off += delta
        fs = mm_file_off + (start_ptr + min_off - mm_base_ptr)
        fe = mm_file_off + (start_ptr + max_off - mm_base_ptr)
        return (max(0, fs), max(0, fe))

    # memoryview (works for read-only AND writable!)
    if obj.nbytes == 0:
        return (0, 0)
    start_ptr = _data_ptr(obj)
    fs = mm_file_off + (start_ptr - mm_base_ptr)
    return (max(0, fs), max(0, fs + int(obj.nbytes)))


def accounting_report_v196(root_obj: Any) -> Dict[str, int]:
    seen_obj: set[int] = set()
    seen_owners: set[Any] = set()
    owner_bytes = 0
    mmap_spans: Dict[Any, List[Tuple[int, int]]] = {}

    def walk(obj: Any) -> None:
        nonlocal owner_bytes
        oid = id(obj)
        if oid in seen_obj:
            return
        seen_obj.add(oid)
        if isinstance(obj, (np.memmap, np.ndarray, memoryview, bytearray, mmap.mmap)):
            root_mm_arr, mm = _walk_to_mmap_root(obj)
            if mm is not None:
                fname = getattr(root_mm_arr, "filename", None) if root_mm_arr is not None else None
                if fname is not None and os.path.exists(fname):
                    st = os.stat(fname)
                    key: Any = ("inode", int(st.st_dev), int(st.st_ino))
                else:
                    key = ("mmap_id", id(mm))
                s, e = _file_span_for_obj(obj, root_mm_arr, mm)
                if e > s:
                    mmap_spans.setdefault(key, []).append((s, e))
                if key not in seen_owners:
                    seen_owners.add(key)
                    owner_bytes += int(len(mm))
                return
            owner = _find_true_owner_v193(obj)
            bid: Any = ("obj_id", id(owner))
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


def unique_backing_bytes_v196(root_obj: Any) -> int:
    return accounting_report_v196(root_obj)["unique_owner_bytes"]


class AuthBoundCompactCacheV196(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v196(self)

    def accounting_report(self) -> Dict[str, int]:
        with self._lock:
            return accounting_report_v196(self)
