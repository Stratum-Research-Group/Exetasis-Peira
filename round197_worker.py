#!/usr/bin/env python3
"""
round197_worker.py — Round 197 fixes (review commit 2f22889):
  - #4 Order-independent physical-memory ownership accounting
       (`accounting_report_v197`, wired into `AuthBoundCompactCacheV197`):
       Uses `owner_max[key] = max(owner_max.get(key, 0), len(mm))` instead of
       first-seen `seen_owners` — commutative, associative, and 100% invariant
       to traversal order across independent mappings of the same inode!
  - Re-exports `validate_refusal_for_request_v196`, `evaluate_schedule_v196`,
    `validate_request_specific_v194`, and `AuthBoundCompactCacheV186`.
"""
from __future__ import annotations

import mmap
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from round196_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV186,
    _file_span_for_obj,
    _find_true_owner_v193,
    _merge_intervals,
    _owner_size_v193,
    _walk_to_mmap_root,
    evaluate_schedule_v196,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
)


def accounting_report_v197(root_obj: Any) -> Dict[str, int]:
    """
    Order-independent inode ownership & file-coordinate span accounting:
      - `unique_owner_bytes = sum(max_len_per_owner_key)` (traversal-invariant!)
      - `unique_memmap_span_bytes = sum(merged_file_intervals_per_inode)`
    """
    seen_obj: set[int] = set()
    owner_max: Dict[Any, int] = {}
    mmap_spans: Dict[Any, List[Tuple[int, int]]] = {}

    def walk(obj: Any) -> None:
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
                sz = int(len(mm))
                prev = owner_max.get(key, 0)
                if sz > prev:
                    owner_max[key] = sz
                return
            owner = _find_true_owner_v193(obj)
            bid: Any = ("obj_id", id(owner))
            sz = _owner_size_v193(owner)
            prev = owner_max.get(bid, 0)
            if sz > prev:
                owner_max[bid] = sz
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
    owner_bytes = sum(owner_max.values())
    span_bytes = sum(_merge_intervals(ivs) for ivs in mmap_spans.values())
    return {
        "unique_owner_bytes": int(owner_bytes),
        "unique_memmap_span_bytes": int(span_bytes),
    }


def unique_backing_bytes_v197(root_obj: Any) -> int:
    return accounting_report_v197(root_obj)["unique_owner_bytes"]


class AuthBoundCompactCacheV197(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v197(self)

    def accounting_report(self) -> Dict[str, int]:
        with self._lock:
            return accounting_report_v197(self)
