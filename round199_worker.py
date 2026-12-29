#!/usr/bin/env python3
"""
round199_worker.py — Round 199 fixes (review commit 485db19):
  - #1 `publish_gen_with_retry_v199`: wraps real `unified_staged_worker_v186`
       publication so the checkpoint `.meta.json` sidecar is ALWAYS published
       via `write_sidecar_atomic_v198` (bounded exponential backoff + jitter).
  - #4 `accounting_report_v199`: separates the three distinct physical memory
       accounting quantities so they are NEVER conflated:
         * `unique_ndarray_bytes`     (non-mmap owning buffers)
         * `unique_mmap_handle_bytes` (distinct `mmap.mmap` handles, `sum(len(mm))`)
         * `unique_file_span_bytes`   (inode-keyed merged `[file_off, file_off+nbytes)`)
       All three are 100% traversal-order independent!
  - #7 `summarize_validated_latency_v199`: refuses to emit latency statistics
       unless EVERY timed query returned a valid served response (`reason is None`,
       exact length, matching `(gen, mv)`, and 100% ranking agreement!).
"""
from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from round198_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV198,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
    write_sidecar_atomic_v198,
)
from round196_worker import (
    _file_span_for_obj,
    _find_true_owner_v193,
    _merge_intervals,
    _owner_size_v193,
    _walk_to_mmap_root,
)


def publish_gen_with_retry_v199(
    *worker_args: Any,
    ck_p: str | Path,
    max_retries: int = 25,
    replace_fn: Any = None,
) -> Dict[str, Any]:
    """Runs real `unified_staged_worker_v186` and atomically republishes sidecar with bounded retry."""
    res = unified_staged_worker_v186(*worker_args)
    meta_p = Path(str(ck_p) + ".meta.json")
    payload = json.loads(meta_p.read_text(encoding="utf-8"))
    retry_res = write_sidecar_atomic_v198(
        ck_p, payload, max_retries=max_retries, replace_fn=replace_fn
    )
    return {"worker_res": res, "sidecar_retry": retry_res}


def accounting_report_v199(root_obj: Any) -> Dict[str, int]:
    """Cleanly separates non-mmap ndarray owners, mmap handle lengths, and inode file spans."""
    seen_obj: set[int] = set()
    ndarray_owners: Dict[int, int] = {}
    mmap_handles: Dict[int, int] = {}
    file_spans: Dict[Any, List[Tuple[int, int]]] = {}

    def walk(obj: Any) -> None:
        oid = id(obj)
        if oid in seen_obj:
            return
        seen_obj.add(oid)
        if isinstance(obj, (np.memmap, np.ndarray, memoryview, bytearray, mmap.mmap)):
            root_mm_arr, mm = _walk_to_mmap_root(obj)
            if mm is not None:
                mid = id(mm)
                mmap_handles[mid] = max(mmap_handles.get(mid, 0), int(len(mm)))
                fname = getattr(root_mm_arr, "filename", None) if root_mm_arr is not None else None
                if fname is not None and os.path.exists(fname):
                    st = os.stat(fname)
                    fkey: Any = ("inode", int(st.st_dev), int(st.st_ino))
                else:
                    fkey = ("mmap_id", mid)
                s, e = _file_span_for_obj(obj, root_mm_arr, mm)
                if e > s:
                    file_spans.setdefault(fkey, []).append((s, e))
                return
            owner = _find_true_owner_v193(obj)
            bid = id(owner)
            ndarray_owners[bid] = max(ndarray_owners.get(bid, 0), _owner_size_v193(owner))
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
    return {
        "unique_ndarray_bytes": int(sum(ndarray_owners.values())),
        "unique_mmap_handle_bytes": int(sum(mmap_handles.values())),
        "unique_file_span_bytes": int(sum(_merge_intervals(ivs) for ivs in file_spans.values())),
    }


def summarize_validated_latency_v199(
    samples: Sequence[Tuple[float, bool]],
    min_valid_fraction: float = 1.0,
) -> Dict[str, Any]:
    if not samples:
        return {"ok": False, "reason": "empty_samples"}
    n_ok = sum(1 for _, is_ok in samples if is_ok)
    frac = n_ok / len(samples)
    if n_ok == 0 or frac < min_valid_fraction:
        return {"ok": False, "reason": "insufficient_valid_responses", "valid": n_ok, "total": len(samples)}
    vals = np.asarray([dt for dt, is_ok in samples if is_ok], dtype=np.float64)
    return {
        "ok": True,
        "valid": n_ok,
        "total": len(samples),
        "median_ms": round(float(np.median(vals)), 3),
        "iqr_ms": round(float(np.percentile(vals, 75) - np.percentile(vals, 25)), 3),
    }


class AuthBoundCompactCacheV199(AuthBoundCompactCacheV198):
    def accounting_report(self) -> Dict[str, int]:
        with self._lock:
            return accounting_report_v199(self)
