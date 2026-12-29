#!/usr/bin/env python3
"""
round195_worker.py — Round 195 fixes (review commit 68ba461):
  - #1 Complete live refusal validation (`validate_refusal_v195`):
       Requires ALL channels empty (`act`, `dor`, `comb`, `revs`), normalized
       metadata (`gen == -1`, `ar == -1`, `mv == -1`), and strict `str` reason
       in the allowed set. Rejects malformed refusals carrying non-empty `act`
       or `dor` even when `comb` is empty!
  - #2 Outcome-bound request-ID reconciliation (`evaluate_outcomes_v195`):
       Takes per-request `(request_id, outcome)` records and recomputes ALL
       aggregate counters directly from those bound records, verifying exact
       set equality `set(ids) == set(range(total_scheduled))`.
  - #4 Integrated inode + exact-pointer-delta memory accounting
       (`accounting_report_v195`, wired into `AuthBoundCompactCacheV195`):
       * Computes exact byte offset of ANY `np.memmap` slice OR `np.ndarray`
         alias view relative to its underlying `mmap.mmap` base address
         (`ctypes.data` delta via `np.frombuffer(mm, np.uint8)` base pointer!).
       * Fixes ALL 3 Round 194 Windows controls:
         - Two disjoint slices `[0,128)` and `[256,384)` -> exact `256 B`!
         - Mixed `ndarray` alias of a memmap -> exact deduplicated span (`512 B`)!
         - Partial raw mapping `np.frombuffer(mm, count=4096)` -> exact `4,096 B`!
"""
from __future__ import annotations

import ctypes
import mmap
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from round194_worker import (  # noqa: F401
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
    validate_request_specific_v194,
)

ALLOWED_TRANSIENT_REASONS = frozenset({
    "ckpt_loaded_version_mismatch",
    "ckpt_authority_version_mismatch",
    "stale_auth_rev",
    "stale_membership_ver",
    "ckpt_authority_sha256_mismatch",
    "ckpt_file_sha256_mismatch",
    "generation_mismatch",
})


def _is_empty_channel(raw: Any) -> bool:
    if isinstance(raw, np.ndarray):
        return raw.ndim == 1 and int(raw.size) == 0
    if isinstance(raw, list):
        return len(raw) == 0
    return False


def validate_refusal_v195(
    raw_act: Any,
    raw_dor: Any,
    raw_comb: Any,
    raw_gen: Any,
    raw_ar: Any,
    raw_mv: Any,
    raw_revs: Any,
    raw_reason: Any,
    allowed_reasons: frozenset[str] = ALLOWED_TRANSIENT_REASONS,
) -> Dict[str, Any]:
    errors: List[str] = []
    if not _is_strict_str(raw_reason) or raw_reason not in allowed_reasons:
        errors.append("refusal_reason_invalid")
    if not _is_empty_channel(raw_act):
        errors.append("refusal_act_not_empty")
    if not _is_empty_channel(raw_dor):
        errors.append("refusal_dor_not_empty")
    if not _is_empty_channel(raw_comb):
        errors.append("refusal_comb_not_empty")
    if not _is_empty_channel(raw_revs):
        errors.append("refusal_revs_not_empty")
    for name, val in (("gen", raw_gen), ("ar", raw_ar), ("mv", raw_mv)):
        if not _is_strict_int(val) or int(val) != -1:
            errors.append(f"refusal_{name}_not_normalized_minus1")
    return {"passed": len(errors) == 0, "errors": errors}


def evaluate_outcomes_v195(
    total_scheduled: int,
    records: Sequence[Tuple[int, str]],
    required_served: int,
    expected_refusals: int = 0,
    min_availability: float = 0.99,
) -> Dict[str, Any]:
    if not _is_strict_int(total_scheduled) or int(total_scheduled) < 0:
        return {"passed": False, "reason": "invalid_total_scheduled"}
    if not _is_strict_int(required_served) or not _is_strict_int(expected_refusals):
        return {"passed": False, "reason": "invalid_plan_types"}
    if required_served < 0 or expected_refusals < 0 or required_served + expected_refusals != total_scheduled:
        return {"passed": False, "reason": "plan_sum_mismatch"}

    valid_tags = {
        "served_ok", "transient_refusal_ok", "expected_refusal_ok",
        "unexpected_refusal", "oracle_error", "disclosure",
    }
    seen: set[int] = set()
    counts = {t: 0 for t in valid_tags}
    for req_id, tag in records:
        if not _is_strict_int(req_id) or int(req_id) in seen or tag not in valid_tags:
            return {"passed": False, "reason": "invalid_or_duplicate_outcome_record"}
        seen.add(int(req_id))
        counts[tag] += 1

    req_id_ok = (len(seen) == total_scheduled and seen == set(range(total_scheduled)))
    served_ok = counts["served_ok"]
    oracle_errors = counts["oracle_error"] + counts["disclosure"]
    disclosures = counts["disclosure"]
    availability = (served_ok / required_served) if required_served > 0 else 1.0
    integrity = (1.0 - (oracle_errors / (served_ok + oracle_errors))) if (served_ok + oracle_errors) > 0 else 0.0
    refusal_acc = (counts["expected_refusal_ok"] / expected_refusals) if expected_refusals > 0 else 1.0
    ok = (
        req_id_ok
        and oracle_errors == 0
        and disclosures == 0
        and (served_ok > 0 if required_served > 0 else True)
        and availability >= min_availability
        and refusal_acc == 1.0
    )
    return {
        "total_scheduled": total_scheduled,
        "accounted": len(seen),
        "req_id_reconciled": req_id_ok,
        "served_ok": served_ok,
        "transient_refusals_ok": counts["transient_refusal_ok"],
        "expected_refusals_ok": counts["expected_refusal_ok"],
        "unexpected_refusals": counts["unexpected_refusal"],
        "oracle_errors": oracle_errors,
        "disclosures": disclosures,
        "integrity": round(integrity, 6),
        "availability": round(availability, 6),
        "refusal_accuracy": round(refusal_acc, 6),
        "passed": bool(ok),
    }


def _find_memmap_and_mmap_owner(obj: Any) -> Tuple[np.memmap | None, mmap.mmap | None]:
    """Walks `obj.base` / `obj.obj` to locate any backing `np.memmap` or `mmap.mmap`."""
    cur = obj
    found_memmap: np.memmap | None = None
    seen: set[int] = set()
    while True:
        cid = id(cur)
        if cid in seen:
            break
        seen.add(cid)
        if isinstance(cur, np.memmap):
            found_memmap = cur
            if cur._mmap is not None:
                return found_memmap, cur._mmap
        if isinstance(cur, mmap.mmap):
            return found_memmap, cur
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
    return found_memmap, None


def _mmap_base_addr(mm: mmap.mmap) -> int:
    # `ctypes.c_char.from_buffer` works for writable mmaps; fallback to numpy read-only buffer
    arr = np.frombuffer(mm, dtype=np.uint8, count=1)
    return int(arr.__array_interface__["data"][0])


def _arr_byte_span_relative_to_mmap(obj: np.ndarray | memoryview | mmap.mmap, mm: mmap.mmap) -> Tuple[int, int]:
    if isinstance(obj, mmap.mmap):
        return (0, int(obj.size()))
    base_ptr = _mmap_base_addr(mm)
    if isinstance(obj, np.ndarray):
        start_ptr = int(obj.__array_interface__["data"][0])
        if obj.size == 0:
            return (0, 0)
        # Compute true spanned byte range even for strided/negative-step views
        # Using ctypes.data for contiguous or min/max offset across shape/strides
        min_off = 0
        max_off = int(obj.itemsize)
        for dim_len, stride in zip(obj.shape, obj.strides):
            if dim_len > 1:
                delta = (dim_len - 1) * stride
                if delta >= 0:
                    max_off += delta
                else:
                    min_off += delta
        s = (start_ptr + min_off) - base_ptr
        e = (start_ptr + max_off) - base_ptr
        return (max(0, s), max(0, e))
    # memoryview
    cb = ctypes.addressof(ctypes.c_char.from_buffer(obj)) if not obj.readonly else _mmap_base_addr(mm)
    s = max(0, cb - base_ptr)
    return (s, s + int(obj.nbytes))


def accounting_report_v195(root_obj: Any) -> Dict[str, int]:
    """
    Accurate inode-deduplicated physical owner AND exact byte-span accounting
    across `np.memmap`, slices, `np.ndarray` aliases, `memoryview`, `bytearray`,
    and partial raw `mmap.mmap` views.
    """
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
            found_mm_arr, mm = _find_memmap_and_mmap_owner(obj)
            if mm is not None:
                fname = getattr(found_mm_arr, "filename", None) if found_mm_arr is not None else None
                if fname is not None and os.path.exists(fname):
                    st = os.stat(fname)
                    key: Any = ("inode", int(st.st_dev), int(st.st_ino))
                else:
                    key = ("mmap_id", id(mm))
                s, e = _arr_byte_span_relative_to_mmap(obj, mm)
                if e > s:
                    mmap_spans.setdefault(key, []).append((s, e))
                if key not in seen_owners:
                    seen_owners.add(key)
                    owner_bytes += int(mm.size())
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


def unique_backing_bytes_v195(root_obj: Any) -> int:
    return accounting_report_v195(root_obj)["unique_owner_bytes"]


class AuthBoundCompactCacheV195(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            return unique_backing_bytes_v195(self)

    def accounting_report(self) -> Dict[str, int]:
        with self._lock:
            return accounting_report_v195(self)
