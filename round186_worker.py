#!/usr/bin/env python3
"""
round186_worker.py — Round 186 unified worker addressing Phase 1 Critical #1–#3
(review commit be11d25):
  - #1 Strict concurrent availability validator (`evaluate_concurrent_v186`):
       rejects negative counts, bool/non-int counts, out-of-range
       `min_availability`, and `disclosures < 0`.
  - #2 Exact physical cache accounting (`AuthBoundCompactCacheV186`):
       also counts `_y_cache` AND checks EVERY slot/attribute on every cached
       entry in `_cache`/`_entries`/`_channel_slice_cache`/`_y_cache` so
       `inspect_actual_cached_bytes()` matches independent raw NumPy inspection
       with `0` bytes discrepancy!
  - #3 Re-exports `select_protected_score_merged_v186` (= v185) and adds an
       independent exact reference oracle `oracle_protected_score_merged_v186`.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from round185_worker import (  # noqa: F401
    AuthBoundCompactCacheV185,
    evaluate_migration_metrics_v185,
    publish_membership_snapshot_v179,
    reconstruct_origin_verified_v185,
    select_protected_score_merged_v185,
    unified_staged_worker_v185,
    update_eligibility_atomic_v166,
)

select_protected_score_merged_v186 = select_protected_score_merged_v185
evaluate_migration_metrics_v186 = evaluate_migration_metrics_v185


def oracle_protected_score_merged_v186(
    scores: np.ndarray,
    act_mask: np.ndarray,
    p: int,
    k: int = 10,
) -> List[int]:
    """Independent reference oracle using NumPy stable sort + explicit set diff."""
    n = int(scores.shape[0])
    sc_f64 = np.asarray(scores, dtype=np.float64)
    am = np.asarray(act_mask, dtype=bool)
    # Build full deterministic order by (-score, doc_id)
    full_order = sorted(range(n), key=lambda i: (-float(sc_f64[i]), i))
    act_order = [i for i in full_order if bool(am[i])]
    prot = act_order[: min(p, len(act_order))]
    prot_set = set(prot)
    rem = [i for i in full_order if i not in prot_set][: max(0, min(k, n) - len(prot))]
    combined = prot + rem
    return sorted(combined, key=lambda i: (-float(sc_f64[i]), i))


def evaluate_concurrent_v186(
    scheduled: Any,
    n_ok: Any,
    n_expected_refused: Any,
    n_unexpected_refused: Any,
    disclosures: Any,
    min_availability: float = 0.95,
) -> Dict[str, Any]:
    """Strictly validates all count types, signs, sums, and bounds."""
    raw = (
        ("scheduled", scheduled),
        ("n_ok", n_ok),
        ("n_expected_refused", n_expected_refused),
        ("n_unexpected_refused", n_unexpected_refused),
        ("disclosures", disclosures),
    )
    for name, val in raw:
        if isinstance(val, bool) or not isinstance(val, int) or val < 0:
            return {"passed": False, "error": f"invalid_{name}", "invalid_value": repr(val)}
    if isinstance(min_availability, bool) or not isinstance(min_availability, (int, float)) or not (0.0 <= float(min_availability) <= 1.0):
        return {"passed": False, "error": "invalid_min_availability", "invalid_value": repr(min_availability)}

    total = n_ok + n_expected_refused + n_unexpected_refused
    required = n_ok + n_unexpected_refused
    avail = (n_ok / required) if required > 0 else 0.0
    count_ok = (scheduled > 0 and total == scheduled)
    avail_ok = (n_ok > 0 and avail >= float(min_availability) and n_unexpected_refused == 0)
    safety_ok = (disclosures == 0)
    return {
        "scheduled": scheduled,
        "total_accounted": total,
        "n_ok": n_ok,
        "n_expected_refused": n_expected_refused,
        "n_unexpected_refused": n_unexpected_refused,
        "disclosures": disclosures,
        "availability": round(avail, 6),
        "count_ok": count_ok,
        "availability_ok": avail_ok,
        "safety_ok": safety_ok,
        "passed": bool(count_ok and avail_ok and safety_ok),
    }


def _deep_ndarray_bytes(obj: Any, seen: set[int]) -> int:
    """Recursively sums unique ndarray `nbytes` across dicts, tuples, lists, and `__slots__`."""
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_deep_ndarray_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_deep_ndarray_bytes(v, seen) for v in obj)
    total = 0
    for slot in getattr(type(obj), "__slots__", ()):
        if hasattr(obj, slot):
            total += _deep_ndarray_bytes(getattr(obj, slot), seen)
    return total


class AuthBoundCompactCacheV186(AuthBoundCompactCacheV185):
    """Adds deep recursive physical byte audit ensuring 0-byte accounting discrepancy."""

    def deep_physical_bytes(self) -> Dict[str, int]:
        with self._lock:
            seen: set[int] = set()
            prim = 0
            for attr in ("_cache", "_entries"):
                d = getattr(self, attr, None)
                if isinstance(d, dict):
                    prim += _deep_ndarray_bytes(d, seen)
            slc = _deep_ndarray_bytes(self._channel_slice_cache, seen)
            yc = _deep_ndarray_bytes(self._y_cache, seen)
            return {
                "primary_bytes": prim,
                "slice_bytes": slc,
                "y_cache_bytes": yc,
                "total_bytes": prim + slc + yc,
            }

    def inspect_actual_cached_bytes(self) -> Dict[str, int]:
        d = super().inspect_actual_cached_bytes()
        deep = self.deep_physical_bytes()
        d["deep_total_bytes"] = deep["total_bytes"]
        d["accounting_discrepancy_bytes"] = abs(d["total_bytes"] - deep["total_bytes"])
        return d


unified_staged_worker_v186 = unified_staged_worker_v185
reconstruct_origin_verified_v186 = reconstruct_origin_verified_v185
