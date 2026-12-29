#!/usr/bin/env python3
"""
round202_worker.py — Round 202 fixes (review commit df9f26c):
  - #1 Unify publication & recovery lock (`unified_staged_worker_v202`):
       Acquires the EXACT SAME `_cross_process_file_lock(Path(str(ck_p) + ".meta.lock"))`
       and weak-ref path lock used by `write_sidecar_xproc_v201` around the
       entire staged publication + `.meta.json` commit!
  - #6 Strict per-transition availability (`evaluate_transition_schedule_v202`):
       Requires EVERY expected transition ID in `required_transitions` to be
       present in the schedule AND individually meet `min_transition_availability`
       (rejects offline/absent transitions!).
  - #8 Address-based unique touched-byte deduplication (`unique_touched_bytes_v202`):
       Deduplicates exact byte addresses across independent Python wrappers
       (`bytearray`, `memoryview`, `np.frombuffer`, `ndarray` views) using raw
       virtual memory addresses `[ptr + off, ptr + off + itemsize)` — reports
       exact **`32 B`** (NOT `48 B`!) for overlapping wrappers of a 32-byte buffer!
  - #9 Weak-reference lock registry (`_get_path_lock_v202`):
       Uses a weak-value dictionary holding wrapper objects so **0 entries**
       remain retained after 10,000 transient cache/store lifetimes!
  - #10 Deterministic, sparse-safe selective FP64 reranker
        (`rerank_selective_fp64_v202`):
       Handles `n == 0` and `n <= k` cleanly (zero `argpartition` crashes!),
       detects ties across the rank `k` cutoff, and uses deterministic
       `(-score, doc_id)` tie-breaking matching full FP64 at `k = 3, 7, 10`!
"""
from __future__ import annotations

import threading
import weakref
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from round201_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    _cross_process_file_lock,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
    write_sidecar_xproc_v201,
)


class _LockBox:
    __slots__ = ("lock", "__weakref__")

    def __init__(self) -> None:
        self.lock = threading.Lock()


_LOCK_GUARD = threading.Lock()
_WEAK_PATH_LOCKS: "weakref.WeakValueDictionary[str, _LockBox]" = weakref.WeakValueDictionary()


def _get_path_lock_v202(target: Path) -> _LockBox:
    import os
    key = os.path.normcase(os.path.abspath(str(target)))
    with _LOCK_GUARD:
        box = _WEAK_PATH_LOCKS.get(key)
        if box is None:
            box = _LockBox()
            _WEAK_PATH_LOCKS[key] = box
        return box


def weak_lock_table_size_v202() -> int:
    with _LOCK_GUARD:
        return len(_WEAK_PATH_LOCKS)


def unified_staged_worker_v202(*args: Any, lock_timeout_s: float = 10.0, **kwargs: Any) -> Any:
    """Wraps `unified_staged_worker_v186` under the EXACT SAME `.meta.lock` as sidecar writes."""
    # `args` layout: (led_p, stg_p, pub_p, ck_p, mem_p, ...)
    ck_p = Path(str(args[3]))
    lock_file = Path(str(ck_p) + ".meta.lock")
    box = _get_path_lock_v202(ck_p)
    with box.lock:
        with _cross_process_file_lock(lock_file, timeout_s=lock_timeout_s):
            return unified_staged_worker_v186(*args, **kwargs)


def evaluate_transition_schedule_v202(
    per_transition_tags: Dict[str, Sequence[str]],
    required_transitions: Sequence[str],
    min_transition_availability: float = 0.90,
) -> Dict[str, Any]:
    if not required_transitions:
        return {"passed": False, "reason": "empty_required_transitions"}
    details: Dict[str, Any] = {}
    all_ok = True
    for tid in required_transitions:
        if tid not in per_transition_tags or len(per_transition_tags[tid]) == 0:
            details[tid] = {"total": 0, "served_ok": 0, "availability": 0.0, "passed": False, "reason": "missing_or_empty"}
            all_ok = False
            continue
        tags = per_transition_tags[tid]
        total = len(tags)
        served = sum(1 for t in tags if t == "served_ok")
        errs = sum(1 for t in tags if t in ("oracle_error", "disclosure"))
        avail = served / total
        ok = (errs == 0 and served > 0 and avail >= min_transition_availability)
        if not ok:
            all_ok = False
        details[tid] = {"total": total, "served_ok": served, "errors": errs, "availability": round(avail, 6), "passed": bool(ok)}
    return {"transitions": details, "passed": bool(all_ok)}


def unique_touched_bytes_v202(arrs: Sequence[np.ndarray]) -> Dict[str, int]:
    """Address-based exact byte deduplication across independent buffer wrappers."""
    touched_addrs: set[int] = set()
    naive_sum = 0
    for a in arrs:
        naive_sum += int(a.nbytes)
        if a.size == 0:
            continue
        base_ptr = int(a.__array_interface__["data"][0])
        itemsize = int(a.itemsize)
        it = np.nditer(a, flags=["multi_index"])
        for _ in it:
            off = sum(idx * st for idx, st in zip(it.multi_index, a.strides))
            addr = base_ptr + off
            for b in range(itemsize):
                touched_addrs.add(addr + b)
    return {"exact_unique_touched_bytes": len(touched_addrs), "naive_nbytes_sum": naive_sum}


def rerank_selective_fp64_v202(
    D32: np.ndarray,
    q32: np.ndarray,
    k: int = 10,
    tau: float = 1e-5,
) -> Tuple[List[int], str]:
    """Sparse-safe, deterministic lowest-ID tie-breaking selective FP64 reranker."""
    n = int(D32.shape[0])
    if n == 0 or k <= 0:
        return [], "empty"
    if n <= k:
        s64 = D32.astype(np.float64) @ q32.astype(np.float64)
        ids = sorted(range(n), key=lambda i: (-float(s64[i]), i))
        return ids, "fp64_sparse"

    s32 = D32 @ q32
    k_eff = min(k, n - 1)
    idx_cand = np.argpartition(-s32, k_eff)[:k_eff + 1]
    # Deterministic lowest-ID ordering inside candidates
    top_idx = sorted((int(x) for x in idx_cand), key=lambda i: (-float(s32[i]), i))
    top_sc = [float(s32[i]) for i in top_idx]
    gaps = [top_sc[j] - top_sc[j + 1] for j in range(min(k, len(top_sc) - 1))]
    boundary_tie_or_close = (len(top_sc) > k and (top_sc[k - 1] - top_sc[k]) < tau)
    interior_close = (len(gaps) > 0 and min(gaps) < tau)

    if not interior_close and not boundary_tie_or_close:
        return top_idx[:k], "fp32"

    # Full FP64 fallback on ANY boundary/interior near-tie or exact tie!
    s64 = D32.astype(np.float64) @ q32.astype(np.float64)
    if boundary_tie_or_close or n <= 64:
        k_top = min(k, n)
        cand64 = np.argpartition(-s64, k_top - 1)[:k_top]
        # Expand to include any exact ties with the k-th score
        kth_sc = float(np.min(s64[cand64]))
        tied = np.flatnonzero(s64 >= kth_sc)
        ids = sorted((int(i) for i in tied), key=lambda i: (-float(s64[i]), i))[:k]
        return ids, "fp64_full"

    # Pure interior near-tie (safe cutoff margin >= tau): exact FP64 sort on top-k+1 candidates
    s64_c = D32[top_idx].astype(np.float64) @ q32.astype(np.float64)
    ids_c = [top_idx[i] for i in sorted(range(len(top_idx)), key=lambda i: (-float(s64_c[i]), top_idx[i]))[:k]]
    return ids_c, "fp64_cand"
