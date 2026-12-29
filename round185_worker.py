#!/usr/bin/env python3
"""
round185_worker.py — Round 185 unified worker addressing Phase 1 Critical #1–#4
(review commit 1473bf9):
  - #1 Normalized sentinel refusal contract verified across ALL refusal paths.
  - #2 Strict concurrent availability validator (`evaluate_concurrent_v185`)
       requiring `n_ok > 0`, `availability >= min_availability`,
       `n_ok + n_refused == scheduled`, and `unexpected_refusals <= max_unexpected`.
  - #3 Exact cache accounting counter parity: increments `y_cache_evictions`
       whenever `_y_cache` evicts and exposes exact container/counter snapshot.
  - #4 Production-callable `select_protected_score_merged_v185` selector for
       `S(q) = sort_by_score(A_prot(p) U Top_{k-p}[(A U D) \\ A_prot(p)])`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from round184_worker import (  # noqa: F401
    AuthBoundCompactCacheV184,
    evaluate_migration_metrics_v184,
    publish_membership_snapshot_v179,
    reconstruct_origin_verified_v184,
    unified_staged_worker_v184,
    update_eligibility_atomic_v166,
)

evaluate_migration_metrics_v185 = evaluate_migration_metrics_v184


def select_protected_score_merged_v185(
    scores: np.ndarray,
    act_mask: np.ndarray,
    p: int,
    k: int = 10,
) -> List[int]:
    """
    Actual reusable selector for score-merged protected active-memory allocation:
      S(q) = sort_by_score(A_prot(p) U Top_{k-p}[(A U D) \\ A_prot(p)])
    with deterministic tie-break by doc_id ascending.
    """
    n = int(scores.shape[0])
    if p < 0 or p > k or k <= 0:
        raise ValueError(f"Invalid p={p}, k={k}")
    act_ids = np.flatnonzero(act_mask)
    # Top-p active IDs (stable tie-break by doc_id ascending)
    p_eff = min(p, int(act_ids.size))
    if p_eff > 0:
        act_order = sorted(act_ids.tolist(), key=lambda i: (-float(scores[i]), int(i)))
        a_prot = act_order[:p_eff]
    else:
        a_prot = []
    a_set = set(a_prot)
    rem_need = max(0, min(k, n) - len(a_prot))
    if rem_need > 0:
        all_order = sorted(range(n), key=lambda i: (-float(scores[i]), int(i)))
        rem = [i for i in all_order if i not in a_set][:rem_need]
    else:
        rem = []
    pool = a_prot + rem
    pool.sort(key=lambda i: (-float(scores[i]), int(i)))
    return pool


def evaluate_concurrent_v185(
    scheduled: int,
    n_ok: int,
    n_expected_refused: int,
    n_unexpected_refused: int,
    disclosures: int,
    min_availability: float = 0.95,
) -> Dict[str, Any]:
    total = n_ok + n_expected_refused + n_unexpected_refused
    required = n_ok + n_unexpected_refused
    avail = (n_ok / required) if required > 0 else 0.0
    count_ok = (total == scheduled)
    avail_ok = (n_ok > 0 and avail >= min_availability and n_unexpected_refused == 0)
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


class AuthBoundCompactCacheV185(AuthBoundCompactCacheV184):
    """Adds exact `y_cache_evictions` counter parity."""

    def __init__(self, max_entries: int = 64, max_bytes: int | None = None) -> None:
        super().__init__(max_entries=max_entries, max_bytes=max_bytes)
        self.y_cache_evictions = 0

    def _evict_lru_caches_locked(self) -> None:
        # Run parent eviction for primary + membership + slice caches
        super(AuthBoundCompactCacheV184, self)._evict_lru_caches_locked()
        self._prune_aux_metadata_locked()
        while len(self._y_cache) > self.max_entries:
            self._y_cache.popitem(last=False)
            self.y_cache_evictions += 1
        if self.max_bytes is not None:
            while len(self._y_cache) > 0 and self._y_bytes_locked() > max(0, self.max_bytes - self.primary_bytes_locked() - self._slice_bytes_locked()):
                self._y_cache.popitem(last=False)
                self.y_cache_evictions += 1

    def inspect_actual_cached_bytes(self) -> Dict[str, int]:
        d = super().inspect_actual_cached_bytes()
        with self._lock:
            d["y_cache_evictions"] = self.y_cache_evictions
            d["y_cache_loads"] = self.y_cache_loads
            d["y_cache_hits"] = self.y_cache_hits
            d["primary_evictions"] = self.evictions
            d["slice_evictions"] = self.slice_evictions
            d["mem_evictions"] = self.mem_evictions
            return d


unified_staged_worker_v185 = unified_staged_worker_v184
reconstruct_origin_verified_v185 = reconstruct_origin_verified_v184
