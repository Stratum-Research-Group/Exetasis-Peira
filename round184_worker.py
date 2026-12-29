#!/usr/bin/env python3
"""
round184_worker.py — Round 184 unified worker addressing Phase 1 Critical #1–#3
and Phase 3 #12 (review commit 5049ac9):
  - #1 Normalize live refusal contract: EVERY refusal (including stale
       membership version from parent) returns `(e, e, e, -1, -1, -1, [], reason)`.
  - #3 Bound auxiliary cache metadata: prune `store_id_by_key` whenever any
       slice key is evicted so `len(store_id_by_key) <= len(_channel_slice_cache)`.
  - #12 Memoize committed `Y` array for live `score_merged=True` keyed by
       `(ck_p, mtime_ns, size, gen)` (bounded & accounted inside `max_bytes`
       when enabled) so repeated reads avoid reopening the `.npz` checkpoint.
"""
from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any, Dict, List, Tuple

import numpy as np

from round183_worker import (  # noqa: F401
    AuthBoundCompactCacheV181,
    AuthBoundCompactCacheV182,
    AuthBoundCompactCacheV183,
    _entry_nbytes,
    _require_strict_int,
    evaluate_migration_metrics_v183,
    publish_membership_snapshot_v179,
    reconstruct_origin_verified_v183,
    unified_staged_worker_v183,
    update_eligibility_atomic_v166,
)

evaluate_migration_metrics_v184 = evaluate_migration_metrics_v183


class AuthBoundCompactCacheV184(AuthBoundCompactCacheV183):
    """
    Normalized refusal contract, bounded auxiliary metadata, and memoized
    committed-`Y` lookup for live score merging.
    """

    def __init__(self, max_entries: int = 64, max_bytes: int | None = None) -> None:
        super().__init__(max_entries=max_entries, max_bytes=max_bytes)
        self._y_cache: "OrderedDict[Tuple[str, int, int, int], np.ndarray]" = OrderedDict()
        self.y_cache_hits = 0
        self.y_cache_loads = 0

    def _prune_aux_metadata_locked(self) -> None:
        live_keys = set(self._channel_slice_cache.keys())
        stale = [k for k in self.store_id_by_key.keys() if k not in live_keys]
        for k in stale:
            del self.store_id_by_key[k]

    def _evict_lru_caches_locked(self) -> None:
        super()._evict_lru_caches_locked()
        # #3: Always prune auxiliary store_id_by_key to match live slice cache!
        self._prune_aux_metadata_locked()
        # Bound _y_cache count & bytes
        while len(self._y_cache) > self.max_entries:
            self._y_cache.popitem(last=False)
        if self.max_bytes is not None:
            while len(self._y_cache) > 0 and self._y_bytes_locked() > max(0, self.max_bytes - self.primary_bytes_locked() - self._slice_bytes_locked()):
                self._y_cache.popitem(last=False)

    def _y_bytes_locked(self) -> int:
        return sum(int(arr.nbytes) for arr in self._y_cache.values())

    def inspect_actual_cached_bytes(self) -> Dict[str, int]:
        base = super().inspect_actual_cached_bytes()
        with self._lock:
            yb = self._y_bytes_locked()
            base["y_cache_bytes"] = yb
            base["total_bytes"] = base["total_bytes"] + yb
            base["store_id_map_len"] = len(self.store_id_by_key)
            base["slice_cache_len"] = len(self._channel_slice_cache)
            base["y_cache_len"] = len(self._y_cache)
            return base

    def _load_committed_y(self, ck_p: str, g: int) -> Tuple[np.ndarray | None, str | None]:
        st = os.stat(ck_p)
        yk = (ck_p, int(st.st_mtime_ns), int(st.st_size), int(g))
        with self._lock:
            if yk in self._y_cache:
                self._y_cache.move_to_end(yk)
                self.y_cache_hits += 1
                return self._y_cache[yk], None
        with np.load(ck_p) as z:
            ck_ver = int(z["version"][0]) if "version" in z else g
            if ck_ver != g:
                return None, "score_merge_gen_mismatch"
            Y_ck = np.array(z["Y"], copy=True)
        with self._lock:
            self.y_cache_loads += 1
            self._y_cache[yk] = Y_ck
            self._y_cache.move_to_end(yk)
        return Y_ck, None

    def query_dual_channel_authoritative(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_active: int = 7,
        k_dormant: int = 3,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
        expected_membership_ver: int | None = None,
        expected_gen: int | None = None,
        supplied_active_pool: set[int] | None = None,
        supplied_dormant_pool: set[int] | None = None,
        score_merged: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, List[int], str | None]:
        e = np.empty(0, dtype=np.int64)
        if expected_gen is not None:
            try:
                eg = _require_strict_int(expected_gen, "expected_gen")
            except ValueError:
                self._refuse("invalid_expected_gen")
                return e, e, e, -1, -1, -1, [], "invalid_expected_gen"
            if eg < 0:
                self._refuse("invalid_expected_gen")
                return e, e, e, -1, -1, -1, [], "invalid_expected_gen"
        else:
            eg = None

        try:
            mv = _require_strict_int(membership_ver, "membership_ver")
        except ValueError:
            self._refuse("invalid_membership_ver")
            return e, e, e, -1, -1, -1, [], "invalid_membership_ver"

        # Run V180 atomic path directly
        res = super(AuthBoundCompactCacheV181, self).query_dual_channel_authoritative(
            ck_p, stg_p, pub_p, session_id, qv, mv,
            k_active=k_active, k_dormant=k_dormant,
            min_auth_rev=min_auth_rev, expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver,
            expected_gen=eg,
            supplied_active_pool=supplied_active_pool,
            supplied_dormant_pool=supplied_dormant_pool,
        )
        act_ids, dor_ids, comb_ids, g, ar, mv_out, revs, reason = res

        # #1: Normalize EVERY refusal to exact sentinel tuple `(e, e, e, -1, -1, -1, [], reason)`!
        if reason is not None:
            with self._lock:
                self._evict_lru_caches_locked()
            return e, e, e, -1, -1, -1, [], reason

        # Promote ONLY on verified, accepted hit scoped to (store_id, session_id, mv)
        if isinstance(expected_store_id, str) and expected_store_id.strip():
            with self._lock:
                for mk in list(self._membership_cache.keys()):
                    if mk[0] == expected_store_id and mk[1] == session_id and mk[2] == mv:
                        self._membership_cache.move_to_end(mk)
                for sk in list(self._channel_slice_cache.keys()):
                    if sk[1] == mv:
                        self_sid = self.store_id_by_key.get(sk)
                        if self_sid is None:
                            self.store_id_by_key[sk] = expected_store_id
                            self._channel_slice_cache.move_to_end(sk)
                        elif self_sid == expected_store_id:
                            self._channel_slice_cache.move_to_end(sk)

        # #12: Memoized committed-Y score merging (avoids reopening .npz per read)
        if score_merged and comb_ids.size > 1:
            try:
                Y_ck, err = self._load_committed_y(ck_p, g)
                if err is not None or Y_ck is None:
                    self._refuse(err or "score_merge_failed")
                    with self._lock:
                        self._evict_lru_caches_locked()
                    return e, e, e, -1, -1, -1, [], (err or "score_merge_failed")
                q32 = np.asarray(qv, dtype=np.float32)
                scores = (Y_ck[comb_ids].astype(np.float32) @ q32).astype(np.float64)
                order = sorted(range(comb_ids.size), key=lambda i: (-float(scores[i]), int(comb_ids[i])))
                comb_ids = comb_ids[np.asarray(order, dtype=np.int64)]
                revs = [revs[i] for i in order]
            except Exception:
                self._refuse("score_merge_failed")
                with self._lock:
                    self._evict_lru_caches_locked()
                return e, e, e, -1, -1, -1, [], "score_merge_failed"

        with self._lock:
            self._evict_lru_caches_locked()

        return act_ids, dor_ids, comb_ids, g, ar, mv_out, revs, None


unified_staged_worker_v184 = unified_staged_worker_v183
reconstruct_origin_verified_v184 = reconstruct_origin_verified_v183
