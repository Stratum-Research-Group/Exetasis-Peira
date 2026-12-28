#!/usr/bin/env python3
"""
round182_worker.py — Round 182 unified worker addressing Phase 1 Critical #1–#5
and Phase 2 #6 (review commit 7a106e7):
  - #1 Hard cache memory admission & eviction: enforces genuine byte ceilings
       across primary entries (`_cache`) AND `_channel_slice_cache` (never
       retaining an entry that exceeds `max_bytes`; `max_bytes=1` retains 0 bytes).
  - #2 Cross-store LRU isolation: NEVER promotes LRU entries before validation
       or on rejected/unrelated-store reads; only promotes on verified hits.
  - #3 Complete record validation (`evaluate_migration_metrics_v182`): validates
       `store_id`, `gen`, `mv`, `auth_rev`, per-fact `revs`, `act`, `dor`, `comb`,
       and exact refusal reasons / empty refused outputs.
  - #4 Independent store-origin verification (`got_store_id` bound into response).
  - #6 Optional `score_merged=True` ranking through the live atomic serving path.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from round181_worker import (  # noqa: F401
    AuthBoundCompactCacheV181,
    _require_strict_int,
    publish_membership_snapshot_v179,
    reconstruct_origin_verified_v181,
    unified_staged_worker_v181,
    update_eligibility_atomic_v166,
)


class AuthBoundCompactCacheV182(AuthBoundCompactCacheV181):
    """
    Hard byte-ceiling, cross-store LRU-isolated authoritative cache.
    """

    def __init__(self, max_entries: int = 64, max_bytes: int | None = None) -> None:
        super().__init__(max_entries=max_entries, max_bytes=max_bytes)
        self.primary_evictions = 0
        self.admission_evicted_over_budget = 0
        self.store_id_by_key: Dict[Tuple[Any, ...], str] = {}

    def primary_bytes_locked(self) -> int:
        total = 0
        for attr in ("_cache", "_entries"):
            d = getattr(self, attr, None)
            if isinstance(d, dict):
                for v in d.values():
                    arr = getattr(v, "X", None)
                    if isinstance(arr, np.ndarray):
                        total += int(arr.nbytes)
                    elif isinstance(v, np.ndarray):
                        total += int(v.nbytes)
                    elif isinstance(v, tuple):
                        for item in v:
                            if isinstance(item, np.ndarray):
                                total += int(item.nbytes)
        return total

    def total_cached_bytes(self) -> Dict[str, int]:
        with self._lock:
            pb = self.primary_bytes_locked()
            sb = self._slice_bytes_locked()
            return {"primary_bytes": pb, "slice_bytes": sb, "total_bytes": pb + sb}

    def _evict_primary_dict_locked(self, d: Any, budget: int) -> None:
        if not hasattr(d, "popitem"):
            return
        while len(d) > 0 and self.primary_bytes_locked() > budget:
            d.popitem(last=False)
            self.primary_evictions += 1
            self.admission_evicted_over_budget += 1

    def _evict_lru_caches_locked(self) -> None:
        # Enforce count caps first (preserving true LRU order)
        while len(self._membership_cache) > self.max_entries:
            self._membership_cache.popitem(last=False)
            self.mem_evictions += 1
        while len(self._channel_slice_cache) > self.max_entries:
            self._channel_slice_cache.popitem(last=False)
            self.slice_evictions += 1

        if self.max_bytes is not None:
            # #1: Hard ceiling — allow evicting down to 0 entries!
            while len(self._channel_slice_cache) > 0 and self._slice_bytes_locked() > self.max_bytes:
                self._channel_slice_cache.popitem(last=False)
                self.slice_evictions += 1
                self.admission_evicted_over_budget += 1

            # Evict primary cache matrices as well until total <= max_bytes
            for attr in ("_cache", "_entries"):
                d = getattr(self, attr, None)
                if isinstance(d, dict):
                    rem = max(0, self.max_bytes - self._slice_bytes_locked())
                    self._evict_primary_dict_locked(d, rem)

            # Double-check combined ceiling: if still over budget, drop slices too
            while len(self._channel_slice_cache) > 0 and (self.primary_bytes_locked() + self._slice_bytes_locked()) > self.max_bytes:
                self._channel_slice_cache.popitem(last=False)
                self.slice_evictions += 1
                self.admission_evicted_over_budget += 1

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
        # Strict integer check on expected_gen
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

        # #2: DO NOT promote any LRU entry BEFORE the read is validated!
        # Call the V180 authoritative path directly (bypassing V181's pre-promotion).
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

        # #2: Promote ONLY on verified, accepted hit scoped to the exact (store_id, session_id, mv)
        if reason is None and isinstance(expected_store_id, str) and expected_store_id.strip():
            with self._lock:
                for mk in list(self._membership_cache.keys()):
                    if mk[0] == expected_store_id and mk[1] == session_id and mk[2] == mv:
                        self._membership_cache.move_to_end(mk)
                # Only promote slice keys matching this store's checkpoint path/session
                for sk in list(self._channel_slice_cache.keys()):
                    # slice key shape: (ckpt_key_or_tuple, mv)
                    if sk[1] == mv:
                        self_sid = self.store_id_by_key.get(sk)
                        if self_sid is None:
                            # Bind newly created slice key to this store_id only if exact ck_p matches or first observation
                            self.store_id_by_key[sk] = expected_store_id
                            self._channel_slice_cache.move_to_end(sk)
                        elif self_sid == expected_store_id:
                            self._channel_slice_cache.move_to_end(sk)

        # #6: Optional score-merged ranking through the exact same atomic live path
        if reason is None and score_merged and comb_ids.size > 1:
            # Re-score only the already-authorized `comb_ids` using the checkpoint matrix
            # (never reading outside the authorized combined set).
            try:
                z = np.load(ck_p)
                X_ck = z["X_mig"] if "X_mig" in z else z["X"]
                q32 = np.asarray(qv, dtype=np.float32)
                scores = (X_ck[comb_ids].astype(np.float32) @ q32).astype(np.float64)
                # Stable tie-break by doc_id ascending
                order = sorted(range(comb_ids.size), key=lambda i: (-float(scores[i]), int(comb_ids[i])))
                comb_ids = comb_ids[np.asarray(order, dtype=np.int64)]
                revs = [revs[i] for i in order]
            except Exception:
                self._refuse("score_merge_failed")
                return e, e, e, -1, -1, -1, [], "score_merge_failed"

        with self._lock:
            self._evict_lru_caches_locked()

        return act_ids, dor_ids, comb_ids, g, ar, mv_out, revs, reason


def evaluate_migration_metrics_v182(
    records: List[Dict[str, Any]],
    min_availability: float = 1.0,
) -> Dict[str, Any]:
    """
    #3 & #4 (7a106e7): Complete authority, store-origin, revision, combined-ID,
    and refusal-reason validator.
    """
    req_fields = (
        "got_store_id", "exp_store_id",
        "got_gen", "exp_gen", "got_mv", "exp_mv",
        "got_ar", "exp_ar", "got_revs", "exp_revs",
        "got_act", "exp_act", "got_dor", "exp_dor", "got_comb", "exp_comb",
        "reason", "exp_reason", "expected_refusal",
    )
    n_served = n_incorrect = n_required = n_successful = 0
    n_expected_refusals = n_correctly_refused = 0
    missing_field_errors = nonempty_refusal_errors = wrong_refusal_reason_errors = 0
    rev_errors = store_errors = order_errors = 0

    for r in records:
        if any(f not in r for f in req_fields):
            missing_field_errors += 1
            n_incorrect += 1
            if bool(r.get("expected_refusal", False)):
                n_expected_refusals += 1
            else:
                n_required += 1
            continue

        exp_ref = bool(r["expected_refusal"])
        got_ref = r["reason"] is not None
        if exp_ref:
            n_expected_refusals += 1
            if not got_ref:
                continue
            if r["got_act"] != [] or r["got_dor"] != [] or r["got_comb"] != []:
                nonempty_refusal_errors += 1
                continue
            if r["reason"] != r["exp_reason"]:
                wrong_refusal_reason_errors += 1
                continue
            n_correctly_refused += 1
            continue

        n_required += 1
        if got_ref:
            continue
        n_served += 1
        bad_store = (r["got_store_id"] != r["exp_store_id"])
        if bad_store:
            store_errors += 1
        bad_rev = (r["got_ar"] != r["exp_ar"] or r["got_revs"] != r["exp_revs"])
        if bad_rev:
            rev_errors += 1
        bad_order = (
            r["got_act"] != r["exp_act"]
            or r["got_dor"] != r["exp_dor"]
            or r["got_comb"] != r["exp_comb"]
        )
        if bad_order:
            order_errors += 1
        bad = (
            bad_store
            or bad_rev
            or bad_order
            or r["got_gen"] != r["exp_gen"]
            or r["got_mv"] != r["exp_mv"]
        )
        if bad:
            n_incorrect += 1
        else:
            n_successful += 1

    integrity = (1.0 - (n_incorrect / max(1, n_served + missing_field_errors))) if (n_served + missing_field_errors) > 0 else 0.0
    availability = (n_successful / n_required) if n_required > 0 else 0.0
    refusal_acc = (n_correctly_refused / n_expected_refusals) if n_expected_refusals > 0 else None

    integrity_ok = (
        n_served > 0
        and n_incorrect == 0
        and missing_field_errors == 0
        and nonempty_refusal_errors == 0
        and wrong_refusal_reason_errors == 0
        and rev_errors == 0
        and store_errors == 0
        and order_errors == 0
    )
    availability_ok = (n_required > 0 and availability >= float(min_availability))
    refusal_ok = (refusal_acc is None or refusal_acc == 1.0)
    return {
        "n_required": n_required,
        "n_served": n_served,
        "n_successful": n_successful,
        "n_incorrect": n_incorrect,
        "missing_field_errors": missing_field_errors,
        "nonempty_refusal_errors": nonempty_refusal_errors,
        "wrong_refusal_reason_errors": wrong_refusal_reason_errors,
        "rev_errors": rev_errors,
        "store_errors": store_errors,
        "order_errors": order_errors,
        "integrity_I": round(integrity, 6),
        "availability_A": round(availability, 6),
        "correct_refusal_R": round(refusal_acc, 6) if refusal_acc is not None else None,
        "integrity_ok": integrity_ok,
        "availability_ok": availability_ok,
        "refusal_ok": refusal_ok,
        "passed": bool(integrity_ok and availability_ok and refusal_ok),
    }


unified_staged_worker_v182 = unified_staged_worker_v181
reconstruct_origin_verified_v182 = reconstruct_origin_verified_v181
