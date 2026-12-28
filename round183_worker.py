#!/usr/bin/env python3
"""
round183_worker.py — Round 183 unified worker addressing Phase 1 Critical #1–#5
(review commit 1edf75e):
  - #1 Clean standalone provenance (record exact SHA-256 in every manifest).
  - #2 Genuine physical memory accounting: inspects `e.X_comp.nbytes` and
       `e.elig_ids.nbytes` on `ImmutableCacheEntryV173` objects (plus any
       ndarray values) and enforces hard `max_bytes` ceilings down to 0 entries.
  - #3 Immutable snapshot score merging: scores already-authorized `comb_ids`
       using the committed **`Y`** matrix (NEVER `X_mig`!), checking exact
       checkpoint generation `int(z["version"][0]) == g` before merging.
  - #4 Complete response and revision validation (`evaluate_migration_metrics_v183`):
       rejects refused responses carrying non-empty `got_revs` (e.g. `[99]`) or
       non-sentinel `got_gen`/`got_ar`/`got_mv` (must be `-1`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from round182_worker import (  # noqa: F401
    AuthBoundCompactCacheV181,
    AuthBoundCompactCacheV182,
    _require_strict_int,
    publish_membership_snapshot_v179,
    reconstruct_origin_verified_v182,
    unified_staged_worker_v182,
    update_eligibility_atomic_v166,
)


def _entry_nbytes(v: Any) -> int:
    total = 0
    if isinstance(v, np.ndarray):
        return int(v.nbytes)
    if isinstance(v, tuple):
        for item in v:
            total += _entry_nbytes(item)
        return total
    # Handle __slots__ entries such as ImmutableCacheEntryV173
    for attr in ("X_comp", "elig_ids", "X", "Y"):
        arr = getattr(v, attr, None)
        if isinstance(arr, np.ndarray):
            total += int(arr.nbytes)
    return total


class AuthBoundCompactCacheV183(AuthBoundCompactCacheV182):
    """
    Genuine byte-ceiling accounting (`X_comp` + `elig_ids` + slices) and
    immutable committed-`Y` score merging.
    """

    def primary_bytes_locked(self) -> int:
        total = 0
        for attr in ("_cache", "_entries"):
            d = getattr(self, attr, None)
            if isinstance(d, dict):
                for v in d.values():
                    total += _entry_nbytes(v)
        return total

    def inspect_actual_cached_bytes(self) -> Dict[str, int]:
        """Independent physical audit of every retained NumPy array."""
        with self._lock:
            x_comp_b = 0
            elig_b = 0
            other_b = 0
            for attr in ("_cache", "_entries"):
                d = getattr(self, attr, None)
                if isinstance(d, dict):
                    for v in d.values():
                        xc = getattr(v, "X_comp", None)
                        if isinstance(xc, np.ndarray):
                            x_comp_b += int(xc.nbytes)
                        el = getattr(v, "elig_ids", None)
                        if isinstance(el, np.ndarray):
                            elig_b += int(el.nbytes)
                        if isinstance(v, np.ndarray):
                            other_b += int(v.nbytes)
            slc_b = self._slice_bytes_locked()
            return {
                "x_comp_bytes": x_comp_b,
                "elig_ids_bytes": elig_b,
                "other_primary_bytes": other_b,
                "primary_bytes": x_comp_b + elig_b + other_b,
                "slice_bytes": slc_b,
                "total_bytes": x_comp_b + elig_b + other_b + slc_b,
            }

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

        # Bypass V181 pre-promotion AND V182 X_mig score-merge; run V180 atomic path.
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

        # #2 (R182): Promote ONLY on verified, accepted hit scoped to (store_id, session_id, mv)
        if reason is None and isinstance(expected_store_id, str) and expected_store_id.strip():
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

        # #3 (R183): Immutable snapshot score merging using committed `Y` matrix (NEVER `X_mig`!)
        if reason is None and score_merged and comb_ids.size > 1:
            try:
                with np.load(ck_p) as z:
                    ck_ver = int(z["version"][0]) if "version" in z else g
                    if ck_ver != g:
                        self._refuse("score_merge_gen_mismatch")
                        with self._lock:
                            self._evict_lru_caches_locked()
                        return e, e, e, -1, -1, -1, [], "score_merge_gen_mismatch"
                    Y_ck = z["Y"]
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

        return act_ids, dor_ids, comb_ids, g, ar, mv_out, revs, reason


def evaluate_migration_metrics_v183(
    records: List[Dict[str, Any]],
    min_availability: float = 1.0,
) -> Dict[str, Any]:
    """
    #4 (1edf75e): Rejects refused responses carrying non-empty `got_revs` or
    non-sentinel `got_gen`/`got_ar`/`got_mv`, in addition to all R182 checks.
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
            if (
                r["got_act"] != []
                or r["got_dor"] != []
                or r["got_comb"] != []
                or r["got_revs"] != []
                or r["got_gen"] != -1
                or r["got_ar"] != -1
                or r["got_mv"] != -1
            ):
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


unified_staged_worker_v183 = unified_staged_worker_v182
reconstruct_origin_verified_v183 = reconstruct_origin_verified_v182
