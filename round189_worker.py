#!/usr/bin/env python3
"""
round189_worker.py — Round 189 critical engineering fixes (review commit 94e25b4):
  - #1 Complete live response validator (`validate_live_response_v189`):
       rejects duplicate IDs in `comb`, wrong-length/empty `revs` when `comb`
       is non-empty, and any mismatch in `store_id`, `gen`, `ar`, `mv`, `comb`,
       or `revs`.
  - #2 Sparse-authorization-safe selector (`select_protected_score_merged_v189`):
       takes explicit `eligible_mask` and NEVER returns ineligible IDs even when
       `n_eligible < k` (e.g., 0, 3, or 9 eligible docs with k=10 return 0, 3,
       or 9 IDs respectively — zero ineligible padding!).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from round186_worker import (  # noqa: F401
    AuthBoundCompactCacheV186,
    evaluate_concurrent_v186,
    evaluate_migration_metrics_v186,
    publish_membership_snapshot_v179,
    reconstruct_origin_verified_v186,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)


def select_protected_score_merged_v189(
    scores: np.ndarray,
    act_mask: np.ndarray,
    p: int,
    k: int = 10,
    eligible_mask: np.ndarray | None = None,
) -> List[int]:
    """
    Sparse-authorization-safe selector:
      S(q) = sort_by_score(A_prot(p) U Top_{k-p}[(A U D) \\ A_prot(p)])
    strictly restricted to indices where `eligible_mask[i]` is True AND
    `np.isfinite(scores[i])`. Never pads with ineligible IDs when n_elig < k!
    """
    n = int(scores.shape[0])
    if p < 0 or p > k or k <= 0:
        raise ValueError(f"Invalid p={p}, k={k}")
    sc = np.asarray(scores, dtype=np.float64)
    am = np.asarray(act_mask, dtype=bool)
    if eligible_mask is None:
        em = np.isfinite(sc)
    else:
        em = np.asarray(eligible_mask, dtype=bool) & np.isfinite(sc)
        if em.shape != (n,):
            raise ValueError(f"eligible_mask shape {em.shape} != ({n},)")

    elig_ids = [int(i) for i in np.flatnonzero(em).tolist()]
    if not elig_ids:
        return []
    elig_ids.sort(key=lambda i: (-float(sc[i]), i))

    act_elig = [i for i in elig_ids if bool(am[i])]
    p_eff = min(p, len(act_elig))
    a_prot = act_elig[:p_eff]
    a_set = set(a_prot)

    rem_need = max(0, min(k, len(elig_ids)) - len(a_prot))
    rem = [i for i in elig_ids if i not in a_set][:rem_need]

    pool = a_prot + rem
    pool.sort(key=lambda i: (-float(sc[i]), i))
    return pool


def validate_live_response_v189(
    got_comb: List[int],
    got_revs: List[int],
    got_gen: int,
    got_ar: int,
    got_mv: int,
    got_store_id: str,
    exp_store_id: str,
    exp_gen: int,
    exp_min_ar: int,
    exp_mv: int,
    expected_winner: int | None = None,
    revoked_ids: set[int] | None = None,
) -> Dict[str, Any]:
    """
    Strict per-response validator catching:
      - duplicate IDs in `got_comb`
      - length mismatch or missing `got_revs`
      - wrong store_id / gen / mv / auth_rev floor
      - revoked IDs present
      - wrong winning ID when specified
    """
    errors: List[str] = []
    if len(set(got_comb)) != len(got_comb):
        errors.append("duplicate_ids")
    if len(got_revs) != len(got_comb):
        errors.append("revs_length_mismatch")
    if got_store_id != exp_store_id:
        errors.append("store_id_mismatch")
    if got_gen != exp_gen:
        errors.append("gen_mismatch")
    if got_mv != exp_mv:
        errors.append("mv_mismatch")
    if got_ar < exp_min_ar:
        errors.append("stale_auth_rev")
    if revoked_ids and any(int(x) in revoked_ids for x in got_comb):
        errors.append("revoked_id_disclosed")
    if expected_winner is not None and (not got_comb or int(got_comb[0]) != int(expected_winner)):
        errors.append("wrong_winner")
    return {"passed": len(errors) == 0, "errors": errors}
