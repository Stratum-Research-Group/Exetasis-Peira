#!/usr/bin/env python3
"""
round231_worker.py — Round 231 FROZEN worker (P0 fixes from review 652023b).
NEVER edit after Phase A runs so ALL Round 231 manifests share ONE SHA-256!

Closes the remaining optional-channel validator gap from review 652023b:
  - `validate_response_oracle_v231` makes `expected_act` AND `expected_dor`
    STRICTLY MANDATORY non-optional parameters (rejects `None` or non-list!),
    eliminating swapped-channel acceptance even when callers omit expectations.
  - Re-exports all verified Round 230 single-lock & single-txn primitives.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from round230_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _HEX64_RE,
    _empty_refusal,
    _file_sha256,
    _is_strict_nonneg_int_list,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _select_global_id_tiesafe_v227,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v230,
    update_eligibility_atomic_v166,
)


def validate_response_oracle_v231(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    expected_auth_rev: int,
    expected_ckpt_sha256: str,
    expected_act: List[int],
    expected_dor: List[int],
    expected_comb: List[int],
    expected_revs: List[int],
    revoked_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """#1 Strict mandatory independent oracle: expected_act & expected_dor REQUIRED."""
    if not _is_strict_nonneg_int_list(expected_act):
        return {"ok": False, "reason": "missing_or_invalid_expected_act"}
    if not _is_strict_nonneg_int_list(expected_dor):
        return {"ok": False, "reason": "missing_or_invalid_expected_dor"}
    if not _is_strict_nonneg_int_list(expected_comb):
        return {"ok": False, "reason": "missing_or_invalid_expected_comb"}
    if not _is_strict_nonneg_int_list(expected_revs):
        return {"ok": False, "reason": "missing_or_invalid_expected_revs"}

    req_keys = {
        "actual_store_id", "inner_store_id", "ckpt_sha256",
        "act", "dor", "comb", "gen", "auth_rev", "mv", "revs", "reason",
    }
    if not isinstance(resp, dict) or set(resp.keys()) != req_keys:
        return {"ok": False, "reason": "schema_key_mismatch"}
    if resp.get("reason") is not None:
        return {"ok": False, "reason": str(resp.get("reason"))}
    for k_i, exp_i in (("gen", expected_gen), ("mv", expected_mv), ("auth_rev", expected_auth_rev)):
        v = resp.get(k_i)
        if isinstance(v, bool) or not isinstance(v, int) or v != int(exp_i):
            return {"ok": False, "reason": f"expected_{k_i}_mismatch"}
    if resp.get("actual_store_id") != expected_store_id or resp.get("inner_store_id") != expected_store_id:
        return {"ok": False, "reason": "store_id_mismatch"}
    sha = resp.get("ckpt_sha256")
    if not isinstance(sha, str) or not _HEX64_RE.match(sha) or sha != expected_ckpt_sha256:
        return {"ok": False, "reason": "expected_ckpt_sha256_mismatch"}

    act, dor, comb, revs = resp["act"], resp["dor"], resp["comb"], resp["revs"]
    if not _is_strict_nonneg_int_list(act):
        return {"ok": False, "reason": "invalid_act_id_type"}
    if not _is_strict_nonneg_int_list(dor):
        return {"ok": False, "reason": "invalid_dor_id_type"}
    if not _is_strict_nonneg_int_list(comb):
        return {"ok": False, "reason": "invalid_comb_id_type"}
    if not _is_strict_nonneg_int_list(revs):
        return {"ok": False, "reason": "invalid_rev_type"}
    if len(revs) != len(comb):
        return {"ok": False, "reason": "revs_len_mismatch"}

    act_s, dor_s, comb_s = set(act), set(dor), set(comb)
    if len(act_s) != len(act) or len(dor_s) != len(dor) or len(comb_s) != len(comb):
        return {"ok": False, "reason": "duplicate_ids"}
    if act_s & dor_s:
        return {"ok": False, "reason": "overlapping_channels"}
    if not comb_s.issubset(act_s | dor_s):
        return {"ok": False, "reason": "comb_not_subset_of_channels"}

    rev_set = set(revoked_ids or [])
    if (comb_s | act_s | dor_s) & rev_set:
        return {"ok": False, "reason": "revoked_id_disclosed"}
    if act != list(expected_act):
        return {"ok": False, "reason": "expected_act_mismatch"}
    if dor != list(expected_dor):
        return {"ok": False, "reason": "expected_dor_mismatch"}
    if comb != list(expected_comb):
        return {"ok": False, "reason": "expected_comb_order_mismatch"}
    if revs != list(expected_revs):
        return {"ok": False, "reason": "expected_revs_mismatch"}
    return {"ok": True}
