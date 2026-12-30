#!/usr/bin/env python3
"""
round232_worker.py — Round 232 FROZEN worker (P0 fixes from review c23b277).
NEVER edit after Phase A runs so ALL Round 232 manifests share ONE SHA-256!

Fixes review c23b277 #1:
  - Strict nonnegative-integer validation (`not isinstance(x, bool) and
    isinstance(x, int) and x >= 0`) for BOTH expected and returned scalar
    metadata (`gen`, `mv`, `auth_rev`).
  - Eliminates `int(exp_i)` coercion that previously accepted `True`, `1.5`,
    `"1"` and raised `TypeError` on `None`.
  - Also validates `expected_store_id`, `expected_ckpt_sha256`, and optional
    `revoked_ids` with structured refusals.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from round231_worker import (  # noqa: F401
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


def _is_strict_nonneg_int(x: Any) -> bool:
    return not isinstance(x, bool) and isinstance(x, int) and x >= 0


def validate_response_oracle_v232(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: Any,
    expected_mv: Any,
    expected_auth_rev: Any,
    expected_ckpt_sha256: Any,
    expected_act: List[int],
    expected_dor: List[int],
    expected_comb: List[int],
    expected_revs: List[int],
    revoked_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """#1 Strict validator for BOTH expected and returned scalar/list metadata."""
    if not isinstance(expected_store_id, str) or not expected_store_id:
        return {"ok": False, "reason": "invalid_expected_store_id"}
    if not isinstance(expected_ckpt_sha256, str) or not _HEX64_RE.match(expected_ckpt_sha256):
        return {"ok": False, "reason": "invalid_expected_ckpt_sha256"}
    for k_i, exp_i in (("gen", expected_gen), ("mv", expected_mv), ("auth_rev", expected_auth_rev)):
        if not _is_strict_nonneg_int(exp_i):
            return {"ok": False, "reason": f"invalid_expected_{k_i}"}
    if not _is_strict_nonneg_int_list(expected_act):
        return {"ok": False, "reason": "missing_or_invalid_expected_act"}
    if not _is_strict_nonneg_int_list(expected_dor):
        return {"ok": False, "reason": "missing_or_invalid_expected_dor"}
    if not _is_strict_nonneg_int_list(expected_comb):
        return {"ok": False, "reason": "missing_or_invalid_expected_comb"}
    if not _is_strict_nonneg_int_list(expected_revs):
        return {"ok": False, "reason": "missing_or_invalid_expected_revs"}
    if revoked_ids is not None and not _is_strict_nonneg_int_list(revoked_ids):
        return {"ok": False, "reason": "invalid_revoked_ids"}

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
        if not _is_strict_nonneg_int(v):
            return {"ok": False, "reason": f"invalid_{k_i}_type"}
        if v != exp_i:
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
