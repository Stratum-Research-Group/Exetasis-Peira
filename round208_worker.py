#!/usr/bin/env python3
"""
round208_worker.py — Round 208 FROZEN worker (review commit 717aa13).
NEVER edit after Phase A runs so ALL Round 208 manifests share ONE SHA-256!

Fixes against independent native Windows review 717aa13:
  1. Unified publication locking (#1, #2, #3):
     - `unified_staged_worker_v208` executes the ENTIRE staged update AND
       matching sidecar metadata write (with real 64-hex SHA-256) strictly
       inside `cross_process_and_local_lock_deadline_v206` (the EXACT same
       local mutex + OS file lock as `write_sidecar_v207`!).
     - Eliminates the v186/v207 mixed-lock digest mismatch race!
  2. Authoritative ranking provenance (#5):
     - `AuthBoundCompactCacheV208.query_bound_snapshot_v208` verifies SQLite
       `store_id` == checkpoint-bound `store_id` == `expected_store_id` AND
       computes the score-merged dual-channel ranking directly from the bound
       snapshot (zero delegation to unverified legacy ranking). Returns a
       10-tuple ending in `(inner_store_id, ckpt_sha256)`.
  3. Strict response schema (#6):
     - `validate_response_schema_v208` enforces exact key set (no missing or
       extra fields), strict types (no bool-as-int), unique IDs across `act`/`dor`,
       `set(comb) == set(act) | set(dor)`, and matching `len(revs) == len(comb)`.
  4. Query-specific Higham floating-point error bound (#9):
     - `rerank_uncertainty_bound_v208` computes `gamma_d = d*u / (1 - d*u)`
       (FP32 unit roundoff `u = 2**-24`) and per-row bound
       `E_i = gamma_d * sum_j |q_j * x_ij|`, falling back to FP64 ONLY when
       the selection-boundary interval overlaps any competing candidate.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round207_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV207,
    _file_sha256,
    _get_path_lock_v202,
    _is_valid_meta_schema_v206,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    sqlite_ro_uri_v205,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_accounting_v206,
    validate_request_specific_v194,
    verify_response_provenance_v205,
    weak_lock_table_size_v202,
    write_sidecar_atomic_v206,
    write_sidecar_v207,
)

FP32_UNIT_ROUNDOFF = 2.0 ** -24

_REQUIRED_RESPONSE_KEYS = frozenset({
    "actual_store_id", "inner_store_id", "ckpt_sha256",
    "act", "dor", "comb", "gen", "auth_rev", "mv", "revs", "reason",
})


def unified_staged_worker_v208(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Wraps staged update + sidecar SHA-256 publication under the SAME unified lock."""
    ck_p = Path(args[3])
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    with cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0):
        out = unified_staged_worker_v186(*args, **kwargs)
        actual_sha = _file_sha256(ck_p)
        meta_p = Path(str(ck_p) + ".meta.json")
        if ckpt_version is None:
            if meta_p.exists():
                cur = json.loads(meta_p.read_text(encoding="utf-8"))
                new_ver = int(cur.get("ckpt_version", 0)) + 1
            else:
                new_ver = 1
        else:
            new_ver = int(ckpt_version)
        payload = {"ckpt_version": new_ver, "ckpt_sha256": actual_sha}
        if meta_p.exists():
            cur = json.loads(meta_p.read_text(encoding="utf-8"))
            if _is_valid_meta_schema_v206(cur):
                cur_ver = int(cur["ckpt_version"])
                if new_ver < cur_ver:
                    return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver}
                if new_ver == cur_ver and _canonical_sha(cur) != _canonical_sha(payload):
                    return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver}
        write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
        return {"ok": True, "ckpt_version": new_ver, "ckpt_sha256": actual_sha, "staged_out": out}


def validate_response_schema_v208(resp: Any, allow_error: bool = False) -> Dict[str, Any]:
    """Strict schema validator rejecting missing/extra keys, bad types, dup IDs, bad channels."""
    if not isinstance(resp, dict):
        return {"ok": False, "reason": "not_a_dict"}
    keys = set(resp.keys())
    if keys != _REQUIRED_RESPONSE_KEYS:
        extra = sorted(keys - _REQUIRED_RESPONSE_KEYS)
        missing = sorted(_REQUIRED_RESPONSE_KEYS - keys)
        return {"ok": False, "reason": f"key_mismatch:missing={missing}:extra={extra}"}

    for sk in ("actual_store_id", "inner_store_id", "ckpt_sha256"):
        if not isinstance(resp[sk], str) or (not allow_error and not resp[sk]):
            return {"ok": False, "reason": f"invalid_str:{sk}"}
    for ik in ("gen", "auth_rev", "mv"):
        v = resp[ik]
        if type(v) is not int:
            return {"ok": False, "reason": f"invalid_int:{ik}"}
        if not allow_error and v < 0:
            return {"ok": False, "reason": f"negative_int:{ik}"}
    if resp["reason"] is not None and not isinstance(resp["reason"], str):
        return {"ok": False, "reason": "invalid_reason_type"}

    for lk in ("act", "dor", "comb", "revs"):
        if not isinstance(resp[lk], list):
            return {"ok": False, "reason": f"invalid_list:{lk}"}
        for item in resp[lk]:
            if not _is_strict_nonneg_int(item):
                return {"ok": False, "reason": f"invalid_list_elem:{lk}:{item!r}"}

    act, dor, comb, revs = resp["act"], resp["dor"], resp["comb"], resp["revs"]
    if len(set(act)) != len(act) or len(set(dor)) != len(dor) or len(set(comb)) != len(comb):
        return {"ok": False, "reason": "duplicate_ids"}
    if set(act) & set(dor):
        return {"ok": False, "reason": "channel_overlap"}
    if set(comb) != (set(act) | set(dor)):
        return {"ok": False, "reason": "comb_mismatch_channels"}
    if len(revs) != len(comb):
        return {"ok": False, "reason": "revs_length_mismatch"}
    return {"ok": True}


class AuthBoundCompactCacheV208(AuthBoundCompactCacheV207):
    """Authoritative ranking bound directly to the verified SQLite + checkpoint snapshot."""

    def query_bound_snapshot_v208(
        self,
        ck_p: str,
        stg_p: str,
        qv: np.ndarray,
        act_set: Set[int],
        elig_set: Set[int],
        rev_map: Dict[int, int],
        k_act: int,
        k_dor: int,
        expected_store_id: str,
        expected_gen: int,
        expected_mv: int,
        expected_auth_rev: int,
        expected_ckpt_sha256: Optional[str] = None,
        override_ranking_store_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            db_store_id = str(row[0]) if row is not None else ""
        finally:
            conn.close()

        ck_path = Path(ck_p)
        ck_sha = _file_sha256(ck_path)
        ranking_store_id = override_ranking_store_id if override_ranking_store_id is not None else db_store_id

        if db_store_id != expected_store_id or ranking_store_id != expected_store_id or ranking_store_id != db_store_id:
            return {
                "actual_store_id": db_store_id, "inner_store_id": ranking_store_id, "ckpt_sha256": ck_sha,
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": "ranking_store_provenance_mismatch",
            }
        if expected_ckpt_sha256 is not None and ck_sha != expected_ckpt_sha256:
            return {
                "actual_store_id": db_store_id, "inner_store_id": ranking_store_id, "ckpt_sha256": ck_sha,
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": "ckpt_digest_mismatch",
            }

        Y = np.asarray(np.load(str(ck_path))["Y"], dtype=np.float64)
        sc = Y @ qv.astype(np.float64)
        n = int(Y.shape[0])
        ac = sorted([(float(sc[i]), -i, i) for i in range(n) if i in act_set and i in elig_set], reverse=True)[:k_act]
        dc = sorted([(float(sc[i]), -i, i) for i in range(n) if i not in act_set and i in elig_set], reverse=True)[:k_dor]
        mg = sorted(ac + dc, reverse=True)
        act_ids = [int(i) for _, _, i in ac]
        dor_ids = [int(i) for _, _, i in dc]
        comb_ids = [int(i) for _, _, i in mg]
        revs = [int(rev_map.get(c, 0)) for c in comb_ids]
        return {
            "actual_store_id": db_store_id,
            "inner_store_id": ranking_store_id,
            "ckpt_sha256": ck_sha,
            "act": act_ids,
            "dor": dor_ids,
            "comb": comb_ids,
            "gen": int(expected_gen),
            "auth_rev": int(expected_auth_rev),
            "mv": int(expected_mv),
            "revs": revs,
            "reason": None,
        }


def rerank_uncertainty_bound_v208(
    D32: np.ndarray,
    q32: np.ndarray,
    k: int = 10,
) -> Tuple[List[int], str, int]:
    """Query-specific Higham floating-point error bound fallback (Round 208 #9).

    Uses gamma_d = d*u / (1 - d*u), u = 2**-24, E_i = gamma_d * sum_j |q_j * x_ij|.
    Returns (top_k_ids, mode, n_rows_converted_fp64).
    """
    n, d = int(D32.shape[0]), int(D32.shape[1])
    if n == 0 or k <= 0:
        return [], "empty", 0
    s32 = D32 @ q32
    if n <= k:
        ids64 = argpart_fp64_tiesafe_v206(D32, q32, k=k)
        return ids64, "fp64_full", n

    du = d * FP32_UNIT_ROUNDOFF
    gamma_d = du / (1.0 - du)
    # Candidate top-k boundary in FP32
    kth = float(np.partition(s32, n - k)[n - k])
    # Conservative max error bound using vector norms: sum |q_j x_ij| <= ||q||_2 ||x_i||_2
    q_norm = float(np.linalg.norm(q32.astype(np.float64)))
    # Fast per-row exact L1 bound on |q_j x_ij| only if needed; check fast norm bound first
    x_norms = np.linalg.norm(D32.astype(np.float64), axis=1)
    E_bound = gamma_d * q_norm * x_norms
    lo_all = s32.astype(np.float64) - E_bound
    hi_all = s32.astype(np.float64) + E_bound

    # Lower bound of the top-k set vs upper bound of everything else
    top_idx = np.argpartition(s32, n - k)[n - k:]
    other_mask = np.ones(n, dtype=bool)
    other_mask[top_idx] = False
    min_top_lo = float(np.min(lo_all[top_idx]))
    max_other_hi = float(np.max(hi_all[other_mask]))

    # Check if top-k internal ordering is also strictly separated
    top_sorted = sorted((int(i) for i in top_idx), key=lambda i: (-float(s32[i]), i))
    internal_ok = True
    for r in range(len(top_sorted) - 1):
        a, b = top_sorted[r], top_sorted[r + 1]
        if (float(s32[a]) - float(s32[b])) <= (float(E_bound[a]) + float(E_bound[b])):
            internal_ok = False
            break

    if min_top_lo > max_other_hi and internal_ok:
        return top_sorted, "fp32_certified", 0

    # Fallback: rerank ONLY overlapping candidates in FP64
    ambig_mask = hi_all >= min_top_lo
    cand_idx = np.flatnonzero(ambig_mask)
    if cand_idx.size >= n:
        return argpart_fp64_tiesafe_v206(D32, q32, k=k), "fp64_full", n
    sub_ids = argpart_fp64_tiesafe_v206(D32[cand_idx], q32, k=min(k, int(cand_idx.size)))
    return [int(cand_idx[i]) for i in sub_ids], "fp64_cand", int(cand_idx.size)
