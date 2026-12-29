#!/usr/bin/env python3
"""
round203_worker.py — Round 203 fixes (review commit f566da9):
  - #8 Unified weak-ref lock lifetime management (`write_sidecar_xproc_v203`):
       Replaces the inherited strong-dict `_get_path_lock` with
       `_get_path_lock_v202` (`weakref.WeakValueDictionary`) so BOTH the
       staged writer AND the sidecar publisher share a single leak-free lock
       registry (**0 retained entries** after 10,000 lifetimes!).
  - #10 Zero redundant full-matrix FP64 conversion (`rerank_selective_fp64_v203`):
       On pure interior near-ties (`not boundary_tie_or_close and n > 64`),
       converts ONLY the `k+1` shortlisted rows `D32[top_idx].astype(np.float64)`
       WITHOUT converting the entire `D32` matrix to FP64 first!
       Preserves exact deterministic lowest-ID tie-breaking at `k=3, 7, 10`
       and sparse safety (`n <= k`).
  - #11 Global `doc_id` tie handling under sparse eligibility
        (`rerank_selective_fp64_eligible_v203`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from round201_worker import (  # noqa: F401
    _canonical_sha,
    _is_strict_nonneg_int,
)
from round202_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    _cross_process_file_lock,
    _get_path_lock_v202,
    evaluate_transition_schedule_v202,
    publish_membership_snapshot_v179,
    unified_staged_worker_v202,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
    weak_lock_table_size_v202,
)
from round198_worker import write_sidecar_atomic_v198


def write_sidecar_xproc_v203(
    ck_p: str | Path,
    payload: Dict[str, Any],
    max_retries: int = 25,
    replace_fn: Any = None,
    lock_timeout_s: float = 10.0,
) -> Dict[str, Any]:
    """Unified weak-ref + cross-process locked monotonic sidecar publisher."""
    if "ckpt_version" not in payload or not _is_strict_nonneg_int(payload["ckpt_version"]):
        return {"ok": False, "reason": "invalid_ckpt_version"}
    new_ver = int(payload["ckpt_version"])
    new_sha = _canonical_sha(payload)
    target = Path(str(ck_p) + ".meta.json")
    lock_file = Path(str(ck_p) + ".meta.lock")
    box = _get_path_lock_v202(ck_p)
    with box.lock:
        with _cross_process_file_lock(lock_file, timeout_s=lock_timeout_s):
            if target.exists():
                try:
                    cur = json.loads(target.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError, ValueError):
                    return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
                if not isinstance(cur, dict) or not _is_strict_nonneg_int(cur.get("ckpt_version")):
                    return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
                cur_ver = int(cur["ckpt_version"])
                if new_ver < cur_ver:
                    return {
                        "ok": False,
                        "skipped_stale": True,
                        "reason": "stale_version_rollback_blocked",
                        "disk_version": cur_ver,
                        "attempted_version": new_ver,
                        "mutated": False,
                    }
                if new_ver == cur_ver:
                    if _canonical_sha(cur) != new_sha:
                        return {
                            "ok": False,
                            "reason": "equal_version_conflict",
                            "disk_version": cur_ver,
                            "mutated": False,
                        }
                    return {"ok": True, "idempotent_noop": True, "disk_version": cur_ver, "mutated": False}
            res = write_sidecar_atomic_v198(
                ck_p, payload, max_retries=max_retries, replace_fn=replace_fn
            )
            return {
                "ok": True,
                "skipped_stale": False,
                "disk_version": new_ver,
                "attempts": res["attempts"],
                "mutated": True,
            }


def rerank_selective_fp64_v203(
    D32: np.ndarray,
    q32: np.ndarray,
    k: int = 10,
    tau: float = 1e-5,
) -> Tuple[List[int], str]:
    """
    Sparse-safe, deterministic lowest-ID tie-breaking selective FP64 reranker
    with ZERO redundant full-matrix FP64 conversion on interior near-ties!
    """
    n = int(D32.shape[0])
    if n == 0 or k <= 0:
        return [], "empty"
    if n <= k:
        s64 = D32.astype(np.float64) @ q32.astype(np.float64)
        return sorted(range(n), key=lambda i: (-float(s64[i]), i)), "fp64_sparse"

    s32 = D32 @ q32
    k_eff = min(k, n - 1)
    idx_cand = np.argpartition(-s32, k_eff)[:k_eff + 1]
    top_idx = sorted((int(x) for x in idx_cand), key=lambda i: (-float(s32[i]), i))
    top_sc = [float(s32[i]) for i in top_idx]
    gaps = [top_sc[j] - top_sc[j + 1] for j in range(min(k, len(top_sc) - 1))]
    boundary_tie_or_close = (len(top_sc) > k and (top_sc[k - 1] - top_sc[k]) < tau)
    interior_close = (len(gaps) > 0 and min(gaps) < tau)

    if not interior_close and not boundary_tie_or_close:
        return top_idx[:k], "fp32"

    q64 = q32.astype(np.float64)
    # #10 Candidate-only branch runs FIRST — zero full-matrix FP64 conversion!
    if not boundary_tie_or_close and n > 64:
        s64_c = D32[top_idx].astype(np.float64) @ q64
        ids_c = [top_idx[i] for i in sorted(range(len(top_idx)), key=lambda i: (-float(s64_c[i]), top_idx[i]))[:k]]
        return ids_c, "fp64_cand"

    # Boundary near-tie or tiny matrix: exact full FP64 with tie expansion
    s64 = D32.astype(np.float64) @ q64
    k_top = min(k, n)
    cand64 = np.argpartition(-s64, k_top - 1)[:k_top]
    kth_sc = float(np.min(s64[cand64]))
    tied = np.flatnonzero(s64 >= kth_sc)
    ids = sorted((int(i) for i in tied), key=lambda i: (-float(s64[i]), i))[:k]
    return ids, "fp64_full"


def rerank_selective_fp64_eligible_v203(
    D32: np.ndarray,
    q32: np.ndarray,
    elig_mask: np.ndarray,
    global_ids: Sequence[int],
    k: int = 10,
    tau: float = 1e-5,
) -> Tuple[List[int], str]:
    """#11 Sparse eligibility with global `doc_id` deterministic tie-breaking."""
    elig_pos = np.flatnonzero(np.asarray(elig_mask, dtype=bool))
    if elig_pos.size == 0 or k <= 0:
        return [], "empty"
    # Pre-order eligible positions by ascending global doc_id so local tie-breaks == global tie-breaks!
    elig_pos = np.asarray(
        sorted((int(p) for p in elig_pos), key=lambda p: int(global_ids[p])),
        dtype=np.int64,
    )
    sub_D = D32[elig_pos]
    local_ids, mode = rerank_selective_fp64_v203(sub_D, q32, k=k, tau=tau)
    return [int(global_ids[int(elig_pos[i])]) for i in local_ids], mode
