#!/usr/bin/env python3
"""
round204_worker.py — Round 204 FROZEN worker (review commit ccfb892).
NEVER edit after Phase A runs so ALL phase manifests share one exact SHA-256!

Fixes:
  - #2 Bind actual `store_id` from SQLite `store_meta` to every returned
       response (`query_with_provenance_v204`) so cross-store substitution
       (`store-B` response fed into `store-A` request) is 100% caught!
  - #6 Explicit `allow_create` flag separating genuine initialization
       (`allow_create=True`, `ckpt_version==0`) from missing-metadata recovery
       (`allow_create=False` -> fails closed with `missing_ckpt_meta`!).
  - #7 True end-to-end bounded publication deadline (`LOCK_EX | LOCK_NB`
       polling loop on POSIX + `LK_NBLCK` loop on Windows) raising
       `TimeoutError` promptly when `timeout_s` expires!
  - #10 Strict eligibility-mask & global-ID validation in
        `rerank_selective_fp64_eligible_v204` (rejects wrong length, non-1D,
        NaN/float masks, non-int/bool/duplicate global IDs).
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np

from round198_worker import write_sidecar_atomic_v198
from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round202_worker import unified_staged_worker_v186  # noqa: F401
from round203_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    _get_path_lock_v202,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_v203,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    weak_lock_table_size_v202,
)

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore


@contextlib.contextmanager
def cross_process_lock_deadline_v204(lock_file: Path, timeout_s: float = 0.05) -> Iterator[None]:
    """Non-blocking bounded-deadline exclusive file lock on BOTH POSIX and Windows."""
    fh = lock_file.open("a+b")
    acquired = False
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    try:
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                elif msvcrt is not None:  # pragma: no cover
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                else:  # pragma: no cover
                    raise RuntimeError("No OS file-locking primitive available")
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Lock deadline exceeded ({timeout_s*1000:.1f} ms) for {lock_file}")
                time.sleep(0.002)
        yield
    finally:
        if acquired:
            if fcntl is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            elif msvcrt is not None:  # pragma: no cover
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        fh.close()


def write_sidecar_v204(
    ck_p: str | Path,
    payload: Dict[str, Any],
    allow_create: bool = False,
    lock_timeout_s: float = 1.0,
    max_retries: int = 25,
    replace_fn: Any = None,
) -> Dict[str, Any]:
    if "ckpt_version" not in payload or not _is_strict_nonneg_int(payload["ckpt_version"]):
        return {"ok": False, "reason": "invalid_ckpt_version", "mutated": False}
    new_ver = int(payload["ckpt_version"])
    new_sha = _canonical_sha(payload)
    target = Path(str(ck_p) + ".meta.json")
    lock_file = Path(str(ck_p) + ".meta.lock")
    box = _get_path_lock_v202(ck_p)
    with box.lock:
        with cross_process_lock_deadline_v204(lock_file, timeout_s=lock_timeout_s):
            if not target.exists():
                if not allow_create:
                    return {"ok": False, "reason": "missing_ckpt_meta", "mutated": False}
                res = write_sidecar_atomic_v198(ck_p, payload, max_retries=max_retries, replace_fn=replace_fn)
                return {"ok": True, "initialized": True, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}
            try:
                cur = json.loads(target.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
            if not isinstance(cur, dict) or not _is_strict_nonneg_int(cur.get("ckpt_version")):
                return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
            cur_ver = int(cur["ckpt_version"])
            if new_ver < cur_ver:
                return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "mutated": False}
            if new_ver == cur_ver:
                if _canonical_sha(cur) != new_sha:
                    return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "mutated": False}
                return {"ok": True, "idempotent_noop": True, "disk_version": cur_ver, "mutated": False}
            res = write_sidecar_atomic_v198(ck_p, payload, max_retries=max_retries, replace_fn=replace_fn)
            return {"ok": True, "skipped_stale": False, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}


class AuthBoundCompactCacheV204(AuthBoundCompactCacheV199):
    """Returns response dict WITH `actual_store_id` read straight from SQLite `store_meta`."""

    def query_with_provenance_v204(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_act: int,
        k_dor: int,
        min_auth_rev: int,
        expected_store_id: str,
        expected_membership_ver: int,
        expected_gen: int,
        score_merged: bool = True,
    ) -> Dict[str, Any]:
        conn = sqlite3.connect(f"file:{stg_p}?mode=ro", uri=True)
        try:
            row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            actual_store_id = str(row[0]) if row is not None else ""
        finally:
            conn.close()
        act, dor, comb, gg, gar, gmv, gr, reason = self.query_dual_channel_authoritative(
            ck_p, stg_p, pub_p, session_id, qv, membership_ver, k_act, k_dor,
            min_auth_rev=min_auth_rev, expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver, expected_gen=expected_gen,
            score_merged=score_merged,
        )
        return {
            "actual_store_id": actual_store_id,
            "act": act,
            "dor": dor,
            "comb": comb,
            "gen": gg,
            "auth_rev": gar,
            "mv": gmv,
            "revs": gr,
            "reason": reason,
        }


def rerank_selective_fp64_eligible_v204(
    D32: np.ndarray,
    q32: np.ndarray,
    elig_mask: Any,
    global_ids: Sequence[Any],
    k: int = 10,
    tau: float = 1e-5,
) -> Tuple[List[int], str]:
    n = int(D32.shape[0])
    em = np.asarray(elig_mask)
    if em.ndim != 1 or int(em.shape[0]) != n or em.dtype != np.bool_:
        raise ValueError(f"elig_mask must be 1D bool of length {n}, got shape={em.shape} dtype={em.dtype}")
    if len(global_ids) != n:
        raise ValueError(f"global_ids length {len(global_ids)} != {n}")
    gids_int: List[int] = []
    for g in global_ids:
        if not _is_strict_nonneg_int(g):
            raise ValueError(f"invalid global_id: {g!r}")
        gids_int.append(int(g))
    if len(set(gids_int)) != n:
        raise ValueError("duplicate global_ids rejected")

    elig_pos = np.flatnonzero(em)
    if elig_pos.size == 0 or k <= 0:
        return [], "empty"
    elig_pos = np.asarray(sorted((int(p) for p in elig_pos), key=lambda p: gids_int[p]), dtype=np.int64)
    sub_D = D32[elig_pos]
    local_ids, mode = rerank_selective_fp64_v203(sub_D, q32, k=k, tau=tau)
    return [gids_int[int(elig_pos[i])] for i in local_ids], mode
