#!/usr/bin/env python3
"""
round207_worker.py — Round 207 FROZEN worker (review commit e653920).
NEVER edit after Phase A runs so ALL Round 207 manifests share ONE SHA-256!

Fixes against independent native Windows review e653920:
  1. Legitimate default cache reads (#1/#2):
     - `AuthBoundCompactCacheV207` overrides `query_dual_channel_authoritative`
       to read `store_id` from `store_meta` via RFC-3986 URI-safe SQLite RO
       connection and return an EXPLICIT 9-tuple ending in `inner_store_id`.
     - `query_with_provenance_v207` now serves legitimate default requests
       (`reason="ok"`) while STILL failing closed on missing 9th element
       (`missing_inner_store_provenance`) and cross-store substitutions
       (`inner_store_provenance_mismatch`).
  2. Concurrent checkpoint digest race (TOCTOU — Critical finding 2):
     - `write_sidecar_v207` moves `ck_path.exists()` AND `_file_sha256(ck_path)`
       verification STRICTLY INSIDE `cross_process_and_local_lock_deadline_v206`.
       A writer that waited while another writer swapped the checkpoint file
       immediately detects `ckpt_digest_mismatch` and leaves metadata untouched
       (`mutated=False`).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from round201_worker import _canonical_sha
from round206_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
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
)


def write_sidecar_v207(
    ck_p: str | Path,
    payload: Dict[str, Any],
    allow_create: bool = False,
    lock_timeout_s: float = 1.0,
    max_retries: int = 25,
    replace_fn: Any = None,
    verify_file_digest: bool = True,
) -> Dict[str, Any]:
    """Sidecar publisher with digest verification strictly INSIDE the lock."""
    ck_path = Path(ck_p)
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    if not _is_valid_meta_schema_v206(payload):
        return {"ok": False, "reason": "invalid_meta_schema", "mutated": False}

    new_ver = int(payload["ckpt_version"])
    new_sha = _canonical_sha(payload)
    target = Path(str(ck_p) + ".meta.json")
    with cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0):
        # Authoritative digest verification STRICTLY INSIDE the lock (fixes e653920 TOCTOU race!)
        if verify_file_digest:
            if not ck_path.exists():
                return {"ok": False, "reason": "missing_checkpoint_file", "mutated": False}
            actual_sha = _file_sha256(ck_path)
            if payload["ckpt_sha256"] != actual_sha:
                return {"ok": False, "reason": "ckpt_digest_mismatch", "mutated": False}

        if not target.exists():
            if not allow_create:
                return {"ok": False, "reason": "missing_ckpt_meta", "mutated": False}
            res = write_sidecar_atomic_v206(ck_p, payload, deadline=deadline, max_retries=max_retries, replace_fn=replace_fn)
            return {"ok": True, "initialized": True, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}
        try:
            cur = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError):
            return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
        if not _is_valid_meta_schema_v206(cur):
            return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
        cur_ver = int(cur["ckpt_version"])
        if new_ver < cur_ver:
            return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "mutated": False}
        if new_ver == cur_ver:
            if _canonical_sha(cur) != new_sha:
                return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "mutated": False}
            return {"ok": True, "idempotent_noop": True, "disk_version": cur_ver, "mutated": False}
        res = write_sidecar_atomic_v206(ck_p, payload, deadline=deadline, max_retries=max_retries, replace_fn=replace_fn)
        return {"ok": True, "skipped_stale": False, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}


class AuthBoundCompactCacheV207(AuthBoundCompactCacheV199):
    """Default reader returns an explicit 9-tuple ending in SQLite `inner_store_id`."""

    def _read_store_id_uri_safe(self, stg_p: str) -> str:
        conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            return str(row[0]) if row is not None else ""
        finally:
            conn.close()

    def query_dual_channel_authoritative(  # type: ignore[override]
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_act: int,
        k_dor: int,
        min_auth_rev: int = 0,
        expected_store_id: Optional[str] = None,
        expected_membership_ver: Optional[int] = None,
        expected_gen: Optional[int] = None,
        score_merged: bool = True,
    ) -> Tuple[Any, ...]:
        inner_store_id = self._read_store_id_uri_safe(stg_p)
        res8 = super().query_dual_channel_authoritative(
            ck_p, stg_p, pub_p, session_id, qv, membership_ver, k_act, k_dor,
            min_auth_rev=min_auth_rev,
            expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver,
            expected_gen=expected_gen,
            score_merged=score_merged,
        )
        return (*res8[:8], inner_store_id)

    def query_with_provenance_v207(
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
        inner_fn: Optional[Callable[..., Tuple[Any, ...]]] = None,
    ) -> Dict[str, Any]:
        db_store_id = self._read_store_id_uri_safe(stg_p)
        fn = inner_fn if inner_fn is not None else self.query_dual_channel_authoritative
        res = fn(
            ck_p, stg_p, pub_p, session_id, qv, membership_ver, k_act, k_dor,
            min_auth_rev=min_auth_rev, expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver, expected_gen=expected_gen,
            score_merged=score_merged,
        )
        if not isinstance(res, (tuple, list)) or len(res) < 9:
            return {
                "actual_store_id": db_store_id,
                "inner_store_id": "",
                "act": [],
                "dor": [],
                "comb": [],
                "gen": -1,
                "auth_rev": -1,
                "mv": -1,
                "revs": [],
                "reason": "missing_inner_store_provenance",
            }
        act, dor, comb, gg, gar, gmv, gr, reason, inner_store_id = res[:9]
        if not isinstance(inner_store_id, str) or not inner_store_id:
            return {
                "actual_store_id": db_store_id,
                "inner_store_id": "",
                "act": [],
                "dor": [],
                "comb": [],
                "gen": -1,
                "auth_rev": -1,
                "mv": -1,
                "revs": [],
                "reason": "missing_inner_store_provenance",
            }
        out = {
            "actual_store_id": db_store_id,
            "inner_store_id": inner_store_id,
            "act": act,
            "dor": dor,
            "comb": comb,
            "gen": gg,
            "auth_rev": gar,
            "mv": gmv,
            "revs": gr,
            "reason": reason,
        }
        prov = verify_response_provenance_v205(out, expected_store_id=expected_store_id, db_store_id=db_store_id)
        if not prov["ok"]:
            return {
                "actual_store_id": db_store_id,
                "inner_store_id": inner_store_id,
                "act": [],
                "dor": [],
                "comb": [],
                "gen": -1,
                "auth_rev": -1,
                "mv": -1,
                "revs": [],
                "reason": prov["reason"],
            }
        return out
