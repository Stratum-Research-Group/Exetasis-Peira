#!/usr/bin/env python3
"""
round209_worker.py — Round 209 FROZEN worker (review commit 3b1b4c6).
NEVER edit after Phase A runs so ALL Round 209 manifests share ONE SHA-256!

Fixes against independent native Windows review 3b1b4c6:
  1. Single ownership of checkpoint versions + ZERO mutation on rejected writes
     (#1, #2, #3):
     - `unified_staged_worker_v209` acquires the unified lock FIRST, reads
       authoritative `store_meta.ckpt_version` AND sidecar `.meta.json` version,
       verifies they agree, and validates `requested_ckpt_version` STRICTLY
       BEFORE invoking `unified_staged_worker_v186`.
     - Stale (`< cur`), duplicate/conflicting (`== cur`), skipped (`> cur+1`),
       or non-int/bool versions are rejected with `mutated=False` — leaving
       SQLite, checkpoint NPZ, sidecar, proposals, stages, and intents
       100% UNCHANGED!
  2. Authoritative live revocation & committed snapshot binding (#5, #6):
     - `AuthBoundCompactCacheV209.query_authoritative_snapshot_v209` reads
       `store_id`, `ckpt_version` (`gen`), `channel_membership` (`mv`,
       `active_json`, `dormant_json`), `row_eligibility` (live revocations —
       excluding `status == 'revoked'` OR `eligible != 1`), and committed
       `proposals` revisions directly from ONE read-only SQLite `BEGIN`/`COMMIT`
       snapshot via RFC-3986 URI-safe `sqlite_ro_uri_v205`.
     - NEVER trusts caller-supplied eligibility or channel sets.
     - Rejects nonexistent `expected_gen` (`generation_mismatch`), nonexistent
       `expected_mv` (`membership_version_mismatch`), cross-store mismatches
       (`ranking_store_provenance_mismatch`), and checkpoint digest mismatches
       (`ckpt_digest_mismatch` — binding checkpoint file to sidecar + store!).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round208_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV208,
    _file_sha256,
    _get_path_lock_v202,
    _is_valid_meta_schema_v206,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    rerank_uncertainty_bound_v208,
    sqlite_ro_uri_v205,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_accounting_v206,
    validate_request_specific_v194,
    validate_response_schema_v208,
    weak_lock_table_size_v202,
    write_sidecar_atomic_v206,
    write_sidecar_v207,
)


def _read_sqlite_ckpt_version(stg_p: Path) -> Optional[int]:
    if not stg_p.exists():
        return None
    conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
    try:
        row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
        if row is None:
            return 0
        return int(row[0])
    finally:
        conn.close()


def unified_staged_worker_v209(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Validate version ownership STRICTLY BEFORE any mutation (zero side effects on reject)."""
    stg_p = Path(args[1])
    ck_p = Path(args[3])
    meta_p = Path(str(ck_p) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    if ckpt_version is not None and not _is_strict_nonneg_int(ckpt_version):
        return {"ok": False, "reason": "invalid_ckpt_version", "mutated": False}

    with cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0):
        db_ver = _read_sqlite_ckpt_version(stg_p)
        meta_ver: Optional[int] = None
        if meta_p.exists():
            try:
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
            if not _is_valid_meta_schema_v206(cur_m):
                return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
            meta_ver = int(cur_m["ckpt_version"])
            # Require checkpoint digest matches sidecar before advancing
            if ck_p.exists() and cur_m["ckpt_sha256"] != _file_sha256(ck_p):
                return {"ok": False, "reason": "preexisting_digest_mismatch", "mutated": False}

        # Single authoritative current version (must not diverge between SQLite and sidecar)
        if meta_ver is not None and db_ver is not None and meta_ver != db_ver:
            return {"ok": False, "reason": "durable_version_divergence", "db_version": db_ver, "meta_version": meta_ver, "mutated": False}
        cur_ver = meta_ver if meta_ver is not None else (db_ver if db_ver is not None else 0)

        if ckpt_version is None:
            new_ver = cur_ver + 1
        else:
            new_ver = int(ckpt_version)
            if new_ver < cur_ver:
                return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "mutated": False}
            if new_ver == cur_ver:
                return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "mutated": False}
            if new_ver != cur_ver + 1:
                return {"ok": False, "reason": "non_monotonic_version_gap", "expected_next": cur_ver + 1, "requested": new_ver, "mutated": False}

        # Validation passed! NOW execute staged update + atomic sidecar commit.
        out = unified_staged_worker_v186(*args, **kwargs)
        actual_sha = _file_sha256(ck_p)
        payload = {"ckpt_version": new_ver, "ckpt_sha256": actual_sha}
        write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
        return {"ok": True, "ckpt_version": new_ver, "ckpt_sha256": actual_sha, "staged_out": out, "mutated": True}


class AuthBoundCompactCacheV209(AuthBoundCompactCacheV208):
    """Authoritative SQLite-snapshot reader: ignores stale caller eligibility/gen/mv."""

    def query_authoritative_snapshot_v209(
        self,
        ck_p: str,
        stg_p: str,
        qv: np.ndarray,
        session_id: str,
        k_act: int,
        k_dor: int,
        expected_store_id: str,
        expected_gen: int,
        expected_mv: int,
        expected_ckpt_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        ck_path = Path(ck_p)
        meta_p = Path(str(ck_path) + ".meta.json")
        if not ck_path.exists() or not meta_p.exists():
            return {
                "actual_store_id": "", "inner_store_id": "", "ckpt_sha256": "",
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": "missing_checkpoint_or_meta",
            }
        ck_sha = _file_sha256(ck_path)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if not _is_valid_meta_schema_v206(meta) or meta["ckpt_sha256"] != ck_sha:
            return {
                "actual_store_id": "", "inner_store_id": "", "ckpt_sha256": ck_sha,
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": "ckpt_digest_mismatch",
            }
        if expected_ckpt_sha256 is not None and ck_sha != expected_ckpt_sha256:
            return {
                "actual_store_id": "", "inner_store_id": "", "ckpt_sha256": ck_sha,
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": "ckpt_digest_mismatch",
            }

        conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            conn.execute("BEGIN")
            smeta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            db_store_id = str(smeta.get("store_id", ""))
            db_gen = int(smeta.get("ckpt_version", -1))
            db_auth_rev = int(smeta.get("auth_rev", 0))

            if db_store_id != expected_store_id:
                conn.execute("COMMIT")
                return {
                    "actual_store_id": db_store_id, "inner_store_id": db_store_id, "ckpt_sha256": ck_sha,
                    "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                    "reason": "ranking_store_provenance_mismatch",
                }
            if int(meta["ckpt_version"]) != db_gen or int(expected_gen) != db_gen:
                conn.execute("COMMIT")
                return {
                    "actual_store_id": db_store_id, "inner_store_id": db_store_id, "ckpt_sha256": ck_sha,
                    "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                    "reason": "generation_mismatch",
                }

            mrow = conn.execute(
                "SELECT active_json, dormant_json FROM channel_membership "
                "WHERE store_id=? AND session_id=? AND membership_ver=?",
                (db_store_id, session_id, int(expected_mv)),
            ).fetchone()
            if mrow is None:
                conn.execute("COMMIT")
                return {
                    "actual_store_id": db_store_id, "inner_store_id": db_store_id, "ckpt_sha256": ck_sha,
                    "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                    "reason": "membership_version_mismatch",
                }
            act_set: Set[int] = {int(x) for x in json.loads(mrow[0])}
            dor_set: Set[int] = {int(x) for x in json.loads(mrow[1])}

            revoked: Set[int] = set()
            for fid, elig_flag, status in conn.execute(
                "SELECT fact_id, eligible, status FROM row_eligibility WHERE session_id=?",
                (session_id,),
            ).fetchall():
                if int(elig_flag) != 1 or str(status) == "revoked":
                    revoked.add(int(fid))

            rev_map: Dict[int, int] = {
                int(fid): int(mx)
                for fid, mx in conn.execute(
                    "SELECT fact_id, MAX(target_rev) FROM proposals WHERE session_id=? AND status='committed' GROUP BY fact_id",
                    (session_id,),
                ).fetchall()
            }
            conn.execute("COMMIT")
        finally:
            conn.close()

        Y = np.asarray(np.load(str(ck_path))["Y"], dtype=np.float64)
        sc = Y @ qv.astype(np.float64)
        n = int(Y.shape[0])
        ac = sorted(
            [(float(sc[i]), -i, i) for i in range(n) if i in act_set and i not in revoked],
            reverse=True,
        )[:k_act]
        dc = sorted(
            [(float(sc[i]), -i, i) for i in range(n) if i in dor_set and i not in revoked],
            reverse=True,
        )[:k_dor]
        mg = sorted(ac + dc, reverse=True)
        comb_ids = [int(i) for _, _, i in mg]
        revs = [int(rev_map.get(c, 0)) for c in comb_ids]
        return {
            "actual_store_id": db_store_id,
            "inner_store_id": db_store_id,
            "ckpt_sha256": ck_sha,
            "act": [int(i) for _, _, i in ac],
            "dor": [int(i) for _, _, i in dc],
            "comb": comb_ids,
            "gen": db_gen,
            "auth_rev": db_auth_rev,
            "mv": int(expected_mv),
            "revs": revs,
            "reason": None,
        }
