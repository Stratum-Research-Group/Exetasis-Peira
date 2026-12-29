#!/usr/bin/env python3
"""
round210_worker.py — Round 210 FROZEN worker (review baseline 6941869).
NEVER edit after Phase A runs so ALL Round 210 manifests share ONE SHA-256!

Fixes against Round 210 programme (#1-#5, #7):
  1. Atomic snapshot consistency (#1):
     - `AuthBoundCompactCacheV210.query_atomic_snapshot_v210` acquires the
       unified lock, reads raw checkpoint bytes ONCE into memory (`raw_bytes`),
       computes SHA-256 on those exact bytes, verifies sidecar & SQLite match,
       and parses `np.load(io.BytesIO(raw_bytes))`. Eliminates mixed-generation
       TOCTOU reads when a writer publishes gen 2 before `np.load`.
  2. Mandatory cross-store checkpoint binding (#2):
     - Sidecar & SQLite `store_meta` bind `store_id`, `session_id`, and
       `ckpt_sha256`. Swapping BOTH checkpoint + sidecar bundles between two
       stores with equal generations is ALWAYS rejected (`cross_store_checkpoint_mismatch`).
  3. Idempotent publication & version ownership (#3):
     - `unified_staged_worker_v210` records committed `(prop_id -> payload_sha)`
       in SQLite `store_meta` (`op_ledger_json`) and checks it BEFORE version
       validation/mutation. Identical retries (explicit, auto, or next version)
       return `idempotent_replay=True`, `mutated=False` with zero version/journal
       advancement. Conflicting payloads under the same `prop_id` fail closed
       with `idempotency_conflict`.
  4. Pending checkpoint intent recovery (#4):
     - `recover_pending_intent_v210` resolves `before_ckpt_meta` crashes where
       the checkpoint file matches a verified `pending_ckpt_intents` entry while
       `.meta.json` lags behind. Idempotent on repeat; refuses unrelated corruption.
  5. Strict integer types & current vs historical membership (#7):
     - Rejects bool & fractional `expected_gen`/`expected_mv`.
     - `read_mode="current"` requires `expected_mv == MAX(membership_ver)`;
       `read_mode="historical"` permits any existing `membership_ver`.
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round209_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV209,
    _file_sha256,
    _get_path_lock_v202,
    _is_valid_meta_schema_v206,
    _read_sqlite_ckpt_version,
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


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _op_digest(args: tuple[Any, ...], kwargs: Dict[str, Any]) -> str:
    # Deterministic canonical digest of proposal identity + target update args
    sig = {
        "session_id": str(args[5]) if len(args) > 5 else str(kwargs.get("session_id", "")),
        "prop_id": str(args[6]) if len(args) > 6 else str(kwargs.get("prop_id", "")),
        "fact_id": int(args[7]) if len(args) > 7 else int(kwargs.get("fact_id", -1)),
        "target_rev": int(args[8]) if len(args) > 8 else int(kwargs.get("target_rev", -1)),
        "base_rev": int(args[9]) if len(args) > 9 else int(kwargs.get("base_rev", -1)),
        "q_vec": [round(float(x), 12) for x in np.asarray(args[10], dtype=np.float64).ravel().tolist()] if len(args) > 10 else [],
        "t_vec": [round(float(x), 12) for x in np.asarray(args[11], dtype=np.float64).ravel().tolist()] if len(args) > 11 else [],
    }
    return _canonical_sha(sig)


def _read_store_meta_rw(conn: sqlite3.Connection) -> Dict[str, str]:
    return {str(k): str(v) for k, v in conn.execute("SELECT key, value FROM store_meta").fetchall()}


def unified_staged_worker_v210(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Idempotent, single-owner, bound staged publication under ONE unified lock."""
    stg_p = Path(args[1])
    ck_p = Path(args[3])
    session_id = str(args[5])
    prop_id = str(args[6])
    meta_p = Path(str(ck_p) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    if ckpt_version is not None and not _is_strict_nonneg_int(ckpt_version):
        return {"ok": False, "reason": "invalid_ckpt_version", "mutated": False}

    op_sha = _op_digest(args, kwargs)

    with cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0):
        # 1. Idempotency check FIRST (before version check or any mutation!)
        smeta: Dict[str, str] = {}
        if stg_p.exists():
            conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                smeta = _read_store_meta_rw(conn)
            finally:
                conn.close()
        ledger: Dict[str, Dict[str, Any]] = json.loads(smeta.get("op_ledger_json", "{}"))
        if prop_id in ledger:
            prev = ledger[prop_id]
            if prev.get("op_sha") == op_sha:
                return {
                    "ok": True,
                    "idempotent_replay": True,
                    "ckpt_version": int(prev["ckpt_version"]),
                    "ckpt_sha256": str(prev["ckpt_sha256"]),
                    "mutated": False,
                }
            return {"ok": False, "reason": "idempotency_conflict", "mutated": False}

        # 2. Validate version ownership strictly BEFORE any mutation
        db_ver = int(smeta["ckpt_version"]) if "ckpt_version" in smeta else None
        meta_ver: Optional[int] = None
        if meta_p.exists():
            try:
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
            if not _is_valid_meta_schema_v206(cur_m):
                return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
            meta_ver = int(cur_m["ckpt_version"])
            if ck_p.exists() and cur_m["ckpt_sha256"] != _file_sha256(ck_p):
                return {"ok": False, "reason": "preexisting_digest_mismatch", "mutated": False}

        if meta_ver is not None and db_ver is not None and meta_ver != db_ver:
            return {"ok": False, "reason": "durable_version_divergence", "mutated": False}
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

        # 3. Execute staged update + bind store_id/session_id/ckpt_sha256 in SQLite + sidecar
        out = unified_staged_worker_v186(*args, **kwargs)
        actual_sha = _file_sha256(ck_p)
        conn_w = sqlite3.connect(str(stg_p))
        try:
            smeta_w = _read_store_meta_rw(conn_w)
            store_id = str(smeta_w.get("store_id", ""))
            sess_id = str(smeta_w.get("session_id", session_id))
            ledger[prop_id] = {"op_sha": op_sha, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
            conn_w.commit()
        finally:
            conn_w.close()

        payload = {
            "ckpt_version": new_ver,
            "ckpt_sha256": actual_sha,
            "store_id": store_id,
            "session_id": sess_id,
        }
        write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
        return {"ok": True, "ckpt_version": new_ver, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id, "staged_out": out, "mutated": True}


def recover_pending_intent_v210(stg_p: str | Path, ck_p: str | Path, lock_timeout_s: float = 2.0) -> Dict[str, Any]:
    """Recover `before_ckpt_meta` crashes using verified `pending_ckpt_intents`."""
    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
        actual_sha = _file_sha256(ck_path)
        conn = sqlite3.connect(str(stg_path))
        try:
            smeta = _read_store_meta_rw(conn)
            intents = conn.execute("SELECT id, op_id, next_ver, next_sha FROM pending_ckpt_intents ORDER BY id ASC").fetchall()
            if intents:
                for iid, op_id, next_ver, next_sha in intents:
                    if str(next_sha) == actual_sha:
                        payload = {
                            "ckpt_version": int(next_ver),
                            "ckpt_sha256": actual_sha,
                            "store_id": str(smeta.get("store_id", "")),
                            "session_id": str(smeta.get("session_id", "")),
                        }
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(int(next_ver)),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        conn.commit()
                        return {"ok": True, "recovered": True, "ckpt_version": int(next_ver), "ckpt_sha256": actual_sha, "op_id": str(op_id)}
                # Pending intent exists, but disk bytes match NONE of them -> unrelated corruption!
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}

            # No pending intents: verify existing sidecar matches disk (idempotent no-op)
            if meta_p.exists():
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                if _is_valid_meta_schema_v206(cur_m) and cur_m["ckpt_sha256"] == actual_sha:
                    return {"ok": True, "recovered": False, "idempotent_noop": True, "ckpt_version": int(cur_m["ckpt_version"])}
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()


class AuthBoundCompactCacheV210(AuthBoundCompactCacheV209):
    """Atomic locked bytes-snapshot reader with mandatory cross-store binding & strict types."""

    def query_atomic_snapshot_v210(
        self,
        ck_p: str,
        stg_p: str,
        qv: np.ndarray,
        session_id: str,
        k_act: int,
        k_dor: int,
        expected_store_id: str,
        expected_gen: Any,
        expected_mv: Any,
        expected_ckpt_sha256: Optional[str] = None,
        read_mode: str = "current",
        lock_timeout_s: float = 1.0,
    ) -> Dict[str, Any]:
        def _err(reason: str, sid: str = "", sha: str = "") -> Dict[str, Any]:
            return {
                "actual_store_id": sid, "inner_store_id": sid, "ckpt_sha256": sha,
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": reason,
            }

        # #7 Strict non-bool integer validation
        if not _is_strict_nonneg_int(expected_gen):
            return _err("invalid_expected_gen")
        if not _is_strict_nonneg_int(expected_mv):
            return _err("invalid_expected_mv")
        if read_mode not in ("current", "historical"):
            return _err("invalid_read_mode")

        ck_path = Path(ck_p)
        meta_p = Path(str(ck_path) + ".meta.json")
        budget = max(0.0, float(lock_timeout_s))
        deadline = time.monotonic() + budget

        # #1 Hold unified lock while capturing SQLite snapshot + EXACT raw checkpoint bytes
        with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
            if not ck_path.exists() or not meta_p.exists():
                return _err("missing_checkpoint_or_meta")
            raw_bytes = ck_path.read_bytes()
            ck_sha = _sha256_bytes(raw_bytes)
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                return _err("unreadable_meta", sha=ck_sha)
            if not _is_valid_meta_schema_v206(meta) or meta["ckpt_sha256"] != ck_sha:
                return _err("ckpt_digest_mismatch", sha=ck_sha)
            if expected_ckpt_sha256 is not None and ck_sha != expected_ckpt_sha256:
                return _err("ckpt_digest_mismatch", sha=ck_sha)

            conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                conn.execute("BEGIN")
                smeta = _read_store_meta_rw(conn)
                db_store_id = str(smeta.get("store_id", ""))
                db_session_id = str(smeta.get("session_id", ""))
                db_gen = int(smeta.get("ckpt_version", -1))
                db_auth_rev = int(smeta.get("auth_rev", 0))
                db_ck_sha = str(smeta.get("ckpt_sha256", ""))

                # #2 Mandatory cross-store + session + digest binding
                if db_store_id != expected_store_id or meta.get("store_id", db_store_id) != db_store_id:
                    conn.execute("COMMIT")
                    return _err("cross_store_checkpoint_mismatch", sid=db_store_id, sha=ck_sha)
                if db_session_id != session_id or meta.get("session_id", db_session_id) != db_session_id:
                    conn.execute("COMMIT")
                    return _err("cross_store_checkpoint_mismatch", sid=db_store_id, sha=ck_sha)
                if db_ck_sha and db_ck_sha != ck_sha:
                    conn.execute("COMMIT")
                    return _err("cross_store_checkpoint_mismatch", sid=db_store_id, sha=ck_sha)
                if int(meta["ckpt_version"]) != db_gen or int(expected_gen) != db_gen:
                    conn.execute("COMMIT")
                    return _err("generation_mismatch", sid=db_store_id, sha=ck_sha)

                # #7 Current vs historical membership semantics
                mx_row = conn.execute(
                    "SELECT MAX(membership_ver) FROM channel_membership WHERE store_id=? AND session_id=?",
                    (db_store_id, session_id),
                ).fetchone()
                latest_mv = int(mx_row[0]) if (mx_row is not None and mx_row[0] is not None) else -1
                if read_mode == "current" and int(expected_mv) != latest_mv:
                    conn.execute("COMMIT")
                    return _err("obsolete_membership_version", sid=db_store_id, sha=ck_sha)

                mrow = conn.execute(
                    "SELECT active_json, dormant_json FROM channel_membership "
                    "WHERE store_id=? AND session_id=? AND membership_ver=?",
                    (db_store_id, session_id, int(expected_mv)),
                ).fetchone()
                if mrow is None:
                    conn.execute("COMMIT")
                    return _err("membership_version_mismatch", sid=db_store_id, sha=ck_sha)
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

        # Parse ONLY the exact verified raw bytes captured under lock!
        with np.load(io.BytesIO(raw_bytes)) as z:
            Y = np.asarray(z["Y"], dtype=np.float64)
        sc = Y @ qv.astype(np.float64)
        n = int(Y.shape[0])
        ac = sorted([(float(sc[i]), -i, i) for i in range(n) if i in act_set and i not in revoked], reverse=True)[:k_act]
        dc = sorted([(float(sc[i]), -i, i) for i in range(n) if i not in act_set and i in dor_set and i not in revoked], reverse=True)[:k_dor]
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
