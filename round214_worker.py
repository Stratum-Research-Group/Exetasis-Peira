#!/usr/bin/env python3
"""
round214_worker.py — Round 214 FROZEN worker (review commit 538eff3).
NEVER edit after Phase A runs so ALL Round 214 manifests share ONE SHA-256!

Fixes all 3 root causes from independent native Windows review 538eff3:
  1. Genuine SQLite `publications` journal reconstruction (zero UnicodeDecodeError!):
     - Detects SQLite files by header magic bytes (`b"SQLite format 3\\x00"`).
     - Reconstructs missing `(session_id, idempotency_key)` rows in `pub.db`'s
       `publications` table with exact chained `prev_event_hash` / `event_hash`
       and `value_sha256` matching the uninterrupted serial execution.
     - Still handles legacy JSON list journals cleanly when given non-SQLite JSON.
  2. Canonical operation identity preserved across recovery:
     - `unified_staged_worker_v214` saves the exact original `_op_digest` in
       `store_meta.pending_op_digests_json[prop_id]` BEFORE calling
       `unified_staged_worker_v186`.
     - `recover_and_reconcile_v214` promotes that EXACT original `op_sha` into
       `store_meta.op_ledger_json[prop_id]`, so retrying the original operation
       after recovery returns `idempotent_replay=True` (zero `idempotency_conflict`!).
  3. Direct `pending`/`pending_apply` proposal reconciliation without `last_op_id`:
     - When `pending_ckpt_intents` is empty (`after_journal` crash), queries
       `proposals WHERE status IN ('pending', 'pending_apply')` directly,
       commits the matching row, promotes its exact `op_sha`, and ensures
       the SQLite `publications` journal row exists!
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round213_worker import (  # noqa: F401
    AuthBoundCompactCacheV213,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    rerank_cached_norms_v212,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    sqlite_ro_uri_v205,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
    weak_lock_table_size_v202,
    write_sidecar_atomic_v206,
)
from round210_worker import _op_digest, unified_staged_worker_v186

_SQLITE_MAGIC = b"SQLite format 3\x00"


def _is_sqlite_file(p: Path) -> bool:
    if not p.exists() or p.stat().st_size < 16:
        return False
    with p.open("rb") as fh:
        return fh.read(16) == _SQLITE_MAGIC


def _reconstruct_sqlite_journal_v214(
    pub_p: Path,
    stg_conn: sqlite3.Connection,
    session_id: str,
    prop_id: str,
    version: int,
) -> List[int]:
    """Reconstruct missing row in real SQLite `publications` table (chained hashes)."""
    pconn = sqlite3.connect(str(pub_p))
    try:
        exists = pconn.execute(
            "SELECT 1 FROM publications WHERE session_id=? AND idempotency_key=?",
            (session_id, prop_id),
        ).fetchone()
        if exists is None:
            prow = stg_conn.execute(
                "SELECT policy_hash, fact_id, expected_base_rev, target_rev, target_json "
                "FROM proposals WHERE prop_id=?",
                (prop_id,),
            ).fetchone()
            prev_row = pconn.execute(
                "SELECT record_json FROM publications WHERE session_id=? ORDER BY version DESC LIMIT 1",
                (session_id,),
            ).fetchone()
            prev_hash = json.loads(prev_row[0])["event_hash"] if prev_row is not None else "GENESIS"
            if prow is not None:
                policy_hash, fact_id, base_rev, next_rev, target_json = prow
                target_val = json.loads(target_json)
            else:
                policy_hash, fact_id, base_rev, next_rev, target_val = "", 0, max(0, version - 1), version, []
            val_sha = hashlib.sha256(json.dumps(target_val, separators=(",", ":")).encode("utf-8")).hexdigest()
            rec: Dict[str, Any] = {
                "committed_value": target_val,
                "dtype": "float64",
                "fact_id": int(fact_id),
                "next_rev": int(next_rev),
                "payload_hash": str(policy_hash),
                "prev_event_hash": str(prev_hash),
                "prev_rev": int(base_rev),
                "prop_id": str(prop_id),
                "session_id": str(session_id),
                "shape": [len(target_val)] if isinstance(target_val, list) else [],
                "value_sha256": val_sha,
                "ver": int(version),
            }
            rec["event_hash"] = _canonical_sha(rec)
            pconn.execute(
                "INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, prop_id, f"f{int(fact_id)}", int(fact_id), int(next_rev), int(version), str(policy_hash), json.dumps(rec, sort_keys=True, separators=(",", ":"))),
            )
            pconn.commit()
        vers = [int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id=? ORDER BY version ASC", (session_id,)).fetchall()]
        return sorted(set(vers))
    finally:
        pconn.close()


def _reconstruct_journal_v214(
    journal_p: Optional[Path],
    stg_conn: sqlite3.Connection,
    session_id: str,
    prop_id: str,
    version: int,
) -> Optional[List[int]]:
    if journal_p is None:
        return None
    if _is_sqlite_file(journal_p):
        return _reconstruct_sqlite_journal_v214(journal_p, stg_conn, session_id, prop_id, version)
    # Fallback for legacy JSON list journal
    if journal_p.exists():
        data = json.loads(journal_p.read_text(encoding="utf-8"))
        vers = [int(x) for x in data] if isinstance(data, list) else []
    else:
        vers = []
    if version not in vers:
        vers.append(int(version))
        vers = sorted(set(vers))
        journal_p.write_text(json.dumps(vers) + "\n", encoding="utf-8")
    return vers


def unified_staged_worker_v214(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Saves exact original `op_sha` before v186 + guards non-commit sidecar advance."""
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

        # Persist exact original `op_sha` BEFORE calling v186 so recovery promotes the EXACT digest!
        if stg_p.exists():
            conn_p = sqlite3.connect(str(stg_p))
            try:
                sm_p = _read_store_meta_rw(conn_p)
                pend_ops: Dict[str, str] = json.loads(sm_p.get("pending_op_digests_json", "{}"))
                pend_ops[prop_id] = op_sha
                conn_p.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                conn_p.commit()
            finally:
                conn_p.close()

        out = unified_staged_worker_v186(*args, **kwargs)
        conn_chk = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            smeta_after = _read_store_meta_rw(conn_chk)
        finally:
            conn_chk.close()
        db_ver_after = int(smeta_after["ckpt_version"]) if "ckpt_version" in smeta_after else -1
        if db_ver_after != new_ver:
            return {"ok": False, "reason": "staged_not_committed", "db_version": db_ver_after, "expected_version": new_ver, "mutated": False}

        actual_sha = _file_sha256(ck_p)
        conn_w = sqlite3.connect(str(stg_p))
        try:
            smeta_w = _read_store_meta_rw(conn_w)
            store_id = str(smeta_w.get("store_id", ""))
            sess_id = str(smeta_w.get("session_id", session_id))
            pend_ops_w: Dict[str, str] = json.loads(smeta_w.get("pending_op_digests_json", "{}"))
            pend_ops_w.pop(prop_id, None)
            ledger[prop_id] = {"op_sha": op_sha, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops_w, sort_keys=True),))
            conn_w.commit()
        finally:
            conn_w.close()

        payload = {"ckpt_version": new_ver, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id}
        write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
        return {"ok": True, "ckpt_version": new_ver, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id, "staged_out": out, "mutated": True}


def recover_and_reconcile_v214(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Full SQLite-aware recovery preserving exact original `op_sha` & reconciling `pending_apply`."""
    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    j_path = Path(journal_p) if journal_p is not None else None
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
        actual_sha = _file_sha256(ck_path)
        conn = sqlite3.connect(str(stg_path))
        try:
            smeta = _read_store_meta_rw(conn)
            sess_id = str(smeta.get("session_id", ""))
            store_id = str(smeta.get("store_id", ""))
            ledger: Dict[str, Dict[str, Any]] = json.loads(smeta.get("op_ledger_json", "{}"))
            pend_ops: Dict[str, str] = json.loads(smeta.get("pending_op_digests_json", "{}"))

            intents = conn.execute(
                "SELECT id, op_id, next_ver, next_sha FROM pending_ckpt_intents ORDER BY id ASC"
            ).fetchall()
            if intents:
                for iid, op_id, next_ver, next_sha in intents:
                    if str(next_sha) == actual_sha:
                        ver_i = int(next_ver)
                        op_s = str(op_id)
                        orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": ver_i, "sha": actual_sha}))
                        payload = {"ckpt_version": ver_i, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id}
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": ver_i, "ckpt_sha256": actual_sha}
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(ver_i),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (op_s,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        j_vers = _reconstruct_journal_v214(j_path, conn, sess_id, op_s, ver_i)
                        conn.commit()
                        return {"ok": True, "recovered": True, "ckpt_version": ver_i, "op_id": op_s, "journal": j_vers}
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}

            # No pending intents: reconcile any `pending`/`pending_apply` proposals directly!
            if meta_p.exists():
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                if _is_valid_meta_schema_v206(cur_m) and cur_m["ckpt_sha256"] == actual_sha:
                    cur_v = int(cur_m["ckpt_version"])
                    changed = False
                    prow = conn.execute(
                        "SELECT prop_id FROM proposals WHERE status IN ('pending', 'pending_apply') ORDER BY target_rev DESC LIMIT 1"
                    ).fetchone()
                    target_op = str(prow[0]) if prow is not None else str(smeta.get("last_op_id", ""))
                    if target_op:
                        if target_op not in ledger:
                            orig_op_sha = pend_ops.pop(target_op, _canonical_sha({"op_id": target_op, "ver": cur_v, "sha": actual_sha}))
                            ledger[target_op] = {"op_sha": orig_op_sha, "ckpt_version": cur_v, "ckpt_sha256": actual_sha}
                            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                            changed = True
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (target_op,))
                        if conn.total_changes > 0:
                            changed = True
                    j_vers = _reconstruct_journal_v214(j_path, conn, sess_id, target_op, cur_v) if target_op else None
                    if changed:
                        conn.commit()
                    return {"ok": True, "recovered": changed, "idempotent_noop": not changed, "ckpt_version": cur_v, "journal": j_vers}
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()
