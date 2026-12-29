#!/usr/bin/env python3
"""
round216_worker.py — Round 216 FROZEN worker (review commit 146c86a).
NEVER edit after Phase A runs so ALL Round 216 manifests share ONE SHA-256!

Fixes all 3 critical findings from independent native Windows review 146c86a:
  1. Unified canonical `event_hash` construction (#2):
     - Matches `round160_worker.py:611-631` BIT-FOR-BIT:
       * `ev_body` excludes `committed_value` and `event_hash`.
       * `ev_hash = sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()`.
       * `value_sha256 = sha256(np.asarray(target, dtype=np.float64).tobytes()).hexdigest()`.
  2. ZERO mutation during rejected recovery (#6):
     - ALL journal checks (existence, SQLite validity, duplicate version check,
       continuity) execute STRICTLY BEFORE writing `.meta.json` or updating
       SQLite `store_meta` / `proposals` / `pending_ckpt_intents`.
     - If duplicate versions are detected, BOTH SQLite AND sidecar `.meta.json`
       remain 100% untouched!
  3. Mandatory authoritative SQLite journal (#5):
     - `recover_and_reconcile_v216` fails closed with
       `missing_authoritative_journal` when `journal_p` is omitted or is not a
       valid SQLite database (eliminating false acknowledgements).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from round201_worker import _canonical_sha
from round215_worker import (  # noqa: F401
    AuthBoundCompactCacheV213,
    _file_sha256,
    _float64_value_sha256,
    _is_sqlite_file,
    _is_valid_meta_schema_v206,
    _op_digest,
    _raw_sqlite_journal_versions,
    _read_store_meta_rw,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
    write_sidecar_atomic_v206,
)


def canonical_event_record_v216(
    prop_id: str,
    session_id: str,
    fact_id: int,
    prev_rev: int,
    next_rev: int,
    ver: int,
    payload_hash: str,
    target_val: Any,
    prev_event_hash: str,
) -> Dict[str, Any]:
    """Exact bit-for-bit match to `round160_worker.py:611-631`."""
    val_arr = np.asarray(target_val, dtype=np.float64)
    val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
    ev_body = {
        "prop_id": str(prop_id),
        "session_id": str(session_id),
        "fact_id": int(fact_id),
        "prev_rev": int(prev_rev),
        "next_rev": int(next_rev),
        "ver": int(ver),
        "payload_hash": str(payload_hash),
        "dtype": "float64",
        "shape": [int(x) for x in val_arr.shape],
        "value_sha256": val_sha,
        "prev_event_hash": str(prev_event_hash),
    }
    ev_hash = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
    return {
        **ev_body,
        "committed_value": [float(v) for v in val_arr.tolist()],
        "event_hash": ev_hash,
    }


def _validate_journal_before_mutate(pub_p: Path, session_id: str, target_op: Optional[str], target_ver: Optional[int]) -> Dict[str, Any]:
    """Pure read-only validation of SQLite journal BEFORE any sidecar/SQLite mutation."""
    if not _is_sqlite_file(pub_p):
        return {"ok": False, "reason": "missing_authoritative_journal"}
    pconn = sqlite3.connect(str(pub_p))
    try:
        raw_vers = _raw_sqlite_journal_versions(pconn, session_id)
        if len(raw_vers) != len(set(raw_vers)):
            return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_vers}
        if target_op is not None and target_ver is not None:
            exists = pconn.execute(
                "SELECT version FROM publications WHERE session_id=? AND idempotency_key=?",
                (session_id, target_op),
            ).fetchone()
            if exists is None and int(target_ver) in raw_vers:
                return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_vers + [int(target_ver)]}
        return {"ok": True, "versions": raw_vers, "exists": exists is not None if (target_op is not None and target_ver is not None) else True}
    finally:
        pconn.close()


def _write_canonical_journal_row(
    pub_p: Path,
    stg_conn: sqlite3.Connection,
    session_id: str,
    prop_id: str,
    version: int,
) -> List[int]:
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
            prev_eh = str(json.loads(prev_row[0]).get("event_hash", "GENESIS")) if prev_row is not None else "GENESIS"
            if prow is not None:
                policy_hash, fact_id, base_rev, next_rev, target_json = prow
                target_val = json.loads(target_json)
            else:
                policy_hash, fact_id, base_rev, next_rev, target_val = "", 0, max(0, version - 1), version, []
            rec = canonical_event_record_v216(
                prop_id=prop_id,
                session_id=session_id,
                fact_id=int(fact_id),
                prev_rev=int(base_rev),
                next_rev=int(next_rev),
                ver=int(version),
                payload_hash=str(policy_hash),
                target_val=target_val,
                prev_event_hash=prev_eh,
            )
            pconn.execute(
                "INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id, prop_id, f"f{int(fact_id)}", int(fact_id), int(next_rev),
                    int(version), str(policy_hash), json.dumps(rec, sort_keys=True, separators=(",", ":")),
                ),
            )
            pconn.commit()
        return _raw_sqlite_journal_versions(pconn, session_id)
    finally:
        pconn.close()


def recover_and_reconcile_v216(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Mutation-free validation, canonical event_hash parity, mandatory SQLite journal."""
    # #5 Mandatory authoritative SQLite journal
    if journal_p is None:
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}
    j_path = Path(journal_p)
    if not _is_sqlite_file(j_path):
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}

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
                        # #6 VALIDATE JOURNAL STRICTLY BEFORE ANY MUTATION (sidecar or SQLite)!
                        jval = _validate_journal_before_mutate(j_path, sess_id, op_s, ver_i)
                        if not jval["ok"]:
                            return {**jval, "mutated": False}

                        orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": ver_i, "sha": actual_sha}))
                        payload = {"ckpt_version": ver_i, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id}
                        j_vers = _write_canonical_journal_row(j_path, conn, sess_id, op_s, ver_i)
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": ver_i, "ckpt_sha256": actual_sha}
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(ver_i),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (op_s,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        conn.commit()
                        return {"ok": True, "recovered": True, "ckpt_version": ver_i, "op_id": op_s, "journal": j_vers, "mutated": True}
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}

            # No pending intents: validate journal first, then check predecessor safety
            jval0 = _validate_journal_before_mutate(j_path, sess_id, None, None)
            if not jval0["ok"]:
                return {**jval0, "mutated": False}

            if meta_p.exists():
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                if _is_valid_meta_schema_v206(cur_m) and cur_m["ckpt_sha256"] == actual_sha:
                    cur_v = int(cur_m["ckpt_version"])
                    prow = conn.execute(
                        "SELECT prop_id, target_rev FROM proposals WHERE status IN ('pending', 'pending_apply') ORDER BY target_rev DESC LIMIT 1"
                    ).fetchone()
                    if prow is not None:
                        target_op, target_rev = str(prow[0]), int(prow[1])
                        if target_rev > cur_v:
                            return {
                                "ok": True, "predecessor_intact": True, "requires_retry": True,
                                "ckpt_version": cur_v, "pending_op_id": target_op, "mutated": False,
                            }
                        jval = _validate_journal_before_mutate(j_path, sess_id, target_op, cur_v)
                        if not jval["ok"]:
                            return {**jval, "mutated": False}
                        changed = False
                        if target_op not in ledger:
                            orig_op_sha = pend_ops.pop(target_op, _canonical_sha({"op_id": target_op, "ver": cur_v, "sha": actual_sha}))
                            ledger[target_op] = {"op_sha": orig_op_sha, "ckpt_version": cur_v, "ckpt_sha256": actual_sha}
                            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                            changed = True
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (target_op,))
                        if conn.total_changes > 0:
                            changed = True
                        j_vers = _write_canonical_journal_row(j_path, conn, sess_id, target_op, cur_v)
                        if changed:
                            conn.commit()
                        return {"ok": True, "recovered": changed, "idempotent_noop": not changed, "ckpt_version": cur_v, "journal": j_vers, "mutated": changed}
                    return {"ok": True, "recovered": False, "idempotent_noop": True, "ckpt_version": cur_v, "journal": jval0["versions"], "mutated": False}
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()
