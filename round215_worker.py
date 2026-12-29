#!/usr/bin/env python3
"""
round215_worker.py — Round 215 FROZEN worker (review commit 156722e).
NEVER edit after Phase A runs so ALL Round 215 manifests share ONE SHA-256!

Fixes all 3 critical findings from independent native Windows review 156722e:
  1. Canonical `value_sha256` parity (#4):
     - `_reconstruct_sqlite_journal_v215` computes `value_sha256` on
       `np.asarray(target_val, dtype=np.float64).tobytes()` (EXACT match with
       the original publication writer and independent replay verifier — NOT
       JSON text bytes!).
  2. NO duplicate-version deduplication (#3):
     - Returns raw ordered `[int(r[0]) ...]` from `publications` (zero `set()`
       hiding duplicates!) and fails closed with `duplicate_journal_version`
       if duplicate version numbers are detected.
  3. Prevent premature generation promotion (`after_mem_replace`, #2/#7):
     - When `pending_ckpt_intents` is empty and a `pending`/`pending_apply`
       proposal has `target_rev > cur_v` (checkpoint still at predecessor `v1`!),
       recovery does NOT commit it against `cur_v`. Instead it returns
       `{"ok": True, "predecessor_intact": True, "requires_retry": True,
       "ckpt_version": cur_v, "mutated": False}` so the caller retries cleanly
       to advance to `v2`!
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
from round214_worker import (  # noqa: F401
    AuthBoundCompactCacheV213,
    _file_sha256,
    _is_sqlite_file,
    _is_valid_meta_schema_v206,
    _op_digest,
    _read_store_meta_rw,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
    write_sidecar_atomic_v206,
)


def _float64_value_sha256(target_val: Any) -> str:
    return hashlib.sha256(np.asarray(target_val, dtype=np.float64).tobytes()).hexdigest()


def _raw_sqlite_journal_versions(pconn: sqlite3.Connection, session_id: str) -> List[int]:
    return [
        int(r[0])
        for r in pconn.execute(
            "SELECT version FROM publications WHERE session_id=? ORDER BY version ASC, idempotency_key ASC",
            (session_id,),
        ).fetchall()
    ]


def _reconstruct_sqlite_journal_v215(
    pub_p: Path,
    stg_conn: sqlite3.Connection,
    session_id: str,
    prop_id: str,
    version: int,
) -> Dict[str, Any]:
    pconn = sqlite3.connect(str(pub_p))
    try:
        raw_before = _raw_sqlite_journal_versions(pconn, session_id)
        if len(raw_before) != len(set(raw_before)):
            return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_before}

        exists = pconn.execute(
            "SELECT 1 FROM publications WHERE session_id=? AND idempotency_key=?",
            (session_id, prop_id),
        ).fetchone()
        if exists is None:
            if version in raw_before:
                return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_before + [int(version)]}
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

            arr = np.asarray(target_val, dtype=np.float64)
            # #4 Exact float64 array-bytes digest matching original publication writer!
            val_sha = _float64_value_sha256(arr)
            rec: Dict[str, Any] = {
                "committed_value": arr.tolist(),
                "dtype": "float64",
                "fact_id": int(fact_id),
                "next_rev": int(next_rev),
                "payload_hash": str(policy_hash),
                "prev_event_hash": str(prev_hash),
                "prev_rev": int(base_rev),
                "prop_id": str(prop_id),
                "session_id": str(session_id),
                "shape": list(arr.shape),
                "value_sha256": val_sha,
                "ver": int(version),
            }
            rec["event_hash"] = _canonical_sha(rec)
            pconn.execute(
                "INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id, prop_id, f"f{int(fact_id)}", int(fact_id), int(next_rev),
                    int(version), str(policy_hash), json.dumps(rec, sort_keys=True, separators=(",", ":")),
                ),
            )
            pconn.commit()
        raw_after = _raw_sqlite_journal_versions(pconn, session_id)
        if len(raw_after) != len(set(raw_after)):
            return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_after}
        return {"ok": True, "versions": raw_after}
    finally:
        pconn.close()


def recover_and_reconcile_v215(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Full recovery with float64 bytes digest parity, no dedup masking, and predecessor safety."""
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
                        if j_path is not None and _is_sqlite_file(j_path):
                            jres = _reconstruct_sqlite_journal_v215(j_path, conn, sess_id, op_s, ver_i)
                            if not jres["ok"]:
                                return jres
                            j_vers = jres["versions"]
                        else:
                            j_vers = None
                        conn.commit()
                        return {"ok": True, "recovered": True, "ckpt_version": ver_i, "op_id": op_s, "journal": j_vers}
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}

            # No pending intents: NEVER prematurely commit a proposal whose target_rev > cur_v!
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
                            # Predecessor checkpoint intact (e.g. after_mem_replace)! Do NOT promote against cur_v!
                            return {
                                "ok": True,
                                "predecessor_intact": True,
                                "requires_retry": True,
                                "ckpt_version": cur_v,
                                "pending_op_id": target_op,
                                "mutated": False,
                            }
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
                        j_vers = None
                        if j_path is not None and _is_sqlite_file(j_path):
                            jres = _reconstruct_sqlite_journal_v215(j_path, conn, sess_id, target_op, cur_v)
                            if not jres["ok"]:
                                return jres
                            j_vers = jres["versions"]
                        if changed:
                            conn.commit()
                        return {"ok": True, "recovered": changed, "idempotent_noop": not changed, "ckpt_version": cur_v, "journal": j_vers}
                    return {"ok": True, "recovered": False, "idempotent_noop": True, "ckpt_version": cur_v}
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()
