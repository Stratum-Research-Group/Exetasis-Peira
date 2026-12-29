#!/usr/bin/env python3
"""
round217_worker.py — Round 217 FROZEN worker (review commit f914b75).
NEVER edit after Phase A runs so ALL Round 217 manifests share ONE SHA-256!

Fixes the critical findings from independent native Windows review f914b75:
  1. #2 Complete journal-prefix continuity:
     - Existing SQLite `publications` versions MUST form an unbroken prefix
       `[1, 2, ..., k]` (rejects missing prefix like `[2]` or gap `[1, 3]` with
       `missing_journal_prefix`, `mutated=False`) strictly before any mutation.
  2. #3 SQL/JSON publication consistency & chain integrity:
     - Every row in `publications` must agree between SQL columns
       `(session_id, idempotency_key, version, payload_hash, fid, vid)` and
       `record_json` `(session_id, prop_id, ver, payload_hash, fact_id, next_rev)`,
       plus unbroken `prev_event_hash` chain and canonical `value_sha256` /
       `event_hash` (rejects disagreement with `sql_json_mismatch` /
       `journal_chain_corrupt`, `mutated=False`) strictly before any mutation.
  3. #1 Pre-recovery stale-revision read gate:
     - `AuthBoundCompactCacheV217.query_coherent_snapshot_v217` refuses closed
       with `incomplete_publication_pending_intent` if `pending_ckpt_intents`
       is non-empty OR `incomplete_publication_pending_proposal` if any
       `pending`/`pending_apply` proposal targets `target_rev <= ckpt_version`.
  4. #4 Strict predecessor classification:
     - Only classifies `predecessor_intact=True` when SQLite `store_meta`,
       sidecar `.meta.json`, on-disk checkpoint bytes, and contiguous SQLite
       journal all agree on `cur_v`.
  5. #8/#9 Strict scheduled availability & generation-advance enforcement:
     - `validate_lifecycle_availability_v217` rejects zero-service controls,
       incomplete accounting, availability below threshold, errors,
       disclosures, and ANY failed generation advance (`gen_succeeded < gen_attempted`).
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
from round216_worker import (  # noqa: F401
    AuthBoundCompactCacheV213,
    _file_sha256,
    _is_sqlite_file,
    _is_valid_meta_schema_v206,
    _op_digest,
    _raw_sqlite_journal_versions,
    _read_store_meta_rw,
    _write_canonical_journal_row,
    canonical_event_record_v216,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
    write_sidecar_atomic_v206,
)


def _validate_journal_before_mutate_v217(
    pub_p: Path,
    session_id: str,
    target_op: Optional[str],
    target_ver: Optional[int],
) -> Dict[str, Any]:
    """Pure read-only validation of journal continuity, SQL/JSON parity, and hash chain."""
    if not _is_sqlite_file(pub_p):
        return {"ok": False, "reason": "missing_authoritative_journal"}
    pconn = sqlite3.connect(str(pub_p))
    try:
        rows = pconn.execute(
            "SELECT version, idempotency_key, payload_hash, fid, vid, record_json "
            "FROM publications WHERE session_id=? ORDER BY rowid ASC",
            (session_id,),
        ).fetchall()
        raw_vers = [int(r[0]) for r in rows]
        if len(raw_vers) != len(set(raw_vers)):
            return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_vers}

        # #2 Complete contiguous prefix continuity: [1, 2, ..., len(rows)]
        expected_prefix = list(range(1, len(rows) + 1))
        if raw_vers != expected_prefix:
            return {"ok": False, "reason": "missing_journal_prefix", "versions": raw_vers, "expected": expected_prefix}

        # #3 SQL/JSON consistency & canonical event_hash / value_sha256 chain
        prev_eh = "GENESIS"
        exists = False
        for ver, idem_key, pay_h, fid, vid, rec_json in rows:
            try:
                rec = json.loads(rec_json)
            except Exception:
                return {"ok": False, "reason": "sql_json_mismatch", "detail": f"invalid_json_v{ver}"}
            if not isinstance(rec, dict):
                return {"ok": False, "reason": "sql_json_mismatch", "detail": f"non_dict_v{ver}"}
            if (
                str(rec.get("session_id")) != str(session_id)
                or str(rec.get("prop_id")) != str(idem_key)
                or int(rec.get("ver", -1)) != int(ver)
                or str(rec.get("payload_hash")) != str(pay_h)
                or int(rec.get("fact_id", -1)) != int(fid)
                or int(rec.get("next_rev", -1)) != int(vid)
            ):
                return {"ok": False, "reason": "sql_json_mismatch", "detail": f"column_mismatch_v{ver}"}
            if str(rec.get("prev_event_hash")) != prev_eh:
                return {"ok": False, "reason": "journal_chain_corrupt", "detail": f"prev_eh_v{ver}"}
            rebuilt = canonical_event_record_v216(
                prop_id=rec["prop_id"],
                session_id=rec["session_id"],
                fact_id=rec["fact_id"],
                prev_rev=rec["prev_rev"],
                next_rev=rec["next_rev"],
                ver=rec["ver"],
                payload_hash=rec["payload_hash"],
                target_val=rec["committed_value"],
                prev_event_hash=rec["prev_event_hash"],
            )
            if rebuilt["value_sha256"] != rec.get("value_sha256") or rebuilt["event_hash"] != rec.get("event_hash"):
                return {"ok": False, "reason": "journal_chain_corrupt", "detail": f"digest_v{ver}"}
            prev_eh = str(rec["event_hash"])
            if target_op is not None and str(idem_key) == str(target_op):
                exists = True

        if target_op is not None and target_ver is not None:
            t_ver = int(target_ver)
            if not exists:
                if t_ver in raw_vers:
                    return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_vers + [t_ver]}
                if t_ver != len(raw_vers) + 1:
                    return {"ok": False, "reason": "missing_journal_prefix", "versions": raw_vers, "target_ver": t_ver}
        return {"ok": True, "versions": raw_vers, "exists": exists if (target_op is not None and target_ver is not None) else True}
    finally:
        pconn.close()


def recover_and_reconcile_v217(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Mutation-free validation of prefix continuity, SQL/JSON parity & hash chain."""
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
                        jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, ver_i)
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

            jval0 = _validate_journal_before_mutate_v217(j_path, sess_id, None, None)
            if not jval0["ok"]:
                return {**jval0, "mutated": False}

            if meta_p.exists():
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                db_ver_s = smeta.get("ckpt_version")
                db_sha_s = smeta.get("ckpt_sha256")
                if (
                    _is_valid_meta_schema_v206(cur_m)
                    and cur_m["ckpt_sha256"] == actual_sha
                    and db_ver_s is not None
                    and int(db_ver_s) == int(cur_m["ckpt_version"])
                    and str(db_sha_s) == actual_sha
                ):
                    cur_v = int(cur_m["ckpt_version"])
                    if jval0["versions"] != list(range(1, cur_v + 1)):
                        # Allow after_journal where journal row for cur_v hasn't been written yet
                        # ONLY if there is a pending_apply proposal targeting cur_v
                        prow_chk = conn.execute(
                            "SELECT prop_id, target_rev FROM proposals WHERE status IN ('pending', 'pending_apply') ORDER BY target_rev DESC LIMIT 1"
                        ).fetchone()
                        if prow_chk is None or int(prow_chk[1]) != cur_v or jval0["versions"] != list(range(1, cur_v)):
                            return {"ok": False, "reason": "missing_journal_prefix", "versions": jval0["versions"], "ckpt_version": cur_v, "mutated": False}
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
                        jval = _validate_journal_before_mutate_v217(j_path, sess_id, target_op, cur_v)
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


class AuthBoundCompactCacheV217(AuthBoundCompactCacheV213):
    """#1 Closes stale-revision pre-recovery read window on pending proposals too."""

    def query_coherent_snapshot_v217(self, ck_p, stg_p, *args, **kwargs) -> Dict[str, Any]:
        conn = sqlite3.connect(str(stg_p))
        try:
            n_int = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
            if n_int > 0:
                return {"reason": "incomplete_publication_pending_intent", "act": [], "dor": [], "comb": [], "revs": []}
            db_ver_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
            cur_ver = int(db_ver_row[0]) if db_ver_row is not None else 0
            n_prop = int(conn.execute(
                "SELECT COUNT(*) FROM proposals WHERE status IN ('pending', 'pending_apply') AND target_rev <= ?",
                (cur_ver,),
            ).fetchone()[0])
            if n_prop > 0:
                return {"reason": "incomplete_publication_pending_proposal", "act": [], "dor": [], "comb": [], "revs": []}
        finally:
            conn.close()
        return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)


def validate_lifecycle_availability_v217(
    scheduled: int,
    served: int,
    transient: int,
    errors: int,
    disclosures: int,
    gen_attempted: int,
    gen_succeeded: int,
    min_availability: float = 0.95,
) -> Dict[str, Any]:
    """#8/#9 Rejects zero-service controls, bad accounting, low avail, & failed gen advances."""
    if scheduled <= 0:
        return {"ok": False, "reason": "empty_schedule"}
    if served < 0 or transient < 0 or errors < 0 or disclosures < 0:
        return {"ok": False, "reason": "negative_count"}
    if served + transient + errors != scheduled:
        return {"ok": False, "reason": "incomplete_accounting"}
    if errors > 0:
        return {"ok": False, "reason": "unexpected_errors"}
    if disclosures > 0:
        return {"ok": False, "reason": "disclosure_detected"}
    if served == 0:
        return {"ok": False, "reason": "zero_served"}
    avail = float(served) / float(scheduled)
    if avail < float(min_availability):
        return {"ok": False, "reason": "below_min_availability", "availability": round(avail, 6)}
    if gen_attempted > 0 and gen_succeeded < gen_attempted:
        return {"ok": False, "reason": "failed_generation_advance", "gen_succeeded": gen_succeeded, "gen_attempted": gen_attempted}
    return {"ok": True, "availability": round(avail, 6)}
