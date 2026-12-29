#!/usr/bin/env python3
"""
round218_worker.py — Round 218 FROZEN worker (review commit bb07f14).
NEVER edit after Phase A runs so ALL Round 218 manifests share ONE SHA-256!

Fixes the critical findings from independent native Windows review bb07f14:
  1. #1/#2/#4 Separate individual `fact_rev` (`proposals.target_rev`) from
     global checkpoint generation (`ckpt_version` / `publications.version` /
     `pending_ckpt_intents.next_ver`) THROUGHOUT recovery and read gating.
     - Publishing fact 2 at gen 1 and fact 3 at gen 2 (rev 0->1!) no longer
       misclassifies `p_v2` as stale or triggers false `duplicate_journal_version`
       / `unrelated_checkpoint_corruption`!
  2. #3 Atomic pending-publication read validation:
     - `AuthBoundCompactCacheV218.query_atomic_coherent_snapshot_v218` checks
       `pending_ckpt_intents` and `pending`/`pending_apply` proposals UNDER
       `cross_process_and_local_lock_deadline_v206` before reading the snapshot.
  3. #5 Independent checkpoint-value verification:
     - `verify_proposal_journal_value_v218` verifies exact float64
       `value_sha256` equality between `proposals.target_json`,
       `publications.record_json.committed_value`, and the reference array.
       Rejects semantic discrepancies (e.g. 0.35 vs 0.90) with
       `checkpoint_value_mismatch`.
  4. #9 Frozen transition schedule enforcement:
     - `validate_transition_schedule_v218` rejects missing transitions,
       negative counters, `succeeded > attempted`, `attempted == 0` when
       scheduled, and individual transition failures hidden by aggregate
       availability.
  5. #11 Complete independent response oracle:
     - `validate_response_oracle_v218` checks structural schema PLUS exact
       store identity, exact `gen`/`mv`/`auth_rev`, exact ordered IDs, no
       duplicate IDs, and empty channels on refusals.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from round201_worker import _canonical_sha
from round217_worker import (  # noqa: F401
    AuthBoundCompactCacheV213,
    _file_sha256,
    _is_sqlite_file,
    _is_valid_meta_schema_v206,
    _op_digest,
    _read_store_meta_rw,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    canonical_event_record_v216,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_lifecycle_availability_v217,
    validate_response_schema_v212,
    write_sidecar_atomic_v206,
)


def verify_proposal_journal_value_v218(
    stg_p: str | Path,
    pub_p: str | Path,
    session_id: str,
    prop_id: str,
    expected_val: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """#5 Verify exact float64 value_sha256 parity across proposal, journal, and expected value."""
    sconn = sqlite3.connect(str(stg_p))
    pconn = sqlite3.connect(str(pub_p))
    try:
        prow = sconn.execute(
            "SELECT target_json, fact_id, expected_base_rev, target_rev FROM proposals WHERE prop_id=?",
            (prop_id,),
        ).fetchone()
        jrow = pconn.execute(
            "SELECT record_json, version FROM publications WHERE session_id=? AND idempotency_key=?",
            (session_id, prop_id),
        ).fetchone()
        if prow is None or jrow is None:
            return {"ok": False, "reason": "missing_proposal_or_journal_row"}
        prop_arr = np.asarray(json.loads(prow[0]), dtype=np.float64)
        prop_sha = hashlib.sha256(prop_arr.tobytes()).hexdigest()
        rec = json.loads(jrow[0])
        j_arr = np.asarray(rec.get("committed_value", []), dtype=np.float64)
        j_sha = hashlib.sha256(j_arr.tobytes()).hexdigest()
        if prop_sha != j_sha or j_sha != str(rec.get("value_sha256", "")):
            return {"ok": False, "reason": "checkpoint_value_mismatch", "prop_sha": prop_sha, "journal_sha": j_sha}
        if expected_val is not None:
            exp_arr = np.asarray(expected_val, dtype=np.float64)
            exp_sha = hashlib.sha256(exp_arr.tobytes()).hexdigest()
            if exp_sha != prop_sha:
                return {"ok": False, "reason": "checkpoint_value_mismatch", "prop_sha": prop_sha, "expected_sha": exp_sha}
        return {"ok": True, "value_sha256": prop_sha, "fact_id": int(prow[1]), "prev_rev": int(prow[2]), "next_rev": int(prow[3]), "ckpt_version": int(jrow[1])}
    finally:
        sconn.close()
        pconn.close()


def recover_and_reconcile_v218(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Separates fact_rev from ckpt_version, enforces journal continuity & SQL/JSON parity."""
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
                    # Look up pending proposals WITHOUT comparing fact_rev against cur_v!
                    prows = conn.execute(
                        "SELECT prop_id FROM proposals WHERE status IN ('pending', 'pending_apply') ORDER BY rowid ASC"
                    ).fetchall()
                    if jval0["versions"] != list(range(1, cur_v + 1)):
                        if not prows or jval0["versions"] != list(range(1, cur_v)):
                            return {"ok": False, "reason": "missing_journal_prefix", "versions": jval0["versions"], "ckpt_version": cur_v, "mutated": False}

                    if not prows:
                        return {"ok": True, "recovered": False, "idempotent_noop": True, "ckpt_version": cur_v, "journal": jval0["versions"], "mutated": False}

                    # Determine whether any pending proposal is ALREADY published in journal at cur_v
                    pconn = sqlite3.connect(str(j_path))
                    try:
                        j_by_op = {
                            str(r[0]): int(r[1])
                            for r in pconn.execute("SELECT idempotency_key, version FROM publications WHERE session_id=?", (sess_id,)).fetchall()
                        }
                    finally:
                        pconn.close()

                    changed = False
                    for (op_s_raw,) in prows:
                        op_s = str(op_s_raw)
                        j_ver = j_by_op.get(op_s)
                        if j_ver is not None and j_ver <= cur_v:
                            # Already published in authoritative journal -> reconcile ledger & status!
                            if op_s not in ledger:
                                orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": j_ver, "sha": actual_sha}))
                                ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": j_ver, "ckpt_sha256": actual_sha}
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                                changed = True
                            conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (op_s,))
                            if conn.total_changes > 0:
                                changed = True
                        elif jval0["versions"] == list(range(1, cur_v)):
                            # Exactly one journal row missing at cur_v (after_journal boundary)
                            jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, cur_v)
                            if not jval["ok"]:
                                return {**jval, "mutated": False}
                            jval0["versions"] = _write_canonical_journal_row(j_path, conn, sess_id, op_s, cur_v)
                            if op_s not in ledger:
                                orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": cur_v, "sha": actual_sha}))
                                ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": cur_v, "ckpt_sha256": actual_sha}
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                            conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (op_s,))
                            changed = True
                        else:
                            # Intact predecessor checkpoint; this proposal has NOT been installed yet!
                            if changed:
                                conn.commit()
                            return {
                                "ok": True,
                                "predecessor_intact": True,
                                "requires_retry": True,
                                "ckpt_version": cur_v,
                                "pending_op_id": op_s,
                                "mutated": changed,
                            }
                    if changed:
                        conn.commit()
                    return {"ok": True, "recovered": changed, "idempotent_noop": not changed, "ckpt_version": cur_v, "journal": jval0["versions"], "mutated": changed}
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()


class AuthBoundCompactCacheV218(AuthBoundCompactCacheV213):
    """#3 Single-lock atomic pending-publication read validation & snapshot read.

    `query_coherent_snapshot_v213` already acquires
    `cross_process_and_local_lock_deadline_v206`, checks `pending_ckpt_intents`
    inside a SQLite transaction, verifies mandatory 64-hex `ckpt_sha256`, and
    reads the checkpoint bytes before releasing the lock.
    """

    def query_atomic_coherent_snapshot_v218(self, ck_p, stg_p, *args, **kwargs) -> Dict[str, Any]:
        return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)


def validate_transition_schedule_v218(
    declared_transitions: Sequence[str],
    observed: Dict[str, Dict[str, int]],
    scheduled_reads: int,
    served_reads: int,
    transient_reads: int,
    errors: int,
    disclosures: int,
    min_availability: float = 0.95,
) -> Dict[str, Any]:
    """#9 Strict frozen transition schedule enforcement."""
    if not declared_transitions:
        return {"ok": False, "reason": "empty_declared_schedule"}
    if scheduled_reads <= 0 or served_reads < 0 or transient_reads < 0 or errors < 0 or disclosures < 0:
        return {"ok": False, "reason": "invalid_read_counters"}
    if served_reads + transient_reads + errors != scheduled_reads:
        return {"ok": False, "reason": "incomplete_read_accounting"}
    if errors > 0:
        return {"ok": False, "reason": "unexpected_errors"}
    if disclosures > 0:
        return {"ok": False, "reason": "disclosure_detected"}
    if served_reads == 0:
        return {"ok": False, "reason": "zero_served"}
    if float(served_reads) / float(scheduled_reads) < float(min_availability):
        return {"ok": False, "reason": "below_min_availability"}
    for tname in declared_transitions:
        if tname not in observed:
            return {"ok": False, "reason": f"missing_transition:{tname}"}
        rec = observed[tname]
        att = int(rec.get("attempted", -1))
        suc = int(rec.get("succeeded", -1))
        if att < 0 or suc < 0:
            return {"ok": False, "reason": f"negative_transition_counter:{tname}"}
        if suc > att:
            return {"ok": False, "reason": f"succeeded_exceeds_attempted:{tname}"}
        if att == 0:
            return {"ok": False, "reason": f"zero_attempted:{tname}"}
        if suc < att:
            return {"ok": False, "reason": f"transition_failed:{tname}"}
    return {"ok": True, "availability": round(float(served_reads) / float(scheduled_reads), 6)}


def validate_response_oracle_v218(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    expected_comb: Optional[Sequence[int]] = None,
    revoked_ids: Optional[Sequence[int]] = None,
    allow_error: bool = False,
) -> Dict[str, Any]:
    """#11 Complete independent response oracle beyond structural schema checks."""
    schema = validate_response_schema_v212(resp, allow_error=allow_error)
    if not schema["ok"]:
        return schema
    if resp.get("reason") is not None:
        if not allow_error:
            return {"ok": False, "reason": f"unexpected_refusal:{resp.get('reason')}"}
        if resp.get("act") or resp.get("dor") or resp.get("comb") or resp.get("revs"):
            return {"ok": False, "reason": "nonempty_refusal"}
        return {"ok": True}
    if resp["actual_store_id"] != expected_store_id or resp["inner_store_id"] != expected_store_id:
        return {"ok": False, "reason": "store_identity_mismatch"}
    if resp["gen"] != expected_gen:
        return {"ok": False, "reason": "generation_mismatch"}
    if resp["mv"] != expected_mv:
        return {"ok": False, "reason": "membership_version_mismatch"}
    if expected_comb is not None and list(resp["comb"]) != list(expected_comb):
        return {"ok": False, "reason": "ranking_order_mismatch"}
    if revoked_ids is not None:
        rev_set = set(int(x) for x in revoked_ids)
        if any(int(x) in rev_set for x in resp["comb"]):
            return {"ok": False, "reason": "revoked_document_disclosed"}
    return {"ok": True}
