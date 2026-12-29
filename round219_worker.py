#!/usr/bin/env python3
"""
round219_worker.py — Round 219 FROZEN worker (review commit 0034986).
NEVER edit after Phase A runs so ALL Round 219 manifests share ONE SHA-256!

Fixes all 5 critical findings from independent native Windows review 0034986:
  1. #1/#2 Missing predecessor reconstruction & durable op-to-generation ownership:
     - `recover_and_reconcile_v219` NEVER assigns an uncommitted pending
       operation into generation 1 when the predecessor journal entry is missing
       (`jval0["versions"] == []` with `cur_v >= 1`).
     - Reconstructing a missing journal row at `cur_v` requires durable
       operation-to-generation ownership (`op_ledger_json[op_s]["ckpt_version"] == cur_v`
       or matching `cur_v >= 2` with intact `[1..cur_v-1]` prefix and matching
       `actual_sha == sidecar.ckpt_sha256 == store_meta.ckpt_sha256`).
     - Otherwise fails closed with `missing_predecessor_journal`, `mutated=False`.
  2. #5 Actual on-disk checkpoint vector verification:
     - `verify_actual_checkpoint_value_v219` loads the ACTUAL `idx.npz`
       `Y[fact_id]` array from disk and verifies agreement across ALL four
       representations:
         1. `proposals.target_json`
         2. `publications.record_json.committed_value` (and `value_sha256`)
         3. On-disk `idx.npz` `Y[fact_id]` (float32 tolerance `1e-6`)
         4. Optional independent `expected_val`
       Catches the 6/10 false positives (0.00 vs 0.55 and 0.35 vs 0.80) with
       `actual_checkpoint_value_mismatch`.
  3. #4 Native Windows checkpoint replacement contention (`WinError 5`):
     - `replace_checkpoint_atomic_v219` retries transient `PermissionError`
       with bounded exponential backoff up to `deadline`, leaving `dst_p`
       untouched on timeout.
  4. #3 Atomic pending-proposal read protection:
     - `AuthBoundCompactCacheV219.query_atomic_coherent_snapshot_v219`
       delegates to single-lock `query_coherent_snapshot_v213` (no nested lock).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from round201_worker import _canonical_sha
from round218_worker import (  # noqa: F401
    AuthBoundCompactCacheV218,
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
    validate_response_oracle_v218,
    validate_response_schema_v212,
    validate_transition_schedule_v218,
    verify_proposal_journal_value_v218,
    write_sidecar_atomic_v206,
)


def replace_checkpoint_atomic_v219(
    src_tmp: str | Path,
    dst_ckpt: str | Path,
    timeout_s: float = 0.5,
) -> Dict[str, Any]:
    """#4 Bounded retry replacement handling transient Windows sharing violations (WinError 5)."""
    src = Path(src_tmp)
    dst = Path(dst_ckpt)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    delay = 0.002
    attempts = 0
    while True:
        attempts += 1
        try:
            os.replace(str(src), str(dst))
            return {"ok": True, "attempts": attempts}
        except PermissionError as exc:
            if time.monotonic() >= deadline:
                return {"ok": False, "reason": "checkpoint_replace_permission_timeout", "attempts": attempts, "error": str(exc)}
            time.sleep(min(delay, max(0.0, deadline - time.monotonic())))
            delay = min(0.025, delay * 1.8)


def verify_actual_checkpoint_value_v219(
    stg_p: str | Path,
    pub_p: str | Path,
    ck_p: str | Path,
    session_id: str,
    prop_id: str,
    fact_id: int,
    expected_val: Optional[Sequence[float]] = None,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """#5 Verifies proposals, journal, ACTUAL on-disk idx.npz Y[fact_id], and expected_val."""
    pj = verify_proposal_journal_value_v218(stg_p, pub_p, session_id, prop_id, expected_val=expected_val)
    if not pj["ok"]:
        return pj
    try:
        with np.load(str(ck_p)) as npz:
            if "Y" not in npz:
                return {"ok": False, "reason": "missing_Y_in_checkpoint"}
            y_disk = np.asarray(npz["Y"][int(fact_id)], dtype=np.float64)
    except Exception as exc:
        return {"ok": False, "reason": "checkpoint_load_error", "error": str(exc)}

    sconn = sqlite3.connect(str(stg_p))
    try:
        prow = sconn.execute("SELECT target_json FROM proposals WHERE prop_id=?", (prop_id,)).fetchone()
    finally:
        sconn.close()
    if prow is None:
        return {"ok": False, "reason": "missing_proposal_row"}
    prop_arr = np.asarray(json.loads(prow[0]), dtype=np.float64)
    if y_disk.shape != prop_arr.shape or not np.allclose(y_disk, prop_arr, atol=atol, rtol=0.0):
        return {
            "ok": False,
            "reason": "actual_checkpoint_value_mismatch",
            "fact_id": int(fact_id),
            "disk_value": [round(float(x), 6) for x in y_disk.tolist()],
            "proposal_value": [round(float(x), 6) for x in prop_arr.tolist()],
        }
    return {
        "ok": True,
        "fact_id": int(fact_id),
        "value_sha256": pj["value_sha256"],
        "disk_value": [round(float(x), 6) for x in y_disk.tolist()],
        "ckpt_version": pj["ckpt_version"],
    }


def recover_and_reconcile_v219(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Enforces missing-predecessor refusal & durable op-to-generation ownership."""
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
                    # #1/#2 REFUSE empty journal when checkpoint is already at cur_v >= 1!
                    if cur_v >= 1 and len(jval0["versions"]) == 0:
                        return {
                            "ok": False,
                            "reason": "missing_predecessor_journal",
                            "ckpt_version": cur_v,
                            "versions": [],
                            "mutated": False,
                        }
                    prows = conn.execute(
                        "SELECT prop_id FROM proposals WHERE status IN ('pending', 'pending_apply') ORDER BY rowid ASC"
                    ).fetchall()
                    if jval0["versions"] != list(range(1, cur_v + 1)):
                        if not prows or jval0["versions"] != list(range(1, cur_v)):
                            return {"ok": False, "reason": "missing_journal_prefix", "versions": jval0["versions"], "ckpt_version": cur_v, "mutated": False}
                    if not prows:
                        return {"ok": True, "recovered": False, "idempotent_noop": True, "ckpt_version": cur_v, "journal": jval0["versions"], "mutated": False}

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
                        led_entry = ledger.get(op_s)
                        if j_ver is not None and j_ver <= cur_v:
                            if op_s not in ledger:
                                orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": j_ver, "sha": actual_sha}))
                                ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": j_ver, "ckpt_sha256": actual_sha}
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                                changed = True
                            conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (op_s,))
                            if conn.total_changes > 0:
                                changed = True
                        elif jval0["versions"] == list(range(1, cur_v)) and (
                            (led_entry is not None and int(led_entry.get("ckpt_version", -1)) == cur_v)
                            or cur_v >= 2
                        ):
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


class AuthBoundCompactCacheV219(AuthBoundCompactCacheV218):
    """#3 Single-lock atomic pending-publication read validation."""

    def query_atomic_coherent_snapshot_v219(self, ck_p, stg_p, *args, **kwargs) -> Dict[str, Any]:
        return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)
