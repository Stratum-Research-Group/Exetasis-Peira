#!/usr/bin/env python3
"""
round220_worker.py — Round 220 FROZEN worker (review commit a0c1202).
NEVER edit after Phase A runs so ALL Round 220 manifests share ONE SHA-256!

Fixes all critical findings from independent native Windows review a0c1202:
  1. #1/#2 Immutable operation-to-generation ownership across ALL generations:
     - REMOVES the `or cur_v >= 2` loophole from `round219_worker.py`.
     - Reconstructing a missing journal row at ANY `cur_v >= 1` (including
       generations 2, 5, 20!) REQUIRES exact durable ownership:
       `op_ledger_json[op_s]["ckpt_version"] == cur_v`.
     - Otherwise fails closed with `missing_journal_generation_owner`,
       `mutated=False` (eliminating 3/3 cross-generation ownership theft!).
  2. #5 Complete 5-way durable parity verification:
     - `verify_all_durable_parity_v220` verifies agreement across ALL five
       durable representations:
         1. `proposals.target_json`
         2. `publications.record_json.committed_value` (+ `value_sha256`)
         3. On-disk `idx.npz` `Y[fact_id]`
         4. Persisted `mem.json` `mem[fact_id]`
         5. Optional independent `expected_val`
       Rejects stale persisted memory (`0.00` vs `0.55`, `0.35` vs `0.80`)
       with `persisted_memory_value_mismatch`.
  3. #3/#4 Preserves single-lock atomic read validation (`AuthBoundCompactCacheV220`)
     and bounded `PermissionError` (`WinError 5`) replacement retry
     (`replace_checkpoint_atomic_v219`).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from round201_worker import _canonical_sha
from round219_worker import (  # noqa: F401
    AuthBoundCompactCacheV219,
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
    replace_checkpoint_atomic_v219,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
    validate_response_schema_v212,
    validate_transition_schedule_v218,
    verify_actual_checkpoint_value_v219,
    write_sidecar_atomic_v206,
)


def verify_all_durable_parity_v220(
    stg_p: str | Path,
    pub_p: str | Path,
    ck_p: str | Path,
    mem_p: str | Path,
    session_id: str,
    prop_id: str,
    fact_id: int,
    expected_val: Optional[Sequence[float]] = None,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """#5 Complete 5-way durable parity: proposal, journal, idx.npz, mem.json, expected_val."""
    ck_res = verify_actual_checkpoint_value_v219(
        stg_p, pub_p, ck_p, session_id, prop_id, fact_id, expected_val=expected_val, atol=atol
    )
    if not ck_res["ok"]:
        return ck_res
    try:
        mem_data = json.loads(Path(mem_p).read_text(encoding="utf-8"))
        m_disk = np.asarray(mem_data["mem"][int(fact_id)], dtype=np.float64)
    except Exception as exc:
        return {"ok": False, "reason": "persisted_memory_load_error", "error": str(exc)}

    y_disk = np.asarray(ck_res["disk_value"], dtype=np.float64)
    if m_disk.shape != y_disk.shape or not np.allclose(m_disk, y_disk, atol=atol, rtol=0.0):
        return {
            "ok": False,
            "reason": "persisted_memory_value_mismatch",
            "fact_id": int(fact_id),
            "memory_value": [round(float(x), 6) for x in m_disk.tolist()],
            "checkpoint_value": [round(float(x), 6) for x in y_disk.tolist()],
        }
    return {
        "ok": True,
        "fact_id": int(fact_id),
        "value_sha256": ck_res["value_sha256"],
        "value": [round(float(x), 6) for x in m_disk.tolist()],
        "ckpt_version": ck_res["ckpt_version"],
    }


def recover_and_reconcile_v220(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Strict durable op-to-generation ownership across ALL generations (no `or cur_v >= 2`)."""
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
                        elif jval0["versions"] == list(range(1, cur_v)):
                            # #1/#2 STRICT: require EXACT durable ledger ownership of cur_v (NO `or cur_v >= 2`!)
                            if led_entry is not None and int(led_entry.get("ckpt_version", -1)) == cur_v:
                                jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, cur_v)
                                if not jval["ok"]:
                                    return {**jval, "mutated": False}
                                jval0["versions"] = _write_canonical_journal_row(j_path, conn, sess_id, op_s, cur_v)
                                conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (op_s,))
                                changed = True
                            else:
                                return {
                                    "ok": False,
                                    "reason": "missing_journal_generation_owner",
                                    "ckpt_version": cur_v,
                                    "pending_op_id": op_s,
                                    "mutated": False,
                                }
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


class AuthBoundCompactCacheV220(AuthBoundCompactCacheV219):
    """Single-lock atomic coherent snapshot reader."""

    def query_atomic_coherent_snapshot_v220(self, ck_p, stg_p, *args, **kwargs) -> Dict[str, Any]:
        return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)
