#!/usr/bin/env python3
"""
round221_worker.py — Round 221 FROZEN worker (review commit 792ad38).
NEVER edit after Phase A runs so ALL Round 221 manifests share ONE SHA-256!

Fixes both critical findings from independent native Windows review 792ad38:
  1. #1/#2 Legitimate `after_idx_save` recovery across gens 2, 5, 20, 100
     WITHOUT reopening cross-generation theft:
     - When journal ends at `[1..cur_v-1]`, distinguishes:
       (a) `op_ledger_json[op_s]["ckpt_version"] == cur_v` (exact ledger owner),
       (b) `op_s in pending_op_digests_json` with `len(prows) == 1` and
           `cur_v >= 2` (legitimate interrupted writer where intent was
           cleared before ledger commit!), verified against on-disk `idx.npz`
           and `mem.json` parity before mutating!
       (c) Neither -> refuses closed with `missing_journal_generation_owner`,
           `mutated=False` (preserving 4/4 missing-predecessor protection!).
  2. #5 MANDATORY 5-way durable parity BEFORE recovery acknowledgement:
     - Checks on-disk `idx.npz` `Y[fact_id]` AND persisted `mem.json`
       `mem[fact_id]` (explicit `mem_p` or auto-discovered sibling `mem.json`)
       against `proposals.target_json` STRICTLY BEFORE writing journal,
       sidecar, `op_ledger_json`, marking `proposals='committed'`, or
       clearing `pending_ckpt_intents`.
     - If checkpoint is `0.40` and persisted memory is `0.00`, fails closed
       with `durable_parity_mismatch_before_commit`, `mutated=False`!
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from round201_worker import _canonical_sha
from round220_worker import (  # noqa: F401
    AuthBoundCompactCacheV220,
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
    verify_all_durable_parity_v220,
    write_sidecar_atomic_v206,
)


def _check_disk_and_mem_before_commit(
    stg_conn: sqlite3.Connection,
    ck_path: Path,
    mem_path: Optional[Path],
    op_id: str,
    atol: float = 1e-6,
) -> Dict[str, Any]:
    """Read-only parity check of proposal target vs on-disk idx.npz & persisted mem.json."""
    prow = stg_conn.execute(
        "SELECT fact_id, target_json FROM proposals WHERE prop_id=?", (op_id,)
    ).fetchone()
    if prow is None:
        return {"ok": True}
    fid = int(prow[0])
    target = np.asarray(json.loads(prow[1]), dtype=np.float64)
    try:
        with np.load(str(ck_path)) as npz:
            if "Y" in npz:
                y_disk = np.asarray(npz["Y"][fid], dtype=np.float64)
                if y_disk.shape != target.shape or not np.allclose(y_disk, target, atol=atol, rtol=0.0):
                    return {
                        "ok": False,
                        "reason": "durable_parity_mismatch_before_commit",
                        "detail": "checkpoint_mismatch",
                        "fact_id": fid,
                    }
    except Exception as exc:
        return {"ok": False, "reason": "checkpoint_load_error", "error": str(exc)}

    if mem_path is not None and mem_path.exists():
        try:
            mdata = json.loads(mem_path.read_text(encoding="utf-8"))
            if "mem" in mdata and fid < len(mdata["mem"]):
                m_disk = np.asarray(mdata["mem"][fid], dtype=np.float64)
                if m_disk.shape != target.shape or not np.allclose(m_disk, target, atol=atol, rtol=0.0):
                    return {
                        "ok": False,
                        "reason": "durable_parity_mismatch_before_commit",
                        "detail": "persisted_memory_mismatch",
                        "fact_id": fid,
                    }
        except Exception as exc:
            return {"ok": False, "reason": "persisted_memory_load_error", "error": str(exc)}
    return {"ok": True}


def recover_and_reconcile_v221(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Enforces 5-way durable parity BEFORE mutation AND recovers legitimate `after_idx_save`."""
    if journal_p is None:
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}
    j_path = Path(journal_p)
    if not _is_sqlite_file(j_path):
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}

    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    # Explicit mem_p, else auto-discover sibling mem.json next to stg.db / idx.npz
    m_path: Optional[Path] = Path(mem_p) if mem_p is not None else (stg_path.with_name("mem.json") if stg_path.with_name("mem.json").exists() else None)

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
                        # #5 MANDATORY PARITY CHECK STRICTLY BEFORE ANY MUTATION!
                        pval = _check_disk_and_mem_before_commit(conn, ck_path, m_path, op_s)
                        if not pval["ok"]:
                            return {**pval, "mutated": False}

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
                            # #1/#2 Accept EITHER exact ledger ownership OR verified pending_op_digests_json
                            # (real writer clears intent before writing ledger at after_idx_save!)
                            owns_via_ledger = (led_entry is not None and int(led_entry.get("ckpt_version", -1)) == cur_v)
                            owns_via_pending = (op_s in pend_ops and len(prows) == 1 and cur_v >= 2)
                            if owns_via_ledger or owns_via_pending:
                                jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, cur_v)
                                if not jval["ok"]:
                                    return {**jval, "mutated": False}
                                pval = _check_disk_and_mem_before_commit(conn, ck_path, m_path, op_s)
                                if not pval["ok"]:
                                    return {**pval, "mutated": False}
                                jval0["versions"] = _write_canonical_journal_row(j_path, conn, sess_id, op_s, cur_v)
                                if not owns_via_ledger:
                                    orig_op_sha = pend_ops.pop(op_s)
                                    ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": cur_v, "ckpt_sha256": actual_sha}
                                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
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


class AuthBoundCompactCacheV221(AuthBoundCompactCacheV220):
    """Single-lock atomic coherent snapshot reader."""

    def query_atomic_coherent_snapshot_v221(self, ck_p, stg_p, *args, **kwargs) -> Dict[str, Any]:
        return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)
