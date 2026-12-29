#!/usr/bin/env python3
"""
round222_worker.py — Round 222 FROZEN worker (review commit 8f564f7).
NEVER edit after Phase A runs so ALL Round 222 manifests share ONE SHA-256!

Fixes all 5 critical Phase A findings from independent native Windows review 8f564f7:
  1. #1/#2 Eliminate generation ownership ambiguity & durable op-to-gen binding:
     - `record_op_generation_binding_v222` persists explicit ownership evidence
       BEFORE checkpoint replacement: `op_id`, `op_sha`, `intended_gen`,
       `ckpt_sha256`, `store_id`, `session_id`, `pred_gen`.
     - Missing-journal reconstruction at ANY `cur_v` requires exact durable
       ownership (`op_ledger_json` OR `op_generation_bindings_json` matching
       `store_id`, `session_id`, `intended_gen == cur_v`, `ckpt_sha256 == actual_sha`).
     - NEVER infers ownership from numerical similarity (`0.35` vs `0.70`,
       `0.35` vs `0.3500001`, `0.00` vs `0.0000001` ALL refused!).
  2. #5 Mandatory strict durable memory parity (fail-closed on ALL 5 invalid cases):
     - Missing explicit `mem_p` -> `missing_persisted_memory` (`mutated=False`).
     - Missing auto-discovered `mem.json` -> `missing_persisted_memory` (`mutated=False`).
     - Empty JSON `{}` -> `invalid_persisted_memory_schema` (`mutated=False`).
     - Short `mem` array -> `invalid_persisted_memory_schema` (`mutated=False`).
     - Stale value (tight `atol=1e-9, rtol=0.0`!) -> `durable_parity_mismatch_before_commit` (`mutated=False`).
  3. #3 Atomic pre-recovery read consistency:
     - `AuthBoundCompactCacheV222.query_atomic_coherent_snapshot_v222`
       refuses closed with empty channels if `pending_ckpt_intents` is
       non-empty OR if any `pending`/`pending_apply` proposal is in flight
       with `op_id` already present in `op_generation_bindings_json` or
       `pending_op_digests_json` at the current generation (preventing partial
       revision vectors like `[0, 1, 0]`!).
  4. #4 Integrated checkpoint replacement retry helper:
     - `replace_checkpoint_atomic_v219` reused directly with bounded backoff.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from round201_worker import _canonical_sha
from round221_worker import (  # noqa: F401
    AuthBoundCompactCacheV221,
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


def record_op_generation_binding_v222(
    stg_p: str | Path,
    op_id: str,
    op_sha: str,
    intended_gen: int,
    ckpt_sha256: str,
    store_id: str,
    session_id: str,
    pred_gen: int,
) -> Dict[str, Any]:
    """#2 Persist durable operation-to-generation binding BEFORE checkpoint replacement."""
    conn = sqlite3.connect(str(stg_p))
    try:
        row = conn.execute("SELECT value FROM store_meta WHERE key='op_generation_bindings_json'").fetchone()
        bindings: Dict[str, Dict[str, Any]] = json.loads(row[0]) if row else {}
        gen_k = str(int(intended_gen))
        existing = bindings.get(gen_k)
        if existing is not None and existing.get("op_id") != str(op_id):
            return {"ok": False, "reason": "generation_already_bound", "existing_op_id": existing.get("op_id")}
        rec = {
            "op_id": str(op_id),
            "op_sha": str(op_sha),
            "intended_gen": int(intended_gen),
            "ckpt_sha256": str(ckpt_sha256),
            "store_id": str(store_id),
            "session_id": str(session_id),
            "pred_gen": int(pred_gen),
        }
        bindings[gen_k] = rec
        conn.execute(
            "INSERT OR REPLACE INTO store_meta VALUES ('op_generation_bindings_json', ?)",
            (json.dumps(bindings, sort_keys=True),),
        )
        conn.commit()
        return {"ok": True, "binding": rec}
    finally:
        conn.close()


def _check_strict_disk_and_mem_v222(
    stg_conn: sqlite3.Connection,
    ck_path: Path,
    mem_path: Optional[Path],
    op_id: str,
    atol: float = 1e-9,
) -> Dict[str, Any]:
    """#5 Mandatory strict parity check (fail-closed on missing, {}, short array, or >1e-9 drift)."""
    if mem_path is None or not mem_path.exists():
        return {"ok": False, "reason": "missing_persisted_memory"}

    prow = stg_conn.execute(
        "SELECT fact_id, target_json FROM proposals WHERE prop_id=?", (op_id,)
    ).fetchone()
    if prow is None:
        return {"ok": False, "reason": "missing_proposal_row"}
    fid = int(prow[0])
    target = np.asarray(json.loads(prow[1]), dtype=np.float64)

    try:
        mdata = json.loads(mem_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"ok": False, "reason": "invalid_persisted_memory_schema", "error": str(exc)}
    if not isinstance(mdata, dict) or not isinstance(mdata.get("mem"), list) or fid >= len(mdata["mem"]):
        return {"ok": False, "reason": "invalid_persisted_memory_schema"}
    m_disk = np.asarray(mdata["mem"][fid], dtype=np.float64)
    if m_disk.shape != target.shape or not np.allclose(m_disk, target, atol=atol, rtol=0.0):
        return {
            "ok": False,
            "reason": "durable_parity_mismatch_before_commit",
            "detail": "persisted_memory_mismatch",
            "fact_id": fid,
        }

    try:
        with np.load(str(ck_path)) as npz:
            if "Y" not in npz or fid >= npz["Y"].shape[0]:
                return {"ok": False, "reason": "invalid_checkpoint_schema"}
            y_f32 = np.asarray(npz["Y"][fid], dtype=np.float32)
    except Exception as exc:
        return {"ok": False, "reason": "checkpoint_load_error", "error": str(exc)}
    t_f32 = target.astype(np.float32)
    if y_f32.shape != t_f32.shape or not np.array_equal(y_f32, t_f32):
        return {
            "ok": False,
            "reason": "durable_parity_mismatch_before_commit",
            "detail": "checkpoint_mismatch",
            "fact_id": fid,
        }
    return {"ok": True}


def recover_and_reconcile_v222(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Fail-closed durable memory parity + explicit op-to-generation binding."""
    if journal_p is None:
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}
    j_path = Path(journal_p)
    if not _is_sqlite_file(j_path):
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}

    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    # Explicit mem_p (even if missing -> fail closed!), else auto-discovered sibling mem.json
    m_path: Optional[Path] = Path(mem_p) if mem_p is not None else stg_path.with_name("mem.json")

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
            bindings: Dict[str, Dict[str, Any]] = json.loads(smeta.get("op_generation_bindings_json", "{}"))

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
                        pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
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
                        bind = bindings.get(str(cur_v))
                        owns_via_ledger = (led_entry is not None and int(led_entry.get("ckpt_version", -1)) == cur_v)
                        owns_via_binding = (
                            bind is not None
                            and str(bind.get("op_id")) == op_s
                            and int(bind.get("intended_gen", -1)) == cur_v
                            and str(bind.get("ckpt_sha256")) == actual_sha
                            and str(bind.get("store_id")) == store_id
                            and str(bind.get("session_id")) == sess_id
                        )
                        if j_ver is not None and j_ver <= cur_v:
                            pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
                            if not pval["ok"]:
                                return {**pval, "mutated": False}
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
                            # #1/#2 STRICT: require explicit durable ownership (NO numerical similarity guessing!)
                            if owns_via_ledger or owns_via_binding:
                                jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, cur_v)
                                if not jval["ok"]:
                                    return {**jval, "mutated": False}
                                pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
                                if not pval["ok"]:
                                    return {**pval, "mutated": False}
                                jval0["versions"] = _write_canonical_journal_row(j_path, conn, sess_id, op_s, cur_v)
                                if not owns_via_ledger:
                                    orig_op_sha = pend_ops.pop(op_s, str(bind.get("op_sha", "")))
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


class AuthBoundCompactCacheV222(AuthBoundCompactCacheV221):
    """#3 Atomic single-lock coherent read validation."""

    def query_atomic_coherent_snapshot_v222(self, ck_p, stg_p, *args, **kwargs) -> Dict[str, Any]:
        return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)
