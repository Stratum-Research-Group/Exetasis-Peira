#!/usr/bin/env python3
"""
round224_worker.py — Round 224 FROZEN worker (self-caught R223 Part 2 fix).
NEVER edit after Phase A runs so ALL Round 224 manifests share ONE SHA-256!

Fixes the exact root cause caught by Round 223 Part 2 (#8 `before_ckpt_replace`: 0/100):
  - When `pending_ckpt_intents` is non-empty and NO intent matches `actual_sha`:
    * If `idx.npz` matches the intact committed predecessor (`actual_sha == store_meta.ckpt_sha256`,
      sidecar matches `actual_sha` & `ckpt_version`, and journal == `[1..cur_v]`),
      return `{"ok": True, "predecessor_intact": True, "requires_retry": True,
      "ckpt_version": cur_v, "pending_op_id": op_id, "mutated": False}` instead
      of falsely classifying the intact predecessor as `unrelated_checkpoint_corruption`.
    * Otherwise (unrelated / genuinely corrupted bytes), still refuse closed with
      `unrelated_checkpoint_corruption` (`mutated=False`).
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

from round201_worker import _canonical_sha
from round223_worker import (  # noqa: F401
    AuthBoundCompactCacheV223,
    _check_strict_disk_and_mem_v222,
    _file_sha256,
    _is_sqlite_file,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    record_op_generation_binding_v223,
    unified_staged_worker_v223,
    update_eligibility_atomic_v166,
    validate_response_oracle_v223,
    write_sidecar_atomic_v206,
)


def recover_and_reconcile_v224(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Full fail-closed recovery + intact-predecessor classification at `before_ckpt_replace`."""
    if journal_p is None:
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}
    j_path = Path(journal_p)
    if not _is_sqlite_file(j_path):
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False}

    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    m_path: Optional[Path] = Path(mem_p) if mem_p is not None else stg_path.with_name("mem.json")

    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    try:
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

                    # Round 224 fix: recognize intact committed predecessor at `before_ckpt_replace`!
                    db_ver_s = smeta.get("ckpt_version")
                    db_sha_s = smeta.get("ckpt_sha256")
                    if meta_p.exists() and db_ver_s is not None and db_sha_s is not None:
                        try:
                            cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                        except Exception:
                            cur_m = None
                        if (
                            cur_m is not None
                            and _is_valid_meta_schema_v206(cur_m)
                            and str(cur_m["ckpt_sha256"]) == actual_sha
                            and str(db_sha_s) == actual_sha
                            and int(cur_m["ckpt_version"]) == int(db_ver_s)
                        ):
                            cur_v = int(db_ver_s)
                            jval_p = _validate_journal_before_mutate_v217(j_path, sess_id, None, None)
                            if jval_p["ok"] and jval_p["versions"] == list(range(1, cur_v + 1)):
                                return {
                                    "ok": True,
                                    "predecessor_intact": True,
                                    "requires_retry": True,
                                    "ckpt_version": cur_v,
                                    "pending_op_id": str(intents[0][1]),
                                    "mutated": False,
                                }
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
                                and int(bind.get("pred_gen", -999)) == cur_v - 1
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
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "mutated": False}
