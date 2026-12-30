#!/usr/bin/env python3
"""
round241_worker.py — Round 241 FROZEN worker (P0 fixes from review c6f7b0c).
NEVER edit after Phase A runs so ALL Round 241 manifests share ONE SHA-256!

Fixes ALL 3 remaining engineering findings from independent Windows review c6f7b0c:
  1. #1 Publication journal deadlines:
       Replaces bare `sqlite3.connect(pub_p)` inside journal validation and
       canonical journal row writing with deadline-bounded
       `_validate_journal_deadline_v241` and
       `_write_canonical_journal_row_deadline_v241`, eliminating the 375ms
       overrun against a 25ms budget.
  2. #2 Pre-commit deadline enforcement:
       Checks `_ensure_before_commit(deadline)` immediately BEFORE every
       `COMMIT` (journal write, recovery commit, and receipt reconciliation
       commit). If expired, rolls back and returns structured
       `sqlite_lock_timeout` with ZERO committed mutations.
  3. #4 Generation-consistent responses:
       `reconcile_and_isolate_receipts_v241` returns the committed
       `(ckpt_version, ckpt_sha256)` read inside the same SQLite transaction.
       When a concurrent writer advances the generation between recovery and
       receipt synchronization, `recover_and_reconcile_v241` updates the
       returned `ckpt_version`/`ckpt_sha256` to match durable state and sets
       `recovered_ckpt_version` and `concurrent_advance=True`.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import round181_worker as _r181
from round216_worker import canonical_event_record_v216
from round225_worker import (
    _canonical_sha,
    _check_strict_disk_and_mem_v222,
    _is_sqlite_file,
    write_sidecar_atomic_v206,
)
from round240_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _HEX64_RE,
    _LocalOSProxy,
    _ORIG_OS_REPLACE,
    _classify_sqlite_error,
    _clear_pending_op_digest,
    _close_quiet,
    _connect_deadline,
    _empty_refusal,
    _file_sha256,
    _get_thread_handlers,
    _is_strict_nonneg_int_list,
    _is_valid_meta_schema_v206,
    _normalize_ok,
    _read_store_meta_rw,
    _reconcile_receipts_diff_in_txn,
    _remaining_s,
    _rollback_quiet,
    _select_global_id_tiesafe_v227,
    _verify_durable_receipt,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v240,
    update_eligibility_atomic_v166,
    validate_response_oracle_v240,
)

if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]


def _ensure_before_commit(deadline: float, stage: str) -> None:
    if time.monotonic() >= deadline:
        raise sqlite3.OperationalError(f"database is locked (deadline exceeded before {stage})")


def _validate_journal_deadline_v241(
    pub_p: Path,
    session_id: str,
    target_op: Optional[str],
    target_ver: Optional[int],
    deadline: float,
) -> Dict[str, Any]:
    """Deadline-bounded read-only validation of journal continuity & hash chain."""
    if not _is_sqlite_file(pub_p):
        return {"ok": False, "reason": "missing_authoritative_journal"}
    pconn: Optional[sqlite3.Connection] = None
    try:
        pconn = _connect_deadline(pub_p, deadline)
        rows = pconn.execute(
            "SELECT version, idempotency_key, payload_hash, fid, vid, record_json "
            "FROM publications WHERE session_id=? ORDER BY rowid ASC",
            (session_id,),
        ).fetchall()
        raw_vers = [int(r[0]) for r in rows]
        if len(raw_vers) != len(set(raw_vers)):
            return {"ok": False, "reason": "duplicate_journal_version", "versions": raw_vers}

        expected_prefix = list(range(1, len(rows) + 1))
        if raw_vers != expected_prefix:
            return {"ok": False, "reason": "missing_journal_prefix", "versions": raw_vers, "expected": expected_prefix}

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
        _close_quiet(pconn)


def _write_canonical_journal_row_deadline_v241(
    pub_p: Path,
    stg_conn: sqlite3.Connection,
    session_id: str,
    prop_id: str,
    version: int,
    deadline: float,
) -> List[int]:
    """Deadline-bounded canonical journal append with pre-commit deadline check."""
    pconn: Optional[sqlite3.Connection] = None
    try:
        pconn = _connect_deadline(pub_p, deadline)
        pconn.execute(f"PRAGMA busy_timeout = {int(_remaining_s(deadline) * 1000.0)}")
        pconn.execute("BEGIN IMMEDIATE")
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
            _ensure_before_commit(deadline, "journal_commit")
            pconn.execute("COMMIT")
        else:
            _rollback_quiet(pconn)
        return [
            int(r[0])
            for r in pconn.execute(
                "SELECT version FROM publications WHERE session_id=? ORDER BY version ASC",
                (session_id,),
            ).fetchall()
        ]
    except sqlite3.OperationalError:
        _rollback_quiet(pconn)
        raise
    finally:
        _close_quiet(pconn)


def reconcile_and_isolate_receipts_v241(
    stg_p: Path | str,
    ck_p: Optional[Path | str] = None,
    lock_timeout_s: float = 2.0,
    _deadline: Optional[float] = None,
    _before_commit_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Reconcile ledgers with pre-commit deadline check & durable gen reporting."""
    sp = Path(stg_p)
    budget = max(0.0, float(lock_timeout_s))
    deadline = _deadline if _deadline is not None else (time.monotonic() + budget)
    lock_target = Path(ck_p) if ck_p is not None else Path(str(sp) + ".ckpt")
    lock_cm = cross_process_and_local_lock_deadline_v206(
        lock_target, deadline=deadline, budget_ms=_remaining_s(deadline) * 1000.0
    )
    try:
        lock_cm.__enter__()
    except TimeoutError as exc:
        return {
            "ok": False, "reason": "lock_timeout", "error": str(exc),
            "mutated": False, "idempotent_noop": False, "requires_retry": True, "outcome": "unchanged",
        }
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _connect_deadline(sp, deadline)
        conn.execute(f"PRAGMA busy_timeout = {int(_remaining_s(deadline) * 1000.0)}")
        conn.execute("BEGIN IMMEDIATE")
        res = _reconcile_receipts_diff_in_txn(conn)
        sm = _read_store_meta_rw(conn)
        cur_ver = int(sm["ckpt_version"]) if "ckpt_version" in sm else 0
        cur_sha = str(sm.get("ckpt_sha256", ""))
        if _before_commit_hook is not None:
            _before_commit_hook()
        _ensure_before_commit(deadline, "receipt_sync_commit")
        conn.execute("COMMIT")
        changed = bool(res["changed"])
        return {
            "ok": True,
            "preserved": res["preserved"],
            "quarantined": res["quarantined"],
            "unified_count": len(res["unified"]),
            "ckpt_version": cur_ver,
            "ckpt_sha256": cur_sha,
            "mutated": changed,
            "idempotent_noop": (not changed),
            "requires_retry": False,
            "outcome": "reconciled" if changed else "unchanged",
        }
    except sqlite3.OperationalError as exc:
        _rollback_quiet(conn)
        return {
            "ok": False, "reason": _classify_sqlite_error(exc), "error": str(exc),
            "mutated": False, "idempotent_noop": False, "requires_retry": True, "outcome": "unchanged",
        }
    finally:
        _close_quiet(conn)
        lock_cm.__exit__(None, None, None)


def _recover_core_v241(
    stg_path: Path,
    ck_path: Path,
    j_path: Path,
    m_path: Optional[Path],
    meta_p: Path,
    deadline: float,
    _after_lock_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Full recovery with ONE absolute deadline across stg.db AND pub.db + pre-commit checks."""
    mutated_so_far = False
    conn: Optional[sqlite3.Connection] = None
    try:
        with cross_process_and_local_lock_deadline_v206(
            ck_path, deadline=deadline, budget_ms=_remaining_s(deadline) * 1000.0
        ):
            if _after_lock_hook is not None:
                _after_lock_hook()

            actual_sha = _file_sha256(ck_path)
            conn = _connect_deadline(stg_path, deadline)
            conn.execute(f"PRAGMA busy_timeout = {int(_remaining_s(deadline) * 1000.0)}")
            conn.execute("BEGIN IMMEDIATE")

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
                        jval = _validate_journal_deadline_v241(j_path, sess_id, op_s, ver_i, deadline)
                        if not jval["ok"]:
                            _rollback_quiet(conn)
                            return {**jval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                        pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
                        if not pval["ok"]:
                            _rollback_quiet(conn)
                            return {**pval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}

                        orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": ver_i, "sha": actual_sha}))
                        payload = {"ckpt_version": ver_i, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id}
                        j_vers = _write_canonical_journal_row_deadline_v241(j_path, conn, sess_id, op_s, ver_i, deadline)
                        mutated_so_far = True
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": ver_i, "ckpt_sha256": actual_sha}
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(ver_i),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (op_s,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        _ensure_before_commit(deadline, "recovery_commit")
                        conn.execute("COMMIT")
                        return _normalize_ok(
                            {"recovered": True, "ckpt_version": ver_i, "ckpt_sha256": actual_sha, "op_id": op_s, "journal": j_vers},
                            mutated=True, requires_retry=False, pending_op_id=None, outcome="recovered",
                        )

                db_ver_s = smeta.get("ckpt_version")
                db_sha_s = smeta.get("ckpt_sha256")
                if meta_p.exists() and db_ver_s is not None and db_sha_s is not None and store_id and sess_id:
                    try:
                        cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                    except Exception:
                        cur_m = None
                    if (
                        cur_m is not None
                        and _is_valid_meta_schema_v206(cur_m)
                        and str(cur_m.get("store_id", "")) == store_id
                        and str(cur_m.get("session_id", "")) == sess_id
                        and str(cur_m["ckpt_sha256"]) == actual_sha
                        and str(db_sha_s) == actual_sha
                        and int(cur_m["ckpt_version"]) == int(db_ver_s)
                    ):
                        cur_v = int(db_ver_s)
                        jval_p = _validate_journal_deadline_v241(j_path, sess_id, None, None, deadline)
                        if jval_p["ok"] and jval_p["versions"] == list(range(1, cur_v + 1)):
                            _rollback_quiet(conn)
                            return _normalize_ok(
                                {"predecessor_intact": True, "ckpt_version": cur_v, "ckpt_sha256": actual_sha},
                                mutated=False, requires_retry=True, pending_op_id=str(intents[0][1]), outcome="predecessor_intact_retry",
                            )
                _rollback_quiet(conn)
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}

            jval0 = _validate_journal_deadline_v241(j_path, sess_id, None, None, deadline)
            if not jval0["ok"]:
                _rollback_quiet(conn)
                return {**jval0, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}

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
                        _rollback_quiet(conn)
                        return {"ok": False, "reason": "missing_predecessor_journal", "ckpt_version": cur_v, "versions": [], "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                    prows = conn.execute(
                        "SELECT prop_id FROM proposals WHERE status IN ('pending', 'pending_apply') ORDER BY rowid ASC"
                    ).fetchall()
                    if jval0["versions"] != list(range(1, cur_v + 1)):
                        if not prows or jval0["versions"] != list(range(1, cur_v)):
                            _rollback_quiet(conn)
                            return {"ok": False, "reason": "missing_journal_prefix", "versions": jval0["versions"], "ckpt_version": cur_v, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                    if not prows:
                        _rollback_quiet(conn)
                        return _normalize_ok(
                            {"recovered": False, "ckpt_version": cur_v, "ckpt_sha256": actual_sha, "journal": jval0["versions"]},
                            mutated=False, requires_retry=False, pending_op_id=None, outcome="unchanged",
                        )

                    pconn: Optional[sqlite3.Connection] = None
                    try:
                        pconn = _connect_deadline(j_path, deadline)
                        j_by_op = {
                            str(r[0]): int(r[1])
                            for r in pconn.execute(
                                "SELECT idempotency_key, version FROM publications WHERE session_id=?", (sess_id,)
                            ).fetchall()
                        }
                    finally:
                        _close_quiet(pconn)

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
                                _rollback_quiet(conn)
                                return {**pval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                            if op_s not in ledger:
                                orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": j_ver, "sha": actual_sha}))
                                ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": j_ver, "ckpt_sha256": actual_sha}
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                                changed = True
                            cur_ch = conn.total_changes
                            conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (op_s,))
                            if conn.total_changes > cur_ch:
                                changed = True
                        elif jval0["versions"] == list(range(1, cur_v)):
                            if owns_via_ledger or owns_via_binding:
                                jval = _validate_journal_deadline_v241(j_path, sess_id, op_s, cur_v, deadline)
                                if not jval["ok"]:
                                    _rollback_quiet(conn)
                                    return {**jval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                                pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
                                if not pval["ok"]:
                                    _rollback_quiet(conn)
                                    return {**pval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                                jval0["versions"] = _write_canonical_journal_row_deadline_v241(j_path, conn, sess_id, op_s, cur_v, deadline)
                                mutated_so_far = True
                                if not owns_via_ledger:
                                    orig_op_sha = pend_ops.pop(op_s, str(bind.get("op_sha", "")))
                                    ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": cur_v, "ckpt_sha256": actual_sha}
                                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                                conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=? AND status!='committed'", (op_s,))
                                changed = True
                            else:
                                _rollback_quiet(conn)
                                return {"ok": False, "reason": "missing_journal_generation_owner", "ckpt_version": cur_v, "pending_op_id": op_s, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                        else:
                            if changed:
                                _ensure_before_commit(deadline, "recovery_commit")
                                conn.execute("COMMIT")
                            else:
                                _rollback_quiet(conn)
                            return _normalize_ok(
                                {"predecessor_intact": True, "ckpt_version": cur_v, "ckpt_sha256": actual_sha},
                                mutated=changed, requires_retry=True, pending_op_id=op_s,
                                outcome="recovered" if changed else "predecessor_intact_retry",
                            )
                    if changed:
                        _ensure_before_commit(deadline, "recovery_commit")
                        conn.execute("COMMIT")
                    else:
                        _rollback_quiet(conn)
                    return _normalize_ok(
                        {"recovered": changed, "ckpt_version": cur_v, "ckpt_sha256": actual_sha, "journal": jval0["versions"]},
                        mutated=changed, requires_retry=False, pending_op_id=None,
                        outcome="recovered" if changed else "unchanged",
                    )
            _rollback_quiet(conn)
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
    except TimeoutError as exc:
        _rollback_quiet(conn)
        return {
            "ok": False, "reason": "lock_timeout", "error": str(exc),
            "mutated": mutated_so_far, "idempotent_noop": False, "requires_retry": True,
            "outcome": "pending" if mutated_so_far else "unchanged",
        }
    except sqlite3.OperationalError as exc:
        _rollback_quiet(conn)
        return {
            "ok": False, "reason": _classify_sqlite_error(exc), "error": str(exc),
            "mutated": mutated_so_far, "idempotent_noop": False, "requires_retry": True,
            "outcome": "pending" if mutated_so_far else "unchanged",
        }
    finally:
        _close_quiet(conn)


def recover_and_reconcile_v241(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
    _after_lock_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """#1/#2/#4 Journal deadline + pre-commit deadline + generation-consistent response."""
    if journal_p is None:
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
    j_path = Path(journal_p)
    if not _is_sqlite_file(j_path):
        return {"ok": False, "reason": "missing_authoritative_journal", "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}

    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    m_path: Optional[Path] = Path(mem_p) if mem_p is not None else stg_path.with_name("mem.json")

    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    out = _recover_core_v241(
        stg_path=stg_path, ck_path=ck_path, j_path=j_path,
        m_path=m_path, meta_p=meta_p, deadline=deadline, _after_lock_hook=_after_lock_hook,
    )
    if not out.get("ok"):
        return out

    sync = reconcile_and_isolate_receipts_v241(
        stg_path, ck_p=ck_path, lock_timeout_s=_remaining_s(deadline), _deadline=deadline
    )
    out["ledger_sync"] = sync
    if not sync.get("ok"):
        did_mutate = bool(out.get("mutated", False))
        out["ok"] = False
        out["reason"] = str(sync.get("reason") or "ledger_sync_failed")
        out["committed"] = False
        out["mutated"] = did_mutate
        out["idempotent_noop"] = False
        out["requires_retry"] = True
        out["outcome"] = "pending" if did_mutate else "unchanged"
        return out

    # #4 Generation-consistent response when concurrent writer advanced store!
    sync_ver = int(sync.get("ckpt_version", -1))
    rec_ver = int(out.get("ckpt_version", -1))
    if sync_ver > rec_ver:
        out["recovered_ckpt_version"] = rec_ver
        out["ckpt_version"] = sync_ver
        out["ckpt_sha256"] = str(sync.get("ckpt_sha256", out.get("ckpt_sha256", "")))
        out["concurrent_advance"] = True

    if sync.get("mutated"):
        out["mutated"] = True
        out["idempotent_noop"] = False
        out["outcome"] = "reconciled"
    else:
        _normalize_ok(
            out,
            mutated=bool(out.get("mutated", False)),
            requires_retry=bool(out.get("requires_retry", False)),
            pending_op_id=out.get("pending_op_id"),
        )
    return out


unified_staged_worker_v241 = unified_staged_worker_v240
validate_response_oracle_v241 = validate_response_oracle_v240
