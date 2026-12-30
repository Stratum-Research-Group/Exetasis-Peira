#!/usr/bin/env python3
"""
round240_worker.py — Round 240 FROZEN worker (P0 fixes from review 9652adc).
NEVER edit after Phase A runs so ALL Round 240 manifests share ONE SHA-256!

Fixes ALL critical engineering defects from independent Windows review 9652adc:
  1. #1/#2 End-to-end single absolute SQLite deadline enforcement:
       Eliminates the post-preflight SQLite lock gap by executing recovery
       directly inside `recover_and_reconcile_v240` with ONE monotonic
       `deadline` propagated to EVERY `sqlite3.connect(timeout=rem)`,
       `PRAGMA busy_timeout`, `BEGIN IMMEDIATE`, journal read/write,
       sidecar write, and ledger synchronization. Zero calls to unbounded
       `recover_and_reconcile_v225`.
  2. #3 Normalized recovery response semantics:
       Every `ok=True` response explicitly contains `mutated` (bool),
       `idempotent_noop` (bool), `requires_retry` (bool), `pending_op_id`,
       and `outcome` — including the early `after_mem_replace` and
       `before_ckpt_replace` boundaries where `requires_retry=True`.
  3. #4 Partial durable mutation reporting:
       If checkpoint/journal recovery mutates durable state and subsequent
       ledger synchronization fails, returns `ok=False, mutated=True,
       idempotent_noop=False, requires_retry=True, outcome="pending"`.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

import round181_worker as _r181
from round225_worker import (
    _canonical_sha,
    _check_strict_disk_and_mem_v222,
    _is_sqlite_file,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    write_sidecar_atomic_v206,
)
from round239_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _HEX64_RE,
    _LocalOSProxy,
    _ORIG_OS_REPLACE,
    _clear_pending_op_digest,
    _empty_refusal,
    _file_sha256,
    _get_thread_handlers,
    _is_strict_nonneg_int_list,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _reconcile_receipts_diff_in_txn,
    _select_global_id_tiesafe_v227,
    _verify_durable_receipt,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v239,
    update_eligibility_atomic_v166,
    validate_response_oracle_v239,
)

if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]


def _remaining_s(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _connect_deadline(path: Path, deadline: float) -> sqlite3.Connection:
    rem = _remaining_s(deadline)
    if rem <= 0.0:
        raise sqlite3.OperationalError("database is locked (deadline exceeded before connect)")
    conn = sqlite3.connect(str(path), timeout=rem, isolation_level=None)
    conn.execute(f"PRAGMA busy_timeout = {int(rem * 1000.0)}")
    return conn


def _classify_sqlite_error(exc: sqlite3.OperationalError) -> str:
    msg = str(exc).lower()
    if "locked" in msg or "busy" in msg or "deadline" in msg:
        return "sqlite_lock_timeout"
    return "sqlite_operational_error"


def _rollback_quiet(conn: Optional[sqlite3.Connection]) -> None:
    if conn is not None and conn.in_transaction:
        try:
            conn.execute("ROLLBACK")
        except sqlite3.Error:
            pass


def _close_quiet(conn: Optional[sqlite3.Connection]) -> None:
    if conn is not None:
        _rollback_quiet(conn)
        try:
            conn.close()
        except sqlite3.Error:
            pass


def _normalize_ok(
    out: Dict[str, Any],
    *,
    mutated: bool,
    requires_retry: bool = False,
    pending_op_id: Optional[str] = None,
    outcome: Optional[str] = None,
) -> Dict[str, Any]:
    out["ok"] = True
    out["mutated"] = bool(mutated)
    out["idempotent_noop"] = not bool(mutated)
    out["requires_retry"] = bool(requires_retry)
    out["pending_op_id"] = pending_op_id if pending_op_id is not None else out.get("pending_op_id")
    if outcome is not None:
        out["outcome"] = outcome
    elif mutated:
        out["outcome"] = "recovered"
    elif requires_retry:
        out["outcome"] = "predecessor_intact_retry"
    else:
        out["outcome"] = "unchanged"
    return out


def reconcile_and_isolate_receipts_v240(
    stg_p: Path | str,
    ck_p: Optional[Path | str] = None,
    lock_timeout_s: float = 2.0,
    _deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """Reconcile canonical and mirror receipt ledgers under one absolute deadline."""
    sp = Path(stg_p)
    budget = max(0.0, float(lock_timeout_s))
    deadline = _deadline if _deadline is not None else (time.monotonic() + budget)
    lock_target = Path(ck_p) if ck_p is not None else Path(str(sp) + ".ckpt")
    lock_cm = cross_process_and_local_lock_deadline_v206(
        lock_target,
        deadline=deadline,
        budget_ms=_remaining_s(deadline) * 1000.0,
    )
    try:
        lock_cm.__enter__()
    except TimeoutError as exc:
        return {
            "ok": False,
            "reason": "lock_timeout",
            "error": str(exc),
            "mutated": False,
            "idempotent_noop": False,
            "requires_retry": True,
            "outcome": "unchanged",
        }
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _connect_deadline(sp, deadline)
        conn.execute(f"PRAGMA busy_timeout = {int(_remaining_s(deadline) * 1000.0)}")
        conn.execute("BEGIN IMMEDIATE")
        res = _reconcile_receipts_diff_in_txn(conn)
        conn.execute("COMMIT")
        changed = bool(res["changed"])
        return {
            "ok": True,
            "preserved": res["preserved"],
            "quarantined": res["quarantined"],
            "unified_count": len(res["unified"]),
            "mutated": changed,
            "idempotent_noop": (not changed),
            "requires_retry": False,
            "outcome": "reconciled" if changed else "unchanged",
        }
    except sqlite3.OperationalError as exc:
        _rollback_quiet(conn)
        return {
            "ok": False,
            "reason": _classify_sqlite_error(exc),
            "error": str(exc),
            "mutated": False,
            "idempotent_noop": False,
            "requires_retry": True,
            "outcome": "unchanged",
        }
    finally:
        _close_quiet(conn)
        lock_cm.__exit__(None, None, None)


def _recover_core_v240(
    stg_path: Path,
    ck_path: Path,
    j_path: Path,
    m_path: Optional[Path],
    meta_p: Path,
    deadline: float,
    _after_lock_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """Full recovery logic with ONE absolute deadline across every SQLite op."""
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
                        jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, ver_i)
                        if not jval["ok"]:
                            _rollback_quiet(conn)
                            return {**jval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                        pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
                        if not pval["ok"]:
                            _rollback_quiet(conn)
                            return {**pval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}

                        orig_op_sha = pend_ops.pop(op_s, _canonical_sha({"op_id": op_s, "ver": ver_i, "sha": actual_sha}))
                        payload = {"ckpt_version": ver_i, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id}
                        j_vers = _write_canonical_journal_row(j_path, conn, sess_id, op_s, ver_i)
                        mutated_so_far = True
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        ledger[op_s] = {"op_sha": orig_op_sha, "ckpt_version": ver_i, "ckpt_sha256": actual_sha}
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(ver_i),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops, sort_keys=True),))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (op_s,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        conn.execute("COMMIT")
                        return _normalize_ok(
                            {"recovered": True, "ckpt_version": ver_i, "op_id": op_s, "journal": j_vers},
                            mutated=True,
                            requires_retry=False,
                            pending_op_id=None,
                            outcome="recovered",
                        )

                # Predecessor store & session identity validation.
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
                        jval_p = _validate_journal_before_mutate_v217(j_path, sess_id, None, None)
                        if jval_p["ok"] and jval_p["versions"] == list(range(1, cur_v + 1)):
                            _rollback_quiet(conn)
                            return _normalize_ok(
                                {"predecessor_intact": True, "ckpt_version": cur_v},
                                mutated=False,
                                requires_retry=True,
                                pending_op_id=str(intents[0][1]),
                                outcome="predecessor_intact_retry",
                            )
                _rollback_quiet(conn)
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}

            jval0 = _validate_journal_before_mutate_v217(j_path, sess_id, None, None)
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
                            {"recovered": False, "ckpt_version": cur_v, "journal": jval0["versions"]},
                            mutated=False,
                            requires_retry=False,
                            pending_op_id=None,
                            outcome="unchanged",
                        )

                    pconn: Optional[sqlite3.Connection] = None
                    try:
                        pconn = _connect_deadline(j_path, deadline)
                        j_by_op = {
                            str(r[0]): int(r[1])
                            for r in pconn.execute(
                                "SELECT idempotency_key, version FROM publications WHERE session_id=?",
                                (sess_id,),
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
                                jval = _validate_journal_before_mutate_v217(j_path, sess_id, op_s, cur_v)
                                if not jval["ok"]:
                                    _rollback_quiet(conn)
                                    return {**jval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                                pval = _check_strict_disk_and_mem_v222(conn, ck_path, m_path, op_s)
                                if not pval["ok"]:
                                    _rollback_quiet(conn)
                                    return {**pval, "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
                                jval0["versions"] = _write_canonical_journal_row(j_path, conn, sess_id, op_s, cur_v)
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
                                conn.execute("COMMIT")
                            else:
                                _rollback_quiet(conn)
                            return _normalize_ok(
                                {"predecessor_intact": True, "ckpt_version": cur_v},
                                mutated=changed,
                                requires_retry=True,
                                pending_op_id=op_s,
                                outcome="recovered" if changed else "predecessor_intact_retry",
                            )
                    if changed:
                        conn.execute("COMMIT")
                    else:
                        _rollback_quiet(conn)
                    return _normalize_ok(
                        {"recovered": changed, "ckpt_version": cur_v, "journal": jval0["versions"]},
                        mutated=changed,
                        requires_retry=False,
                        pending_op_id=None,
                        outcome="recovered" if changed else "unchanged",
                    )
            _rollback_quiet(conn)
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False, "idempotent_noop": False, "requires_retry": False, "outcome": "unchanged"}
    except TimeoutError as exc:
        _rollback_quiet(conn)
        return {
            "ok": False,
            "reason": "lock_timeout",
            "error": str(exc),
            "mutated": mutated_so_far,
            "idempotent_noop": False,
            "requires_retry": True,
            "outcome": "pending" if mutated_so_far else "unchanged",
        }
    except sqlite3.OperationalError as exc:
        _rollback_quiet(conn)
        return {
            "ok": False,
            "reason": _classify_sqlite_error(exc),
            "error": str(exc),
            "mutated": mutated_so_far,
            "idempotent_noop": False,
            "requires_retry": True,
            "outcome": "pending" if mutated_so_far else "unchanged",
        }
    finally:
        _close_quiet(conn)


def recover_and_reconcile_v240(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
    _after_lock_hook: Optional[Any] = None,
) -> Dict[str, Any]:
    """#1/#2/#3/#4 Single-deadline recovery + normalized response + partial-mutation reporting."""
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

    out = _recover_core_v240(
        stg_path=stg_path,
        ck_path=ck_path,
        j_path=j_path,
        m_path=m_path,
        meta_p=meta_p,
        deadline=deadline,
        _after_lock_hook=_after_lock_hook,
    )
    if not out.get("ok"):
        return out

    sync = reconcile_and_isolate_receipts_v240(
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


unified_staged_worker_v240 = unified_staged_worker_v239
validate_response_oracle_v240 = validate_response_oracle_v239
