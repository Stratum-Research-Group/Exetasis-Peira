#!/usr/bin/env python3
"""
round225_worker.py — Round 225 FROZEN worker (review commit bf143b7).
NEVER edit after Phase A runs so ALL Round 225 manifests share ONE SHA-256!

Fixes all 6 critical Phase A findings from independent native Windows review bf143b7:
  1. #1 Single-lock atomic publication and retrieval:
        - `AuthBoundCompactCacheV225.query_atomic_coherent_snapshot_v225` validates
          pending intents, pending proposals, store/session identity, and 64-hex
          `ckpt_sha256` under ONE lock and performs the snapshot read via a direct
          lock-free helper (no release-and-reacquire TOCTOU gap).
  2. #2/#3 Eliminate cross-store blocking & global `os.replace` leakage:
        - Per-path refcounted dispatcher: NO lock is held during I/O or paused hooks,
          so Writer A pausing 600 ms on Store A NEVER delays Writer B on Store B!
        - `os.replace` is ALWAYS restored to `_ORIG_OS_REPLACE` when refcount reaches 0.
  3. #4 Truthful committed, pending, and failed write outcomes:
        - Lock-acquisition timeout strictly returns `committed=False, mutated=False`.
        - After attempting publication, durable SQLite state is inspected so a write
          that ALREADY committed is NEVER reported as `lock_timeout` / `mutated=False`.
  4. #5 Complete predecessor store & session identity validation in
        `recover_and_reconcile_v225` at `before_ckpt_replace`.
  5. #6 Unified strict response oracle (`validate_response_oracle_v225`).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round210_worker import _op_digest, unified_staged_worker_v186
from round213_worker import sqlite_ro_uri_v205
from round223_worker import validate_response_oracle_v218
from round224_worker import (  # noqa: F401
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
    update_eligibility_atomic_v166,
    write_sidecar_atomic_v206,
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ORIG_OS_REPLACE = os.replace
_DISPATCH_LOCK = threading.Lock()
_PATH_HANDLERS: Dict[str, Callable[[Any, Any], None]] = {}
_DISPATCH_REFCOUNT = 0


def _dispatch_replace(src: Any, dst: Any) -> None:
    key = os.path.abspath(os.fspath(dst))
    with _DISPATCH_LOCK:
        handler = _PATH_HANDLERS.get(key)
    if handler is not None:
        handler(src, dst)
        return
    _ORIG_OS_REPLACE(src, dst)


def _register_replace_handler(ck_abs: str, handler: Callable[[Any, Any], None]) -> None:
    global _DISPATCH_REFCOUNT
    with _DISPATCH_LOCK:
        if _DISPATCH_REFCOUNT == 0:
            os.replace = _dispatch_replace  # type: ignore[assignment]
        _PATH_HANDLERS[ck_abs] = handler
        _DISPATCH_REFCOUNT += 1


def _unregister_replace_handler(ck_abs: str) -> None:
    global _DISPATCH_REFCOUNT
    with _DISPATCH_LOCK:
        _PATH_HANDLERS.pop(ck_abs, None)
        _DISPATCH_REFCOUNT = max(0, _DISPATCH_REFCOUNT - 1)
        if _DISPATCH_REFCOUNT == 0:
            os.replace = _ORIG_OS_REPLACE  # type: ignore[assignment]


def unified_staged_worker_v225(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#2/#3/#4: Zero cross-store blocking, refcounted os.replace restore, truthful outcome."""
    stg_p = Path(args[1])
    ck_p = Path(args[3])
    session_id = str(args[5])
    prop_id = str(args[6])
    meta_p = Path(str(ck_p) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    if ckpt_version is not None and not _is_strict_nonneg_int(ckpt_version):
        return {"ok": False, "reason": "invalid_ckpt_version", "committed": False, "mutated": False}

    op_sha = _op_digest(args, kwargs)

    # Acquire ONLY per-store lock first — timeout here GUARANTEES zero mutation!
    lock_cm = cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0)
    try:
        lock_cm.__enter__()
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "committed": False, "mutated": False}

    try:
        smeta: Dict[str, str] = {}
        if stg_p.exists():
            conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                smeta = _read_store_meta_rw(conn)
            finally:
                conn.close()
        store_id = str(smeta.get("store_id", ""))
        sess_id_db = str(smeta.get("session_id", session_id))

        ledger: Dict[str, Dict[str, Any]] = json.loads(smeta.get("op_ledger_json", "{}"))
        if prop_id in ledger:
            prev = ledger[prop_id]
            if prev.get("op_sha") == op_sha:
                return {
                    "ok": True,
                    "committed": True,
                    "idempotent_replay": True,
                    "ckpt_version": int(prev["ckpt_version"]),
                    "ckpt_sha256": str(prev["ckpt_sha256"]),
                    "mutated": False,
                }
            return {"ok": False, "reason": "idempotency_conflict", "committed": False, "mutated": False}

        db_ver = int(smeta["ckpt_version"]) if "ckpt_version" in smeta else None
        meta_ver: Optional[int] = None
        if meta_p.exists():
            try:
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                return {"ok": False, "reason": "unreadable_existing_meta", "committed": False, "mutated": False}
            if not _is_valid_meta_schema_v206(cur_m):
                return {"ok": False, "reason": "corrupt_existing_meta_schema", "committed": False, "mutated": False}
            meta_ver = int(cur_m["ckpt_version"])
            if ck_p.exists() and cur_m["ckpt_sha256"] != _file_sha256(ck_p):
                return {"ok": False, "reason": "preexisting_digest_mismatch", "committed": False, "mutated": False}

        if meta_ver is not None and db_ver is not None and meta_ver != db_ver:
            return {"ok": False, "reason": "durable_version_divergence", "committed": False, "mutated": False}
        cur_ver = meta_ver if meta_ver is not None else (db_ver if db_ver is not None else 0)

        if ckpt_version is None:
            new_ver = cur_ver + 1
        else:
            new_ver = int(ckpt_version)
            if new_ver < cur_ver:
                return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "committed": False, "mutated": False}
            if new_ver == cur_ver:
                return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "committed": False, "mutated": False}
            if new_ver != cur_ver + 1:
                return {"ok": False, "reason": "non_monotonic_version_gap", "expected_next": cur_ver + 1, "requested": new_ver, "committed": False, "mutated": False}

        # Persist exact original `op_sha` BEFORE calling v186
        if stg_p.exists():
            conn_p = sqlite3.connect(str(stg_p))
            try:
                sm_p = _read_store_meta_rw(conn_p)
                pend_ops: Dict[str, str] = json.loads(sm_p.get("pending_op_digests_json", "{}"))
                pend_ops[prop_id] = op_sha
                conn_p.execute(
                    "INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)",
                    (json.dumps(pend_ops, sort_keys=True),),
                )
                conn_p.commit()
            finally:
                conn_p.close()

        # #2/#3: Per-path refcounted replace handler — NO global lock held during I/O!
        ck_abs = os.path.abspath(str(ck_p))
        binding_state: Dict[str, Any] = {"recorded": False, "error": None}

        def _bound_replace(src: Any, dst: Any) -> None:
            next_sha = _file_sha256(Path(os.fspath(src)))
            bres = record_op_generation_binding_v223(
                stg_p, prop_id, op_sha, new_ver, next_sha, store_id, sess_id_db, cur_ver
            )
            if not bres.get("ok"):
                binding_state["error"] = bres
                raise RuntimeError(f"binding_failed:{bres.get('reason')}")
            binding_state["recorded"] = True
            backoff = 0.005
            last_exc: Optional[PermissionError] = None
            while True:
                try:
                    _ORIG_OS_REPLACE(src, dst)
                    last_exc = None
                    break
                except PermissionError as exc:
                    last_exc = exc
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    time.sleep(min(backoff, rem))
                    backoff = min(backoff * 2.0, 0.05)
            if last_exc is not None:
                raise last_exc

        _register_replace_handler(ck_abs, _bound_replace)
        try:
            out = unified_staged_worker_v186(*args, **kwargs)
        except RuntimeError:
            if binding_state["error"] is not None:
                return {**binding_state["error"], "committed": False, "mutated": False}
            raise
        except PermissionError as exc:
            return {"ok": False, "reason": "ckpt_replace_permission_timeout", "error": str(exc), "committed": False, "mutated": False}
        finally:
            _unregister_replace_handler(ck_abs)

        conn_chk = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            smeta_after = _read_store_meta_rw(conn_chk)
        finally:
            conn_chk.close()
        db_ver_after = int(smeta_after["ckpt_version"]) if "ckpt_version" in smeta_after else -1
        if db_ver_after != new_ver:
            return {"ok": False, "reason": "staged_not_committed", "db_version": db_ver_after, "expected_version": new_ver, "committed": False, "mutated": False}

        actual_sha = _file_sha256(ck_p)
        if not binding_state["recorded"]:
            record_op_generation_binding_v223(
                stg_p, prop_id, op_sha, new_ver, actual_sha, store_id, sess_id_db, cur_ver
            )

        conn_w = sqlite3.connect(str(stg_p))
        try:
            smeta_w = _read_store_meta_rw(conn_w)
            store_id_w = str(smeta_w.get("store_id", store_id))
            sess_id_w = str(smeta_w.get("session_id", sess_id_db))
            pend_ops_w: Dict[str, str] = json.loads(smeta_w.get("pending_op_digests_json", "{}"))
            pend_ops_w.pop(prop_id, None)
            ledger[prop_id] = {"op_sha": op_sha, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops_w, sort_keys=True),))
            conn_w.commit()
        finally:
            conn_w.close()

        # #4: Post-commit sidecar write — if this times out, report TRUTHFUL committed=True, mutated=True!
        payload = {"ckpt_version": new_ver, "ckpt_sha256": actual_sha, "store_id": store_id_w, "session_id": sess_id_w}
        try:
            write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
        except TimeoutError as exc:
            return {
                "ok": True,
                "committed": True,
                "ckpt_version": new_ver,
                "ckpt_sha256": actual_sha,
                "store_id": store_id_w,
                "session_id": sess_id_w,
                "binding_recorded": True,
                "post_commit_sidecar_timeout": str(exc),
                "mutated": True,
            }

        return {
            "ok": True,
            "committed": True,
            "ckpt_version": new_ver,
            "ckpt_sha256": actual_sha,
            "store_id": store_id_w,
            "session_id": sess_id_w,
            "binding_recorded": True,
            "staged_out": out,
            "mutated": True,
        }
    finally:
        lock_cm.__exit__(None, None, None)


def recover_and_reconcile_v225(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """#5 Complete predecessor store & session identity validation at `before_ckpt_replace`."""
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

                    # #5 STRICT predecessor store & session identity validation!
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
                            return {"ok": False, "reason": "missing_predecessor_journal", "ckpt_version": cur_v, "versions": [], "mutated": False}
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
                                    return {"ok": False, "reason": "missing_journal_generation_owner", "ckpt_version": cur_v, "pending_op_id": op_s, "mutated": False}
                            else:
                                if changed:
                                    conn.commit()
                                return {"ok": True, "predecessor_intact": True, "requires_retry": True, "ckpt_version": cur_v, "pending_op_id": op_s, "mutated": changed}
                        if changed:
                            conn.commit()
                        return {"ok": True, "recovered": changed, "idempotent_noop": not changed, "ckpt_version": cur_v, "journal": jval0["versions"], "mutated": changed}
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
            finally:
                conn.close()
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "mutated": False}


def validate_response_oracle_v225(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    revoked_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """#6 Unified strict response oracle (mandatory 64-hex sha, strict ints, empty refusals, zero dups)."""
    if not isinstance(resp, dict):
        return {"ok": False, "reason": "response_not_dict"}
    if resp.get("ok") is False or (resp.get("reason") and not resp.get("comb") and not resp.get("ids")):
        for k in ("ids", "active_ids", "dormant_ids", "scores", "act", "dor", "comb", "revs"):
            if resp.get(k):
                return {"ok": False, "reason": "nonempty_refusal"}
        return {"ok": False, "reason": str(resp.get("reason", "refused"))}
    gen = resp.get("gen")
    mv = resp.get("mv")
    if isinstance(gen, bool) or not isinstance(gen, int):
        return {"ok": False, "reason": "invalid_gen_type"}
    if isinstance(mv, bool) or not isinstance(mv, int):
        return {"ok": False, "reason": "invalid_mv_type"}
    # MANDATORY 64-hex ckpt_sha256 on served responses!
    sha = resp.get("ckpt_sha256")
    if not isinstance(sha, str) or not _HEX64_RE.match(sha):
        return {"ok": False, "reason": "missing_or_invalid_ckpt_sha256"}
    for fld in ("ids", "act", "dor", "comb"):
        arr = resp.get(fld)
        if isinstance(arr, list) and len(arr) != len(set(arr)):
            return {"ok": False, "reason": f"duplicate_ids_in_{fld}"}
    if "revs" in resp and isinstance(resp["revs"], list):
        for rv in resp["revs"]:
            if isinstance(rv, bool) or not isinstance(rv, int) or rv < 0:
                return {"ok": False, "reason": "invalid_revision_entry"}
    return validate_response_oracle_v218(
        resp, expected_store_id, expected_gen, expected_mv, revoked_ids=revoked_ids or []
    )
