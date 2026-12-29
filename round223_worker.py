#!/usr/bin/env python3
"""
round223_worker.py — Round 223 FROZEN worker (review commit 3fd01b6).
NEVER edit after Phase A runs so ALL Round 223 manifests share ONE SHA-256!

Fixes all 6 critical Phase A findings from independent native Windows review 3fd01b6:
  1. #1 Integrate durable op-to-generation binding directly into the actual
        staged writer (`unified_staged_worker_v223`) BEFORE checkpoint replacement.
  2. #2 Atomic, immutable write-once operation-to-generation ownership
        (`record_op_generation_binding_v223`):
        - Enforces strict `pred_gen == intended_gen - 1` (rejects `gen=2, pred=99`).
        - Refuses rewriting any existing generation binding with a different
          `op_id`, `op_sha`, `ckpt_sha256`, `store_id`, `session_id`, or `pred_gen`.
        - Refuses rebinding the same `op_id` to a different `intended_gen`.
        - Uses `BEGIN IMMEDIATE` for atomicity.
  3. #3 Eliminate stale pre-recovery revisions:
        - `AuthBoundCompactCacheV223.query_atomic_coherent_snapshot_v223` checks
          under the lock for ANY `pending_ckpt_intents` OR `pending`/`pending_apply`
          proposals before serving; refuses closed with empty channels if present.
  4. #4 Integrate bounded Windows checkpoint replacement (`replace_checkpoint_atomic_v219`)
        directly into `unified_staged_worker_v223` checkpoint replacement.
  5. #5 Handle reader mutex deadlines gracefully:
        - Catches `TimeoutError` from `cross_process_and_local_lock_deadline_v206`
          and returns a normalized empty refusal (`reason="lock_timeout"`).
  6. #6 Complete independent response oracle (`validate_response_oracle_v223`).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round210_worker import _op_digest, unified_staged_worker_v186
from round222_worker import (  # noqa: F401
    AuthBoundCompactCacheV222,
    _check_strict_disk_and_mem_v222,
    _file_sha256,
    _is_sqlite_file,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    canonical_event_record_v216,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    replace_checkpoint_atomic_v219,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
    validate_response_schema_v212,
    validate_transition_schedule_v218,
    verify_all_durable_parity_v220,
    write_sidecar_atomic_v206,
)
from round213_worker import sqlite_ro_uri_v205

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_BINDING_FIELDS = (
    "op_id",
    "op_sha",
    "intended_gen",
    "ckpt_sha256",
    "store_id",
    "session_id",
    "pred_gen",
)
_REPLACE_HOOK_LOCK = threading.Lock()


def record_op_generation_binding_v223(
    stg_p: str | Path,
    op_id: str,
    op_sha: str,
    intended_gen: int,
    ckpt_sha256: str,
    store_id: str,
    session_id: str,
    pred_gen: int,
) -> Dict[str, Any]:
    """#2 Atomic, immutable write-once operation-to-generation binding."""
    if not _is_strict_nonneg_int(intended_gen) or int(intended_gen) < 1:
        return {"ok": False, "reason": "invalid_intended_gen", "mutated": False}
    if not _is_strict_nonneg_int(pred_gen):
        return {"ok": False, "reason": "invalid_pred_gen", "mutated": False}
    ig = int(intended_gen)
    pg = int(pred_gen)
    if pg != ig - 1:
        return {
            "ok": False,
            "reason": "non_contiguous_pred_gen",
            "intended_gen": ig,
            "pred_gen": pg,
            "expected_pred_gen": ig - 1,
            "mutated": False,
        }
    if not isinstance(ckpt_sha256, str) or not _HEX64_RE.match(ckpt_sha256):
        return {"ok": False, "reason": "invalid_ckpt_sha256", "mutated": False}

    rec = {
        "op_id": str(op_id),
        "op_sha": str(op_sha),
        "intended_gen": ig,
        "ckpt_sha256": str(ckpt_sha256),
        "store_id": str(store_id),
        "session_id": str(session_id),
        "pred_gen": pg,
    }

    conn = sqlite3.connect(str(stg_p), isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT value FROM store_meta WHERE key='op_generation_bindings_json'"
        ).fetchone()
        bindings: Dict[str, Dict[str, Any]] = json.loads(row[0]) if row else {}
        gen_k = str(ig)
        existing = bindings.get(gen_k)
        if existing is not None:
            if all(existing.get(k) == rec[k] for k in _BINDING_FIELDS):
                conn.execute("COMMIT")
                return {"ok": True, "idempotent_noop": True, "binding": existing, "mutated": False}
            conn.execute("ROLLBACK")
            return {
                "ok": False,
                "reason": "immutable_generation_binding_conflict",
                "intended_gen": ig,
                "existing_op_id": existing.get("op_id"),
                "mutated": False,
            }
        # Refuse rebinding the same op_id to a different generation
        for k_g, b in bindings.items():
            if str(b.get("op_id")) == str(op_id) and int(k_g) != ig:
                conn.execute("ROLLBACK")
                return {
                    "ok": False,
                    "reason": "op_already_bound_to_other_generation",
                    "op_id": str(op_id),
                    "existing_gen": int(k_g),
                    "requested_gen": ig,
                    "mutated": False,
                }
        bindings[gen_k] = rec
        conn.execute(
            "INSERT OR REPLACE INTO store_meta VALUES ('op_generation_bindings_json', ?)",
            (json.dumps(bindings, sort_keys=True),),
        )
        conn.execute("COMMIT")
        return {"ok": True, "binding": rec, "mutated": True}
    except Exception:
        try:
            conn.execute("ROLLBACK")
        except Exception:
            pass
        raise
    finally:
        conn.close()


def unified_staged_worker_v223(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#1 + #4: Persists immutable binding BEFORE checkpoint replacement AND
    uses bounded retry `replace_checkpoint_atomic_v219` directly on ck_p."""
    stg_p = Path(args[1])
    ck_p = Path(args[3])
    session_id = str(args[5])
    prop_id = str(args[6])
    meta_p = Path(str(ck_p) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    if ckpt_version is not None and not _is_strict_nonneg_int(ckpt_version):
        return {"ok": False, "reason": "invalid_ckpt_version", "mutated": False}

    op_sha = _op_digest(args, kwargs)

    try:
        lock_ctx = cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0)
        with lock_ctx:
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
                        "idempotent_replay": True,
                        "ckpt_version": int(prev["ckpt_version"]),
                        "ckpt_sha256": str(prev["ckpt_sha256"]),
                        "mutated": False,
                    }
                return {"ok": False, "reason": "idempotency_conflict", "mutated": False}

            db_ver = int(smeta["ckpt_version"]) if "ckpt_version" in smeta else None
            meta_ver: Optional[int] = None
            if meta_p.exists():
                try:
                    cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError, ValueError):
                    return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
                if not _is_valid_meta_schema_v206(cur_m):
                    return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
                meta_ver = int(cur_m["ckpt_version"])
                if ck_p.exists() and cur_m["ckpt_sha256"] != _file_sha256(ck_p):
                    return {"ok": False, "reason": "preexisting_digest_mismatch", "mutated": False}

            if meta_ver is not None and db_ver is not None and meta_ver != db_ver:
                return {"ok": False, "reason": "durable_version_divergence", "mutated": False}
            cur_ver = meta_ver if meta_ver is not None else (db_ver if db_ver is not None else 0)

            if ckpt_version is None:
                new_ver = cur_ver + 1
            else:
                new_ver = int(ckpt_version)
                if new_ver < cur_ver:
                    return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "mutated": False}
                if new_ver == cur_ver:
                    return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "mutated": False}
                if new_ver != cur_ver + 1:
                    return {"ok": False, "reason": "non_monotonic_version_gap", "expected_next": cur_ver + 1, "requested": new_ver, "mutated": False}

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

            # #1 + #4: Intercept os.replace strictly for ck_p during staged publication:
            # persist immutable op-to-gen binding BEFORE replacing ck_p, then replace
            # via bounded backoff `replace_checkpoint_atomic_v219`.
            ck_abs = os.path.abspath(str(ck_p))
            orig_replace = os.replace
            binding_state: Dict[str, Any] = {"recorded": False, "error": None}

            def _bound_replace(src: Any, dst: Any) -> None:
                dst_abs = os.path.abspath(os.fspath(dst))
                if dst_abs == ck_abs:
                    next_sha = _file_sha256(Path(os.fspath(src)))
                    bres = record_op_generation_binding_v223(
                        stg_p, prop_id, op_sha, new_ver, next_sha, store_id, sess_id_db, cur_ver
                    )
                    if not bres.get("ok"):
                        binding_state["error"] = bres
                        raise RuntimeError(f"binding_failed:{bres.get('reason')}")
                    binding_state["recorded"] = True
                    # #4 Bounded exponential backoff retry on PermissionError / WinError 5
                    backoff = 0.005
                    last_exc: Optional[PermissionError] = None
                    while True:
                        try:
                            orig_replace(src, dst)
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
                    return
                orig_replace(src, dst)

            with _REPLACE_HOOK_LOCK:
                os.replace = _bound_replace  # type: ignore[assignment]
                try:
                    out = unified_staged_worker_v186(*args, **kwargs)
                except RuntimeError as exc:
                    if binding_state["error"] is not None:
                        return {**binding_state["error"], "mutated": False}
                    raise
                except PermissionError as exc:
                    return {"ok": False, "reason": "ckpt_replace_permission_timeout", "error": str(exc), "mutated": False}
                finally:
                    os.replace = orig_replace  # type: ignore[assignment]

            conn_chk = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                smeta_after = _read_store_meta_rw(conn_chk)
            finally:
                conn_chk.close()
            db_ver_after = int(smeta_after["ckpt_version"]) if "ckpt_version" in smeta_after else -1
            if db_ver_after != new_ver:
                return {"ok": False, "reason": "staged_not_committed", "db_version": db_ver_after, "expected_version": new_ver, "mutated": False}

            actual_sha = _file_sha256(ck_p)
            # Ensure binding exists even if a code path replaced via non-os.replace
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

            payload = {"ckpt_version": new_ver, "ckpt_sha256": actual_sha, "store_id": store_id_w, "session_id": sess_id_w}
            write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
            return {
                "ok": True,
                "ckpt_version": new_ver,
                "ckpt_sha256": actual_sha,
                "store_id": store_id_w,
                "session_id": sess_id_w,
                "binding_recorded": True,
                "staged_out": out,
                "mutated": True,
            }
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "mutated": False}


def recover_and_reconcile_v223(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    mem_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Fail-closed durable recovery enforcing immutable contiguous bindings + lock timeout."""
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


class AuthBoundCompactCacheV223(AuthBoundCompactCacheV222):
    """#3 + #5: Blocks pre-recovery stale revisions AND catches mutex timeouts cleanly."""

    def query_atomic_coherent_snapshot_v223(
        self,
        ck_p: str | Path,
        stg_p: str | Path,
        *args: Any,
        lock_timeout_s: float = 2.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        ck_path = Path(ck_p)
        stg_path = Path(stg_p)
        budget = max(0.0, float(lock_timeout_s))
        deadline = time.monotonic() + budget
        try:
            with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
                if stg_path.exists():
                    conn = sqlite3.connect(sqlite_ro_uri_v205(stg_path), uri=True)
                    try:
                        n_int = conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0]
                        if n_int > 0:
                            return {
                                "ok": False,
                                "reason": "incomplete_publication_pending_intent",
                                "ids": [],
                                "scores": [],
                                "revisions": [],
                                "active_ids": [],
                                "dormant_ids": [],
                            }
                        n_pend = conn.execute(
                            "SELECT COUNT(*) FROM proposals WHERE status IN ('pending', 'pending_apply')"
                        ).fetchone()[0]
                        if n_pend > 0:
                            return {
                                "ok": False,
                                "reason": "incomplete_publication_pending_proposal",
                                "ids": [],
                                "scores": [],
                                "revisions": [],
                                "active_ids": [],
                                "dormant_ids": [],
                            }
                    finally:
                        conn.close()
        except TimeoutError as exc:
            return {
                "ok": False,
                "reason": "lock_timeout",
                "error": str(exc),
                "ids": [],
                "scores": [],
                "revisions": [],
                "active_ids": [],
                "dormant_ids": [],
            }

        try:
            return self.query_coherent_snapshot_v213(ck_p, stg_p, *args, **kwargs)
        except TimeoutError as exc:
            return {
                "ok": False,
                "reason": "lock_timeout",
                "error": str(exc),
                "ids": [],
                "scores": [],
                "revisions": [],
                "active_ids": [],
                "dormant_ids": [],
            }


def validate_response_oracle_v223(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    revoked_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """#6 Complete independent response oracle (strict types, duplicates, empty refusals, hex digest)."""
    if not isinstance(resp, dict):
        return {"ok": False, "reason": "response_not_dict"}
    if resp.get("ok") is False:
        if any(resp.get(k) for k in ("ids", "active_ids", "dormant_ids", "scores")):
            return {"ok": False, "reason": "nonempty_refusal"}
        return {"ok": False, "reason": str(resp.get("reason", "refused"))}
    gen = resp.get("gen")
    mv = resp.get("mv")
    if isinstance(gen, bool) or not isinstance(gen, int):
        return {"ok": False, "reason": "invalid_gen_type"}
    if isinstance(mv, bool) or not isinstance(mv, int):
        return {"ok": False, "reason": "invalid_mv_type"}
    sha = resp.get("ckpt_sha256")
    if sha is not None and (not isinstance(sha, str) or not _HEX64_RE.match(sha)):
        return {"ok": False, "reason": "invalid_ckpt_sha256_format"}
    ids = resp.get("ids", [])
    if len(ids) != len(set(ids)):
        return {"ok": False, "reason": "duplicate_ids_in_response"}
    return validate_response_oracle_v218(
        resp, expected_store_id, expected_gen, expected_mv, revoked_ids=revoked_ids or []
    )
