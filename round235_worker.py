#!/usr/bin/env python3
"""
round235_worker.py — Round 235 FROZEN worker (P0 fixes from review 6fb7264).
NEVER edit after Phase A runs so ALL Round 235 manifests share ONE SHA-256!

Closes the remaining P0 receipt defects from review 6fb7264:
  1. #1 Historical false receipts:
       On replay hit, verifies durable publication evidence inside SQLite:
       `proposals.status == 'committed'` AND `rec_ver <= cur_ver` AND exact
       agreement with `op_ledger_json` / `op_receipt_ledger_json` (when both
       exist). Never blesses unbacked or contradictory historical receipts.
  2. #2 Unified receipt ledger:
       Uses `op_ledger_json` as the single canonical receipt ledger (matching
       `recover_and_reconcile_v225`) and mirrors it atomically to
       `op_receipt_ledger_json` in the SAME SQLite transaction. Any divergence
       between the two keys is rejected (`receipt_ledger_divergence`).
  3. #4 Receipt migration / isolation (`reconcile_and_isolate_receipts_v235`):
       Preserves legitimate committed historical receipts while quarantining
       contradictory or unbacked entries into `quarantined_receipts_json`.
  Preserves Round 234 P0 fixes (#1 rejection propagation, #2 pre-mutation
  contiguity, #4 truthful timeout pending outcome), Round 233 `_LocalOSProxy`,
  and Round 232 strict scalar/channel `validate_response_oracle_v232`.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import round181_worker as _r181
from round210_worker import _op_digest, unified_staged_worker_v186
from round223_worker import record_op_generation_binding_v223
from round225_worker import _is_strict_nonneg_int, sqlite_ro_uri_v205
from round234_worker import (  # noqa: F401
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
    _select_global_id_tiesafe_v227,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    update_eligibility_atomic_v166,
    validate_response_oracle_v234,
)

if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]


def _verify_durable_receipt(conn: sqlite3.Connection, prop_id: str, rec: Dict[str, Any], cur_ver: int) -> Tuple[bool, str]:
    """#1 Verify receipt is backed by committed proposal and valid generation."""
    rec_ver = rec.get("ckpt_version")
    if not _is_strict_nonneg_int(rec_ver):
        return False, "unverified_historical_receipt_bad_version"
    if int(rec_ver) > cur_ver:
        return False, "historical_receipt_ahead_of_store"
    try:
        row = conn.execute("SELECT status FROM proposals WHERE prop_id=?", (prop_id,)).fetchone()
    except sqlite3.OperationalError:
        return False, "unverified_historical_receipt_no_proposals_table"
    if row is None or str(row[0]) != "committed":
        return False, "unverified_historical_receipt"
    return True, "ok"


def reconcile_and_isolate_receipts_v235(stg_p: Path | str) -> Dict[str, Any]:
    """#4 Migrate valid receipts into unified op_ledger_json and quarantine invalid ones."""
    p = Path(stg_p)
    conn = sqlite3.connect(str(p))
    try:
        sm = _read_store_meta_rw(conn)
        cur_ver = int(sm["ckpt_version"]) if "ckpt_version" in sm else 0
        led_a: Dict[str, Any] = json.loads(sm.get("op_ledger_json", "{}"))
        led_b: Dict[str, Any] = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        quarantined: Dict[str, Any] = json.loads(sm.get("quarantined_receipts_json", "{}"))
        unified: Dict[str, Any] = {}
        all_ids = sorted(set(led_a.keys()) | set(led_b.keys()))
        preserved = 0
        isolated = 0
        for pid in all_ids:
            ra, rb = led_a.get(pid), led_b.get(pid)
            if ra is not None and rb is not None and ra != rb:
                quarantined[pid] = {"reason": "receipt_ledger_divergence", "op_ledger": ra, "op_receipt_ledger": rb}
                isolated += 1
                continue
            cand = ra if ra is not None else rb
            ok_ev, reason = _verify_durable_receipt(conn, pid, cand, cur_ver)
            if not ok_ev:
                quarantined[pid] = {"reason": reason, "entry": cand}
                isolated += 1
                continue
            unified[pid] = cand
            preserved += 1
        blob = json.dumps(unified, sort_keys=True)
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (blob,))
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (blob,))
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('quarantined_receipts_json', ?)", (json.dumps(quarantined, sort_keys=True),))
        conn.commit()
        return {"ok": True, "preserved": preserved, "quarantined": isolated, "unified_count": len(unified)}
    finally:
        conn.close()


def unified_staged_worker_v235(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    replace_fn: Optional[Callable[[Any, Any], None]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#1/#2/#3/#4 Unified canonical receipt ledger + verified replay + P0 guards."""
    stg_p = Path(args[1])
    ck_p = Path(args[3])
    session_id = str(args[5])
    prop_id = str(args[6])
    meta_p = Path(str(ck_p) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    raw_replace = replace_fn if replace_fn is not None else _ORIG_OS_REPLACE

    if ckpt_version is not None and not _is_strict_nonneg_int(ckpt_version):
        return {"ok": False, "reason": "invalid_ckpt_version", "committed": False, "mutated": False, "outcome": "unchanged"}

    op_sha = _op_digest(args, kwargs)
    lock_cm = cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0)
    try:
        lock_cm.__enter__()
    except TimeoutError as exc:
        return {"ok": False, "reason": "lock_timeout", "error": str(exc), "committed": False, "mutated": False, "outcome": "unchanged"}

    try:
        smeta: Dict[str, str] = {}
        led_a: Dict[str, Any] = {}
        led_b: Dict[str, Any] = {}
        cur_ver = 0
        if stg_p.exists():
            conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                smeta = _read_store_meta_rw(conn)
                cur_ver = int(smeta["ckpt_version"]) if "ckpt_version" in smeta else 0
                led_a = json.loads(smeta.get("op_ledger_json", "{}"))
                led_b = json.loads(smeta.get("op_receipt_ledger_json", "{}"))
                has_a = prop_id in led_a
                has_b = prop_id in led_b
                if has_a or has_b:
                    if has_a and has_b and led_a[prop_id] != led_b[prop_id]:
                        return {"ok": False, "reason": "receipt_ledger_divergence", "committed": False, "mutated": False, "outcome": "unchanged"}
                    rec = led_a[prop_id] if has_a else led_b[prop_id]
                    if str(rec.get("op_sha")) != op_sha:
                        return {"ok": False, "reason": "idempotency_conflict", "committed": False, "mutated": False, "outcome": "unchanged"}
                    ok_ev, ev_reason = _verify_durable_receipt(conn, prop_id, rec, cur_ver)
                    if not ok_ev:
                        return {"ok": False, "reason": ev_reason, "committed": False, "mutated": False, "outcome": "unchanged"}
                    return {
                        "ok": True,
                        "reason": "idempotent_replay",
                        "ckpt_version": int(rec["ckpt_version"]),
                        "ckpt_sha256": str(rec["ckpt_sha256"]),
                        "committed": True,
                        "mutated": False,
                        "outcome": "committed",
                    }
            finally:
                conn.close()

        store_id = str(smeta.get("store_id", ""))
        sess_id_db = str(smeta.get("session_id", session_id))
        expected_next_ver = cur_ver + 1
        if ckpt_version is not None and int(ckpt_version) != expected_next_ver:
            return {
                "ok": False,
                "reason": "non_contiguous_ckpt_version",
                "current_version": cur_ver,
                "requested_version": int(ckpt_version),
                "expected_version": expected_next_ver,
                "committed": False,
                "mutated": False,
                "outcome": "unchanged",
            }
        new_ver = expected_next_ver
        ck_abs = os.path.abspath(str(ck_p))
        binding_state: Dict[str, Any] = {"recorded": False, "error": None}
        wrote_pending_meta = False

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
                wrote_pending_meta = True
            finally:
                conn_p.close()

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
                    raw_replace(src, dst)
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

        handlers = _get_thread_handlers()
        prev_handler = handlers.get(ck_abs)
        handlers[ck_abs] = _bound_replace
        try:
            out = unified_staged_worker_v186(*args, **kwargs)
        except RuntimeError:
            if binding_state["error"] is not None:
                _clear_pending_op_digest(stg_p, prop_id)
                return {
                    **binding_state["error"],
                    "committed": False,
                    "mutated": bool(binding_state["recorded"]),
                    "outcome": "pending" if binding_state["recorded"] else "unchanged",
                }
            raise
        except PermissionError as exc:
            mut = bool(binding_state["recorded"] or wrote_pending_meta)
            return {
                "ok": False,
                "reason": "ckpt_replace_permission_timeout",
                "error": str(exc),
                "committed": False,
                "mutated": mut,
                "outcome": "pending" if mut else "unchanged",
            }
        finally:
            if prev_handler is None:
                handlers.pop(ck_abs, None)
            else:
                handlers[ck_abs] = prev_handler

        inner_decision = out.get("decision") if isinstance(out, dict) else None
        if inner_decision != "accept":
            _clear_pending_op_digest(stg_p, prop_id)
            return {"ok": False, "reason": str(inner_decision or "inner_rejected"), "committed": False, "mutated": False, "outcome": "unchanged", "inner": out}

        conn_chk = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            smeta_after = _read_store_meta_rw(conn_chk)
        finally:
            conn_chk.close()
        db_ver_after = int(smeta_after["ckpt_version"]) if "ckpt_version" in smeta_after else -1
        if db_ver_after != new_ver:
            _clear_pending_op_digest(stg_p, prop_id)
            return {"ok": False, "reason": "staged_not_committed", "db_version": db_ver_after, "expected_version": new_ver, "committed": False, "mutated": False, "outcome": "unchanged", "inner": out}

        actual_sha = _file_sha256(ck_p)
        if not binding_state["recorded"]:
            record_op_generation_binding_v223(stg_p, prop_id, op_sha, new_ver, actual_sha, store_id, sess_id_db, cur_ver)

        # #2 Write BOTH canonical op_ledger_json AND mirror op_receipt_ledger_json atomically!
        conn_w = sqlite3.connect(str(stg_p))
        try:
            smeta_w = _read_store_meta_rw(conn_w)
            pend_ops_w: Dict[str, str] = json.loads(smeta_w.get("pending_op_digests_json", "{}"))
            pend_ops_w.pop(prop_id, None)
            unified: Dict[str, Any] = json.loads(smeta_w.get("op_ledger_json", "{}"))
            unified[prop_id] = {"op_sha": op_sha, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
            blob = json.dumps(unified, sort_keys=True)
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(new_ver),))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops_w, sort_keys=True),))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (blob,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (blob,))
            conn_w.commit()
        finally:
            conn_w.close()

        meta_obj = {"store_id": store_id, "session_id": sess_id_db, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
        tmp_meta = Path(str(meta_p) + f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp_meta.write_text(json.dumps(meta_obj, sort_keys=True))
        _ORIG_OS_REPLACE(tmp_meta, meta_p)
        return {"ok": True, "reason": None, "ckpt_version": new_ver, "ckpt_sha256": actual_sha, "committed": True, "mutated": True, "outcome": "committed", "inner": out}
    finally:
        lock_cm.__exit__(None, None, None)


validate_response_oracle_v235 = validate_response_oracle_v234
