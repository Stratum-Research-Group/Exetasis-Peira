#!/usr/bin/env python3
"""
round233_worker.py — Round 233 FROZEN worker (closes #4 from review c23b277).
NEVER edit after Phase A runs so ALL Round 233 manifests share ONE SHA-256!

Eliminates ALL mutation of process-wide `os.replace`:
  - Uses a module-local `_OSProxy` installed ONLY in `round181_worker.os`
    with a `threading.local()` per-path handler map.
  - Process-wide `os.replace` stays identical to `_ORIG_OS_REPLACE`
    100% of the time, continuously, even under 2/8/32 simultaneous stores.
  - Re-exports all verified Round 232 strict scalar/channel validation
    and single-lock/single-txn primitives.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import round181_worker as _r181
from round210_worker import _op_digest, unified_staged_worker_v186
from round223_worker import record_op_generation_binding_v223
from round225_worker import _is_strict_nonneg_int, sqlite_ro_uri_v205
from round232_worker import (  # noqa: F401
    AuthBoundCompactCacheV230,
    _HEX64_RE,
    _empty_refusal,
    _file_sha256,
    _is_strict_nonneg_int_list,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _select_global_id_tiesafe_v227,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    update_eligibility_atomic_v166,
    validate_response_oracle_v232,
)

_ORIG_OS_REPLACE = os.replace
_TLS = threading.local()


def _get_thread_handlers() -> Dict[str, Callable[[Any, Any], None]]:
    h = getattr(_TLS, "handlers", None)
    if h is None:
        h = {}
        _TLS.handlers = h
    return h


class _LocalOSProxy:
    """Module-local os proxy for round181_worker — NEVER mutates global os.replace."""

    def __init__(self, real_os: Any) -> None:
        self._real_os = real_os

    def replace(self, src: Any, dst: Any) -> None:
        key = self._real_os.path.abspath(self._real_os.fspath(dst))
        handler = _get_thread_handlers().get(key)
        if handler is not None:
            handler(src, dst)
            return
        _ORIG_OS_REPLACE(src, dst)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real_os, name)


# Install proxy ONLY inside round181_worker's namespace — global os.replace is untouched.
if not isinstance(_r181.os, _LocalOSProxy):
    _r181.os = _LocalOSProxy(os)  # type: ignore[assignment]


def unified_staged_worker_v233(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    replace_fn: Optional[Callable[[Any, Any], None]] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#4 Zero global os.replace mutation; per-thread operation-local replace handler."""
    stg_p = Path(args[1])
    ck_p = Path(args[3])
    session_id = str(args[5])
    prop_id = str(args[6])
    meta_p = Path(str(ck_p) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    raw_replace = replace_fn if replace_fn is not None else _ORIG_OS_REPLACE

    if ckpt_version is not None and not _is_strict_nonneg_int(ckpt_version):
        return {"ok": False, "reason": "invalid_ckpt_version", "committed": False, "mutated": False}

    op_sha = _op_digest(args, kwargs)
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
        cur_ver = int(smeta["ckpt_version"]) if "ckpt_version" in smeta else 0
        store_id = str(smeta.get("store_id", ""))
        sess_id_db = str(smeta.get("session_id", session_id))
        ledger: Dict[str, Any] = json.loads(smeta.get("op_receipt_ledger_json", "{}"))
        if prop_id in ledger:
            rec = ledger[prop_id]
            if str(rec.get("op_sha")) != op_sha:
                return {"ok": False, "reason": "idempotency_conflict", "committed": False, "mutated": False}
            return {
                "ok": True,
                "reason": "idempotent_replay",
                "ckpt_version": int(rec["ckpt_version"]),
                "ckpt_sha256": str(rec["ckpt_sha256"]),
                "committed": True,
                "mutated": False,
            }

        new_ver = int(ckpt_version) if ckpt_version is not None else cur_ver + 1
        ck_abs = os.path.abspath(str(ck_p))
        binding_state: Dict[str, Any] = {"recorded": False, "error": None}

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
                return {**binding_state["error"], "committed": False, "mutated": False}
            raise
        except PermissionError as exc:
            return {"ok": False, "reason": "ckpt_replace_permission_timeout", "error": str(exc), "committed": False, "mutated": False}
        finally:
            if prev_handler is None:
                handlers.pop(ck_abs, None)
            else:
                handlers[ck_abs] = prev_handler

        actual_sha = _file_sha256(ck_p)
        if not binding_state["recorded"]:
            record_op_generation_binding_v223(
                stg_p, prop_id, op_sha, new_ver, actual_sha, store_id, sess_id_db, cur_ver
            )

        conn_w = sqlite3.connect(str(stg_p))
        try:
            smeta_w = _read_store_meta_rw(conn_w)
            pend_ops_w: Dict[str, str] = json.loads(smeta_w.get("pending_op_digests_json", "{}"))
            pend_ops_w.pop(prop_id, None)
            ledger[prop_id] = {"op_sha": op_sha, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(new_ver),))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps(pend_ops_w, sort_keys=True),))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
            conn_w.commit()
        finally:
            conn_w.close()

        meta_obj = {
            "store_id": store_id,
            "session_id": sess_id_db,
            "ckpt_version": new_ver,
            "ckpt_sha256": actual_sha,
        }
        tmp_meta = Path(str(meta_p) + f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp_meta.write_text(json.dumps(meta_obj, sort_keys=True))
        _ORIG_OS_REPLACE(tmp_meta, meta_p)
        return {
            "ok": True,
            "reason": None,
            "ckpt_version": new_ver,
            "ckpt_sha256": actual_sha,
            "committed": True,
            "mutated": True,
            "inner": out,
        }
    finally:
        lock_cm.__exit__(None, None, None)


validate_response_oracle_v233 = validate_response_oracle_v232
