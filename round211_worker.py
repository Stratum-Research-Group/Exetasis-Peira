#!/usr/bin/env python3
"""
round211_worker.py — Round 211 FROZEN worker.
Fixes the real Round 210 Phase B `#9` defect:
  - In `unified_staged_worker_v210`, when `unified_staged_worker_v186` returned
    `{'decision': 'awaiting_evidence', 'stages': 0}` (no commit!), v210 still
    unconditionally wrote `.meta.json` at `new_ver` (causing `db_ver=1` vs
    `meta_ver=2`!).
  - `unified_staged_worker_v211` checks `db_ver_after` inside the lock
    IMMEDIATELY after `unified_staged_worker_v186`. If `db_ver_after != new_ver`
    (or `out.get("decision") == "awaiting_evidence"`), it does NOT advance
    `.meta.json` and does NOT record `op_ledger_json` — returning
    `{"ok": False, "reason": "staged_not_committed", "db_ver": db_ver_after,
    "mutated": False}`.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Optional

from round201_worker import _is_strict_nonneg_int
from round210_worker import (  # noqa: F401
    AuthBoundCompactCacheV210,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _op_digest,
    _read_store_meta_rw,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_pending_intent_v210,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    rerank_uncertainty_bound_v208,
    sqlite_ro_uri_v205,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_accounting_v206,
    validate_request_specific_v194,
    validate_response_schema_v208,
    weak_lock_table_size_v202,
    write_sidecar_atomic_v206,
    write_sidecar_v207,
)


def unified_staged_worker_v211(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Only advances sidecar `.meta.json` when SQLite `ckpt_version` actually commits."""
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

    with cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0):
        smeta: Dict[str, str] = {}
        if stg_p.exists():
            conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                smeta = _read_store_meta_rw(conn)
            finally:
                conn.close()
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

        out = unified_staged_worker_v186(*args, **kwargs)
        # Round 211 guard: verify SQLite actually committed `new_ver` BEFORE advancing sidecar!
        conn_chk = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            smeta_after = _read_store_meta_rw(conn_chk)
        finally:
            conn_chk.close()
        db_ver_after = int(smeta_after["ckpt_version"]) if "ckpt_version" in smeta_after else -1
        if db_ver_after != new_ver:
            return {
                "ok": False,
                "reason": "staged_not_committed",
                "decision": str(out.get("decision", "")) if isinstance(out, dict) else "",
                "db_version": db_ver_after,
                "expected_version": new_ver,
                "mutated": False,
            }

        actual_sha = _file_sha256(ck_p)
        conn_w = sqlite3.connect(str(stg_p))
        try:
            smeta_w = _read_store_meta_rw(conn_w)
            store_id = str(smeta_w.get("store_id", ""))
            sess_id = str(smeta_w.get("session_id", session_id))
            ledger[prop_id] = {"op_sha": op_sha, "ckpt_version": new_ver, "ckpt_sha256": actual_sha}
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
            conn_w.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
            conn_w.commit()
        finally:
            conn_w.close()

        payload = {
            "ckpt_version": new_ver,
            "ckpt_sha256": actual_sha,
            "store_id": store_id,
            "session_id": sess_id,
        }
        write_sidecar_atomic_v206(ck_p, payload, deadline=deadline)
        return {"ok": True, "ckpt_version": new_ver, "ckpt_sha256": actual_sha, "store_id": store_id, "session_id": sess_id, "staged_out": out, "mutated": True}
