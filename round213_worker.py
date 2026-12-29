#!/usr/bin/env python3
"""
round213_worker.py — Round 213 FROZEN worker (review commit 7fc0924).
NEVER edit after Phase A runs so ALL Round 213 manifests share ONE SHA-256!

Fixes against independent native Windows review 7fc0924:
  1. Mandatory authoritative SQLite digest validation (#8):
     - `AuthBoundCompactCacheV213.query_coherent_snapshot_v213` removes the
       optional `if db_ck_sha` guard: a missing, empty, non-64-hex, or
       mismatched `store_meta.ckpt_sha256` ALWAYS fails closed with
       `missing_or_mismatched_db_ckpt_sha256` (`comb=[]`).
  2. Complete pending-intent, replay-ledger & journal reconstruction (#2-#6):
     - `recover_and_reconcile_v213` inside the unified lock:
       * Reconciles verified `pending_ckpt_intents` matching disk `actual_sha`.
       * Writes `.meta.json` atomically (`ckpt_version`, `ckpt_sha256`, `store_id`, `session_id`).
       * Updates `store_meta` (`ckpt_version`, `ckpt_sha256`).
       * Marks `proposals.status = 'committed'` for `op_id`.
       * Records `op_id` in `store_meta.op_ledger_json` (closing the missing
         replay-ledger entry across `before_ckpt_meta`, `after_idx_save`, and
         `after_journal`!).
       * Reconstructs any missing version entry in the optional JSON journal
         file (`journal_p`), keeping strictly sorted unique integer versions.
       * Deletes the resolved `pending_ckpt_intents` row.
     - Also reconciles any uncommitted `proposals` row referenced by an
       existing `store_meta.last_op_id` when `pending_ckpt_intents` is empty
       (`after_journal` recovery).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round212_worker import (  # noqa: F401
    AuthBoundCompactCacheV212,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    rerank_cached_norms_v212,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    sqlite_ro_uri_v205,
    unified_staged_worker_v211,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
    weak_lock_table_size_v202,
    write_sidecar_atomic_v206,
    write_sidecar_v207,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _reconstruct_journal(journal_p: Optional[Path], version: int) -> Optional[List[int]]:
    if journal_p is None:
        return None
    if journal_p.exists():
        data = json.loads(journal_p.read_text(encoding="utf-8"))
        vers = [int(x) for x in data] if isinstance(data, list) else []
    else:
        vers = []
    if version not in vers:
        vers.append(int(version))
        vers = sorted(set(vers))
        journal_p.write_text(json.dumps(vers) + "\n", encoding="utf-8")
    return vers


def recover_and_reconcile_v213(
    stg_p: str | Path,
    ck_p: str | Path,
    journal_p: Optional[str | Path] = None,
    lock_timeout_s: float = 2.0,
) -> Dict[str, Any]:
    """Complete intent, proposal, replay-ledger, sidecar, and journal recovery."""
    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    j_path = Path(journal_p) if journal_p is not None else None
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
        actual_sha = _file_sha256(ck_path)
        conn = sqlite3.connect(str(stg_path))
        try:
            smeta = _read_store_meta_rw(conn)
            ledger: Dict[str, Dict[str, Any]] = json.loads(smeta.get("op_ledger_json", "{}"))
            intents = conn.execute(
                "SELECT id, op_id, next_ver, next_sha FROM pending_ckpt_intents ORDER BY id ASC"
            ).fetchall()
            if intents:
                for iid, op_id, next_ver, next_sha in intents:
                    if str(next_sha) == actual_sha:
                        ver_i = int(next_ver)
                        op_s = str(op_id)
                        payload = {
                            "ckpt_version": ver_i,
                            "ckpt_sha256": actual_sha,
                            "store_id": str(smeta.get("store_id", "")),
                            "session_id": str(smeta.get("session_id", "")),
                        }
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        op_sha = _canonical_sha({"op_id": op_s, "ver": ver_i, "sha": actual_sha})
                        ledger[op_s] = {"op_sha": op_sha, "ckpt_version": ver_i, "ckpt_sha256": actual_sha}
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(ver_i),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (op_s,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        conn.commit()
                        j_vers = _reconstruct_journal(j_path, ver_i)
                        return {
                            "ok": True,
                            "recovered": True,
                            "ckpt_version": ver_i,
                            "op_id": op_s,
                            "ledger_has_op": op_s in ledger,
                            "journal": j_vers,
                        }
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}

            # No pending intents: verify sidecar matches disk & reconcile missing ledger/journal
            if meta_p.exists():
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                if _is_valid_meta_schema_v206(cur_m) and cur_m["ckpt_sha256"] == actual_sha:
                    cur_v = int(cur_m["ckpt_version"])
                    changed = False
                    last_op = smeta.get("last_op_id", "")
                    if last_op and last_op not in ledger:
                        op_sha = _canonical_sha({"op_id": last_op, "ver": cur_v, "sha": actual_sha})
                        ledger[last_op] = {"op_sha": op_sha, "ckpt_version": cur_v, "ckpt_sha256": actual_sha}
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(ledger, sort_keys=True),))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (last_op,))
                        changed = True
                    if changed:
                        conn.commit()
                    j_vers = _reconstruct_journal(j_path, cur_v)
                    return {
                        "ok": True,
                        "recovered": changed,
                        "idempotent_noop": not changed,
                        "ckpt_version": cur_v,
                        "journal": j_vers,
                    }
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()


class AuthBoundCompactCacheV213(AuthBoundCompactCacheV212):
    """Mandatory non-empty 64-hex SQLite `ckpt_sha256` validation (#8)."""

    def query_coherent_snapshot_v213(
        self,
        ck_p: str,
        stg_p: str,
        qv: np.ndarray,
        session_id: str,
        k_act: int,
        k_dor: int,
        expected_store_id: str,
        expected_gen: Any,
        expected_mv: Any,
        expected_ckpt_sha256: Optional[str] = None,
        read_mode: str = "current",
        lock_timeout_s: float = 1.0,
    ) -> Dict[str, Any]:
        def _err(reason: str, sid: str = "", sha: str = "") -> Dict[str, Any]:
            return {
                "actual_store_id": sid, "inner_store_id": sid, "ckpt_sha256": sha,
                "act": [], "dor": [], "comb": [], "gen": -1, "auth_rev": -1, "mv": -1, "revs": [],
                "reason": reason,
            }

        if not _is_strict_nonneg_int(expected_gen):
            return _err("invalid_expected_gen")
        if not _is_strict_nonneg_int(expected_mv):
            return _err("invalid_expected_mv")
        if read_mode not in ("current", "historical"):
            return _err("invalid_read_mode")

        ck_path = Path(ck_p)
        meta_p = Path(str(ck_path) + ".meta.json")
        budget = max(0.0, float(lock_timeout_s))
        deadline = time.monotonic() + budget

        with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
            conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                conn.execute("BEGIN")
                n_pend = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
                if n_pend > 0:
                    conn.execute("COMMIT")
                    return _err("incomplete_publication_pending_intent")
                smeta = _read_store_meta_rw(conn)
                db_store_id = str(smeta.get("store_id", ""))
                db_session_id = str(smeta.get("session_id", ""))
                db_gen = int(smeta.get("ckpt_version", -1))
                db_ck_sha = str(smeta.get("ckpt_sha256", ""))
                conn.execute("COMMIT")
            finally:
                conn.close()

            if not ck_path.exists() or not meta_p.exists():
                return _err("missing_checkpoint_or_meta", sid=db_store_id)
            ck_sha = hashlib.sha256(ck_path.read_bytes()).hexdigest()
            # #8 MANDATORY non-empty 64-hex SQLite ckpt_sha256 binding!
            if not db_ck_sha or _SHA256_RE.match(db_ck_sha) is None or db_ck_sha != ck_sha:
                return _err("missing_or_mismatched_db_ckpt_sha256", sid=db_store_id, sha=ck_sha)

        return self.query_coherent_snapshot_v212(
            ck_p, stg_p, qv, session_id, k_act, k_dor,
            expected_store_id, expected_gen, expected_mv,
            expected_ckpt_sha256=expected_ckpt_sha256,
            read_mode=read_mode,
            lock_timeout_s=lock_timeout_s,
        )
