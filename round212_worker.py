#!/usr/bin/env python3
"""
round212_worker.py — Round 212 FROZEN worker (review commit e4f1405).
NEVER edit after Phase A runs so ALL Round 212 manifests share ONE SHA-256!

Fixes against independent native Windows review e4f1405:
  1. Coherent publication before successful reads (#1-#6):
     - `AuthBoundCompactCacheV212.query_coherent_snapshot_v212` refuses reads
       with `incomplete_publication_pending_intent` whenever SQLite
       `pending_ckpt_intents` is non-empty, AND verifies `db_ck_sha == ck_sha`
       and `meta["ckpt_version"] == db_gen` under the unified lock.
     - `recover_and_reconcile_v212` recovers verified pending intents,
       marks corresponding proposals committed, and clears the intent table;
       second call is an idempotent no-op; unrelated corruption fails closed.
  2. Cached-norm FP64 interior ordering (#12):
     - `rerank_cached_norms_v212` checks BOTH top-k membership separation
       (`min_top_lo > max_other_hi`) AND internal adjacent ordering separation
       (`s32[a] - s32[b] > E[a] + E[b]`) for every pair `(a, b)` in `top_sorted`.
     - Eliminates the `[0,1,2,3,...]` vs `[0,1,3,2,...]` interior-swap counterexample!
  3. Stricter response schema validation (#9):
     - `validate_response_schema_v212` enforces `^[0-9a-f]{64}$` `ckpt_sha256`,
       exact keys, strict non-neg ints (no bool/float), disjoint channels,
       and exact `len(revs) == len(comb)`.
"""
from __future__ import annotations

import io
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from round201_worker import _is_strict_nonneg_int
from round211_worker import (  # noqa: F401
    AuthBoundCompactCacheV210,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    sqlite_ro_uri_v205,
    unified_staged_worker_v211,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
    weak_lock_table_size_v202,
    write_sidecar_atomic_v206,
    write_sidecar_v207,
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FP32_U = 2.0 ** -24


def validate_response_schema_v212(resp: Any, allow_error: bool = False) -> Dict[str, Any]:
    """Strict schema check including 64-hex digest & exact non-bool integer types."""
    base = validate_response_schema_v208(resp, allow_error=allow_error)
    if not base["ok"]:
        return base
    sha = resp["ckpt_sha256"]
    if not allow_error:
        if not isinstance(sha, str) or _SHA256_RE.match(sha) is None:
            return {"ok": False, "reason": "invalid_ckpt_sha256_format"}
        if not resp["actual_store_id"].strip() or not resp["inner_store_id"].strip():
            return {"ok": False, "reason": "blank_store_id"}
        if resp["reason"] is not None:
            return {"ok": False, "reason": "unexpected_reason_on_served"}
    elif resp["reason"] is None and (not isinstance(sha, str) or _SHA256_RE.match(sha) is None):
        return {"ok": False, "reason": "invalid_ckpt_sha256_format"}
    return {"ok": True}


def recover_and_reconcile_v212(stg_p: str | Path, ck_p: str | Path, lock_timeout_s: float = 2.0) -> Dict[str, Any]:
    """Recover verified pending checkpoint intents & ensure sidecar/SQLite coherence."""
    stg_path = Path(stg_p)
    ck_path = Path(ck_p)
    meta_p = Path(str(ck_path) + ".meta.json")
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget

    with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
        actual_sha = _file_sha256(ck_path)
        conn = sqlite3.connect(str(stg_path))
        try:
            smeta = _read_store_meta_rw(conn)
            intents = conn.execute("SELECT id, op_id, next_ver, next_sha FROM pending_ckpt_intents ORDER BY id ASC").fetchall()
            if intents:
                for iid, op_id, next_ver, next_sha in intents:
                    if str(next_sha) == actual_sha:
                        payload = {
                            "ckpt_version": int(next_ver),
                            "ckpt_sha256": actual_sha,
                            "store_id": str(smeta.get("store_id", "")),
                            "session_id": str(smeta.get("session_id", "")),
                        }
                        write_sidecar_atomic_v206(ck_path, payload, deadline=deadline)
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(int(next_ver)),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("UPDATE proposals SET status='committed' WHERE prop_id=?", (str(op_id),))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=?", (iid,))
                        conn.commit()
                        return {"ok": True, "recovered": True, "ckpt_version": int(next_ver), "op_id": str(op_id)}
                return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}

            if meta_p.exists():
                cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                if _is_valid_meta_schema_v206(cur_m) and cur_m["ckpt_sha256"] == actual_sha:
                    return {"ok": True, "recovered": False, "idempotent_noop": True, "ckpt_version": int(cur_m["ckpt_version"])}
            return {"ok": False, "reason": "unrelated_checkpoint_corruption", "mutated": False}
        finally:
            conn.close()


class AuthBoundCompactCacheV212(AuthBoundCompactCacheV210):
    """Refuses reads whenever publication is incomplete (`pending_ckpt_intents` non-empty)."""

    def query_coherent_snapshot_v212(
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
                # Block reads if ANY pending checkpoint intent remains unresolved!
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
            raw_bytes = ck_path.read_bytes()
            import hashlib
            ck_sha = hashlib.sha256(raw_bytes).hexdigest()
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            if not _is_valid_meta_schema_v206(meta) or meta["ckpt_sha256"] != ck_sha:
                return _err("ckpt_digest_mismatch", sid=db_store_id, sha=ck_sha)
            if db_ck_sha and db_ck_sha != ck_sha:
                return _err("ckpt_digest_mismatch", sid=db_store_id, sha=ck_sha)
            if db_store_id != expected_store_id or db_session_id != session_id:
                return _err("cross_store_checkpoint_mismatch", sid=db_store_id, sha=ck_sha)
            if int(meta["ckpt_version"]) != db_gen or int(expected_gen) != db_gen:
                return _err("generation_mismatch", sid=db_store_id, sha=ck_sha)

        return self.query_atomic_snapshot_v210(
            ck_p, stg_p, qv, session_id, k_act, k_dor,
            expected_store_id, expected_gen, expected_mv,
            expected_ckpt_sha256=expected_ckpt_sha256,
            read_mode=read_mode,
            lock_timeout_s=lock_timeout_s,
        )


def rerank_cached_norms_v212(
    D32: np.ndarray,
    q32: np.ndarray,
    x_norms: np.ndarray,
    k: int = 10,
) -> Tuple[List[int], str, int]:
    """Cached-norm Higham bound checking BOTH membership AND interior ordering!"""
    n, d = int(D32.shape[0]), int(D32.shape[1])
    if n == 0 or k <= 0:
        return [], "empty", 0
    if n <= k:
        return argpart_fp64_tiesafe_v206(D32, q32, k=k), "fp64_full", n

    s32 = D32 @ q32
    du = d * _FP32_U
    gamma_d = du / (1.0 - du)
    E = gamma_d * float(np.linalg.norm(q32.astype(np.float64))) * x_norms
    lo = s32.astype(np.float64) - E
    hi = s32.astype(np.float64) + E

    top_idx = np.argpartition(s32, n - k)[n - k:]
    other_mask = np.ones(n, dtype=bool)
    other_mask[top_idx] = False
    min_top_lo = float(np.min(lo[top_idx]))
    max_other_hi = float(np.max(hi[other_mask]))
    top_sorted = sorted((int(i) for i in top_idx), key=lambda i: (-float(s32[i]), i))

    # Check BOTH boundary membership AND every interior adjacent pair!
    interior_ok = True
    for r in range(len(top_sorted) - 1):
        a, b = top_sorted[r], top_sorted[r + 1]
        if (float(s32[a]) - float(s32[b])) <= (float(E[a]) + float(E[b])):
            interior_ok = False
            break

    if min_top_lo > max_other_hi and interior_ok:
        return top_sorted, "fp32_certified", 0

    cand_idx = np.flatnonzero(hi >= min_top_lo)
    sub = argpart_fp64_tiesafe_v206(D32[cand_idx], q32, k=min(k, int(cand_idx.size)))
    return [int(cand_idx[i]) for i in sub], "fp64_cand", int(cand_idx.size)
