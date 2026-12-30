#!/usr/bin/env python3
"""
round226_worker.py — Round 226 FROZEN worker (#1 single-lock atomic reader).
NEVER edit after Phase A runs so ALL Round 226 manifests share ONE SHA-256!

Eliminates the outer-check / inner-`query_coherent_snapshot_v213` lock release
window completely:
  - `AuthBoundCompactCacheV226.query_single_lock_snapshot_v226` acquires
    `cross_process_and_local_lock_deadline_v206` EXACTLY ONCE and performs
    ALL checks inside that single critical section:
      1. `pending_ckpt_intents == 0` and `pending`/`pending_apply` == 0
      2. `store_id`, `session_id`, `ckpt_version`, `membership_version`
      3. Single-read `idx.npz` bytes -> SHA-256 check against SQLite & sidecar
      4. Live eligibility (revoked docs excluded) & membership channels
      5. Exact tie-safe score-merged ranking from the verified in-memory bytes
      6. Exact committed `revs` from the same SQLite read transaction
      7. Graceful `TimeoutError` -> normalized empty refusal (`lock_timeout`)
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from round190_worker import select_protected_score_merged_v190
from round201_worker import _is_strict_nonneg_int
from round213_worker import sqlite_ro_uri_v205
from round225_worker import (  # noqa: F401
    AuthBoundCompactCacheV223,
    _HEX64_RE,
    _check_strict_disk_and_mem_v222,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    unified_staged_worker_v225,
    update_eligibility_atomic_v166,
    validate_response_oracle_v225,
)


def _empty_refusal(reason: str, sid: str = "", sha: str = "") -> Dict[str, Any]:
    return {
        "actual_store_id": sid,
        "inner_store_id": sid,
        "ckpt_sha256": sha,
        "act": [],
        "dor": [],
        "comb": [],
        "gen": -1,
        "auth_rev": -1,
        "mv": -1,
        "revs": [],
        "reason": reason,
    }


class AuthBoundCompactCacheV226(AuthBoundCompactCacheV223):
    """#1 Single-lock atomic snapshot reader — ZERO lock release between checks & np.load."""

    def __init__(self) -> None:
        super().__init__()
        self.lock_acquire_count: int = 0

    def query_single_lock_snapshot_v226(
        self,
        ck_p: str | Path,
        stg_p: str | Path,
        qv: np.ndarray,
        session_id: str,
        k_act: int,
        k_dor: int,
        expected_store_id: str,
        expected_gen: Any,
        expected_mv: Any,
        expected_ckpt_sha256: Optional[str] = None,
        lock_timeout_s: float = 1.0,
    ) -> Dict[str, Any]:
        if not _is_strict_nonneg_int(expected_gen):
            return _empty_refusal("invalid_expected_gen")
        if not _is_strict_nonneg_int(expected_mv):
            return _empty_refusal("invalid_expected_mv")

        ck_path = Path(ck_p)
        stg_path = Path(stg_p)
        meta_p = Path(str(ck_path) + ".meta.json")
        budget = max(0.0, float(lock_timeout_s))
        deadline = time.monotonic() + budget

        try:
            with cross_process_and_local_lock_deadline_v206(ck_path, deadline=deadline, budget_ms=budget * 1000.0):
                self.lock_acquire_count += 1
                if not stg_path.exists() or not ck_path.exists() or not meta_p.exists():
                    return _empty_refusal("missing_store_checkpoint_or_meta")

                conn = sqlite3.connect(sqlite_ro_uri_v205(stg_path), uri=True)
                try:
                    conn.execute("BEGIN")
                    if int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0]) > 0:
                        return _empty_refusal("incomplete_publication_pending_intent")
                    if int(conn.execute("SELECT COUNT(*) FROM proposals WHERE status IN ('pending', 'pending_apply')").fetchone()[0]) > 0:
                        return _empty_refusal("incomplete_publication_pending_proposal")

                    smeta = _read_store_meta_rw(conn)
                    db_store_id = str(smeta.get("store_id", ""))
                    db_sess_id = str(smeta.get("session_id", ""))
                    db_gen = int(smeta.get("ckpt_version", -1))
                    db_sha = str(smeta.get("ckpt_sha256", ""))
                    if db_store_id != expected_store_id or db_sess_id != session_id:
                        return _empty_refusal("store_or_session_mismatch", sid=db_store_id)
                    if db_gen != int(expected_gen):
                        return _empty_refusal("generation_mismatch", sid=db_store_id, sha=db_sha)
                    if not _HEX64_RE.match(db_sha):
                        return _empty_refusal("missing_or_invalid_db_ckpt_sha256", sid=db_store_id)
                    if expected_ckpt_sha256 is not None and db_sha != expected_ckpt_sha256:
                        return _empty_refusal("ckpt_digest_mismatch", sid=db_store_id, sha=db_sha)

                    cur_m = json.loads(meta_p.read_text(encoding="utf-8"))
                    if (
                        not _is_valid_meta_schema_v206(cur_m)
                        or str(cur_m.get("ckpt_sha256", "")) != db_sha
                        or int(cur_m.get("ckpt_version", -1)) != db_gen
                        or str(cur_m.get("store_id", "")) != db_store_id
                        or str(cur_m.get("session_id", "")) != db_sess_id
                    ):
                        return _empty_refusal("sidecar_meta_mismatch", sid=db_store_id, sha=db_sha)

                    # Read checkpoint ONCE into memory and verify exact SHA-256 of loaded bytes
                    raw_ck = ck_path.read_bytes()
                    actual_sha = hashlib.sha256(raw_ck).hexdigest()
                    if actual_sha != db_sha:
                        return _empty_refusal("ckpt_digest_mismatch", sid=db_store_id, sha=actual_sha)

                    # Live eligibility & revoked set from SAME SQLite read transaction
                    revoked: Set[int] = set()
                    max_auth_rev = int(smeta.get("auth_rev", 0))
                    try:
                        for fid_r, elig_r, status_r in conn.execute(
                            "SELECT fact_id, eligible, status FROM row_eligibility WHERE session_id=?", (session_id,)
                        ).fetchall():
                            if int(elig_r) == 0 or str(status_r) == "revoked":
                                revoked.add(int(fid_r))
                    except sqlite3.OperationalError:
                        pass

                    # Membership snapshot from SAME SQLite read transaction
                    act_set: Set[int] = set()
                    dor_set: Set[int] = set()
                    cur_mv = -1
                    try:
                        mrow = conn.execute(
                            "SELECT membership_ver, active_json, dormant_json FROM channel_membership "
                            "WHERE store_id=? AND session_id=? ORDER BY membership_ver DESC LIMIT 1",
                            (db_store_id, db_sess_id),
                        ).fetchone()
                        if mrow is not None:
                            cur_mv = int(mrow[0])
                            act_set = {int(x) for x in json.loads(mrow[1])}
                            dor_set = {int(x) for x in json.loads(mrow[2])}
                    except sqlite3.OperationalError:
                        pass
                    if cur_mv != int(expected_mv):
                        return _empty_refusal("membership_version_mismatch", sid=db_store_id, sha=actual_sha)

                    # Exact committed fact revisions from SAME SQLite read transaction
                    fact_revs: Dict[int, int] = {}
                    for fid_c, trev_c in conn.execute(
                        "SELECT fact_id, MAX(target_rev) FROM proposals WHERE status='committed' GROUP BY fact_id"
                    ).fetchall():
                        fact_revs[int(fid_c)] = int(trev_c)
                    conn.execute("COMMIT")
                finally:
                    conn.close()

                with np.load(io.BytesIO(raw_ck)) as npz:
                    Y = np.asarray(npz["Y"], dtype=np.float64)
                n_docs = Y.shape[0]
                if not act_set and not dor_set:
                    act_set = set(range(n_docs))
                q64 = np.asarray(qv, dtype=np.float64)
                scores = Y @ q64

                act_elig = sorted(i for i in act_set if 0 <= i < n_docs and i not in revoked)
                dor_elig = sorted(i for i in dor_set if 0 <= i < n_docs and i not in revoked)
                act_elig.sort(key=lambda i: (-float(scores[i]), i))
                dor_elig.sort(key=lambda i: (-float(scores[i]), i))
                top_a = act_elig[: int(k_act)]
                top_d = dor_elig[: int(k_dor)]

                cands = top_a + top_d
                if cands:
                    c_sc = np.array([scores[i] for i in cands], dtype=np.float64)
                    c_am = np.array([True] * len(top_a) + [False] * len(top_d), dtype=bool)
                    p_keep = min(len(top_a), max(0, int(k_act)))
                    sel = select_protected_score_merged_v190(c_sc, c_am, p=p_keep, k=min(len(cands), int(k_act) + int(k_dor)))
                    comb = [int(cands[i]) for i in sel]
                else:
                    comb = []

                revs = [int(fact_revs.get(fid, 0)) for fid in comb]
                return {
                    "actual_store_id": db_store_id,
                    "inner_store_id": db_store_id,
                    "ckpt_sha256": actual_sha,
                    "act": top_a,
                    "dor": top_d,
                    "comb": comb,
                    "gen": db_gen,
                    "auth_rev": max_auth_rev,
                    "mv": cur_mv,
                    "revs": revs,
                    "reason": None,
                }
        except TimeoutError as exc:
            return _empty_refusal("lock_timeout")
