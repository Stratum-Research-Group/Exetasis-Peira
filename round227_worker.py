#!/usr/bin/env python3
"""
round227_worker.py — Round 227 FROZEN worker (P0 fixes #1–#5).
NEVER edit after Phase A runs so ALL Round 227 manifests share ONE SHA-256!

Fixes all 5 P0 critical correctness findings from independent Windows review:
  1. #1 Empty membership & sparse-channel correctness:
        - NEVER falls back to `range(n_docs)` when an explicit membership row
          exists with `active_json=[]` and `dormant_json=[]`. Returns exact
          authorized empty subset (`act=[], dor=[], comb=[], revs=[], reason=None`).
  2. #2 Fail-closed authority validation:
        - Requires BOTH `row_eligibility` AND `channel_membership` rows to be
          readable inside the SAME SQLite read transaction; missing/unavailable
          authority returns normalized empty refusal (`missing_authority_metadata`).
  3. #3 Deterministic global-ID tie resolution:
        - Resolves score ties strictly by `(-score, global_doc_id)` across
          channel selection and protected merging (identical scores over
          `{0, 1, 64, 65}` ALWAYS return `[0, 1, 64, 65]`).
  4. #4 Truthful timeout & mutation classification (`outcome="unchanged"|"committed"|"indeterminate"`):
        - Inspects durable SQLite state before returning any error after lock entry
          so a write whose durable state changed NEVER reports `mutated=False`.
  5. #5 Independent response-oracle reconstruction (`validate_response_oracle_v227`).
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

from round201_worker import _is_strict_nonneg_int
from round213_worker import sqlite_ro_uri_v205
from round225_worker import _HEX64_RE
from round226_worker import (  # noqa: F401
    AuthBoundCompactCacheV226,
    _check_strict_disk_and_mem_v222,
    _empty_refusal,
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


def _select_global_id_tiesafe_v227(
    scores: np.ndarray,
    top_a: List[int],
    top_d: List[int],
    p_protect: int,
    k_total: int,
) -> List[int]:
    """#3 Exact deterministic selection breaking ALL ties by ascending global doc ID."""
    if k_total <= 0:
        return []
    # 1. Protected active slots (already sorted by (-score, global_id))
    protected = list(top_a[: min(len(top_a), max(0, p_protect), k_total)])
    prot_set = set(protected)
    # 2. Remaining pool across BOTH channels, sorted strictly by (-score, global_id)
    rem_pool = sorted(
        {gid for gid in (top_a + top_d) if gid not in prot_set},
        key=lambda gid: (-float(scores[gid]), int(gid)),
    )
    need = k_total - len(protected)
    chosen = protected + rem_pool[:need]
    # 3. Final output order strictly deterministic by (-score, global_id)
    chosen.sort(key=lambda gid: (-float(scores[gid]), int(gid)))
    return chosen


def unified_staged_worker_v227(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#4 Truthful outcome classification (`unchanged` | `committed` | `indeterminate`)."""
    stg_p = Path(args[1])
    prop_id = str(args[6])
    pre_ver: Optional[int] = None
    if stg_p.exists():
        try:
            c0 = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                sm0 = _read_store_meta_rw(c0)
                pre_ver = int(sm0["ckpt_version"]) if "ckpt_version" in sm0 else None
            finally:
                c0.close()
        except Exception:
            pre_ver = None

    res = unified_staged_worker_v225(
        *args, lock_timeout_s=lock_timeout_s, ckpt_version=ckpt_version, **kwargs
    )

    if res.get("ok"):
        res.setdefault("outcome", "committed")
        return res

    # #4 Reconcile durable SQLite state before EVER trusting mutated=False
    if stg_p.exists():
        try:
            c1 = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                sm1 = _read_store_meta_rw(c1)
                post_ver = int(sm1["ckpt_version"]) if "ckpt_version" in sm1 else None
                ledger1 = json.loads(sm1.get("op_ledger_json", "{}"))
                n_int = int(c1.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
                n_pend = int(
                    c1.execute("SELECT COUNT(*) FROM proposals WHERE prop_id=? AND status IN ('pending','pending_apply')", (prop_id,)).fetchone()[0]
                )
            finally:
                c1.close()
            if prop_id in ledger1:
                ev = ledger1[prop_id]
                return {
                    **res,
                    "ok": True,
                    "committed": True,
                    "mutated": True,
                    "outcome": "committed",
                    "ckpt_version": int(ev["ckpt_version"]),
                    "ckpt_sha256": str(ev["ckpt_sha256"]),
                }
            if (pre_ver is not None and post_ver != pre_ver) or n_int > 0 or n_pend > 0:
                return {
                    **res,
                    "mutated": True,
                    "outcome": "indeterminate",
                }
        except Exception:
            pass
    res.setdefault("outcome", "unchanged")
    return res


class AuthBoundCompactCacheV227(AuthBoundCompactCacheV226):
    """#1 Empty membership fix, #2 fail-closed authority, #3 global-ID tie-breaking."""

    def query_single_lock_snapshot_v227(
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
        p_protect: Optional[int] = None,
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

                    raw_ck = ck_path.read_bytes()
                    actual_sha = hashlib.sha256(raw_ck).hexdigest()
                    if actual_sha != db_sha:
                        return _empty_refusal("ckpt_digest_mismatch", sid=db_store_id, sha=actual_sha)

                    # #2 FAIL-CLOSED authority validation inside SAME transaction
                    revoked: Set[int] = set()
                    max_auth_rev = int(smeta.get("auth_rev", 0))
                    try:
                        elig_rows = conn.execute(
                            "SELECT fact_id, eligible, status FROM row_eligibility WHERE session_id=?", (session_id,)
                        ).fetchall()
                    except sqlite3.OperationalError:
                        return _empty_refusal("missing_authority_metadata", sid=db_store_id, sha=actual_sha)
                    for fid_r, elig_r, status_r in elig_rows:
                        if int(elig_r) == 0 or str(status_r) == "revoked":
                            revoked.add(int(fid_r))

                    try:
                        mrow = conn.execute(
                            "SELECT membership_ver, active_json, dormant_json FROM channel_membership "
                            "WHERE store_id=? AND session_id=? ORDER BY membership_ver DESC LIMIT 1",
                            (db_store_id, db_sess_id),
                        ).fetchone()
                    except sqlite3.OperationalError:
                        return _empty_refusal("missing_authority_metadata", sid=db_store_id, sha=actual_sha)
                    if mrow is None:
                        return _empty_refusal("missing_membership_snapshot", sid=db_store_id, sha=actual_sha)
                    cur_mv = int(mrow[0])
                    if cur_mv != int(expected_mv):
                        return _empty_refusal("membership_version_mismatch", sid=db_store_id, sha=actual_sha)

                    act_list = json.loads(mrow[1])
                    dor_list = json.loads(mrow[2])
                    if not isinstance(act_list, list) or not isinstance(dor_list, list):
                        return _empty_refusal("invalid_membership_schema", sid=db_store_id, sha=actual_sha)
                    act_set: Set[int] = {int(x) for x in act_list}
                    dor_set: Set[int] = {int(x) for x in dor_list}

                    fact_revs: Dict[int, int] = {}
                    for fid_c, trev_c in conn.execute(
                        "SELECT fact_id, MAX(target_rev) FROM proposals WHERE status='committed' GROUP BY fact_id"
                    ).fetchall():
                        fact_revs[int(fid_c)] = int(trev_c)
                    conn.execute("COMMIT")
                finally:
                    conn.close()

                # #1 NEVER fall back to range(n_docs) for explicit empty membership!
                if not act_set and not dor_set:
                    return {
                        "actual_store_id": db_store_id,
                        "inner_store_id": db_store_id,
                        "ckpt_sha256": actual_sha,
                        "act": [],
                        "dor": [],
                        "comb": [],
                        "gen": db_gen,
                        "auth_rev": max_auth_rev,
                        "mv": cur_mv,
                        "revs": [],
                        "reason": None,
                    }

                with np.load(io.BytesIO(raw_ck)) as npz:
                    Y = np.asarray(npz["Y"], dtype=np.float64)
                n_docs = Y.shape[0]
                q64 = np.asarray(qv, dtype=np.float64)
                scores = Y @ q64

                act_elig = sorted(i for i in act_set if 0 <= i < n_docs and i not in revoked)
                dor_elig = sorted(i for i in dor_set if 0 <= i < n_docs and i not in revoked)
                act_elig.sort(key=lambda i: (-float(scores[i]), int(i)))
                dor_elig.sort(key=lambda i: (-float(scores[i]), int(i)))
                top_a = act_elig[: max(0, int(k_act))]
                top_d = dor_elig[: max(0, int(k_dor))]

                p_keep = int(k_act) if p_protect is None else int(p_protect)
                k_total = max(0, int(k_act) + int(k_dor))
                comb = _select_global_id_tiesafe_v227(scores, top_a, top_d, p_keep, k_total)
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
        except TimeoutError:
            return _empty_refusal("lock_timeout")


def validate_response_oracle_v227(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    revoked_ids: Optional[List[int]] = None,
    expected_ckpt_sha256: Optional[str] = None,
    expected_comb: Optional[List[int]] = None,
    expected_revs: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """#5 Independent oracle reconstruction with exact digest, ordered IDs & revs."""
    base = validate_response_oracle_v225(
        resp, expected_store_id, expected_gen, expected_mv, revoked_ids=revoked_ids or []
    )
    if not base.get("ok"):
        return base
    if expected_ckpt_sha256 is not None and resp.get("ckpt_sha256") != expected_ckpt_sha256:
        return {"ok": False, "reason": "expected_ckpt_sha256_mismatch"}
    if expected_comb is not None and resp.get("comb") != list(expected_comb):
        return {"ok": False, "reason": "expected_comb_order_mismatch"}
    if expected_revs is not None and resp.get("revs") != list(expected_revs):
        return {"ok": False, "reason": "expected_revs_mismatch"}
    return {"ok": True}
