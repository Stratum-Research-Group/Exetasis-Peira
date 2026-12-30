#!/usr/bin/env python3
"""
round228_worker.py — Round 228 FROZEN worker (P0 fixes #1–#5 from review 15621fa).
NEVER edit after Phase A runs so ALL Round 228 manifests share ONE SHA-256!

Fixes all 5 P0 critical correctness findings from independent Windows review 15621fa:
  1. #1 Conflicting idempotency protection:
        - `unified_staged_worker_v228` NEVER flips `idempotency_conflict` to `ok=True`!
        - Reconciling `prop_id in ledger` strictly requires `ev["op_sha"] == op_sha`;
          mismatched payloads/facts/revisions/sessions ALWAYS return
          `ok=False, reason="idempotency_conflict", committed=False, mutated=False, outcome="unchanged"`.
  2. #2 Transactional outcome classification (`unchanged` | `pending` | `committed` | `indeterminate`).
  3. #3 Independent `auth_rev` validation (`validate_response_oracle_v228`):
        - Rejects `auth_rev=999` or any non-int/bool `auth_rev`.
  4. #4 Complete membership integrity validation inside single-lock reader:
        - Strict non-bool ints, uniqueness within each channel, disjointness
          between active & dormant channels, range `[0, n_docs)`, preserving
          exact empty-membership behavior (`[]` -> `comb=[]`).
  5. #5 Distinct `fixed_quota` (e.g. 7+3) and `protected_global_fill` policies
        with exact global-ID tie resolution `(-score, global_doc_id)`.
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
from round210_worker import _op_digest
from round213_worker import sqlite_ro_uri_v205
from round225_worker import _HEX64_RE
from round227_worker import (  # noqa: F401
    AuthBoundCompactCacheV227,
    _empty_refusal,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _select_global_id_tiesafe_v227,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    unified_staged_worker_v225,
    update_eligibility_atomic_v166,
    validate_response_oracle_v227,
)


def select_fixed_quota_tiesafe_v228(
    scores: np.ndarray,
    top_a: List[int],
    top_d: List[int],
    q_act: int,
    q_dor: int,
) -> List[int]:
    """#5 Distinct fixed-quota policy (e.g. 7 active + 3 dormant), global-ID tie-safe."""
    a_sel = sorted(top_a, key=lambda g: (-float(scores[g]), int(g)))[: max(0, int(q_act))]
    d_sel = sorted(top_d, key=lambda g: (-float(scores[g]), int(g)))[: max(0, int(q_dor))]
    chosen = sorted(set(a_sel) | set(d_sel), key=lambda g: (-float(scores[g]), int(g)))
    return chosen


def unified_staged_worker_v228(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#1/#2 Never acknowledge conflicting idempotency retries as ok=True/mutated=True."""
    stg_p = Path(args[1])
    prop_id = str(args[6])
    op_sha = _op_digest(args, kwargs)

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

    # #1 CRITICAL: idempotency_conflict is ALWAYS a truthful refusal (zero mutation!).
    if res.get("reason") == "idempotency_conflict":
        return {
            **res,
            "ok": False,
            "committed": False,
            "mutated": False,
            "outcome": "unchanged",
        }

    # #2 Reconcile durable SQLite state safely (match exact op_sha before claiming committed!)
    if stg_p.exists():
        try:
            c1 = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                sm1 = _read_store_meta_rw(c1)
                post_ver = int(sm1["ckpt_version"]) if "ckpt_version" in sm1 else None
                ledger1 = json.loads(sm1.get("op_ledger_json", "{}"))
                n_int = int(c1.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
                n_pend = int(
                    c1.execute(
                        "SELECT COUNT(*) FROM proposals WHERE prop_id=? AND status IN ('pending','pending_apply')",
                        (prop_id,),
                    ).fetchone()[0]
                )
            finally:
                c1.close()
            if prop_id in ledger1:
                ev = ledger1[prop_id]
                if str(ev.get("op_sha", "")) == op_sha:
                    return {
                        **res,
                        "ok": True,
                        "committed": True,
                        "mutated": True,
                        "outcome": "committed",
                        "ckpt_version": int(ev["ckpt_version"]),
                        "ckpt_sha256": str(ev["ckpt_sha256"]),
                    }
                return {
                    "ok": False,
                    "reason": "idempotency_conflict",
                    "committed": False,
                    "mutated": False,
                    "outcome": "unchanged",
                }
            if pre_ver is not None and post_ver != pre_ver:
                return {**res, "mutated": True, "outcome": "indeterminate"}
            if n_int > 0 or n_pend > 0:
                return {**res, "mutated": True, "outcome": "pending"}
        except Exception:
            pass
    res.setdefault("outcome", "unchanged")
    return res


class AuthBoundCompactCacheV228(AuthBoundCompactCacheV227):
    """#4 Complete membership integrity (strict ints, unique, disjoint, range-checked)."""

    def query_single_lock_snapshot_v228(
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
        policy: str = "protected",
        p_protect: Optional[int] = None,
        lock_timeout_s: float = 1.0,
    ) -> Dict[str, Any]:
        if not _is_strict_nonneg_int(expected_gen):
            return _empty_refusal("invalid_expected_gen")
        if not _is_strict_nonneg_int(expected_mv):
            return _empty_refusal("invalid_expected_mv")
        if policy not in ("protected", "fixed_quota"):
            return _empty_refusal("invalid_policy")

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

                    # #4 STRICT membership integrity validation
                    act_list = json.loads(mrow[1])
                    dor_list = json.loads(mrow[2])
                    if not isinstance(act_list, list) or not isinstance(dor_list, list):
                        return _empty_refusal("invalid_membership_schema", sid=db_store_id, sha=actual_sha)
                    for x in act_list + dor_list:
                        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                            return _empty_refusal("invalid_membership_member_id", sid=db_store_id, sha=actual_sha)
                    act_set: Set[int] = set(act_list)
                    dor_set: Set[int] = set(dor_list)
                    if len(act_set) != len(act_list) or len(dor_set) != len(dor_list):
                        return _empty_refusal("duplicate_membership_id", sid=db_store_id, sha=actual_sha)
                    if act_set & dor_set:
                        return _empty_refusal("overlapping_channel_membership", sid=db_store_id, sha=actual_sha)

                    fact_revs: Dict[int, int] = {}
                    for fid_c, trev_c in conn.execute(
                        "SELECT fact_id, MAX(target_rev) FROM proposals WHERE status='committed' GROUP BY fact_id"
                    ).fetchall():
                        fact_revs[int(fid_c)] = int(trev_c)
                    conn.execute("COMMIT")
                finally:
                    conn.close()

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
                if any(i >= n_docs for i in (act_set | dor_set)):
                    return _empty_refusal("membership_id_out_of_range", sid=db_store_id, sha=actual_sha)

                q64 = np.asarray(qv, dtype=np.float64)
                scores = Y @ q64

                act_elig = sorted(i for i in act_set if i not in revoked)
                dor_elig = sorted(i for i in dor_set if i not in revoked)
                act_elig.sort(key=lambda i: (-float(scores[i]), int(i)))
                dor_elig.sort(key=lambda i: (-float(scores[i]), int(i)))
                top_a = act_elig[: max(0, int(k_act))]
                top_d = dor_elig[: max(0, int(k_dor))]

                if policy == "fixed_quota":
                    comb = select_fixed_quota_tiesafe_v228(scores, top_a, top_d, int(k_act), int(k_dor))
                else:
                    p_keep = int(k_act) if p_protect is None else int(p_protect)
                    comb = _select_global_id_tiesafe_v227(scores, top_a, top_d, p_keep, max(0, int(k_act) + int(k_dor)))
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


def validate_response_oracle_v228(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    revoked_ids: Optional[List[int]] = None,
    expected_ckpt_sha256: Optional[str] = None,
    expected_comb: Optional[List[int]] = None,
    expected_revs: Optional[List[int]] = None,
    expected_auth_rev: Optional[int] = None,
) -> Dict[str, Any]:
    """#3 Rejects auth_rev=999 or any non-int/bool auth_rev + full independent checks."""
    base = validate_response_oracle_v227(
        resp,
        expected_store_id,
        expected_gen,
        expected_mv,
        revoked_ids=revoked_ids or [],
        expected_ckpt_sha256=expected_ckpt_sha256,
        expected_comb=expected_comb,
        expected_revs=expected_revs,
    )
    if not base.get("ok"):
        return base
    arev = resp.get("auth_rev")
    if isinstance(arev, bool) or not isinstance(arev, int) or arev < 0:
        return {"ok": False, "reason": "invalid_auth_rev_type"}
    if expected_auth_rev is not None and arev != int(expected_auth_rev):
        return {"ok": False, "reason": "expected_auth_rev_mismatch", "actual": arev, "expected": int(expected_auth_rev)}
    return {"ok": True}
