#!/usr/bin/env python3
"""
round230_worker.py — Round 230 FROZEN worker (P0 fixes #1–#5 from review b23edc5).
NEVER edit after Phase A runs so ALL Round 230 manifests share ONE SHA-256!

Fixes ALL four response-validator deficiencies plus #4 & #5 from review b23edc5:
  1. #1 Strict document-ID & revision validation BEFORE any set conversion:
        - Rejects bool (`True`/`False`), float (`1.0`/`2.5`), negative, string,
          or `None` elements in `act`, `dor`, `comb`, AND `revs`.
        - Enforces `len(revs) == len(comb)`.
  2. #2 Independent channel reconstruction:
        - Enforces strict disjointness `not (set(act) & set(dor))` (rejects overlap!).
        - Enforces exact `expected_act` and `expected_dor` (rejects swapped channels!).
  3. #3 Genuine independent oracle `validate_response_oracle_v230`.
  4. #4 Single-transaction outcome reconciliation (`unified_staged_worker_v230`):
        - Reads `store_meta`, `op_ledger_json`, `pending_ckpt_intents`, and
          `proposals` inside ONE `BEGIN`...`COMMIT` SQLite read transaction.
        - Returns `outcome="indeterminate"` whenever durable state cannot be read.
  5. #5 Persisted membership digest verification (`AuthBoundCompactCacheV230`):
        - Verifies `channel_membership.digest == _membership_digest_v179(act_set, dor_set)`
          inside the authoritative read transaction (preserves empty membership).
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

from round179_worker import _membership_digest_v179
from round201_worker import _is_strict_nonneg_int
from round210_worker import _op_digest
from round213_worker import sqlite_ro_uri_v205
from round225_worker import _HEX64_RE
from round229_worker import (  # noqa: F401
    AuthBoundCompactCacheV229,
    _empty_refusal,
    _file_sha256,
    _is_valid_meta_schema_v206,
    _read_store_meta_rw,
    _select_global_id_tiesafe_v227,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v225,
    update_eligibility_atomic_v166,
)


def _is_strict_nonneg_int_list(xs: Any) -> bool:
    if not isinstance(xs, list):
        return False
    for x in xs:
        if isinstance(x, bool) or not isinstance(x, int) or x < 0:
            return False
    return True


def unified_staged_worker_v230(
    *args: Any,
    lock_timeout_s: float = 2.0,
    ckpt_version: Optional[int] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """#4 Single-transaction outcome reconciliation + exact op_id pending ownership."""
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

    if res.get("reason") in (
        "idempotency_conflict",
        "immutable_generation_binding_conflict",
        "op_already_bound_to_other_generation",
        "non_contiguous_pred_gen",
    ):
        return {
            **res,
            "ok": False,
            "committed": False,
            "mutated": False,
            "outcome": "unchanged",
        }

    # #4 ONE consistent read transaction for ledger, intents, proposals, and generation
    if stg_p.exists():
        try:
            c1 = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
            try:
                c1.execute("BEGIN")
                sm1 = _read_store_meta_rw(c1)
                post_ver = int(sm1["ckpt_version"]) if "ckpt_version" in sm1 else None
                ledger1 = json.loads(sm1.get("op_ledger_json", "{}"))
                n_int_op = int(
                    c1.execute("SELECT COUNT(*) FROM pending_ckpt_intents WHERE op_id=?", (prop_id,)).fetchone()[0]
                )
                n_pend_op = int(
                    c1.execute(
                        "SELECT COUNT(*) FROM proposals WHERE prop_id=? AND status IN ('pending','pending_apply')",
                        (prop_id,),
                    ).fetchone()[0]
                )
                c1.execute("COMMIT")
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
            if n_int_op > 0 or n_pend_op > 0:
                return {**res, "mutated": True, "outcome": "pending"}
        except Exception:
            return {**res, "mutated": True, "outcome": "indeterminate"}
    return {**res, "mutated": False, "committed": False, "outcome": "unchanged"}


class AuthBoundCompactCacheV230(AuthBoundCompactCacheV229):
    """#5 Verifies persisted `channel_membership.digest` inside single read transaction."""

    def query_single_lock_snapshot_v230(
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
                            "SELECT membership_ver, active_json, dormant_json, digest FROM channel_membership "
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

                    try:
                        act_list = json.loads(mrow[1])
                        dor_list = json.loads(mrow[2])
                    except Exception:
                        return _empty_refusal("invalid_membership_schema", sid=db_store_id, sha=actual_sha)
                    if not _is_strict_nonneg_int_list(act_list) or not _is_strict_nonneg_int_list(dor_list):
                        return _empty_refusal("invalid_membership_member_id", sid=db_store_id, sha=actual_sha)
                    act_set: Set[int] = set(act_list)
                    dor_set: Set[int] = set(dor_list)
                    if len(act_set) != len(act_list) or len(dor_set) != len(dor_list):
                        return _empty_refusal("duplicate_membership_id", sid=db_store_id, sha=actual_sha)
                    if act_set & dor_set:
                        return _empty_refusal("overlapping_channel_membership", sid=db_store_id, sha=actual_sha)

                    # #5 VERIFY persisted canonical membership digest!
                    stored_dig = str(mrow[3]) if mrow[3] is not None else ""
                    expected_dig = _membership_digest_v179(act_set, dor_set)
                    if not stored_dig or stored_dig != expected_dig:
                        return _empty_refusal("membership_digest_mismatch", sid=db_store_id, sha=actual_sha)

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

                k_total = max(0, int(k_act) + int(k_dor))
                if policy == "fixed_quota":
                    top_a = act_elig[: max(0, int(k_act))]
                    top_d = dor_elig[: max(0, int(k_dor))]
                    comb = select_fixed_quota_tiesafe_v228(scores, top_a, top_d, int(k_act), int(k_dor))
                else:
                    p_keep = int(k_act) if p_protect is None else int(p_protect)
                    pool_a = act_elig[:k_total]
                    pool_d = dor_elig[:k_total]
                    top_a = pool_a
                    top_d = pool_d
                    comb = _select_global_id_tiesafe_v227(scores, pool_a, pool_d, p_keep, k_total)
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


def validate_response_oracle_v230(
    resp: Dict[str, Any],
    expected_store_id: str,
    expected_gen: int,
    expected_mv: int,
    expected_auth_rev: int,
    expected_ckpt_sha256: str,
    expected_comb: List[int],
    expected_revs: List[int],
    expected_act: Optional[List[int]] = None,
    expected_dor: Optional[List[int]] = None,
    revoked_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """#1/#2/#3 Complete strict validator (rejects bool/float IDs & revs, swapped & overlapping channels)."""
    req_keys = {"actual_store_id", "inner_store_id", "ckpt_sha256", "act", "dor", "comb", "gen", "auth_rev", "mv", "revs", "reason"}
    if not isinstance(resp, dict) or set(resp.keys()) != req_keys:
        return {"ok": False, "reason": "schema_key_mismatch"}
    if resp.get("reason") is not None:
        return {"ok": False, "reason": str(resp.get("reason"))}
    for k_i, exp_i in (("gen", expected_gen), ("mv", expected_mv), ("auth_rev", expected_auth_rev)):
        v = resp.get(k_i)
        if isinstance(v, bool) or not isinstance(v, int) or v != int(exp_i):
            return {"ok": False, "reason": f"expected_{k_i}_mismatch"}
    if resp.get("actual_store_id") != expected_store_id or resp.get("inner_store_id") != expected_store_id:
        return {"ok": False, "reason": "store_id_mismatch"}
    sha = resp.get("ckpt_sha256")
    if not isinstance(sha, str) or not _HEX64_RE.match(sha) or sha != expected_ckpt_sha256:
        return {"ok": False, "reason": "expected_ckpt_sha256_mismatch"}

    act, dor, comb, revs = resp["act"], resp["dor"], resp["comb"], resp["revs"]
    # #1 Strict non-bool, non-float, non-neg integer checks BEFORE any set() conversion!
    if not _is_strict_nonneg_int_list(act):
        return {"ok": False, "reason": "invalid_act_id_type"}
    if not _is_strict_nonneg_int_list(dor):
        return {"ok": False, "reason": "invalid_dor_id_type"}
    if not _is_strict_nonneg_int_list(comb):
        return {"ok": False, "reason": "invalid_comb_id_type"}
    if not _is_strict_nonneg_int_list(revs):
        return {"ok": False, "reason": "invalid_rev_type"}
    if len(revs) != len(comb):
        return {"ok": False, "reason": "revs_len_mismatch"}

    act_s, dor_s, comb_s = set(act), set(dor), set(comb)
    if len(act_s) != len(act) or len(dor_s) != len(dor) or len(comb_s) != len(comb):
        return {"ok": False, "reason": "duplicate_ids"}
    # #2 Reject overlapping channels!
    if act_s & dor_s:
        return {"ok": False, "reason": "overlapping_channels"}
    if not comb_s.issubset(act_s | dor_s):
        return {"ok": False, "reason": "comb_not_subset_of_channels"}

    rev_set = set(revoked_ids or [])
    if (comb_s | act_s | dor_s) & rev_set:
        return {"ok": False, "reason": "revoked_id_disclosed"}
    # #2 Reject swapped / mismatched channels!
    if expected_act is not None and act != list(expected_act):
        return {"ok": False, "reason": "expected_act_mismatch"}
    if expected_dor is not None and dor != list(expected_dor):
        return {"ok": False, "reason": "expected_dor_mismatch"}
    if comb != list(expected_comb):
        return {"ok": False, "reason": "expected_comb_order_mismatch"}
    if revs != list(expected_revs):
        return {"ok": False, "reason": "expected_revs_mismatch"}
    return {"ok": True}
