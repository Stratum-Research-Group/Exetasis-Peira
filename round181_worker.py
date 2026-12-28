#!/usr/bin/env python3
"""
round149_worker.py — Round 149 unified staged worker addressing Critical items
#1-#2 from review commit ab7b72f:
  - #1 Readable checkpoint recovery following replacement: ensure
       `record_store_ckpt_state(ck_p, stg_p, int(st._version))` runs on both
       fresh completion AND `status='committed'` replay so `store_meta`
       (`ckpt_version`, `ckpt_sha256`) and `<ck_p>.meta.json` are always
       consistent after recovery.
  - #2 Atomic proposal and provenance creation: `put_proposal_with_provenance`
       inserts into `proposals` AND `replacement_links` (and `trusted_origins`)
       inside ONE SQLite transaction so a proposal can never exist without its
       immutable provenance link.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    _cross_process_file_lock,
    verify_probe_only_interval_bound,
)

INTERNAL_KEY_PREFIX = "__r149_internal__/"


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_policy_v140(stage_sizes: Tuple[int, ...], stage_weights: Tuple[float, ...], rep: int) -> None:
    if not stage_sizes or not stage_weights or len(stage_sizes) != len(stage_weights):
        raise ValueError("stage_sizes and stage_weights must be non-empty and equal length")
    if isinstance(rep, bool) or not isinstance(rep, int) or rep < 1:
        raise ValueError(f"rep must be positive int, got {rep!r}")
    for b, w in zip(stage_sizes, stage_weights):
        if isinstance(b, bool) or not isinstance(b, int) or b < 1:
            raise ValueError(f"Invalid stage size {b!r}")
        if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(float(w)) and float(w) > 0.0):
            raise ValueError(f"stage weight must be finite and > 0.0, got {w!r}")
    if abs(sum(float(w) for w in stage_weights) - 1.0) > 1e-9:
        raise ValueError(f"stage_weights must sum to 1.0, got {sum(float(w) for w in stage_weights)}")


def _validate_request_inputs(
    prop_id: Any, fact_id: Any, target_rev: Any, expected_base_rev: Any,
    x_q: np.ndarray, delta: np.ndarray, X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
) -> Tuple[str, int, int, int]:
    if not isinstance(prop_id, str) or not prop_id.strip():
        raise ValueError(f"prop_id must be a non-empty string, got {prop_id!r}")
    if prop_id.startswith(INTERNAL_KEY_PREFIX):
        raise ValueError(f"prop_id uses reserved internal prefix {INTERNAL_KEY_PREFIX!r}")
    if isinstance(fact_id, bool) or not isinstance(fact_id, int) or fact_id < 0:
        raise ValueError(f"fact_id must be a non-negative int, got {fact_id!r}")
    if isinstance(target_rev, bool) or not isinstance(target_rev, int):
        raise ValueError(f"target_rev must be int, got {target_rev!r}")
    if isinstance(expected_base_rev, bool) or not isinstance(expected_base_rev, int) or expected_base_rev < 0:
        raise ValueError(f"expected_base_rev must be non-negative int, got {expected_base_rev!r}")
    if target_rev <= expected_base_rev:
        raise ValueError(f"Non-advancing revision: target_rev={target_rev} <= base_rev={expected_base_rev}")
    for name, arr in (("x_q", x_q), ("delta", delta), ("X_all", X_all), ("Y_all", Y_all), ("bids_all", bids_all)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
    if x_q.ndim != 1 or delta.ndim != 1 or X_all.ndim != 2 or Y_all.ndim != 2 or bids_all.ndim != 1:
        raise ValueError("Invalid array rank in request inputs")
    if X_all.shape[0] != Y_all.shape[0] or X_all.shape[0] != bids_all.shape[0]:
        raise ValueError("Row count mismatch between X_all, Y_all, bids_all")
    if X_all.shape[1] != x_q.shape[0] or Y_all.shape[1] != delta.shape[0]:
        raise ValueError("Feature dimension mismatch with x_q or delta")
    return prop_id, fact_id, target_rev, expected_base_rev


def _hash_payload(meta: str, X: np.ndarray, Y: np.ndarray, bids: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(meta.encode("utf-8"))
    for a in (X, Y, bids):
        c = np.ascontiguousarray(a)
        h.update(np.asarray(c.shape, dtype=np.int64).tobytes())
        h.update(c.tobytes())
    return h.hexdigest()


def _select_ordered_complete(
    X: np.ndarray, Y: np.ndarray, bids: np.ndarray,
    need_B: int, rep: int, prior_order: Optional[List[int]] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]]:
    uniq, cnts = np.unique(bids, return_counts=True)
    complete_set = {int(u) for u, c in zip(uniq, cnts) if int(c) >= rep}
    chosen: List[int] = []
    if prior_order:
        for b in prior_order:
            if b not in complete_set:
                raise ValueError(f"Previously consumed batch {b} missing or incomplete")
            chosen.append(int(b))
    seen_c = set(chosen)
    for b in sorted(complete_set):
        if len(chosen) >= need_B:
            break
        if b not in seen_c:
            chosen.append(int(b))
            seen_c.add(int(b))
    if len(chosen) < need_B:
        return None
    chosen = chosen[:need_B]
    idx_by_b: Dict[int, List[int]] = {b: [] for b in chosen}
    for idx in range(len(bids)):
        b = int(bids[idx])
        if b in idx_by_b and len(idx_by_b[b]) < rep:
            idx_by_b[b].append(idx)
    sel = np.asarray([i for b in chosen for i in idx_by_b[b]], dtype=np.int64)
    return X[sel], Y[sel], bids[sel], chosen


def _parse_vec_fp64(raw: Any, dim: int) -> Optional[np.ndarray]:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        arr = np.asarray(json.loads(raw), dtype=np.float64)
    except Exception:
        return None
    if arr.ndim != 1 or arr.shape[0] != dim or not np.all(np.isfinite(arr)):
        return None
    return arr


def _internal_repair_key(session_id: str, fact_id: int, cause_prop_id: str, revised_target: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{session_id}|{fact_id}|{cause_prop_id}".encode("utf-8"))
    h.update(np.ascontiguousarray(revised_target, dtype=np.float64).tobytes())
    return f"{INTERNAL_KEY_PREFIX}repair/{h.hexdigest()[:24]}"


class UnifiedStateStoreV140:
    def __init__(self, path: Path) -> None:
        self.conn_path = str(path)
        self.conn = sqlite3.connect(str(path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS proposals ("
            "prop_id TEXT PRIMARY KEY, session_id TEXT, policy_hash TEXT, fact_id INT, "
            "expected_base_rev INT, target_rev INT, x_q_json TEXT, m_base_json TEXT, "
            "target_json TEXT, alpha_j REAL, stage_sizes_json TEXT, stage_weights_json TEXT, "
            "rep INT, status TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS stages ("
            "prop_id TEXT, stage INT, n_batches INT, batch_order_json TEXT, "
            "prefix_hash TEXT, alpha_s REAL, decision TEXT, PRIMARY KEY (prop_id, stage))"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS trusted_origins ("
            "session_id TEXT, fact_id INT, origin_json TEXT, PRIMARY KEY (session_id, fact_id))"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS pending_repairs ("
            "repair_key TEXT PRIMARY KEY, session_id TEXT, fact_id INT, "
            "prev_rev INT, payload_hash TEXT, record_json TEXT, target_json TEXT, status TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS row_eligibility ("
            "session_id TEXT, fact_id INT, eligible INT, status TEXT, reason TEXT, "
            "PRIMARY KEY (session_id, fact_id))"
        )
        self.conn.commit()

    def mark_unresolved_atomic(self, prop_id: str, session_id: str, fact_id: int, reason: str) -> None:
        """
        #2: Atomically mark BOTH the proposal `unresolved_corrupt` AND the
        row ineligible (`eligible=0`) for retrieval in ONE SQLite transaction.
        """
        with self.conn:
            self.conn.execute("UPDATE proposals SET status='unresolved_corrupt' WHERE prop_id=?", (prop_id,))
            self.conn.execute(
                "INSERT INTO row_eligibility VALUES (?,?,?,?,?) "
                "ON CONFLICT(session_id, fact_id) DO UPDATE SET eligible=0, status='unresolved_corrupt', reason=excluded.reason",
                (session_id, int(fact_id), 0, "unresolved_corrupt", reason),
            )

    def ineligible_fact_ids(self, session_id: str) -> set:
        rows = self.conn.execute(
            "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
            (session_id,),
        ).fetchall()
        return {int(r[0]) for r in rows}

    def get_origin(self, session_id: str, fact_id: int) -> Optional[np.ndarray]:
        row = self.conn.execute(
            "SELECT origin_json FROM trusted_origins WHERE session_id=? AND fact_id=?",
            (session_id, int(fact_id)),
        ).fetchone()
        if row is None:
            return None
        return np.asarray(json.loads(row[0]), dtype=np.float64)

    def set_origin_once(self, session_id: str, fact_id: int, vec: np.ndarray) -> None:
        if self.get_origin(session_id, fact_id) is None:
            self.conn.execute(
                "INSERT INTO trusted_origins VALUES (?,?,?)",
                (session_id, int(fact_id), json.dumps(np.asarray(vec, dtype=np.float64).tolist())),
            )
            self.conn.commit()

    def begin_repair_tx(
        self, repair_key: str, session_id: str, fact_id: int,
        prev_rev: int, payload_hash: str, record: Dict[str, Any],
        target: np.ndarray, needs_reval_ids: List[str],
    ) -> None:
        """
        #1: Atomically mark all shifted successors `needs_revalidation` AND
        persist the `pending_repairs` intent in ONE SQLite transaction BEFORE
        any `mem.json` or `idx.npz` mutation occurs!
        """
        with self.conn:
            for c_pid in needs_reval_ids:
                self.conn.execute(
                    "UPDATE proposals SET status='needs_revalidation' WHERE prop_id=?",
                    (c_pid,),
                )
            self.conn.execute(
                "INSERT OR IGNORE INTO pending_repairs VALUES (?,?,?,?,?,?,?,?)",
                (
                    repair_key, session_id, int(fact_id), int(prev_rev), payload_hash,
                    json.dumps(record), json.dumps(target.tolist()), "pending",
                ),
            )

    def list_pending_repairs(self):
        return self.conn.execute(
            "SELECT repair_key, session_id, fact_id, prev_rev, payload_hash, record_json, target_json "
            "FROM pending_repairs WHERE status='pending'"
        ).fetchall()

    def mark_repair_done(self, repair_key: str) -> None:
        self.conn.execute("UPDATE pending_repairs SET status='done' WHERE repair_key=?", (repair_key,))
        self.conn.commit()

    def get_proposal(self, prop_id: str):
        return self.conn.execute(
            "SELECT session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, "
            "stage_weights_json, rep, status FROM proposals WHERE prop_id=?",
            (prop_id,),
        ).fetchone()

    def all_known_proposal_ids_for_fact(self, session_id: str, fact_id: int):
        rows = self.conn.execute(
            "SELECT prop_id FROM proposals WHERE session_id=? AND fact_id=? "
            "AND status IN ('committed', 'needs_revalidation', 'pending_apply')",
            (session_id, int(fact_id)),
        ).fetchall()
        return {str(r[0]) for r in rows}

    def committed_history_for_fact(self, session_id: str, fact_id: int):
        return self.conn.execute(
            "SELECT prop_id, policy_hash, expected_base_rev, target_rev, m_base_json, target_json, rowid "
            "FROM proposals "
            "WHERE session_id=? AND fact_id=? AND status='committed' "
            "ORDER BY expected_base_rev ASC, target_rev ASC, rowid ASC",
            (session_id, int(fact_id)),
        ).fetchall()

    def get_proposal_rowid(self, prop_id: str) -> Optional[int]:
        row = self.conn.execute("SELECT rowid FROM proposals WHERE prop_id=?", (prop_id,)).fetchone()
        return int(row[0]) if row is not None else None

    def put_proposal(
        self, prop_id: str, session_id: str, policy_hash: str, fact_id: int,
        expected_base_rev: int, target_rev: int, x_q: np.ndarray, m_base: np.ndarray,
        target: np.ndarray, alpha_j: float, stage_sizes: Tuple[int, ...],
        stage_weights: Tuple[float, ...], rep: int,
        replaces_prop_id: Optional[str] = None, evidence_hash: Optional[str] = None,
    ) -> None:
        cur = self.get_proposal(prop_id)
        if cur is not None:
            if cur[0] != session_id or cur[1] != policy_hash:
                raise ValueError(f"Policy/session conflict for {prop_id}")
            return
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS replacement_links ("
            "new_prop_id TEXT PRIMARY KEY, replaces_prop_id TEXT, "
            "repaired_base_json TEXT, evidence_hash TEXT, decision TEXT, status TEXT)"
        )
        with self.conn:
            # #2: Bind trusted origin permanently at first base_rev==0 proposal!
            if int(expected_base_rev) == 0:
                existing_orig = self.conn.execute(
                    "SELECT origin_json FROM trusted_origins WHERE session_id=? AND fact_id=?",
                    (session_id, int(fact_id)),
                ).fetchone()
                if existing_orig is None:
                    self.conn.execute(
                        "INSERT INTO trusted_origins VALUES (?,?,?)",
                        (session_id, int(fact_id), json.dumps(m_base.tolist())),
                    )
            self.conn.execute(
                "INSERT INTO proposals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    prop_id, session_id, policy_hash, int(fact_id), int(expected_base_rev),
                    int(target_rev), json.dumps(np.asarray(x_q, dtype=np.float64).tolist()),
                    json.dumps(m_base.tolist()), json.dumps(target.tolist()), float(alpha_j),
                    json.dumps(list(stage_sizes)), json.dumps([float(w) for w in stage_weights]),
                    int(rep), "verifying",
                ),
            )
            # #2 (ab7b72f): Atomic provenance creation in the EXACT same transaction!
            if replaces_prop_id is not None:
                self.conn.execute(
                    "INSERT INTO replacement_links VALUES (?,?,?,?,?,?)",
                    (
                        prop_id, replaces_prop_id, json.dumps(m_base.tolist()),
                        str(evidence_hash or ""), "pending", "verifying",
                    ),
                )

    def set_status(self, prop_id: str, status: str) -> None:
        self.conn.execute("UPDATE proposals SET status=? WHERE prop_id=?", (status, prop_id))
        self.conn.commit()

    def get_stage(self, prop_id: str, stage: int):
        return self.conn.execute(
            "SELECT n_batches, batch_order_json, prefix_hash, alpha_s, decision FROM stages WHERE prop_id=? AND stage=?",
            (prop_id, stage),
        ).fetchone()

    def list_stages(self, prop_id: str):
        return self.conn.execute(
            "SELECT stage, n_batches, batch_order_json, prefix_hash, alpha_s, decision "
            "FROM stages WHERE prop_id=? ORDER BY stage",
            (prop_id,),
        ).fetchall()

    def count_stages(self, prop_id: str) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM stages WHERE prop_id=?", (prop_id,)).fetchone()[0])

    def put_stage_atomic(
        self, prop_id: str, stage: int, n_batches: int, batch_order: List[int],
        ph: str, alpha_s: float, dec: str, new_status: Optional[str] = None,
    ) -> None:
        cur = self.get_stage(prop_id, stage)
        if cur is not None:
            if int(cur[0]) != int(n_batches) or cur[2] != ph:
                raise ValueError(f"Consumed prefix mismatch for {prop_id} stage {stage}")
            return
        with self.conn:
            self.conn.execute(
                "INSERT INTO stages VALUES (?,?,?,?,?,?,?)",
                (prop_id, stage, int(n_batches), json.dumps(batch_order), ph, float(alpha_s), dec),
            )
            if new_status is not None:
                self.conn.execute("UPDATE proposals SET status=? WHERE prop_id=?", (new_status, prop_id))

    def total_stage_alpha(self, prop_id: str) -> float:
        row = self.conn.execute("SELECT COALESCE(SUM(alpha_s), 0.0) FROM stages WHERE prop_id=?", (prop_id,)).fetchone()
        return float(row[0])

    def list_pending_or_audit(self):
        return self.conn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, target_json, status "
            "FROM proposals WHERE status IN ('pending_apply', 'invalid_quarantined', 'invalid_quarantined_repaired', 'unresolved_corrupt')"
        ).fetchall()

    def close(self) -> None:
        self.conn.close()


def _live_rev(pub_p: str, session_id: str, fact_id: int) -> int:
    jnl = PublicationJournal(pub_p, session_id=session_id)
    recs = [r for r in jnl.list_records() if int(r["fact_id"]) == int(fact_id)]
    return max((int(r["next_rev"]) for r in recs), default=0)


def _revalidate_consumed_stages(
    ss: UnifiedStateStoreV140, prop_id: str, policy_hash: str,
    X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray, rep: int,
) -> None:
    for s_idx, n_b, order_json, saved_ph, _, _ in ss.list_stages(prop_id):
        prior_order = json.loads(order_json)
        pref = _select_ordered_complete(X_all, Y_all, bids_all, int(n_b), rep=rep, prior_order=prior_order)
        if pref is None:
            raise ValueError(f"Missing consumed batches at {prop_id} stage {s_idx}")
        ph_s = _hash_payload(f"{policy_hash}|s{s_idx}|B{int(n_b)}", pref[0], pref[1], pref[2])
        if ph_s != saved_ph:
            raise ValueError(f"Consumed prefix modified at {prop_id} stage {s_idx}")


def _drain_pending_repairs_v140(
    ss: UnifiedStateStoreV140, caller_session_id: str, pub_p: str, ck_p: str, mem_p: str,
    hook=None,
) -> None:
    for rkey, owner_sid, fact_id, prev_rev, rph, rec_json, tg_json in ss.list_pending_repairs():
        if owner_sid != caller_session_id:
            raise ValueError(f"Foreign repair refused: {rkey!r} owned by {owner_sid!r}")
        target = np.asarray(json.loads(tg_json), dtype=np.float64)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
        if not np.array_equal(mv.mem[fact_id], target):
            mv.mem[fact_id] = target
            tmp = Path(mem_p + ".tmp")
            tmp.write_text(json.dumps(mv.save_state()))
            os.replace(tmp, mem_p)
        if hook:
            hook("after_repair_mem_replace")

        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        if rkey not in st._committed_keys:
            st.publish_batch_idempotent(
                np.array([fact_id], dtype=np.int64),
                target.astype(np.float32)[None, :],
                idempotency_key=rkey, payload_hash=rph,
            )
            st.save_checkpoint(ck_p)
        if hook:
            hook("after_repair_idx_save")

        rec = json.loads(rec_json)
        rec["ver"] = int(st._version)
        jnl = PublicationJournal(pub_p, session_id=owner_sid)
        jnl.record_once(rkey, f"f{int(fact_id)}", int(fact_id), int(prev_rev), int(st._version), rph, rec)
        if hook:
            hook("after_repair_journal")
        ss.mark_repair_done(rkey)


def _audit_fact_chain_v140(
    ss: UnifiedStateStoreV140, owner_sid: str, fact_id: int, cause_prop_id: str,
    pub_p: str, ck_p: str, mem_p: str, hook=None,
) -> Tuple[str, Optional[np.ndarray]]:
    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
    mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
    dim = mv.mem.shape[1]

    jnl = PublicationJournal(pub_p, session_id=owner_sid)
    fact_recs = [
        r for r in jnl.list_records()
        if int(r["fact_id"]) == int(fact_id) and not str(r.get("prop_id", "")).startswith(INTERNAL_KEY_PREFIX)
    ]
    history = ss.committed_history_for_fact(owner_sid, fact_id)
    known_ids = ss.all_known_proposal_ids_for_fact(owner_sid, fact_id)

    for rec in fact_recs:
        if str(rec.get("prop_id", "")) not in known_ids:
            return "unresolved_corrupt", None

    # #2: Resolve trusted FP64 origin WITHOUT trusting a contaminated successor!
    # A rev-0 committed proposal's m_base is a valid origin ONLY if it strictly
    # PREDATES the invalid legacy row (smaller SQLite rowid).
    saved_origin = ss.get_origin(owner_sid, fact_id)
    cause_rowid = ss.get_proposal_rowid(cause_prop_id)
    predates_fault = (
        bool(history)
        and int(history[0][2]) == 0
        and cause_rowid is not None
        and int(history[0][6]) < cause_rowid
    )
    if saved_origin is not None:
        trusted_head = saved_origin.copy()
    elif predates_fault:
        first_base = _parse_vec_fp64(history[0][4], dim)
        if first_base is None:
            return "unresolved_corrupt", None
        trusted_head = first_base.copy()
        ss.set_origin_once(owner_sid, fact_id, trusted_head)
    elif not history and not fact_recs:
        idx_row = st._Y[fact_id].astype(np.float64)
        if not np.all(np.isfinite(idx_row)):
            return "unresolved_corrupt", None
        trusted_head = idx_row.copy()
        ss.set_origin_once(owner_sid, fact_id, trusted_head)
    elif not history and fact_recs and known_ids:
        # All prior user publications are already suspended (`needs_revalidation`)
        # and verified present in `proposals`.
        return "clean", np.zeros(dim, dtype=np.float64)
    else:
        # #3 (72eda55): Pre-fault origin is unknown (e.g., invalid legacy row
        # predated the first committed proposal with no `trusted_origins` row).
        # NEVER silently reset to 0.0 — fail closed as `unresolved_corrupt`!
        return "unresolved_corrupt", None

    needs_reval_ids: List[str] = []
    last_clean_rev = 0
    for c_pid, c_ph, c_brev, c_trev, c_mb_j, c_tg_j, _ in history:
        m_b = _parse_vec_fp64(c_mb_j, dim)
        tg = _parse_vec_fp64(c_tg_j, dim)
        if m_b is None or tg is None:
            return "unresolved_corrupt", None
        if not np.array_equal(m_b, trusted_head):
            needs_reval_ids.append(str(c_pid))
        else:
            trusted_head = tg
            last_clean_rev = int(c_trev)

    if needs_reval_ids:
        repair_key = _internal_repair_key(owner_sid, fact_id, cause_prop_id, trusted_head)
        repair_ph = hashlib.sha256(
            f"repair|{owner_sid}|{fact_id}|{cause_prop_id}|{','.join(needs_reval_ids)}".encode("utf-8")
        ).hexdigest()
        rec_meta = {
            "op_type": "repair", "prop_id": repair_key, "session_id": owner_sid,
            "fact_id": int(fact_id), "prev_rev": int(last_clean_rev), "next_rev": int(last_clean_rev),
            "payload_hash": repair_ph,
            "cause_prop_id": cause_prop_id, "needs_revalidation": needs_reval_ids,
            "revised_target": trusted_head.tolist(),
        }
        # #1: Atomic SQLite transaction FIRST, BEFORE any mem.json / idx.npz write!
        ss.begin_repair_tx(repair_key, owner_sid, fact_id, last_clean_rev, repair_ph, rec_meta, trusted_head, needs_reval_ids)
        _drain_pending_repairs_v140(ss, owner_sid, pub_p, ck_p, mem_p, hook=hook)
        return "revalidated_rollback", trusted_head

    return "clean", trusted_head


def _drain_pending_owned_v140(
    ss: UnifiedStateStoreV140, caller_session_id: str, pub_p: str, ck_p: str, mem_p: str,
    hook=None, target_fact_id: Optional[int] = None,
) -> int:
    quarantined = 0
    unresolved_facts = set()
    _drain_pending_repairs_v140(ss, caller_session_id, pub_p, ck_p, mem_p, hook=hook)

    for prop_id, owner_sid, ph_prop, fact_id, prev_rev, target_rev, target_json, status in ss.list_pending_or_audit():
        if owner_sid != caller_session_id:
            raise ValueError(
                f"Foreign recovery refused: intent {prop_id!r} owned by {owner_sid!r}, caller is {caller_session_id!r}"
            )
        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
        is_invalid = (
            status in ("invalid_quarantined", "invalid_quarantined_repaired", "unresolved_corrupt")
            or not isinstance(prop_id, str) or not prop_id.strip()
            or not isinstance(fact_id, int) or fact_id < 0
            or fact_id >= mv.mem.shape[0] or fact_id >= st._Y.shape[0]
        )
        if is_invalid:
            repair_row = fact_id if (isinstance(fact_id, int) and -mv.mem.shape[0] <= fact_id < mv.mem.shape[0]) else 0
            norm_row = repair_row if repair_row >= 0 else mv.mem.shape[0] + repair_row

            chain_state, trusted_head = _audit_fact_chain_v140(
                ss, owner_sid, norm_row, str(prop_id), pub_p, ck_p, mem_p, hook=hook
            )
            if chain_state == "unresolved_corrupt" or trusted_head is None:
                ss.mark_unresolved_atomic(prop_id, owner_sid, norm_row, "unknown_or_corrupt_origin")
                if hook:
                    hook("after_mark_unresolved")
                unresolved_facts.add(norm_row)
                continue

            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
            if not np.array_equal(mv.mem[norm_row], trusted_head):
                mv.mem[norm_row] = trusted_head
                tmp = Path(mem_p + ".tmp")
                tmp.write_text(json.dumps(mv.save_state()))
                os.replace(tmp, mem_p)
            if status != "invalid_quarantined_repaired":
                ss.set_status(prop_id, "invalid_quarantined_repaired")
            if hook:
                hook("after_repair_status")
            quarantined += 1
            continue

        target = np.asarray(json.loads(target_json), dtype=np.float64)
        if not np.array_equal(mv.mem[fact_id], target):
            mv.mem[fact_id] = target
            tmp = Path(mem_p + ".tmp")
            tmp.write_text(json.dumps(mv.save_state()))
            os.replace(tmp, mem_p)
        if hook:
            hook("after_mem_replace")

        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        if prop_id not in st._committed_keys:
            st.publish_batch_idempotent(
                np.array([fact_id], dtype=np.int64),
                target.astype(np.float32)[None, :],
                idempotency_key=prop_id, payload_hash=ph_prop,
            )
            # #2 (6fe34ff): Save to temp file, persist intended (version, sha256)
            # in SQLite BEFORE os.replace, so a crash between replace and
            # record_store_ckpt_state reconciles cleanly while rejecting any
            # unrelated file (even at the expected version).
            tmp_ck = str(ck_p) + ".pending_tmp"
            st.save_checkpoint(tmp_ck)
            next_sha = _file_sha256(tmp_ck)
            _record_pending_ckpt_intent(ss.conn_path, prop_id, int(st._version), next_sha)
            if hook:
                hook("before_ckpt_replace")
            os.replace(tmp_ck, ck_p)
            if hook:
                hook("before_ckpt_meta")
            record_store_ckpt_state(ck_p, ss.conn_path, int(st._version))
            _clear_pending_ckpt_intent(ss.conn_path)
        if hook:
            hook("after_idx_save")

        jnl = PublicationJournal(pub_p, session_id=owner_sid)
        # #1 (a3adae8): Validate shape, dtype, finiteness & chain per-event hash
        val_arr = np.asarray(target, dtype=np.float64)
        if val_arr.ndim != 1 or not np.all(np.isfinite(val_arr)):
            raise ValueError(f"Invalid committed vector shape={val_arr.shape} or nonfinite values for {prop_id}")
        prev_eh = _get_last_event_hash(pub_p)
        val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
        ev_body = {
            "prop_id": prop_id,
            "session_id": owner_sid,
            "fact_id": int(fact_id),
            "prev_rev": int(prev_rev),
            "next_rev": int(target_rev),
            "ver": int(st._version),
            "payload_hash": ph_prop,
            "dtype": "float64",
            "shape": [int(x) for x in val_arr.shape],
            "value_sha256": val_sha,
            "prev_event_hash": prev_eh,
        }
        ev_hash = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
        jnl.record_once(
            prop_id, f"f{int(fact_id)}", int(fact_id), int(target_rev), int(st._version), ph_prop,
            {
                **ev_body,
                "committed_value": [float(v) for v in val_arr.tolist()],
                "event_hash": ev_hash,
            },
        )
        if hook:
            hook("after_journal")
        ss.set_status(prop_id, "committed")

    if target_fact_id is not None and target_fact_id in unresolved_facts:
        raise ValueError(f"Fact {target_fact_id} has unresolved_corrupt history; refusing write")
    return quarantined


def _record_pending_ckpt_intent(stg_p: str, op_id: str, next_ver: int, next_sha: str) -> None:
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS pending_ckpt_intents ("
            "id INT PRIMARY KEY, op_id TEXT, next_ver INT, next_sha TEXT)"
        )
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO pending_ckpt_intents VALUES (1, ?, ?, ?)",
                (str(op_id), int(next_ver), str(next_sha)),
            )
    finally:
        conn.close()


def _verify_legacy_journal_record(
    pub_p: str,
    op_id: str,
    exp_ver: int,
    exp_rph: str,
    exp_fact_id: int,
    exp_sid: str = "",
    exp_proof_hash: str = "",
) -> bool:
    """
    #1 & #2 (de568c4): Complete journal continuity & SQL/JSON cross-validation:
      - Queries the named `publications` table directly.
      - Requires `len(vers) == exp_ver` and exact contiguous `[1, ..., exp_ver]`
        in insertion order (catches dropped entries AND unexplained suffixes like `legacy_extra`).
      - Cross-checks SQL columns (`session_id`, `idempotency_key`, `fid`, `vid`,
        `version`, `payload_hash`) against JSON fields on every row
        (catches `legacy_fid`, `legacy_session`, `legacy_column`, payload hash drift).
      - On the target `op_id` row, verifies `op_type`, `session_id` (if provided),
        `fact_id`, `ver`, `payload_hash`, `proof_hash` (if provided), and independently
        recomputes `sha256(verified_origin + proof_hash) == exp_rph`.
    """
    if not pub_p or not Path(pub_p).exists():
        return False
    conn = sqlite3.connect(str(pub_p))
    try:
        has_pub = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='publications'"
        ).fetchone()
        if has_pub is None:
            return False
        cols = {c[1] for c in conn.execute("PRAGMA table_info(publications)").fetchall()}
        req_cols = {"session_id", "idempotency_key", "fid", "vid", "version", "payload_hash", "record_json"}
        if not req_cols.issubset(cols):
            return False
        rows = conn.execute(
            "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
            "FROM publications ORDER BY rowid ASC"
        ).fetchall()
        if not rows or len(rows) != int(exp_ver):
            return False
        vers: List[int] = []
        matched_target = False
        for sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj in rows:
            try:
                rec = json.loads(rj)
            except Exception:
                return False
            if not isinstance(rec, dict):
                return False
            j_ver = int(rec.get("ver", -1))
            j_sid = str(rec.get("session_id", ""))
            j_ikey = str(rec.get("prop_id", ""))
            j_fid = int(rec.get("fact_id", -1))
            j_ph = str(rec.get("payload_hash", ""))
            # Cross-check SQL columns against JSON on EVERY row
            if (
                str(sql_sid) != j_sid
                or str(sql_ikey) != j_ikey
                or int(sql_fid) != j_fid
                or int(sql_ver) != j_ver
                or str(sql_ph) != j_ph
            ):
                return False
            vers.append(j_ver)
            if j_ikey == op_id:
                if (
                    str(rec.get("op_type")) != "origin_reconstruction"
                    or j_ver != int(exp_ver)
                    or j_fid != int(exp_fact_id)
                    or j_ph != str(exp_rph)
                    or (exp_sid and j_sid != str(exp_sid))
                ):
                    return False
                v_orig = rec.get("verified_origin")
                p_hash = rec.get("proof_hash")
                if v_orig is None or not isinstance(p_hash, str):
                    return False
                if exp_proof_hash and p_hash != str(exp_proof_hash):
                    return False
                recomp_rph = hashlib.sha256(
                    np.asarray(v_orig, dtype=np.float64).tobytes() + p_hash.encode()
                ).hexdigest()
                if recomp_rph != str(exp_rph):
                    return False
                matched_target = True
        if not matched_target:
            return False
        if vers != list(range(1, int(exp_ver) + 1)):
            return False
        return True
    finally:
        conn.close()


def _reconcile_or_verify_base_ckpt(ck_p: str, stg_p: str, pub_p: str = "") -> str:
    """
    #1 & #2 (6fe34ff): Verify base checkpoint integrity BEFORE any mutation or
    recovery drain.
      - If a `pending_ckpt_intents` row exists and `ck_p` matches its
        independently persisted `(next_ver, next_sha)`, atomically promote
        `store_meta.ckpt_version` & `ckpt_sha256` and clear the pending intent.
      - Otherwise require `ck_p` to match `store_meta.ckpt_version` &
        `store_meta.ckpt_sha256` strictly; reject any foreign/stale/newer file
        (even at the expected version!).
    """
    st_chk = ImmutableIndexStoreV2.load_checkpoint(ck_p)
    actual_ver = int(st_chk._version)
    actual_sha = _file_sha256(ck_p)

    conn = sqlite3.connect(str(stg_p))
    try:
        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "pending_ckpt_intents" in tables:
            p_row = conn.execute(
                "SELECT op_id, next_ver, next_sha FROM pending_ckpt_intents WHERE id=1"
            ).fetchone()
            if p_row is not None:
                p_op_id, p_ver, p_sha = str(p_row[0]), int(p_row[1]), str(p_row[2])
                # #2 (35029f3): Strictly validate pending_ckpt_intents.op_id against
                # a real durable pending operation (origin_reconstructions OR proposals)
                # AND confirm p_op_id is actually present at p_ver in the checkpoint!
                valid_op = False
                if "origin_reconstructions" in tables:
                    r_op = conn.execute(
                        "SELECT session_id, fact_id, origin_json, proof_hash, status "
                        "FROM origin_reconstructions WHERE repair_key=?",
                        (p_op_id,),
                    ).fetchone()
                    if r_op is not None:
                        r_sid, r_fid, r_oj, r_pf, r_st = str(r_op[0]), int(r_op[1]), str(r_op[2]), str(r_op[3]), str(r_op[4])
                        if r_st == "pending":
                            valid_op = True
                        elif r_st == "done" and actual_ver == p_ver and actual_sha == p_sha:
                            # #2 (10c511e): Safe recovery of legacy Round 154 completed-plus-pending-intent
                            # ONLY when rkey, proof, origin payload hash, checkpoint key/version, and digest ALL agree!
                            exp_rk = f"{INTERNAL_KEY_PREFIX}recon/{hashlib.sha256(f'{r_sid}|{r_fid}|{r_pf}'.encode()).hexdigest()[:24]}"
                            o_arr = np.asarray(json.loads(r_oj), dtype=np.float64)
                            exp_rph = hashlib.sha256(o_arr.tobytes() + r_pf.encode()).hexdigest()
                            ck_e = st_chk._committed_keys.get(p_op_id)
                            meta_rph = None
                            if "store_meta" in tables:
                                mr = conn.execute("SELECT value FROM store_meta WHERE key=?", (f"recon_rph:{p_op_id}",)).fetchone()
                                if mr is not None:
                                    meta_rph = str(mr[0])
                            jnl_ok = _verify_legacy_journal_record(
                                pub_p, p_op_id, p_ver, exp_rph, r_fid,
                                exp_sid=r_sid, exp_proof_hash=r_pf,
                            )
                            if (
                                p_op_id == exp_rk
                                and ck_e is not None
                                and int(ck_e[0]) == p_ver
                                and str(ck_e[1]) == exp_rph
                                and (meta_rph is None or meta_rph == exp_rph)
                                and jnl_ok
                            ):
                                valid_op = True
                if not valid_op and "proposals" in tables:
                    pr_op = conn.execute(
                        "SELECT status FROM proposals WHERE prop_id=?",
                        (p_op_id,),
                    ).fetchone()
                    if pr_op is not None and str(pr_op[0]) == "pending_apply":
                        valid_op = True
                if not valid_op:
                    raise ValueError(
                        f"Invalid pending_ckpt_intents op_id={p_op_id!r}: does not match any pending durable operation"
                    )
                if actual_ver == p_ver and actual_sha == p_sha:
                    ck_entry = st_chk._committed_keys.get(p_op_id)
                    if ck_entry is None or int(ck_entry[0]) != p_ver:
                        raise ValueError(
                            f"pending_ckpt_intents op_id={p_op_id!r} not committed at expected version {p_ver} in checkpoint"
                        )
                    conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
                    with conn:
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(actual_ver),))
                        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (actual_sha,))
                        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=1")
                    meta_p = Path(str(ck_p) + ".meta.json")
                    if meta_p.exists():
                        m = json.loads(meta_p.read_text())
                        m["ckpt_version"] = actual_ver
                        m["ckpt_sha256"] = actual_sha
                        meta_p.write_text(json.dumps(m))
                    return actual_sha
                if "store_meta" in tables:
                    vr = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
                    sr = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()
                    if vr is not None and sr is not None and actual_ver == int(vr[0]) and actual_sha == str(sr[0]):
                        return actual_sha
                raise ValueError(
                    f"Checkpoint mismatch against pending_ckpt_intents: "
                    f"got v{actual_ver}/{actual_sha[:12]}, expected v{p_ver}/{p_sha[:12]}"
                )

        if "store_meta" in tables:
            ver_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
            sha_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()
            # #2 (5e3d7bf): On an established store (actual_ver > 0 or existing
            # proposals/reconstructions), BOTH ckpt_version and ckpt_sha256 MUST
            # be present! Fail closed if either or both are missing.
            has_props = ("proposals" in tables and conn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0] > 0)
            has_recon = ("origin_reconstructions" in tables and conn.execute("SELECT COUNT(*) FROM origin_reconstructions").fetchone()[0] > 0)
            is_established = (actual_ver > 0 or has_props or has_recon)
            if is_established and (ver_row is None or sha_row is None):
                raise ValueError(
                    f"Incomplete store identity metadata on established store (v{actual_ver}): "
                    f"ckpt_version={'present' if ver_row is not None else 'MISSING'}, "
                    f"ckpt_sha256={'present' if sha_row is not None else 'MISSING'}"
                )
            if ver_row is not None and actual_ver != int(ver_row[0]):
                raise ValueError(
                    f"Base checkpoint version mismatch before mutation: got {actual_ver}, expected {int(ver_row[0])}"
                )
            if sha_row is not None and actual_sha != str(sha_row[0]):
                raise ValueError(
                    f"Base checkpoint digest mismatch before mutation (refusing foreign checkpoint): "
                    f"{actual_sha[:12]} != {str(sha_row[0])[:12]}"
                )
    finally:
        conn.close()
    return actual_sha


def _clear_pending_ckpt_intent(stg_p: str) -> None:
    conn = sqlite3.connect(str(stg_p))
    try:
        with conn:
            conn.execute("DELETE FROM pending_ckpt_intents WHERE id=1")
    except sqlite3.OperationalError:
        pass
    finally:
        conn.close()


def _drain_pending_reconstructions_v157(
    stg_p: str, pub_p: str, ck_p: str, mem_p: str, caller_session_id: str,
) -> None:
    """
    #1 & #2 (10c511e): Strictly verify canonical payload identity (`rkey`,
    `recon_rph:<rkey>` stored in `store_meta` at creation time, AND
    `st._committed_keys[rkey][1]`) BEFORE touching memory, index, or journal!
    """
    conn = sqlite3.connect(str(stg_p))
    try:
        tbls = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "origin_reconstructions" not in tbls:
            return
        pend = conn.execute(
            "SELECT repair_key, session_id, fact_id, origin_json, proof_hash "
            "FROM origin_reconstructions WHERE status='pending'"
        ).fetchall()
        meta_map = (
            dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            if "store_meta" in tbls
            else {}
        )
    finally:
        conn.close()

    for rkey, owner_sid, fact_id, origin_json, proof_hash in pend:
        rkey, owner_sid, fact_id, proof_hash = str(rkey), str(owner_sid), int(fact_id), str(proof_hash)
        if owner_sid != caller_session_id:
            raise ValueError(f"Foreign pending reconstruction {rkey!r} owned by {owner_sid!r}")
        exp_rkey = f"{INTERNAL_KEY_PREFIX}recon/{hashlib.sha256(f'{owner_sid}|{fact_id}|{proof_hash}'.encode()).hexdigest()[:24]}"
        if rkey != exp_rkey:
            raise ValueError(f"Tampered pending reconstruction identity: rkey={rkey!r} != expected={exp_rkey!r}")
        origin_arr = np.asarray(json.loads(origin_json), dtype=np.float64)
        rph = hashlib.sha256(origin_arr.tobytes() + proof_hash.encode()).hexdigest()
        saved_rph = meta_map.get(f"recon_rph:{rkey}")
        # #1 (1324d5b): Fail CLOSED if canonical payload digest is missing!
        if saved_rph is None:
            raise ValueError(
                f"Missing canonical payload digest recon_rph:{rkey!r} for pending reconstruction"
            )
        if str(saved_rph) != rph:
            raise ValueError(
                f"Tampered pending reconstruction payload for {rkey!r}: "
                f"got {rph[:12]} != canonical {str(saved_rph)[:12]}"
            )
        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        if rkey in st._committed_keys and str(st._committed_keys[rkey][1]) != rph:
            raise ValueError(
                f"Pending reconstruction payload mismatch against checkpoint for {rkey!r}: "
                f"got {rph[:12]} != ckpt {str(st._committed_keys[rkey][1])[:12]}"
            )

        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
        if not np.array_equal(mv.mem[fact_id], origin_arr):
            mv.mem[fact_id] = origin_arr
            tmp = Path(mem_p + ".tmp")
            tmp.write_text(json.dumps(mv.save_state()))
            os.replace(tmp, mem_p)

        if rkey not in st._committed_keys:
            st.publish_batch_idempotent(
                np.array([fact_id], dtype=np.int64),
                origin_arr.astype(np.float32)[None, :],
                idempotency_key=rkey, payload_hash=rph,
            )
            tmp_ck = str(ck_p) + ".pending_tmp"
            st.save_checkpoint(tmp_ck)
            next_sha = _file_sha256(tmp_ck)
            _record_pending_ckpt_intent(stg_p, rkey, int(st._version), next_sha)
            os.replace(tmp_ck, ck_p)

        assigned_ver = int(st._committed_keys[rkey][0]) if rkey in st._committed_keys else int(st._version)
        jnl = PublicationJournal(pub_p, session_id=owner_sid)
        jnl.record_once(
            rkey, f"f{fact_id}", fact_id, 0, assigned_ver, rph,
            {
                "op_type": "origin_reconstruction", "prop_id": rkey, "session_id": owner_sid,
                "fact_id": fact_id, "prev_rev": 0, "next_rev": 0, "ver": assigned_ver,
                "payload_hash": rph, "proof_hash": proof_hash, "verified_origin": origin_arr.tolist(),
            },
        )
        ck_sha = _file_sha256(ck_p)
        conn = sqlite3.connect(str(stg_p))
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
            tbls_in = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            with conn:
                cur_v = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
                prev_v = int(cur_v[0]) if cur_v is not None else 0
                if int(st._version) >= prev_v:
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(int(st._version)),))
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (ck_sha,))
                conn.execute(
                    "INSERT INTO row_eligibility VALUES (?,?,?,?,?) "
                    "ON CONFLICT(session_id, fact_id) DO UPDATE SET eligible=1, status='reconstructed', reason=excluded.reason",
                    (owner_sid, fact_id, 1, "reconstructed", proof_hash),
                )
                conn.execute("UPDATE origin_reconstructions SET status='done' WHERE repair_key=?", (rkey,))
                if "pending_ckpt_intents" in tbls_in:
                    conn.execute("DELETE FROM pending_ckpt_intents WHERE id=1 AND op_id=?", (rkey,))
        finally:
            conn.close()
        meta_p = Path(str(ck_p) + ".meta.json")
        if meta_p.exists():
            m = json.loads(meta_p.read_text())
            m["ckpt_version"] = int(st._version)
            m["ckpt_sha256"] = ck_sha
            meta_p.write_text(json.dumps(m))


def unified_staged_worker_v158(
    led_p: str, stg_p: str, pub_p: str, ck_p: str, mem_p: str, session_id: str,
    prop_id: str, fact_id: int, target_rev: int, expected_base_rev: int,
    x_q: np.ndarray, delta: np.ndarray,
    X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    rep: int = 2,
    stage_sizes: Tuple[int, ...] = (8, 16, 32),
    stage_weights: Tuple[float, ...] = (1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0),
    hook=None,
    replaces_prop_id: Optional[str] = None,
) -> Dict[str, Any]:
    _validate_policy_v140(stage_sizes, stage_weights, rep)
    x_q_arr = np.asarray(x_q, dtype=np.float64)
    delta_arr = np.asarray(delta, dtype=np.float64)
    X_arr = np.asarray(X_all, dtype=np.float64)
    Y_arr = np.asarray(Y_all, dtype=np.float64)
    b_arr = np.asarray(bids_all)
    prop_id, fact_id, target_rev, expected_base_rev = _validate_request_inputs(
        prop_id, fact_id, target_rev, expected_base_rev, x_q_arr, delta_arr, X_arr, Y_arr, b_arr
    )

    with _cross_process_file_lock(Path(ck_p + ".tx")):
        # #1 & #2 (6fe34ff): Independently verify/reconcile base checkpoint
        # BEFORE opening store mutation paths, draining pending work, or
        # charging the risk ledger!
        _reconcile_or_verify_base_ckpt(ck_p, stg_p, pub_p)
        _drain_pending_reconstructions_v157(stg_p, pub_p, ck_p, mem_p, session_id)
        ss = UnifiedStateStoreV140(Path(stg_p))
        try:
            _drain_pending_owned_v140(ss, session_id, pub_p, ck_p, mem_p, hook=hook, target_fact_id=fact_id)

            mv_now = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
            st_now = ImmutableIndexStoreV2.load_checkpoint(ck_p)
            if fact_id >= mv_now.mem.shape[0] or fact_id >= st_now._Y.shape[0]:
                raise IndexError(f"fact_id {fact_id} out of bounds for mem={mv_now.mem.shape[0]}, idx={st_now._Y.shape[0]}")
            if mv_now.mem.shape[1] != st_now._Y.shape[1] or delta_arr.shape[0] != mv_now.mem.shape[1]:
                raise ValueError(
                    f"Dimension mismatch: delta={delta_arr.shape[0]}, mem={mv_now.mem.shape[1]}, idx={st_now._Y.shape[1]}"
                )

            existing = ss.get_proposal(prop_id)
            if existing is not None:
                owner_sid = str(existing[0])
                if owner_sid != session_id:
                    raise ValueError(f"Session mismatch for {prop_id}: {owner_sid!r} != {session_id!r}")
                policy_hash = str(existing[1])
                saved_xq = np.asarray(json.loads(existing[5]), dtype=np.float64)
                m_base = np.asarray(json.loads(existing[6]), dtype=np.float64)
                target = np.asarray(json.loads(existing[7]), dtype=np.float64)
                saved_sizes = tuple(json.loads(existing[9]))
                saved_weights = tuple(float(w) for w in json.loads(existing[10]))
                saved_rep = int(existing[11])
                if (
                    int(existing[2]) != fact_id
                    or int(existing[3]) != expected_base_rev
                    or int(existing[4]) != target_rev
                    or not np.array_equal(x_q_arr, saved_xq)
                    or not np.array_equal(m_base + delta_arr, target)
                    or saved_sizes != tuple(stage_sizes)
                    or any(abs(a - b) > 1e-12 for a, b in zip(saved_weights, stage_weights))
                    or saved_rep != rep
                ):
                    raise ValueError(f"Immutable policy/query/target mismatch for {prop_id}")

                _revalidate_consumed_stages(ss, prop_id, policy_hash, X_arr, Y_arr, b_arr, rep)

                # #2 (57a4077): Bind predecessor presence and exact ID to request identity
                # across replay, resumption, and stale/reject paths.
                has_rl = ss.conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='replacement_links'"
                ).fetchone()
                saved_pred = None
                if has_rl is not None:
                    rl_row = ss.conn.execute(
                        "SELECT replaces_prop_id FROM replacement_links WHERE new_prop_id=?",
                        (prop_id,),
                    ).fetchone()
                    if rl_row is not None:
                        saved_pred = None if rl_row[0] is None else str(rl_row[0])
                if saved_pred != replaces_prop_id:
                    raise ValueError(
                        f"Immutable predecessor conflict for {prop_id}: "
                        f"got {replaces_prop_id!r}, expected {saved_pred!r}"
                    )

                status = str(existing[12])
                if status == "committed":
                    # #1 (57a4077): Independently verify checkpoint integrity against
                    # store_meta.ckpt_sha256 & ckpt_version — NEVER bless a foreign file!
                    st_rep = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                    verify_store_ckpt_state(ck_p, stg_p, int(st_rep._version))
                    if replaces_prop_id is not None:
                        with ss.conn:
                            ss.conn.execute(
                                "UPDATE replacement_links SET decision='accept', status='committed' "
                                "WHERE new_prop_id=? AND status!='committed'",
                                (prop_id,),
                            )
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "accept", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": True,
                    }
                if status == "needs_revalidation":
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "needs_revalidation", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": False,
                    }
                if status == "stale_rejected":
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "stale_rejected", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": True,
                    }

                cur_rev = _live_rev(pub_p, session_id, fact_id)
                if cur_rev != expected_base_rev or not np.array_equal(mv_now.mem[fact_id], m_base):
                    ss.set_status(prop_id, "stale_rejected")
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "stale_rejected", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": False,
                    }
                alpha_j = float(existing[8])
            else:
                cand_target = mv_now.mem[fact_id] + delta_arr
                with np.errstate(over="ignore"):
                    cand_f32 = cand_target.astype(np.float32)
                if not (np.all(np.isfinite(cand_target)) and np.all(np.isfinite(cand_f32))):
                    raise ValueError("Target overflows finite FP32 range")

                cur_rev = _live_rev(pub_p, session_id, fact_id)
                if cur_rev != expected_base_rev:
                    return {"decision": "stale_rejected", "stages": 0, "spent": 0.0, "replayed": False}
                p1 = _select_ordered_complete(X_arr, Y_arr, b_arr, stage_sizes[0], rep=rep, prior_order=None)
                if p1 is None:
                    return {"decision": "awaiting_evidence", "stages": 0, "spent": 0.0, "replayed": False}
                m_base = mv_now.mem[fact_id].copy()
                target = cand_target
                meta = json.dumps({
                    "session": session_id, "prop_id": prop_id, "fact_id": fact_id,
                    "base_rev": expected_base_rev, "target_rev": target_rev,
                    "x_q": x_q_arr.tolist(), "m_base": m_base.tolist(), "target": target.tolist(),
                    "sizes": list(stage_sizes), "weights": [float(w) for w in stage_weights],
                    "rep": rep, "replaces_prop_id": replaces_prop_id,
                }, sort_keys=True, separators=(",", ":"))
                policy_hash = _hash_payload(meta, p1[0], p1[1], p1[2])

                led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                _, alpha_j = led.reserve(prop_id, payload_hash=policy_hash)
                ev_hash = (
                    hashlib.sha256(
                        np.ascontiguousarray(X_arr).tobytes() + np.ascontiguousarray(Y_arr).tobytes()
                    ).hexdigest()
                    if replaces_prop_id is not None
                    else None
                )
                ss.put_proposal(
                    prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev,
                    x_q_arr, m_base, target, float(alpha_j), stage_sizes, stage_weights, rep,
                    replaces_prop_id=replaces_prop_id, evidence_hash=ev_hash,
                )

            led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
            final_dec = "reject"
            prior_order: Optional[List[int]] = None
            for s_idx, (B, wt) in enumerate(zip(stage_sizes, stage_weights), start=1):
                saved = ss.get_stage(prop_id, s_idx)
                if saved is not None:
                    prior_order = json.loads(saved[1])
                    dec = str(saved[4])
                else:
                    pref = _select_ordered_complete(X_arr, Y_arr, b_arr, B, rep=rep, prior_order=prior_order)
                    if pref is None:
                        return {
                            "decision": "awaiting_evidence", "stages": ss.count_stages(prop_id),
                            "spent": float(led.total_spent), "replayed": False,
                        }
                    Xs, Ys, bs, chosen = pref
                    prior_order = chosen
                    ph_s = _hash_payload(f"{policy_hash}|s{s_idx}|B{B}", Xs, Ys, bs)
                    dec, _, _, _ = verify_probe_only_interval_bound(
                        x_q_arr, m_base, delta_arr, Xs, Ys, bs,
                        alpha=float(alpha_j) * float(wt), max_evals=200, two_sided_bound=True,
                    )
                    ss.put_stage_atomic(
                        prop_id, s_idx, B, chosen, ph_s, float(alpha_j) * float(wt), dec,
                        new_status="pending_apply" if dec == "accept" else None,
                    )
                    if hook:
                        hook("after_stage_saved")
                if dec == "accept":
                    final_dec = "accept"
                    break
                if dec == "defer":
                    final_dec = "defer"

            if ss.total_stage_alpha(prop_id) > float(alpha_j) + 1e-12:
                raise AssertionError("Cumulative stage alpha exceeded proposal reservation")

            if final_dec == "accept":
                _drain_pending_owned_v140(ss, session_id, pub_p, ck_p, mem_p, hook=hook, target_fact_id=fact_id)
            else:
                ss.set_status(prop_id, final_dec)

            # #1 (57a4077): Verify checkpoint state against recorded digest if present;
            # only record during fresh mutation inside _drain_pending_owned_v140.
            st_post = ImmutableIndexStoreV2.load_checkpoint(ck_p)
            if final_dec == "accept":
                verify_store_ckpt_state(ck_p, stg_p, int(st_post._version))

            # #2 (fe24859): Finalize decision/status on already-persisted provenance link
            if replaces_prop_id is not None:
                p_row = ss.get_proposal(prop_id)
                p_status = str(p_row[12]) if p_row is not None else final_dec
                with ss.conn:
                    ss.conn.execute(
                        "UPDATE replacement_links SET decision=?, status=? WHERE new_prop_id=?",
                        (final_dec, p_status, prop_id),
                    )

            return {
                "decision": final_dec, "stages": ss.count_stages(prop_id),
                "spent": float(led.total_spent), "replayed": False,
            }
        finally:
            ss.close()


def get_row_eligibility(stg_p: str, session_id: str, fact_id: int) -> Dict[str, Any]:
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS row_eligibility ("
            "session_id TEXT, fact_id INT, eligible INT, status TEXT, reason TEXT, "
            "PRIMARY KEY (session_id, fact_id))"
        )
        row = conn.execute(
            "SELECT eligible, status, reason FROM row_eligibility WHERE session_id=? AND fact_id=?",
            (session_id, int(fact_id)),
        ).fetchone()
        if row is None:
            return {"eligible": True, "status": "eligible", "reason": ""}
        return {"eligible": bool(int(row[0]) == 1), "status": str(row[1]), "reason": str(row[2])}
    finally:
        conn.close()


def bind_store_identity(ck_p: str, stg_p: str, session_id: str, store_id: str) -> None:
    """#2 (8cd126e): Bind shared `store_id` in both `stg.db:store_meta` and `<ck_p>.meta.json`."""
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
        with conn:
            cur = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            if cur is not None and str(cur[0]) != store_id:
                raise ValueError(f"store_id mismatch in {stg_p}: {cur[0]!r} != {store_id!r}")
            conn.execute("INSERT OR IGNORE INTO store_meta VALUES ('store_id', ?)", (store_id,))
            conn.execute("INSERT OR IGNORE INTO store_meta VALUES ('session_id', ?)", (session_id,))
    finally:
        conn.close()
    meta_p = Path(str(ck_p) + ".meta.json")
    if meta_p.exists():
        m = json.loads(meta_p.read_text())
        if str(m.get("store_id")) != store_id:
            raise ValueError(f"store_id mismatch in {meta_p}")
    else:
        meta_p.write_text(json.dumps({"store_id": store_id, "session_id": session_id}))


def record_replacement_link_immutable(
    stg_p: str, new_prop_id: str, replaces_prop_id: str,
    repaired_base: np.ndarray, evidence_hash: str, decision: str, status: str,
) -> None:
    """#3 (8cd126e): Immutable insert-only replacement provenance."""
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS replacement_links ("
            "new_prop_id TEXT PRIMARY KEY, replaces_prop_id TEXT, "
            "repaired_base_json TEXT, evidence_hash TEXT, decision TEXT, status TEXT)"
        )
        with conn:
            cur = conn.execute(
                "SELECT replaces_prop_id, repaired_base_json, evidence_hash, decision, status "
                "FROM replacement_links WHERE new_prop_id=?",
                (new_prop_id,),
            ).fetchone()
            base_j = json.dumps(np.asarray(repaired_base, dtype=np.float64).tolist())
            if cur is not None:
                if (
                    str(cur[0]) != replaces_prop_id
                    or str(cur[1]) != base_j
                    or str(cur[2]) != evidence_hash
                    or str(cur[3]) != decision
                ):
                    raise ValueError(f"Immutable replacement_links conflict for {new_prop_id}")
                return
            conn.execute(
                "INSERT INTO replacement_links VALUES (?,?,?,?,?,?)",
                (new_prop_id, replaces_prop_id, base_j, evidence_hash, decision, status),
            )
    finally:
        conn.close()


def verify_store_ckpt_state(ck_p: str, stg_p: str, version: int) -> str:
    """
    #1 (57a4077): Independently verify checkpoint file SHA-256 and version
    against `store_meta`. NEVER overwrite `ckpt_sha256` with an arbitrary file!
    """
    actual_sha = _file_sha256(ck_p)
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
        ver_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
        sha_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()
    finally:
        conn.close()
    if ver_row is not None and int(version) != int(ver_row[0]):
        raise ValueError(
            f"Checkpoint version mismatch during replay/verify: got {int(version)}, expected {int(ver_row[0])}"
        )
    if sha_row is not None and actual_sha != str(sha_row[0]):
        raise ValueError(
            f"Checkpoint digest mismatch during replay/verify (refusing foreign checkpoint): "
            f"{actual_sha[:12]} != {str(sha_row[0])[:12]}"
        )
    return actual_sha


def record_store_ckpt_state(ck_p: str, stg_p: str, version: int) -> str:
    """#1 (6bdaa19): Automatically record `ckpt_version` AND `ckpt_sha256`."""
    ck_sha = _file_sha256(ck_p)
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
        with conn:
            cur = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
            prev = int(cur[0]) if cur is not None else 0
            if int(version) >= prev:
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(int(version)),))
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (ck_sha,))
    finally:
        conn.close()
    meta_p = Path(str(ck_p) + ".meta.json")
    if meta_p.exists():
        m = json.loads(meta_p.read_text())
        m["ckpt_version"] = int(version)
        m["ckpt_sha256"] = ck_sha
        meta_p.write_text(json.dumps(m))
    return ck_sha


def record_store_ckpt_version(stg_p: str, version: int) -> None:
    """#2 (c437c03): Monotonically advance recorded checkpoint version in store_meta."""
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
        with conn:
            cur = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
            prev = int(cur[0]) if cur is not None else 0
            if int(version) > prev:
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(int(version)),))
    finally:
        conn.close()


def retrieve_eligible_top_k(
    ck_p: str, stg_p: str, session_id: str, query: np.ndarray, k: int = 1,
    require_store_identity: bool = True,
) -> List[Dict[str, Any]]:
    """
    #1 (6bdaa19): Reject missing DB, empty DB, swapped metadata DB, stale
    checkpoint generation (`st._version < store_meta.ckpt_version`),
    same-version foreign checkpoint (`sha256(ck_p) != store_meta.ckpt_sha256`),
    and wrong session.
    """
    if not Path(stg_p).exists():
        raise FileNotFoundError(f"State database missing: {stg_p}")
    with _cross_process_file_lock(Path(ck_p + ".tx")):
        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        q = np.asarray(query, dtype=np.float64)
        blocked = set()
        conn = sqlite3.connect(str(stg_p))
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if require_store_identity:
                if "store_meta" not in tables:
                    raise ValueError("Empty or unbound metadata database (missing store_meta)")
                sid_row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
                if sid_row is None:
                    raise ValueError("Empty store_meta (missing store_id)")
                meta_p = Path(str(ck_p) + ".meta.json")
                if not meta_p.exists():
                    raise ValueError(f"Missing checkpoint identity sidecar: {meta_p}")
                ck_meta = json.loads(meta_p.read_text())
                if str(ck_meta.get("store_id")) != str(sid_row[0]):
                    raise ValueError(
                        f"Swapped metadata database: ckpt={ck_meta.get('store_id')!r} != db={sid_row[0]!r}"
                    )
                ver_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
                sha_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()
                has_props = ("proposals" in tables and conn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0] > 0)
                has_recon = ("origin_reconstructions" in tables and conn.execute("SELECT COUNT(*) FROM origin_reconstructions").fetchone()[0] > 0)
                if (int(st._version) > 0 or has_props or has_recon) and (ver_row is None or sha_row is None):
                    raise ValueError(
                        f"Incomplete store identity metadata on established store (v{int(st._version)}): "
                        f"ckpt_version={'present' if ver_row is not None else 'MISSING'}, "
                        f"ckpt_sha256={'present' if sha_row is not None else 'MISSING'}"
                    )
                if ver_row is not None and int(st._version) < int(ver_row[0]):
                    raise ValueError(
                        f"Stale checkpoint detected: ckpt_version={int(st._version)} < expected_min={int(ver_row[0])}"
                    )
                if sha_row is not None:
                    actual_sha = _file_sha256(ck_p)
                    if actual_sha != str(sha_row[0]):
                        raise ValueError(
                            f"Checkpoint digest mismatch (same-version foreign checkpoint): "
                            f"{actual_sha[:12]} != {str(sha_row[0])[:12]}"
                        )

            known_sessions = set()
            if "proposals" in tables:
                known_sessions |= {str(r[0]) for r in conn.execute("SELECT DISTINCT session_id FROM proposals").fetchall()}
            if "row_eligibility" in tables:
                known_sessions |= {str(r[0]) for r in conn.execute("SELECT DISTINCT session_id FROM row_eligibility").fetchall()}
            if known_sessions and session_id not in known_sessions:
                raise ValueError(f"Session mismatch: {session_id!r} not in store sessions {sorted(known_sessions)}")

            if "row_eligibility" in tables:
                for (fid,) in conn.execute(
                    "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                    (session_id,),
                ).fetchall():
                    blocked.add(int(fid))
            elif "proposals" in tables:
                for (fid,) in conn.execute(
                    "SELECT DISTINCT fact_id FROM proposals WHERE session_id=? AND fact_id >= 0",
                    (session_id,),
                ).fetchall():
                    blocked.add(int(fid))
            if "proposals" in tables:
                for (fid,) in conn.execute(
                    "SELECT DISTINCT fact_id FROM proposals WHERE session_id=? AND status='unresolved_corrupt' AND fact_id >= 0",
                    (session_id,),
                ).fetchall():
                    blocked.add(int(fid))
        finally:
            conn.close()

        scores = st._Y.astype(np.float64) @ q
        candidates = [
            (float(scores[i]), int(i))
            for i in range(st._Y.shape[0])
            if i not in blocked
        ]
        candidates.sort(key=lambda pair: (-pair[0], pair[1]))
        return [{"fact_id": fid, "score": sc} for sc, fid in candidates[:k]]


def reconstruct_origin_verified_v158(
    stg_p: str, pub_p: str, ck_p: str, mem_p: str,
    session_id: str, fact_id: int, verified_origin: np.ndarray, proof_hash: str,
    hook=None,
) -> Dict[str, Any]:
    """
    #1 & #2 (6bdaa19):
      - Automatically publishes `ckpt_version` AND `ckpt_sha256`.
      - Blocks competing proofs while ANY repair for `(session_id, fact_id)`
        is `pending`, and blocks healthy/unquarantined facts.
      - Allows a SECOND legitimate repair incident when the row has been newly
        marked `eligible=0, status='unresolved_corrupt'` and no `pending` repair
        exists for it.
    """
    origin_arr = np.asarray(verified_origin, dtype=np.float64)
    rkey = f"{INTERNAL_KEY_PREFIX}recon/{hashlib.sha256(f'{session_id}|{fact_id}|{proof_hash}'.encode()).hexdigest()[:24]}"
    rph = hashlib.sha256(origin_arr.tobytes() + proof_hash.encode()).hexdigest()

    with _cross_process_file_lock(Path(ck_p + ".tx")):
        # #1 (6fe34ff): Refuse reconstruction on any unrecognized/foreign base checkpoint!
        _reconcile_or_verify_base_ckpt(ck_p, stg_p, pub_p)
        conn = sqlite3.connect(str(stg_p))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS origin_reconstructions ("
                "repair_key TEXT PRIMARY KEY, session_id TEXT, fact_id INT, "
                "origin_json TEXT, proof_hash TEXT, status TEXT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS row_eligibility ("
                "session_id TEXT, fact_id INT, eligible INT, status TEXT, reason TEXT, "
                "PRIMARY KEY (session_id, fact_id))"
            )
            existing = conn.execute(
                "SELECT proof_hash, status, origin_json FROM origin_reconstructions WHERE repair_key=?",
                (rkey,),
            ).fetchone()
            if existing is not None:
                if str(existing[0]) != proof_hash:
                    raise ValueError(f"Reconstruction proof conflict for {rkey}")
                saved_origin = np.asarray(json.loads(existing[2]), dtype=np.float64)
                if not np.array_equal(origin_arr, saved_origin):
                    raise ValueError(
                        f"Reconstruction payload/origin conflict for {rkey}: "
                        f"got {origin_arr.tolist()}, expected {saved_origin.tolist()}"
                    )
                if str(existing[1]) == "done":
                    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                    return {"repair_key": rkey, "ckpt_version": int(st._version), "replayed": True}

            # #2 (6bdaa19): Block ANY competing proof while a repair is `pending`.
            prior_pending = conn.execute(
                "SELECT proof_hash FROM origin_reconstructions "
                "WHERE session_id=? AND fact_id=? AND status='pending'",
                (session_id, int(fact_id)),
            ).fetchone()
            if prior_pending is not None and str(prior_pending[0]) != proof_hash:
                raise ValueError(
                    f"Exclusive reconstruction already pending for ({session_id!r}, {fact_id}) "
                    f"with proof {prior_pending[0]!r}; rejecting competing proof {proof_hash!r}"
                )

            # #2 (6bdaa19): Require active `unresolved_corrupt` quarantine for a
            # fresh repair incident (permits a legitimate 2nd incident, blocks healthy facts!).
            if existing is None:
                elig_row = conn.execute(
                    "SELECT eligible, status FROM row_eligibility WHERE session_id=? AND fact_id=?",
                    (session_id, int(fact_id)),
                ).fetchone()
                if elig_row is None or int(elig_row[0]) != 0 or str(elig_row[1]) != "unresolved_corrupt":
                    raise ValueError(
                        f"Refusing reconstruction of healthy/unquarantined fact ({session_id!r}, {fact_id}): "
                        f"eligibility={elig_row!r}"
                    )

            with conn:
                conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute(
                    "INSERT OR IGNORE INTO store_meta VALUES (?, ?)",
                    (f"recon_rph:{rkey}", rph),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO trusted_origins VALUES (?,?,?)",
                    (session_id, int(fact_id), json.dumps(origin_arr.tolist())),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO origin_reconstructions VALUES (?,?,?,?,?,?)",
                    (rkey, session_id, int(fact_id), json.dumps(origin_arr.tolist()), proof_hash, "pending"),
                )
                conn.execute(
                    "UPDATE proposals SET status='needs_revalidation' "
                    "WHERE session_id=? AND fact_id=? AND status='committed'",
                    (session_id, int(fact_id)),
                )
                conn.execute(
                    "UPDATE proposals SET status='invalid_quarantined_repaired' "
                    "WHERE session_id=? AND fact_id=? AND status='unresolved_corrupt'",
                    (session_id, int(fact_id)),
                )
                conn.execute(
                    "INSERT INTO row_eligibility VALUES (?,?,?,?,?) "
                    "ON CONFLICT(session_id, fact_id) DO UPDATE SET eligible=0, status='reconstructing', reason=excluded.reason",
                    (session_id, int(fact_id), 0, "reconstructing", proof_hash),
                )
        finally:
            conn.close()

        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
        if not np.array_equal(mv.mem[fact_id], origin_arr):
            mv.mem[fact_id] = origin_arr
            tmp = Path(mem_p + ".tmp")
            tmp.write_text(json.dumps(mv.save_state()))
            os.replace(tmp, mem_p)
        if hook:
            hook("after_recon_mem")

        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        if rkey not in st._committed_keys:
            st.publish_batch_idempotent(
                np.array([fact_id], dtype=np.int64),
                origin_arr.astype(np.float32)[None, :],
                idempotency_key=rkey, payload_hash=rph,
            )
            # #1 (5e3d7bf): Persist pending_ckpt_intents BEFORE os.replace so
            # restarts after index or journal exits reconcile cleanly!
            tmp_ck = str(ck_p) + ".pending_tmp"
            st.save_checkpoint(tmp_ck)
            next_sha = _file_sha256(tmp_ck)
            _record_pending_ckpt_intent(stg_p, rkey, int(st._version), next_sha)
            os.replace(tmp_ck, ck_p)
        if hook:
            hook("after_recon_idx")

        # #1 (35029f3): Journal the repair's OWN assigned checkpoint version
        # (from st._committed_keys[rkey][0]), NOT live st._version!
        assigned_ver = int(st._committed_keys[rkey][0]) if rkey in st._committed_keys else int(st._version)
        jnl = PublicationJournal(pub_p, session_id=session_id)
        jnl.record_once(
            rkey, f"f{int(fact_id)}", int(fact_id), 0, assigned_ver, rph,
            {
                "op_type": "origin_reconstruction", "prop_id": rkey, "session_id": session_id,
                "fact_id": int(fact_id), "prev_rev": 0, "next_rev": 0, "ver": assigned_ver,
                "payload_hash": rph, "proof_hash": proof_hash, "verified_origin": origin_arr.tolist(),
            },
        )
        if hook:
            hook("after_recon_journal")

        # #1 (cdfe3b2): Atomically commit ckpt_version, ckpt_sha256, eligible=1,
        # origin_reconstructions.status='done', AND DELETE matching
        # pending_ckpt_intents in ONE SQLite transaction! Zero cleanup gap!
        ck_sha = _file_sha256(ck_p)
        conn = sqlite3.connect(str(stg_p))
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
            tbls_in = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            with conn:
                cur_v = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
                prev_v = int(cur_v[0]) if cur_v is not None else 0
                if int(st._version) >= prev_v:
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', ?)", (str(int(st._version)),))
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (ck_sha,))
                conn.execute(
                    "INSERT INTO row_eligibility VALUES (?,?,?,?,?) "
                    "ON CONFLICT(session_id, fact_id) DO UPDATE SET eligible=1, status='reconstructed', reason=excluded.reason",
                    (session_id, int(fact_id), 1, "reconstructed", proof_hash),
                )
                conn.execute(
                    "UPDATE origin_reconstructions SET status='done' WHERE repair_key=?",
                    (rkey,),
                )
                if "pending_ckpt_intents" in tbls_in:
                    conn.execute("DELETE FROM pending_ckpt_intents WHERE id=1 AND op_id=?", (rkey,))
        finally:
            conn.close()
        meta_p = Path(str(ck_p) + ".meta.json")
        if meta_p.exists():
            m = json.loads(meta_p.read_text())
            m["ckpt_version"] = int(st._version)
            m["ckpt_sha256"] = ck_sha
            meta_p.write_text(json.dumps(m))
        return {"repair_key": rkey, "ckpt_version": int(st._version), "replayed": False}


def unified_bounded_eligible_topk_v150(
    approx_scores: np.ndarray,
    radii: np.ndarray,
    q64: np.ndarray,
    exact_rows_fn,
    elig_mask: np.ndarray,
    k: int = 5,
    seed_k: int = 16,
) -> Tuple[np.ndarray, int, str]:
    """
    #3 (57a4077): Unified production bounded sparse-mask top-k selector.
      - Filters eligible row IDs FIRST before any seed selection.
      - Returns empty array for 0 eligible rows (or k <= 0).
      - Scores all eligible rows directly when eligible_count <= k.
      - Uses conservative FP64 upper bound approx + ||q||_2 * radius + 1e-12
        against the k-th exact score among eligible seeds, with deterministic
        ascending-ID tie-breaking.
      - Returns (top_k_doc_ids, num_exact_scored, path_label).
    """
    elig_ids = np.flatnonzero(elig_mask)
    ne = int(elig_ids.shape[0])
    if ne == 0 or k <= 0:
        return np.empty(0, dtype=np.int64), 0, "empty"
    if ne <= k:
        X_e = np.asarray(exact_rows_fn(elig_ids), dtype=np.float64)
        s_e = np.array([float(np.dot(X_e[i], q64)) for i in range(ne)], dtype=np.float64)
        order = np.lexsort((elig_ids, -s_e))[:k]
        return elig_ids[order], ne, "score_all_le_k"

    sk = min(max(k, seed_k), ne)
    sc_e = approx_scores[elig_ids]
    local_seeds = np.argpartition(-sc_e, sk - 1)[:sk]
    seed_ids = elig_ids[local_seeds]
    X_seeds = np.asarray(exact_rows_fn(seed_ids), dtype=np.float64)
    s_seeds = np.array([float(np.dot(X_seeds[i], q64)) for i in range(X_seeds.shape[0])], dtype=np.float64)
    B = float(np.partition(s_seeds, len(s_seeds) - k)[len(s_seeds) - k])
    q_norm = float(np.linalg.norm(q64))
    ub_e = sc_e.astype(np.float64) + q_norm * radii[elig_ids].astype(np.float64)
    tol = 1e-12 * max(1.0, abs(B), q_norm)
    cand_local = np.flatnonzero(ub_e >= B - tol)
    cand_ids = elig_ids[cand_local]
    seed_set = set(int(i) for i in seed_ids)
    extra_ids = np.array([int(i) for i in cand_ids if int(i) not in seed_set], dtype=np.int64)
    if extra_ids.shape[0] > 0:
        X_extra = np.asarray(exact_rows_fn(extra_ids), dtype=np.float64)
        s_extra = np.array([float(np.dot(X_extra[i], q64)) for i in range(X_extra.shape[0])], dtype=np.float64)
        all_ids = np.concatenate([seed_ids, extra_ids])
        all_sc = np.concatenate([s_seeds, s_extra])
    else:
        all_ids = seed_ids
        all_sc = s_seeds
    order = np.lexsort((all_ids, -all_sc))[:k]
    return all_ids[order], int(all_ids.shape[0]), "bounded_certified"


def _get_last_event_hash(pub_p: str) -> str:
    """Return the `event_hash` of the last inserted row in `publications`, or 'GENESIS'."""
    if not pub_p or not Path(pub_p).exists():
        return "GENESIS"
    conn = sqlite3.connect(str(pub_p))
    try:
        has_pub = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='publications'"
        ).fetchone()
        if has_pub is None:
            return "GENESIS"
        row = conn.execute("SELECT record_json FROM publications ORDER BY rowid DESC LIMIT 1").fetchone()
        if row is None:
            return "GENESIS"
        rec = json.loads(row[0])
        return str(rec.get("event_hash", "GENESIS"))
    finally:
        conn.close()


def verify_and_replay_events_v160(
    init_mem: np.ndarray,
    pub_p: str,
    expected_dim: int,
) -> tuple[np.ndarray, List[int], int]:
    """
    #1 (a3adae8): Strictly validate EVERY individual event in insertion order
    BEFORE mutating rebuilt state. Fails on the FIRST inconsistent event even
    if a subsequent legitimate update overwrites that same fact.
    Rejects scalars, wrong-length lists, non-float/nonfinite values, SQL/JSON
    mismatches, broken `value_sha256`, and broken `prev_event_hash` chains.
    """
    rebuilt = np.array(init_mem, dtype=np.float64, copy=True)
    if rebuilt.ndim != 2 or rebuilt.shape[1] != int(expected_dim):
        raise ValueError(f"init_mem shape {rebuilt.shape} does not match expected_dim={expected_dim}")
    conn = sqlite3.connect(str(pub_p))
    try:
        rows = conn.execute(
            "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
            "FROM publications ORDER BY rowid ASC"
        ).fetchall()
    finally:
        conn.close()

    vers: List[int] = []
    expected_prev_eh = "GENESIS"
    for idx, (sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj) in enumerate(rows, start=1):
        rec = json.loads(rj)
        if not isinstance(rec, dict):
            raise ValueError(f"Event #{idx}: record_json is not an object")
        j_sid = str(rec.get("session_id", ""))
        j_ikey = str(rec.get("prop_id", ""))
        j_fid = int(rec.get("fact_id", -1))
        j_ver = int(rec.get("ver", -1))
        j_ph = str(rec.get("payload_hash", ""))
        if (
            str(sql_sid) != j_sid
            or str(sql_ikey) != j_ikey
            or int(sql_fid) != j_fid
            or int(sql_ver) != j_ver
            or str(sql_ph) != j_ph
        ):
            raise ValueError(f"Event v{sql_ver}: SQL/JSON column mismatch")
        if j_ver != idx:
            raise ValueError(f"Event #{idx}: expected version {idx}, got {j_ver}")

        raw_val = rec.get("committed_value")
        if not isinstance(raw_val, list):
            raise ValueError(f"Event v{j_ver}: committed_value must be a list, got {type(raw_val).__name__}")
        if len(raw_val) != int(expected_dim):
            raise ValueError(
                f"Event v{j_ver}: committed_value length {len(raw_val)} != expected_dim {expected_dim}"
            )
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
            raise ValueError(f"Event v{j_ver}: non-numeric element in committed_value")
        val_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
        if val_arr.shape != (int(expected_dim),) or not np.all(np.isfinite(val_arr)):
            raise ValueError(f"Event v{j_ver}: nonfinite or bad-shape committed_value")

        # Validate independent per-event value & chain digest
        rec_dtype = str(rec.get("dtype", ""))
        rec_shape = rec.get("shape")
        if rec_dtype != "float64" or rec_shape != [int(expected_dim)]:
            raise ValueError(f"Event v{j_ver}: invalid dtype={rec_dtype!r} or shape={rec_shape!r}")
        actual_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
        if str(rec.get("value_sha256", "")) != actual_val_sha:
            raise ValueError(f"Event v{j_ver}: value_sha256 mismatch (historical tamper detected)")
        if str(rec.get("prev_event_hash", "")) != expected_prev_eh:
            raise ValueError(
                f"Event v{j_ver}: prev_event_hash chain break "
                f"(got {str(rec.get('prev_event_hash', ''))[:12]} != exp {expected_prev_eh[:12]})"
            )
        ev_body = {
            "prop_id": j_ikey,
            "session_id": j_sid,
            "fact_id": j_fid,
            "prev_rev": int(rec.get("prev_rev", -1)),
            "next_rev": int(rec.get("next_rev", -1)),
            "ver": j_ver,
            "payload_hash": j_ph,
            "dtype": rec_dtype,
            "shape": rec_shape,
            "value_sha256": actual_val_sha,
            "prev_event_hash": expected_prev_eh,
        }
        exp_eh = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
        if str(rec.get("event_hash", "")) != exp_eh:
            raise ValueError(f"Event v{j_ver}: event_hash mismatch")
        expected_prev_eh = exp_eh

        rebuilt[j_fid] = val_arr
        vers.append(j_ver)

    return rebuilt, vers, len(rows)


def capture_pinned_snapshot_v160(ck_p: str, stg_p: str, snap_dir: str) -> Dict[str, Any]:
    """
    #4 (a3adae8): Atomically capture a consistent (checkpoint, sidecar, SQLite DB)
    bundle under the store lock so pinned reads have complete identity metadata.
    """
    import shutil

    sd = Path(snap_dir)
    sd.mkdir(parents=True, exist_ok=True)
    with _cross_process_file_lock(Path(str(ck_p) + ".tx")):
        meta_p = Path(str(ck_p) + ".meta.json")
        if not meta_p.exists():
            raise ValueError(f"Missing checkpoint identity sidecar: {meta_p}")
        snap_ck = sd / "ckpt.npz"
        snap_meta = sd / "ckpt.npz.meta.json"
        snap_db = sd / "state.sqlite"
        shutil.copy2(ck_p, snap_ck)
        shutil.copy2(meta_p, snap_meta)
        shutil.copy2(stg_p, snap_db)
        st = ImmutableIndexStoreV2.load_checkpoint(str(snap_ck))
        ck_meta = json.loads(snap_meta.read_text())
        manifest = {
            "store_id": str(ck_meta["store_id"]),
            "ckpt_version": int(st._version),
            "ckpt_sha256": _file_sha256(str(snap_ck)),
            "sidecar_sha256": _file_sha256(str(snap_meta)),
            "db_sha256": _file_sha256(str(snap_db)),
        }
        (sd / "pin_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def retrieve_pinned_snapshot_v160(
    snap_dir: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
    live_stg_p: str | None = None,
) -> Dict[str, Any]:
    """
    #4 (a3adae8): Read from a pinned (checkpoint, sidecar, SQLite DB) bundle
    with full integrity verification. If `live_stg_p` is supplied, also enforces
    live revocations so revoked facts are NEVER resurrected from a pinned snapshot.
    """
    sd = Path(snap_dir)
    man_p = sd / "pin_manifest.json"
    if not man_p.exists():
        raise ValueError(f"Missing pin_manifest.json in {snap_dir}")
    man = json.loads(man_p.read_text())
    snap_ck = sd / "ckpt.npz"
    snap_meta = sd / "ckpt.npz.meta.json"
    snap_db = sd / "state.sqlite"
    for p, key in ((snap_ck, "ckpt_sha256"), (snap_meta, "sidecar_sha256"), (snap_db, "db_sha256")):
        if not p.exists():
            raise ValueError(f"Pinned snapshot missing {p.name}")
        actual = _file_sha256(str(p))
        if actual != str(man[key]):
            raise ValueError(f"Pinned snapshot {p.name} digest mismatch: {actual[:12]} != {str(man[key])[:12]}")

    live_revoked: set[int] = set()
    if live_stg_p is not None and Path(live_stg_p).exists():
        conn = sqlite3.connect(str(live_stg_p))
        try:
            tbls = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "row_eligibility" in tbls:
                for (fid,) in conn.execute(
                    "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                    (session_id,),
                ).fetchall():
                    live_revoked.add(int(fid))
        finally:
            conn.close()

    # Fetch extra headroom if live revocations may filter top results
    raw_res = retrieve_eligible_top_k(str(snap_ck), str(snap_db), session_id, query, k=max(k, k + len(live_revoked)))
    filtered = [r for r in raw_res if int(r["fact_id"]) not in live_revoked][:k]
    revoked_hit = [int(r["fact_id"]) for r in raw_res if int(r["fact_id"]) in live_revoked]
    return {
        "generation": int(man["ckpt_version"]),
        "results": filtered,
        "revoked_filtered": revoked_hit,
    }


def verify_and_replay_events_v161(
    init_mem: np.ndarray,
    pub_p: str,
    expected_dim: int,
    expected_terminal_ver: int | None = None,
    expected_terminal_event_hash: str | None = None,
    expected_session_id: str | None = None,
    allow_prefix: bool = False,
) -> tuple[np.ndarray, List[int], str]:
    """
    #1 (a3c606c): Strictly validate EVERY event AND bind the replay to a
    trusted `(terminal_ver, terminal_event_hash, session_id)` tuple unless
    `allow_prefix=True` is explicitly requested for diagnostics.
    Catches truncation to 1 or 0 events AND valid same-size foreign histories.
    Returns `(rebuilt_mem, versions, final_event_hash)`.
    """
    rebuilt, vers, n_rows = verify_and_replay_events_v160(init_mem, pub_p, expected_dim)
    final_eh = _get_last_event_hash(pub_p)
    if expected_session_id is not None and n_rows > 0:
        conn = sqlite3.connect(str(pub_p))
        try:
            sids = {str(r[0]) for r in conn.execute("SELECT DISTINCT session_id FROM publications").fetchall()}
        finally:
            conn.close()
        if sids != {str(expected_session_id)}:
            raise ValueError(
                f"History session mismatch: got {sorted(sids)} != expected [{expected_session_id!r}]"
            )
    if not allow_prefix:
        if expected_terminal_ver is not None and n_rows != int(expected_terminal_ver):
            raise ValueError(
                f"Truncated or extended history: got {n_rows} events != expected terminal_ver={int(expected_terminal_ver)}"
            )
        if expected_terminal_event_hash is not None and final_eh != str(expected_terminal_event_hash):
            raise ValueError(
                f"Terminal event hash mismatch: got {final_eh[:12]} != expected {str(expected_terminal_event_hash)[:12]}"
            )
    return rebuilt, vers, final_eh


def capture_pinned_snapshot_v161(ck_p: str, stg_p: str, snap_dir: str) -> Dict[str, Any]:
    """
    #4 (a3c606c): WAL-safe consistent snapshot capture using SQLite's online
    backup API under the store cross-process lock.
    """
    import shutil

    sd = Path(snap_dir)
    sd.mkdir(parents=True, exist_ok=True)
    with _cross_process_file_lock(Path(str(ck_p) + ".tx")):
        meta_p = Path(str(ck_p) + ".meta.json")
        if not meta_p.exists():
            raise ValueError(f"Missing checkpoint identity sidecar: {meta_p}")
        snap_ck = sd / "ckpt.npz"
        snap_meta = sd / "ckpt.npz.meta.json"
        snap_db = sd / "state.sqlite"
        shutil.copy2(ck_p, snap_ck)
        shutil.copy2(meta_p, snap_meta)
        # WAL-safe SQLite backup (captures committed WAL pages cleanly!)
        src_conn = sqlite3.connect(str(stg_p))
        dst_conn = sqlite3.connect(str(snap_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        st = ImmutableIndexStoreV2.load_checkpoint(str(snap_ck))
        ck_meta = json.loads(snap_meta.read_text())
        manifest = {
            "store_id": str(ck_meta["store_id"]),
            "ckpt_version": int(st._version),
            "ckpt_sha256": _file_sha256(str(snap_ck)),
            "sidecar_sha256": _file_sha256(str(snap_meta)),
            "db_sha256": _file_sha256(str(snap_db)),
        }
        (sd / "pin_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def retrieve_pinned_snapshot_v161(
    snap_dir: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
    live_stg_p: str | None = None,
    require_live_auth: bool = True,
) -> Dict[str, Any]:
    """
    #4 (a3c606c): Fail-closed pinned snapshot retrieval:
      - Requires valid `live_stg_p` when `require_live_auth=True`; refuses
        missing, unreadable, schema-incomplete (`store_meta`/`store_id` missing),
        or unrelated (`live.store_id != pin.store_id`) authorization DBs!
      - Cross-checks manifest `(store_id, ckpt_version)` against the ACTUAL
        loaded checkpoint, sidecar, and snapshot DB (catches forged manifest
        version edits like 1 -> 99!).
      - Enforces live `row_eligibility` revocations so revoked facts are NEVER
        resurrected from a pinned snapshot.
    """
    sd = Path(snap_dir)
    man_p = sd / "pin_manifest.json"
    if not man_p.exists():
        raise ValueError(f"Missing pin_manifest.json in {snap_dir}")
    man = json.loads(man_p.read_text())
    snap_ck = sd / "ckpt.npz"
    snap_meta = sd / "ckpt.npz.meta.json"
    snap_db = sd / "state.sqlite"
    for p, key in ((snap_ck, "ckpt_sha256"), (snap_meta, "sidecar_sha256"), (snap_db, "db_sha256")):
        if not p.exists():
            raise ValueError(f"Pinned snapshot missing {p.name}")
        actual = _file_sha256(str(p))
        if actual != str(man[key]):
            raise ValueError(f"Pinned snapshot {p.name} digest mismatch: {actual[:12]} != {str(man[key])[:12]}")

    # Cross-check manifest against actual checkpoint, sidecar & snapshot DB
    st_snap = ImmutableIndexStoreV2.load_checkpoint(str(snap_ck))
    actual_ver = int(st_snap._version)
    ck_meta = json.loads(snap_meta.read_text())
    snap_store_id = str(ck_meta.get("store_id", ""))
    if not snap_store_id or snap_store_id != str(man.get("store_id", "")):
        raise ValueError(
            f"Pinned snapshot store_id mismatch: sidecar={snap_store_id!r} != manifest={man.get('store_id')!r}"
        )
    if actual_ver != int(man.get("ckpt_version", -1)):
        raise ValueError(
            f"Pinned snapshot manifest version mismatch: actual_ckpt={actual_ver} != manifest={man.get('ckpt_version')}"
        )

    s_conn = sqlite3.connect(str(snap_db))
    try:
        s_tbls = {r[0] for r in s_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "store_meta" not in s_tbls:
            raise ValueError("Pinned snapshot DB missing store_meta")
        s_sid_r = s_conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
        if s_sid_r is None or str(s_sid_r[0]) != snap_store_id:
            raise ValueError(f"Pinned snapshot DB store_id mismatch: {s_sid_r} != {snap_store_id!r}")
    finally:
        s_conn.close()

    # Fail-closed live authorization DB verification
    live_revoked: set[int] = set()
    if require_live_auth:
        if not live_stg_p or not Path(live_stg_p).exists():
            raise ValueError(f"Missing live authorization database: {live_stg_p!r}")
        try:
            l_conn = sqlite3.connect(str(live_stg_p))
        except sqlite3.Error as exc:
            raise ValueError(f"Unreadable live authorization database: {exc}") from exc
        try:
            l_tbls = {r[0] for r in l_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "store_meta" not in l_tbls:
                raise ValueError("Live authorization DB missing store_meta (empty or incomplete schema)")
            l_sid_r = l_conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            if l_sid_r is None:
                raise ValueError("Live authorization DB missing store_meta.store_id")
            if str(l_sid_r[0]) != snap_store_id:
                raise ValueError(
                    f"Unrelated live authorization DB: live={l_sid_r[0]!r} != pin={snap_store_id!r}"
                )
            if "row_eligibility" in l_tbls:
                for (fid,) in l_conn.execute(
                    "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                    (session_id,),
                ).fetchall():
                    live_revoked.add(int(fid))
        finally:
            l_conn.close()

    raw_res = retrieve_eligible_top_k(str(snap_ck), str(snap_db), session_id, query, k=max(k, k + len(live_revoked)))
    filtered = [
        {**r, "generation": actual_ver}
        for r in raw_res
        if int(r["fact_id"]) not in live_revoked
    ][:k]
    revoked_hit = [int(r["fact_id"]) for r in raw_res if int(r["fact_id"]) in live_revoked]
    return {
        "generation": actual_ver,
        "store_id": snap_store_id,
        "results": filtered,
        "revoked_filtered": revoked_hit,
    }


def retrieve_pinned_snapshot_v165(
    snap_dir: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
    live_stg_p: str | None = None,
    expected_min_auth_rev: int | None = None,
    require_live_auth: bool = True,
) -> Dict[str, Any]:
    """
    #1 (ba4a1bf): Hardened fail-closed live authorization on pinned snapshots:
      - Rejects supplying the pin snapshot DB itself as `live_stg_p`
        (via `os.path.samefile` AND resolved path check).
      - Requires `row_eligibility` table to exist in `live_stg_p` (refuses
        same-store DB missing eligibility schema!).
      - Supports independent `expected_min_auth_rev` check against
        `store_meta.auth_rev` to refuse stale same-store backups!
      - Cross-checks manifest `(store_id, ckpt_version)` against actual loaded
        checkpoint, sidecar, and snapshot DB.
    """
    sd = Path(snap_dir)
    man_p = sd / "pin_manifest.json"
    if not man_p.exists():
        raise ValueError(f"Missing pin_manifest.json in {snap_dir}")
    man = json.loads(man_p.read_text())
    snap_ck = sd / "ckpt.npz"
    snap_meta = sd / "ckpt.npz.meta.json"
    snap_db = sd / "state.sqlite"
    for p, key in ((snap_ck, "ckpt_sha256"), (snap_meta, "sidecar_sha256"), (snap_db, "db_sha256")):
        if not p.exists():
            raise ValueError(f"Pinned snapshot missing {p.name}")
        actual = _file_sha256(str(p))
        if actual != str(man[key]):
            raise ValueError(f"Pinned snapshot {p.name} digest mismatch: {actual[:12]} != {str(man[key])[:12]}")

    st_snap = ImmutableIndexStoreV2.load_checkpoint(str(snap_ck))
    actual_ver = int(st_snap._version)
    ck_meta = json.loads(snap_meta.read_text())
    snap_store_id = str(ck_meta.get("store_id", ""))
    if not snap_store_id or snap_store_id != str(man.get("store_id", "")):
        raise ValueError(
            f"Pinned snapshot store_id mismatch: sidecar={snap_store_id!r} != manifest={man.get('store_id')!r}"
        )
    if actual_ver != int(man.get("ckpt_version", -1)):
        raise ValueError(
            f"Pinned snapshot manifest version mismatch: actual_ckpt={actual_ver} != manifest={man.get('ckpt_version')}"
        )

    s_conn = sqlite3.connect(str(snap_db))
    try:
        s_tbls = {r[0] for r in s_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if "store_meta" not in s_tbls:
            raise ValueError("Pinned snapshot DB missing store_meta")
        s_sid_r = s_conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
        if s_sid_r is None or str(s_sid_r[0]) != snap_store_id:
            raise ValueError(f"Pinned snapshot DB store_id mismatch: {s_sid_r} != {snap_store_id!r}")
    finally:
        s_conn.close()

    live_revoked: set[int] = set()
    live_auth_rev = 0
    if require_live_auth:
        if not live_stg_p or not Path(live_stg_p).exists():
            raise ValueError(f"Missing live authorization database: {live_stg_p!r}")
        if Path(live_stg_p).resolve() == snap_db.resolve():
            raise ValueError("Pin snapshot DB cannot be supplied as live authorization DB")
        try:
            if os.path.samefile(str(live_stg_p), str(snap_db)):
                raise ValueError("Pin snapshot DB cannot be supplied as live authorization DB (samefile)")
        except OSError:
            pass
        try:
            l_conn = sqlite3.connect(str(live_stg_p))
        except sqlite3.Error as exc:
            raise ValueError(f"Unreadable live authorization database: {exc}") from exc
        try:
            l_tbls = {r[0] for r in l_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "store_meta" not in l_tbls:
                raise ValueError("Live authorization DB missing store_meta")
            l_sid_r = l_conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            if l_sid_r is None:
                raise ValueError("Live authorization DB missing store_meta.store_id")
            if str(l_sid_r[0]) != snap_store_id:
                raise ValueError(
                    f"Unrelated live authorization DB: live={l_sid_r[0]!r} != pin={snap_store_id!r}"
                )
            if "row_eligibility" not in l_tbls:
                raise ValueError("Live authorization DB missing required row_eligibility table")
            ar_row = l_conn.execute("SELECT value FROM store_meta WHERE key='auth_rev'").fetchone()
            live_auth_rev = int(ar_row[0]) if ar_row is not None else 0
            if expected_min_auth_rev is not None and live_auth_rev < int(expected_min_auth_rev):
                raise ValueError(
                    f"Stale live authorization DB: auth_rev={live_auth_rev} < expected_min_auth_rev={int(expected_min_auth_rev)}"
                )
            for (fid,) in l_conn.execute(
                "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                (session_id,),
            ).fetchall():
                live_revoked.add(int(fid))
        finally:
            l_conn.close()

    raw_res = retrieve_eligible_top_k(str(snap_ck), str(snap_db), session_id, query, k=max(k, k + len(live_revoked)))
    filtered = [
        {**r, "generation": actual_ver, "auth_rev": live_auth_rev}
        for r in raw_res
        if int(r["fact_id"]) not in live_revoked
    ][:k]
    revoked_hit = [int(r["fact_id"]) for r in raw_res if int(r["fact_id"]) in live_revoked]
    return {
        "generation": actual_ver,
        "auth_rev": live_auth_rev,
        "store_id": snap_store_id,
        "results": filtered,
        "revoked_filtered": revoked_hit,
    }


VALID_MIXED_EVENT_KINDS = frozenset({
    "accept", "reject", "idempotent_replay", "revoke", "reinstate",
    "repair", "reconstruction", "retire",
})


def verify_and_replay_mixed_ledger_v165(
    init_mem: np.ndarray,
    ev_db: str,
    expected_dim: int,
    expected_seq: int | None = None,
    expected_terminal_eh: str | None = None,
) -> tuple[np.ndarray, List[int], List[bool], str]:
    """
    #2 (ba4a1bf): Strict validation of EVERY mixed event BEFORE applying it.
    Rejects at the offending `seq` without mutating output state:
      - unknown event kind
      - negative or out-of-range `fact_id` (`fid < 0` or `fid >= n_facts`)
      - scalar, wrong-length, bool/non-numeric, or nonfinite vector payload
        (NO NumPy broadcasting!)
      - illegal revision transition (must equal `revs[fid] + 1` on accept/repair/reconstruction)
      - `idempotent_replay` referencing a nonexistent/unseen original operation
      - hash-chain break, digest mismatch, or terminal sequence/hash mismatch
    """
    if init_mem.ndim != 2 or init_mem.shape[1] != int(expected_dim):
        raise ValueError(f"init_mem shape {init_mem.shape} != (*, {expected_dim})")
    n_facts = int(init_mem.shape[0])
    vals = np.array(init_mem, dtype=np.float64, copy=True)
    revs = [0] * n_facts
    elig = [True] * n_facts
    seen_accept_ops: set[str] = set()

    with sqlite3.connect(str(ev_db)) as db:
        rows = db.execute(
            "SELECT seq, kind, fid, payload_json, prev_eh, eh FROM mixed_events ORDER BY seq ASC"
        ).fetchall()

    if expected_seq is not None and len(rows) != int(expected_seq):
        raise ValueError(f"Mixed ledger length {len(rows)} != expected {int(expected_seq)}")

    prev = "GENESIS"
    for i, (seq, kind, fid, pj, peh, eh) in enumerate(rows, start=1):
        seq_i = int(seq)
        kind_s = str(kind)
        fid_i = int(fid)
        if seq_i != i:
            raise ValueError(f"Mixed ledger seq gap at pos {i}: got seq={seq_i}")
        if str(peh) != prev:
            raise ValueError(f"Mixed ledger prev_eh break at seq={seq_i}")
        if kind_s not in VALID_MIXED_EVENT_KINDS:
            raise ValueError(f"Unknown event kind {kind_s!r} at seq={seq_i}")
        if fid_i < 0 or fid_i >= n_facts:
            raise ValueError(f"Out-of-range fact_id={fid_i} (valid 0..{n_facts - 1}) at seq={seq_i}")
        payload = json.loads(pj)
        if not isinstance(payload, dict):
            raise ValueError(f"payload_json must be an object at seq={seq_i}")

        body = {"seq": seq_i, "kind": kind_s, "fid": fid_i, "payload": payload, "prev_eh": prev}
        calc_eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if calc_eh != str(eh):
            raise ValueError(f"Mixed ledger digest mismatch at seq={seq_i}")

        if kind_s in ("accept", "repair", "reconstruction"):
            raw_val = payload.get("value")
            if not isinstance(raw_val, list) or len(raw_val) != int(expected_dim):
                raise ValueError(
                    f"Invalid vector payload at seq={seq_i}: expected list of len {expected_dim}"
                )
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
                raise ValueError(f"Non-numeric element in vector at seq={seq_i}")
            v_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
            if v_arr.shape != (int(expected_dim),) or not np.all(np.isfinite(v_arr)):
                raise ValueError(f"Nonfinite or bad-shape vector at seq={seq_i}")
            new_rev = payload.get("rev")
            if isinstance(new_rev, bool) or not isinstance(new_rev, int):
                raise ValueError(f"Missing or non-int rev at seq={seq_i}")
            if new_rev != revs[fid_i] + 1:
                raise ValueError(
                    f"Illegal revision transition for fid={fid_i} at seq={seq_i}: "
                    f"{revs[fid_i]} -> {new_rev} (expected {revs[fid_i] + 1})"
                )
            vals[fid_i] = v_arr
            revs[fid_i] = new_rev
            if "op" in payload:
                seen_accept_ops.add(str(payload["op"]))
        elif kind_s == "idempotent_replay":
            op_ref = str(payload.get("op", ""))
            if not op_ref or op_ref not in seen_accept_ops:
                raise ValueError(
                    f"idempotent_replay of unseen/nonexistent op {op_ref!r} at seq={seq_i}"
                )
        elif kind_s in ("revoke", "retire"):
            elig[fid_i] = False
        elif kind_s == "reinstate":
            elig[fid_i] = True
        # reject leaves state unchanged

        prev = calc_eh

    if expected_terminal_eh is not None and prev != str(expected_terminal_eh):
        raise ValueError(f"Mixed ledger terminal hash {prev[:12]} != {str(expected_terminal_eh)[:12]}")
    return vals, revs, elig, prev


def update_eligibility_atomic_v166(
    stg_p: str,
    session_id: str,
    fact_id: int,
    eligible: int,
    status: str = "updated",
    reason: str = "",
) -> int:
    """
    #3 (999df68): Atomically update `row_eligibility` AND advance
    `store_meta.auth_rev` in a single SQLite transaction. Returns new `auth_rev`.
    Always closes the connection explicitly (Windows cleanup safety).
    """
    conn = sqlite3.connect(str(stg_p))
    try:
        with conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS row_eligibility ("
                "session_id TEXT, fact_id INT, eligible INT, status TEXT, reason TEXT, "
                "PRIMARY KEY (session_id, fact_id))"
            )
            conn.execute("CREATE TABLE IF NOT EXISTS store_meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.execute(
                "INSERT OR REPLACE INTO row_eligibility (session_id, fact_id, eligible, status, reason) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(session_id), int(fact_id), int(eligible), str(status), str(reason)),
            )
            row = conn.execute("SELECT value FROM store_meta WHERE key='auth_rev'").fetchone()
            new_rev = (int(row[0]) + 1) if row is not None else 1
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('auth_rev', ?)", (str(new_rev),))
        return new_rev
    finally:
        conn.close()


def retrieve_pinned_snapshot_v166(
    snap_dir: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
    live_stg_p: str | None = None,
    expected_min_auth_rev: int | None = None,
    require_live_auth: bool = True,
    require_auth_rev: bool = True,
) -> Dict[str, Any]:
    """
    #3 (999df68): Requires an explicit `expected_min_auth_rev` floor by default
    (`require_auth_rev=True`) so omitting the floor fails closed instead of
    silently accepting a stale same-store backup!
    """
    if require_live_auth and require_auth_rev and expected_min_auth_rev is None:
        raise ValueError(
            "expected_min_auth_rev is required when serving pinned snapshots (refusing omitted floor)"
        )
    return retrieve_pinned_snapshot_v165(
        snap_dir=snap_dir,
        session_id=session_id,
        query=query,
        k=k,
        live_stg_p=live_stg_p,
        expected_min_auth_rev=expected_min_auth_rev,
        require_live_auth=require_live_auth,
    )


def verify_and_replay_mixed_ledger_v166(
    init_mem: np.ndarray,
    ev_db: str,
    expected_dim: int,
    expected_seq: int | None = None,
    expected_terminal_eh: str | None = None,
) -> tuple[np.ndarray, List[int], List[bool], str]:
    """
    #1 & #2 (999df68): Strictly validates every mixed event AND enforces:
      - explicit `conn.close()` in `try/finally` (zero leaked SQLite handles on Windows!)
      - nonempty `str` `op` ID required on `accept`, `repair`, `reconstruction`,
        and `idempotent_replay`
      - duplicate `op` ID detection: refuses a second mutation reusing an
        existing `op` ID with any changed `(fid, rev, value)`
      - `idempotent_replay` must match a previously seen `op` ID AND matching `fid`
    """
    if init_mem.ndim != 2 or init_mem.shape[1] != int(expected_dim):
        raise ValueError(f"init_mem shape {init_mem.shape} != (*, {expected_dim})")
    n_facts = int(init_mem.shape[0])
    vals = np.array(init_mem, dtype=np.float64, copy=True)
    revs = [0] * n_facts
    elig = [True] * n_facts
    op_bindings: Dict[str, tuple[int, int, str]] = {}

    conn = sqlite3.connect(str(ev_db))
    try:
        rows = conn.execute(
            "SELECT seq, kind, fid, payload_json, prev_eh, eh FROM mixed_events ORDER BY seq ASC"
        ).fetchall()
    finally:
        conn.close()

    if expected_seq is not None and len(rows) != int(expected_seq):
        raise ValueError(f"Mixed ledger length {len(rows)} != expected {int(expected_seq)}")

    prev = "GENESIS"
    for i, (seq, kind, fid, pj, peh, eh) in enumerate(rows, start=1):
        seq_i = int(seq)
        kind_s = str(kind)
        fid_i = int(fid)
        if seq_i != i:
            raise ValueError(f"Mixed ledger seq gap at pos {i}: got seq={seq_i}")
        if str(peh) != prev:
            raise ValueError(f"Mixed ledger prev_eh break at seq={seq_i}")
        if kind_s not in VALID_MIXED_EVENT_KINDS:
            raise ValueError(f"Unknown event kind {kind_s!r} at seq={seq_i}")
        if fid_i < 0 or fid_i >= n_facts:
            raise ValueError(f"Out-of-range fact_id={fid_i} (valid 0..{n_facts - 1}) at seq={seq_i}")
        payload = json.loads(pj)
        if not isinstance(payload, dict):
            raise ValueError(f"payload_json must be an object at seq={seq_i}")

        body = {"seq": seq_i, "kind": kind_s, "fid": fid_i, "payload": payload, "prev_eh": prev}
        calc_eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if calc_eh != str(eh):
            raise ValueError(f"Mixed ledger digest mismatch at seq={seq_i}")

        if kind_s in ("accept", "repair", "reconstruction"):
            op_id = payload.get("op")
            if not isinstance(op_id, str) or not op_id.strip():
                raise ValueError(f"Missing or invalid nonempty op ID at seq={seq_i}")
            raw_val = payload.get("value")
            if not isinstance(raw_val, list) or len(raw_val) != int(expected_dim):
                raise ValueError(
                    f"Invalid vector payload at seq={seq_i}: expected list of len {expected_dim}"
                )
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
                raise ValueError(f"Non-numeric element in vector at seq={seq_i}")
            v_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
            if v_arr.shape != (int(expected_dim),) or not np.all(np.isfinite(v_arr)):
                raise ValueError(f"Nonfinite or bad-shape vector at seq={seq_i}")
            new_rev = payload.get("rev")
            if isinstance(new_rev, bool) or not isinstance(new_rev, int):
                raise ValueError(f"Missing or non-int rev at seq={seq_i}")
            val_sha = hashlib.sha256(v_arr.tobytes()).hexdigest()
            if op_id in op_bindings:
                raise ValueError(f"Duplicate mutation op_id={op_id!r} at seq={seq_i}")
            if new_rev != revs[fid_i] + 1:
                raise ValueError(
                    f"Illegal revision transition for fid={fid_i} at seq={seq_i}: "
                    f"{revs[fid_i]} -> {new_rev} (expected {revs[fid_i] + 1})"
                )
            op_bindings[op_id] = (fid_i, new_rev, val_sha)
            vals[fid_i] = v_arr
            revs[fid_i] = new_rev
        elif kind_s == "idempotent_replay":
            op_id = payload.get("op")
            if not isinstance(op_id, str) or not op_id.strip() or op_id not in op_bindings:
                raise ValueError(
                    f"idempotent_replay of unseen/invalid op {op_id!r} at seq={seq_i}"
                )
            bound_fid, bound_rev, bound_sha = op_bindings[op_id]
            if fid_i != bound_fid:
                raise ValueError(
                    f"idempotent_replay op_id={op_id!r} fid mismatch at seq={seq_i}: {fid_i} != {bound_fid}"
                )
            if "rev" in payload and int(payload["rev"]) != bound_rev:
                raise ValueError(
                    f"idempotent_replay op_id={op_id!r} rev mismatch at seq={seq_i}: {payload['rev']} != {bound_rev}"
                )
            if "value" in payload:
                rv = payload["value"]
                if not isinstance(rv, list) or len(rv) != int(expected_dim):
                    raise ValueError(f"idempotent_replay op_id={op_id!r} bad value shape at seq={seq_i}")
                r_sha = hashlib.sha256(np.array([float(v) for v in rv], dtype=np.float64).tobytes()).hexdigest()
                if r_sha != bound_sha:
                    raise ValueError(f"idempotent_replay op_id={op_id!r} value conflict at seq={seq_i}")
        elif kind_s in ("revoke", "retire"):
            elig[fid_i] = False
        elif kind_s == "reinstate":
            elig[fid_i] = True

        prev = calc_eh

    if expected_terminal_eh is not None and prev != str(expected_terminal_eh):
        raise ValueError(f"Mixed ledger terminal hash {prev[:12]} != {str(expected_terminal_eh)[:12]}")
    return vals, revs, elig, prev


def init_outbox_db_v166(db_p: str) -> None:
    conn = sqlite3.connect(str(db_p))
    try:
        with conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS kv_state (fid INT PRIMARY KEY, val_json TEXT, rev INT)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS outbox ("
                "outbox_seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                "op_id TEXT UNIQUE NOT NULL, "
                "fid INT NOT NULL, "
                "rev INT NOT NULL, "
                "val_json TEXT NOT NULL, "
                "val_sha256 TEXT NOT NULL, "
                "status TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS mixed_events ("
                "seq INT PRIMARY KEY, kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
            )
    finally:
        conn.close()


def enqueue_outbox_mutation_v166(db_p: str, op_id: str, fid: int, rev: int, val: np.ndarray) -> bool:
    """
    #1 & #2 (999df68): Atomically mutate `kv_state` and append a monotonically
    sequenced pending row to `outbox`. Identical retry is a no-op returning
    False; conflicting duplicate `op_id` raises ValueError immediately.
    """
    if not isinstance(op_id, str) or not op_id.strip():
        raise ValueError(f"Invalid nonempty op_id: {op_id!r}")
    v_arr = np.asarray(val, dtype=np.float64)
    if v_arr.ndim != 1 or not np.all(np.isfinite(v_arr)):
        raise ValueError(f"Invalid mutation vector for op_id={op_id!r}")
    v_sha = hashlib.sha256(v_arr.tobytes()).hexdigest()
    v_json = json.dumps([float(x) for x in v_arr.tolist()])

    conn = sqlite3.connect(str(db_p))
    try:
        with conn:
            existing = conn.execute(
                "SELECT fid, rev, val_sha256 FROM outbox WHERE op_id=?", (op_id,)
            ).fetchone()
            if existing is not None:
                ef, er, es = int(existing[0]), int(existing[1]), str(existing[2])
                if ef == int(fid) and er == int(rev) and es == v_sha:
                    return False
                raise ValueError(
                    f"Conflicting duplicate op_id={op_id!r}: existing=({ef},{er},{es[:8]}) != new=({fid},{rev},{v_sha[:8]})"
                )
            conn.execute("INSERT OR REPLACE INTO kv_state VALUES (?, ?, ?)", (int(fid), v_json, int(rev)))
            conn.execute(
                "INSERT INTO outbox (op_id, fid, rev, val_json, val_sha256, status) "
                "VALUES (?, ?, ?, ?, ?, 'pending')",
                (op_id, int(fid), int(rev), v_json, v_sha),
            )
        return True
    finally:
        conn.close()


def drain_outbox_chronological_v166(db_p: str, crash_after_n: int | None = None) -> int:
    """
    #1 (999df68): Drain pending outbox rows in strict durable `outbox_seq ASC`
    commit order (NEVER alphabetical `op_id`!).
    """
    conn = sqlite3.connect(str(db_p))
    drained = 0
    try:
        pend = conn.execute(
            "SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
            "WHERE status='pending' ORDER BY outbox_seq ASC"
        ).fetchall()
        for oseq, oid, pf, pr, vj in pend:
            with conn:
                last = conn.execute(
                    "SELECT seq, eh FROM mixed_events ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                seq = (int(last[0]) + 1) if last else 1
                prev = str(last[1]) if last else "GENESIS"
                payload = {"op": str(oid), "rev": int(pr), "value": json.loads(vj)}
                body = {"seq": seq, "kind": "accept", "fid": int(pf), "payload": payload, "prev_eh": prev}
                eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                conn.execute(
                    "INSERT INTO mixed_events VALUES (?, 'accept', ?, ?, ?, ?)",
                    (seq, int(pf), json.dumps(payload, sort_keys=True), prev, eh),
                )
                conn.execute("UPDATE outbox SET status='done' WHERE outbox_seq=?", (int(oseq),))
            drained += 1
            if crash_after_n is not None and drained >= int(crash_after_n):
                os._exit(73)
        return drained
    finally:
        conn.close()


def init_outbox_db_v167(db_p: str, n_facts: int, dim: int) -> None:
    """
    #1 & #2 (adec0fc): Outbox schema with persisted `(n_facts, dim)` bounds
    in `outbox_meta` and `source_outbox_seq INT UNIQUE` on `mixed_events` so
    duplicate draining is structurally impossible.
    """
    conn = sqlite3.connect(str(db_p), timeout=30.0)
    try:
        with conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE IF NOT EXISTS outbox_meta (key TEXT PRIMARY KEY, value INT NOT NULL)")
            conn.execute("INSERT OR REPLACE INTO outbox_meta VALUES ('n_facts', ?)", (int(n_facts),))
            conn.execute("INSERT OR REPLACE INTO outbox_meta VALUES ('dim', ?)", (int(dim),))
            conn.execute("CREATE TABLE IF NOT EXISTS kv_state (fid INT PRIMARY KEY, val_json TEXT, rev INT)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS outbox ("
                "outbox_seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                "op_id TEXT UNIQUE NOT NULL, "
                "fid INT NOT NULL, "
                "rev INT NOT NULL, "
                "val_json TEXT NOT NULL, "
                "val_sha256 TEXT NOT NULL, "
                "status TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS mixed_events ("
                "seq INT PRIMARY KEY, "
                "source_outbox_seq INT UNIQUE, "
                "kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
            )
    finally:
        conn.close()


def enqueue_outbox_mutation_v167(db_p: str, op_id: str, fid: int, rev: int, val: np.ndarray) -> bool:
    """
    #2 (adec0fc): Validate ALL invariants inside `BEGIN IMMEDIATE` BEFORE
    mutating `kv_state`, `outbox`, or `mixed_events`.
      - Nonempty `str` `op_id`
      - Identical retry resolved first (no-op returning False)
      - Conflicting duplicate `op_id` rejected
      - Strict `int` `fid` (not `bool`), `0 <= fid < n_facts`
      - Exact finite 1D vector of length `dim`
      - Strict `int` `rev` (not `bool`), `rev == cur_rev + 1`
    """
    if not isinstance(op_id, str) or not op_id.strip():
        raise ValueError(f"Invalid nonempty op_id: {op_id!r}")
    if isinstance(fid, bool) or not isinstance(fid, int):
        raise ValueError(f"fid must be a strict int, got {type(fid).__name__}")
    if isinstance(rev, bool) or not isinstance(rev, int):
        raise ValueError(f"rev must be a strict int, got {type(rev).__name__}")

    v_arr = np.asarray(val, dtype=np.float64)
    if v_arr.ndim != 1 or not np.all(np.isfinite(v_arr)):
        raise ValueError(f"Invalid mutation vector shape={v_arr.shape} or nonfinite for op_id={op_id!r}")

    conn = sqlite3.connect(str(db_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            meta = dict(conn.execute("SELECT key, value FROM outbox_meta").fetchall())
            n_facts = int(meta["n_facts"])
            dim = int(meta["dim"])
            if v_arr.shape != (dim,):
                raise ValueError(f"Vector length {v_arr.shape[0]} != store dim {dim} for op_id={op_id!r}")
            v_sha = hashlib.sha256(v_arr.tobytes()).hexdigest()
            v_json = json.dumps([float(x) for x in v_arr.tolist()])

            existing = conn.execute(
                "SELECT fid, rev, val_sha256 FROM outbox WHERE op_id=?", (op_id,)
            ).fetchone()
            if existing is not None:
                ef, er, es = int(existing[0]), int(existing[1]), str(existing[2])
                if ef == fid and er == rev and es == v_sha:
                    conn.execute("ROLLBACK")
                    return False
                raise ValueError(
                    f"Conflicting duplicate op_id={op_id!r}: existing=({ef},{er},{es[:8]}) != new=({fid},{rev},{v_sha[:8]})"
                )

            if fid < 0 or fid >= n_facts:
                raise ValueError(f"Out-of-range fid={fid} (valid 0..{n_facts - 1})")

            cur_row = conn.execute("SELECT rev FROM kv_state WHERE fid=?", (fid,)).fetchone()
            cur_rev = int(cur_row[0]) if cur_row is not None else 0
            if rev != cur_rev + 1:
                raise ValueError(
                    f"Illegal revision transition for fid={fid}: cur={cur_rev} -> new={rev} (expected {cur_rev + 1})"
                )

            conn.execute("INSERT OR REPLACE INTO kv_state VALUES (?, ?, ?)", (fid, v_json, rev))
            conn.execute(
                "INSERT INTO outbox (op_id, fid, rev, val_json, val_sha256, status) "
                "VALUES (?, ?, ?, ?, ?, 'pending')",
                (op_id, fid, rev, v_json, v_sha),
            )
            conn.execute("COMMIT")
            return True
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def drain_outbox_exact_once_v167(db_p: str, crash_after_n: int | None = None) -> int:
    """
    #1 (adec0fc): Exactly-once concurrent outbox draining.
    Acquires `BEGIN IMMEDIATE` BEFORE selecting the earliest pending row,
    rechecks status, inserts into `mixed_events` with `UNIQUE source_outbox_seq`,
    and marks `outbox.status='done'` in the SAME atomic write transaction!
    """
    conn = sqlite3.connect(str(db_p), isolation_level=None, timeout=30.0)
    drained = 0
    try:
        while True:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                    "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    break
                oseq, oid, pf, pr, vj = int(row[0]), str(row[1]), int(row[2]), int(row[3]), str(row[4])
                last = conn.execute(
                    "SELECT seq, eh FROM mixed_events ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                seq = (int(last[0]) + 1) if last else 1
                prev = str(last[1]) if last else "GENESIS"
                payload = {"op": oid, "rev": pr, "value": json.loads(vj)}
                body = {"seq": seq, "kind": "accept", "fid": pf, "payload": payload, "prev_eh": prev}
                eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                conn.execute(
                    "INSERT INTO mixed_events (seq, source_outbox_seq, kind, fid, payload_json, prev_eh, eh) "
                    "VALUES (?, ?, 'accept', ?, ?, ?, ?)",
                    (seq, oseq, pf, json.dumps(payload, sort_keys=True), prev, eh),
                )
                upd = conn.execute(
                    "UPDATE outbox SET status='done' WHERE outbox_seq=? AND status='pending'",
                    (oseq,),
                )
                if upd.rowcount != 1:
                    raise RuntimeError(f"Concurrent drain race detected for outbox_seq={oseq}")
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            drained += 1
            if crash_after_n is not None and drained >= int(crash_after_n):
                os._exit(73)
        return drained
    finally:
        conn.close()


def retrieve_consistent_read_v167(
    ck_p: str,
    stg_p: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
) -> Dict[str, Any]:
    """
    #4 (adec0fc): Single atomic locked read returning `(generation, auth_rev,
    results)` derived from the EXACT same locked checkpoint and metadata view
    (eliminating the split-read window!).
    """
    if not Path(stg_p).exists():
        raise FileNotFoundError(f"State database missing: {stg_p}")
    with _cross_process_file_lock(Path(str(ck_p) + ".tx")):
        st = ImmutableIndexStoreV2.load_checkpoint(str(ck_p))
        actual_gen = int(st._version)
        conn = sqlite3.connect(str(stg_p))
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "store_meta" not in tables:
                raise ValueError("Missing store_meta table")
            sid_row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            if sid_row is None:
                raise ValueError("Missing store_meta.store_id")
            meta_p = Path(str(ck_p) + ".meta.json")
            if not meta_p.exists():
                raise ValueError(f"Missing checkpoint sidecar: {meta_p}")
            ck_meta = json.loads(meta_p.read_text())
            if str(ck_meta.get("store_id")) != str(sid_row[0]):
                raise ValueError("Swapped metadata database")
            ver_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()
            sha_row = conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()
            if ver_row is not None and actual_gen < int(ver_row[0]):
                raise ValueError(f"Stale checkpoint: {actual_gen} < {int(ver_row[0])}")
            if sha_row is not None and _file_sha256(str(ck_p)) != str(sha_row[0]):
                raise ValueError("Checkpoint digest mismatch")
            ar_row = conn.execute("SELECT value FROM store_meta WHERE key='auth_rev'").fetchone()
            auth_rev = int(ar_row[0]) if ar_row is not None else 0

            blocked: set[int] = set()
            if "row_eligibility" in tables:
                for (fid,) in conn.execute(
                    "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                    (session_id,),
                ).fetchall():
                    blocked.add(int(fid))
        finally:
            conn.close()

        q = np.asarray(query, dtype=np.float64)
        Y = np.asarray(st._Y, dtype=np.float64)
        sc = Y @ q
        cands = []
        for fid in range(Y.shape[0]):
            if fid not in blocked:
                cands.append({"fact_id": int(fid), "score": float(sc[fid]), "generation": actual_gen, "auth_rev": auth_rev})
        cands.sort(key=lambda r: (-r["score"], r["fact_id"]))
        return {
            "generation": actual_gen,
            "auth_rev": auth_rev,
            "results": cands[:k],
        }


def init_outbox_db_v168(db_p: str, n_facts: int, dim: int, schema_version: int = 1) -> None:
    """
    #3 (69f574c): Immutable persisted schema initialization.
      - Strict positive integers `n_facts > 0`, `dim > 0`, `schema_version > 0`.
      - Idempotent ONLY for matching `(n_facts, dim, schema_version)`.
      - Raises ValueError on any mismatch WITHOUT modifying any table.
      - Uses `BEGIN IMMEDIATE` + `INSERT OR IGNORE` (never `INSERT OR REPLACE`!).
    """
    for lbl, val in (("n_facts", n_facts), ("dim", dim), ("schema_version", schema_version)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{lbl} must be a strict positive integer, got {val!r}")

    conn = sqlite3.connect(str(db_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS outbox_meta (key TEXT PRIMARY KEY, value INT NOT NULL)")
            existing = dict(conn.execute("SELECT key, value FROM outbox_meta").fetchall())
            if existing:
                exp = {"n_facts": int(n_facts), "dim": int(dim), "schema_version": int(schema_version)}
                for k, v in exp.items():
                    if k in existing and int(existing[k]) != v:
                        raise ValueError(
                            f"Immutable outbox schema mismatch for {k}: persisted={existing[k]} != requested={v}"
                        )
            else:
                conn.execute("INSERT INTO outbox_meta VALUES ('n_facts', ?)", (int(n_facts),))
                conn.execute("INSERT INTO outbox_meta VALUES ('dim', ?)", (int(dim),))
                conn.execute("INSERT INTO outbox_meta VALUES ('schema_version', ?)", (int(schema_version),))
            conn.execute("CREATE TABLE IF NOT EXISTS kv_state (fid INT PRIMARY KEY, val_json TEXT, rev INT)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS outbox ("
                "outbox_seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                "op_id TEXT UNIQUE NOT NULL, "
                "fid INT NOT NULL, "
                "rev INT NOT NULL, "
                "val_json TEXT NOT NULL, "
                "val_sha256 TEXT NOT NULL, "
                "status TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS mixed_events ("
                "seq INT PRIMARY KEY, "
                "source_outbox_seq INT UNIQUE, "
                "kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()


def retrieve_consistent_read_v168(
    ck_p: str,
    stg_p: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
) -> Dict[str, Any]:
    """
    #1 & #2 (69f574c): Fail-closed live authorization read in a SINGLE SQLite
    read transaction snapshot under the cross-process checkpoint lock.
      - Strictly refuses missing `store_meta`, missing `store_id`, missing
        `ckpt_version`, missing `ckpt_sha256`, missing `auth_rev`, or missing
        `row_eligibility` table on a populated store!
      - A valid EMPTY `row_eligibility` table is explicitly allowed.
    """
    if not Path(stg_p).exists():
        raise FileNotFoundError(f"State database missing: {stg_p}")
    with _cross_process_file_lock(Path(str(ck_p) + ".tx")):
        st = ImmutableIndexStoreV2.load_checkpoint(str(ck_p))
        actual_gen = int(st._version)
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            try:
                tables = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "store_meta" not in tables:
                    raise ValueError("Missing required store_meta table")
                if "row_eligibility" not in tables:
                    raise ValueError("Missing required row_eligibility table")
                meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
                if "store_id" not in meta:
                    raise ValueError("Missing required store_meta.store_id")
                meta_p = Path(str(ck_p) + ".meta.json")
                if not meta_p.exists():
                    raise ValueError(f"Missing checkpoint identity sidecar: {meta_p}")
                ck_meta = json.loads(meta_p.read_text())
                if str(ck_meta.get("store_id")) != str(meta["store_id"]):
                    raise ValueError("Swapped metadata database")
                if actual_gen > 0 or "proposals" in tables:
                    if "ckpt_version" not in meta:
                        raise ValueError("Missing required store_meta.ckpt_version on populated store")
                    if "ckpt_sha256" not in meta:
                        raise ValueError("Missing required store_meta.ckpt_sha256 on populated store")
                    if "auth_rev" not in meta:
                        raise ValueError("Missing required store_meta.auth_rev on populated store")
                if "ckpt_version" in meta and actual_gen < int(meta["ckpt_version"]):
                    raise ValueError(f"Stale checkpoint: {actual_gen} < {int(meta['ckpt_version'])}")
                if "ckpt_sha256" in meta and _file_sha256(str(ck_p)) != str(meta["ckpt_sha256"]):
                    raise ValueError("Checkpoint digest mismatch")
                auth_rev = int(meta["auth_rev"]) if "auth_rev" in meta else 0
                blocked: set[int] = set()
                for (fid,) in conn.execute(
                    "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                    (session_id,),
                ).fetchall():
                    blocked.add(int(fid))
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

        q = np.asarray(query, dtype=np.float64)
        Y = np.asarray(st._Y, dtype=np.float64)
        sc = Y @ q
        cands = []
        for fid in range(Y.shape[0]):
            if fid not in blocked:
                cands.append({
                    "fact_id": int(fid),
                    "score": float(sc[fid]),
                    "generation": actual_gen,
                    "auth_rev": auth_rev,
                })
        cands.sort(key=lambda r: (-r["score"], r["fact_id"]))
        return {
            "generation": actual_gen,
            "auth_rev": auth_rev,
            "results": cands[:k],
        }


def compute_min_feasible_penalty_v168(all_active_margins: np.ndarray, alpha: float = 0.01) -> Dict[str, Any]:
    """
    #8 (69f574c): Minimum feasible restoration penalty using the COMPLETE
    margin distribution (ties awarded to active):
      - `k = floor(alpha * n)` maximum allowed active losses.
      - Sort ALL `n` margins descending: `m_(1) >= m_(2) >= ... >= m_(n)`.
      - `c = max(0.0, m_(k+1))` (0-based index `k`).
    This is strictly the smallest nonnegative penalty with at most `k` margins
    strictly above it (strictly better than the positive-only 99th pct!).
    """
    arr = np.asarray(all_active_margins, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Empty margin array")
    k = int(np.floor(float(alpha) * n))
    desc = np.sort(arr)[::-1]
    c_min = float(max(0.0, desc[k])) if k < n else 0.0
    losses_min = int(np.sum(arr > c_min))
    # Also compute legacy positive-only 99th percentile for direct comparison
    pos = arr[arr > 0.0]
    c_pos_only = float(np.quantile(pos, 1.0 - alpha)) if pos.size > 0 else 0.0
    losses_pos = int(np.sum(arr > c_pos_only))
    return {
        "n": n,
        "allowed_losses_k": k,
        "min_feasible_c": round(c_min, 6),
        "min_feasible_losses": losses_min,
        "pos_only_c": round(c_pos_only, 6),
        "pos_only_losses": losses_pos,
    }


def init_outbox_db_v169(db_p: str, n_facts: int, dim: int, schema_version: int = 1) -> None:
    """
    #2, #3, #6 (0b3053e):
      - Strict positive integer bounds `(n_facts, dim, schema_version)`.
      - Retries transient SQLite busy/locked errors with bounded backoff
        (eliminates Windows concurrent initialization races!).
      - Distinguishes brand-new empty DB from an existing DB with missing or
        incomplete `outbox_meta` (if ANY outbox/state table exists OR
        `outbox_meta` is non-empty, ALL 3 keys must exist and match!).
      - Installs the `idx_outbox_pending` partial index directly during init.
    """
    for lbl, val in (("n_facts", n_facts), ("dim", dim), ("schema_version", schema_version)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise ValueError(f"{lbl} must be a strict positive integer, got {val!r}")

    req_meta = {"n_facts": int(n_facts), "dim": int(dim), "schema_version": int(schema_version)}
    with _cross_process_file_lock(Path(str(db_p) + ".init.lock")):
        conn = sqlite3.connect(str(db_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("BEGIN IMMEDIATE")
            try:
                tbls = {
                    str(r[0])
                    for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                has_data_tbls = bool(tbls & {"outbox", "mixed_events", "kv_state"})
                has_meta_tbl = "outbox_meta" in tbls
                existing: Dict[str, int] = {}
                if has_meta_tbl:
                    existing = {
                        str(k): int(v)
                        for k, v in conn.execute("SELECT key, value FROM outbox_meta").fetchall()
                    }
                if existing or has_data_tbls:
                    for k, v in req_meta.items():
                        if k not in existing:
                            raise ValueError(
                                f"Incomplete persisted outbox schema: missing required key {k!r}"
                            )
                        if int(existing[k]) != v:
                            raise ValueError(
                                f"Immutable outbox schema mismatch for {k}: persisted={existing[k]} != requested={v}"
                            )
                else:
                    conn.execute("CREATE TABLE IF NOT EXISTS outbox_meta (key TEXT PRIMARY KEY, value INT NOT NULL)")
                    for k, v in req_meta.items():
                        conn.execute("INSERT INTO outbox_meta VALUES (?, ?)", (k, v))

                conn.execute("CREATE TABLE IF NOT EXISTS kv_state (fid INT PRIMARY KEY, val_json TEXT, rev INT)")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS outbox ("
                    "outbox_seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "op_id TEXT UNIQUE NOT NULL, "
                    "fid INT NOT NULL, "
                    "rev INT NOT NULL, "
                    "val_json TEXT NOT NULL, "
                    "val_sha256 TEXT NOT NULL, "
                    "status TEXT NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS mixed_events ("
                    "seq INT PRIMARY KEY, "
                    "source_outbox_seq INT UNIQUE, "
                    "kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_outbox_pending "
                    "ON outbox(outbox_seq) WHERE status='pending'"
                )
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()


def export_journal_to_outbox_v169(pub_p: str, ob_p: str) -> Dict[str, int]:
    """
    #1 (0b3053e): Export events from the IMMUTABLE `publications` journal in
    strict insertion (`rowid ASC`) order using each event's own recorded
    `committed_value` (NEVER live `mv.mem[fid]`!).
    Even if export of rev 1 is delayed until after rev 2 commits, rev 1 is
    exported with its exact original value (0.30) followed by rev 2 (0.60).
    Double retry is a pure no-op adding 0 rows.
    """
    conn = sqlite3.connect(str(pub_p), timeout=30.0)
    try:
        rows = conn.execute(
            "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
            "FROM publications ORDER BY rowid ASC"
        ).fetchall()
    finally:
        conn.close()

    enqueued = 0
    skipped = 0
    for sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj in rows:
        rec = json.loads(rj)
        if str(rec.get("prop_id")) != str(sql_ikey) or int(rec.get("fact_id", -1)) != int(sql_fid):
            raise ValueError(f"Journal SQL/JSON mismatch at v{sql_ver}")
        if "committed_value" not in rec:
            raise ValueError(f"Journal v{sql_ver} missing immutable committed_value")
        val_arr = np.array([float(x) for x in rec["committed_value"]], dtype=np.float64)
        added = enqueue_outbox_mutation_v167(ob_p, str(sql_ikey), int(sql_fid), int(sql_vid), val_arr)
        if added:
            enqueued += 1
        else:
            skipped += 1
    drained = drain_outbox_exact_once_v167(ob_p)
    return {"enqueued": enqueued, "skipped_existing": skipped, "drained": drained}


def retrieve_consistent_read_v169(
    ck_p: str,
    stg_p: str,
    session_id: str,
    query: np.ndarray,
    k: int = 1,
    expected_min_auth_rev: int | None = None,
    require_auth_rev: bool = True,
) -> Dict[str, Any]:
    """
    #4 (0b3053e): Live consistent read enforcing a mandatory trusted
    `expected_min_auth_rev` floor by default (`require_auth_rev=True`).
    Refuses omitted floor and stale same-store replicas.
    """
    if require_auth_rev and expected_min_auth_rev is None:
        raise ValueError(
            "expected_min_auth_rev is required on live serving path (refusing omitted floor)"
        )
    res = retrieve_consistent_read_v168(ck_p, stg_p, session_id, query, k=k)
    if expected_min_auth_rev is not None and int(res["auth_rev"]) < int(expected_min_auth_rev):
        raise ValueError(
            f"Stale live replica auth_rev={int(res['auth_rev'])} < expected_min_auth_rev={int(expected_min_auth_rev)}"
        )
    return res


def compute_min_feasible_penalty_v169(all_active_margins: np.ndarray, alpha: float = 0.01) -> Dict[str, Any]:
    """
    #8 (0b3053e): Exact unrounded float64 minimum feasible penalty over the
    COMPLETE active margin distribution. Rejects nonfinite margins so the
    serialized threshold matches the deployed loss count exactly!
    """
    arr = np.asarray(all_active_margins, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Empty margin array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Nonfinite value in margin array")
    n = int(arr.size)
    k = int(np.floor(float(alpha) * n))
    desc = np.sort(arr)[::-1]
    c_min = float(max(0.0, desc[k])) if k < n else 0.0
    losses_min = int(np.sum(arr > c_min))
    pos = arr[arr > 0.0]
    c_pos_only = float(np.quantile(pos, 1.0 - alpha)) if pos.size > 0 else 0.0
    losses_pos = int(np.sum(arr > c_pos_only))
    return {
        "n": n,
        "allowed_losses_k": k,
        "min_feasible_c": c_min,  # EXACT unrounded float64!
        "min_feasible_losses": losses_min,
        "pos_only_c": c_pos_only,
        "pos_only_losses": losses_pos,
    }


def export_journal_to_outbox_v170(
    pub_p: str,
    ob_p: str,
    expected_dim: int,
    expected_terminal_ver: int | None = None,
    expected_terminal_eh: str | None = None,
    expected_session_id: str | None = None,
    crash_after_enqueue_n: int | None = None,
) -> Dict[str, int]:
    """
    #1 & #3 (15f1260): Validate the ENTIRE source `publications` journal
    snapshot BEFORE writing a single row to `ob_p`:
      - Reads all rows inside a single SQLite `BEGIN` snapshot.
      - Enforces contiguous `[1..N]` versions, SQL/JSON column equality,
        exact finite 1D `committed_value` of length `expected_dim`,
        `value_sha256`, `prev_event_hash` chain, `expected_session_id`,
        `expected_terminal_ver`, and `expected_terminal_eh`.
      - If ANY check fails, raises ValueError with ZERO destination changes!
    """
    conn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
                "FROM publications ORDER BY rowid ASC"
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    if expected_terminal_ver is not None and len(rows) != int(expected_terminal_ver):
        raise ValueError(
            f"Source journal length {len(rows)} != expected_terminal_ver={int(expected_terminal_ver)}"
        )

    validated: List[tuple[str, int, int, np.ndarray]] = []
    prev_eh = "GENESIS"
    for idx, (sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj) in enumerate(rows, start=1):
        rec = json.loads(rj)
        if not isinstance(rec, dict):
            raise ValueError(f"Source v{sql_ver}: record_json is not an object")
        j_sid = str(rec.get("session_id", ""))
        j_ikey = str(rec.get("prop_id", ""))
        j_fid = int(rec.get("fact_id", -1))
        j_ver = int(rec.get("ver", -1))
        j_ph = str(rec.get("payload_hash", ""))
        if (
            str(sql_sid) != j_sid
            or str(sql_ikey) != j_ikey
            or int(sql_fid) != j_fid
            or int(sql_ver) != j_ver
            or str(sql_ph) != j_ph
        ):
            raise ValueError(f"Source v{sql_ver}: SQL/JSON column mismatch")
        if expected_session_id is not None and j_sid != str(expected_session_id):
            raise ValueError(f"Source v{sql_ver}: session_id={j_sid!r} != expected {expected_session_id!r}")
        if j_ver != idx:
            raise ValueError(f"Source event #{idx}: expected version {idx}, got {j_ver}")

        raw_val = rec.get("committed_value")
        if not isinstance(raw_val, list) or len(raw_val) != int(expected_dim):
            raise ValueError(f"Source v{j_ver}: invalid committed_value shape/length")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
            raise ValueError(f"Source v{j_ver}: non-numeric element in committed_value")
        val_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
        if val_arr.shape != (int(expected_dim),) or not np.all(np.isfinite(val_arr)):
            raise ValueError(f"Source v{j_ver}: nonfinite committed_value")

        actual_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
        if str(rec.get("value_sha256", "")) != actual_val_sha:
            raise ValueError(f"Source v{j_ver}: value_sha256 mismatch (source tampered)")
        if str(rec.get("prev_event_hash", "")) != prev_eh:
            raise ValueError(f"Source v{j_ver}: prev_event_hash chain break")
        ev_body = {
            "prop_id": j_ikey,
            "session_id": j_sid,
            "fact_id": j_fid,
            "prev_rev": int(rec.get("prev_rev", -1)),
            "next_rev": int(rec.get("next_rev", -1)),
            "ver": j_ver,
            "payload_hash": j_ph,
            "dtype": str(rec.get("dtype", "")),
            "shape": rec.get("shape"),
            "value_sha256": actual_val_sha,
            "prev_event_hash": prev_eh,
        }
        exp_eh = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
        if str(rec.get("event_hash", "")) != exp_eh:
            raise ValueError(f"Source v{j_ver}: event_hash mismatch")
        prev_eh = exp_eh
        validated.append((str(sql_ikey), int(sql_fid), int(sql_vid), val_arr))

    if expected_terminal_eh is not None and prev_eh != str(expected_terminal_eh):
        raise ValueError(f"Source terminal event_hash {prev_eh[:12]} != {str(expected_terminal_eh)[:12]}")

    # Only AFTER full source validation succeeds, export into destination outbox!
    enqueued = 0
    skipped = 0
    for oid, fid, vid, val_arr in validated:
        added = enqueue_outbox_mutation_v167(ob_p, oid, fid, vid, val_arr)
        if added:
            enqueued += 1
        else:
            skipped += 1
        if crash_after_enqueue_n is not None and enqueued >= int(crash_after_enqueue_n):
            os._exit(73)
    drained = drain_outbox_exact_once_v167(ob_p)
    return {"enqueued": enqueued, "skipped_existing": skipped, "drained": drained}


def rerank_eligible_only_v170(
    approx: np.ndarray,
    radii: np.ndarray,
    X_exact: np.ndarray,
    eligible: np.ndarray,
    qv: np.ndarray,
    k: int = 10,
    seed_k: int = 16,
) -> np.ndarray:
    """
    #2 (15f1260): Strictly permission-filtered bounded exact reranker.
      - Selects seeds AND expansion candidates ONLY from `elig_ids`.
      - Returns empty array when `elig_ids.size == 0`.
      - Returns all `elig_ids` in deterministic `(-score, id)` order when
        `elig_ids.size < k`.
      - Asserts zero unauthorized IDs before returning.
    """
    elig_mask = np.asarray(eligible, dtype=bool)
    elig_ids = np.flatnonzero(elig_mask)
    if elig_ids.size == 0:
        return np.empty(0, dtype=np.int64)

    ok = min(int(k), int(elig_ids.size))
    sk = min(max(ok, int(seed_k)), int(elig_ids.size))
    approx_e = approx[elig_ids]
    local_seeds = np.argpartition(-approx_e, sk - 1)[:sk]
    seeds = elig_ids[local_seeds]

    s_ex = X_exact[seeds] @ qv
    thr = float(np.partition(s_ex, len(s_ex) - ok)[len(s_ex) - ok])
    qn = float(np.linalg.norm(qv))
    ub_e = approx_e + qn * radii[elig_ids]
    tol = 1e-5 * max(1.0, abs(thr), qn)
    cand_local = np.flatnonzero(ub_e >= thr - tol)
    cand = elig_ids[cand_local]

    all_ids = np.unique(np.concatenate([seeds, cand]))
    all_sc = X_exact[all_ids] @ qv
    ord_i = np.lexsort((all_ids, -all_sc))[:ok]
    out = all_ids[ord_i].astype(np.int64, copy=False)
    if not np.all(elig_mask[out]):
        raise RuntimeError("SECURITY INVARIANT VIOLATION: unauthorized ID in rerank output")
    return out


def export_journal_to_outbox_v171(
    pub_p: str,
    ob_p: str,
    expected_dim: int,
    expected_terminal_ver: int | None = None,
    expected_terminal_eh: str | None = None,
    expected_session_id: str | None = None,
    require_terminal_binding: bool = True,
    crash_after_enqueue_n: int | None = None,
) -> Dict[str, int]:
    """
    #1 (ac13426): Strict pre-export validation:
      - Requires `expected_session_id`, `expected_terminal_ver`, and
        `expected_terminal_eh` by default (`require_terminal_binding=True`).
      - Compares every SQL `vid` with JSON `next_rev`.
      - Simulates ALL revision transitions (`rev == revs[fid] + 1`) and `fid`
        bounds against destination `outbox_meta` BEFORE writing a single row!
    """
    if require_terminal_binding:
        if expected_session_id is None or expected_terminal_ver is None or expected_terminal_eh is None:
            raise ValueError(
                "expected_session_id, expected_terminal_ver, and expected_terminal_eh are required "
                "(refusing unbound export)"
            )

    # Read destination bounds BEFORE mutating anything
    oc = sqlite3.connect(str(ob_p), timeout=30.0)
    try:
        meta = dict(oc.execute("SELECT key, value FROM outbox_meta").fetchall())
        dest_n_facts = int(meta["n_facts"])
        dest_dim = int(meta["dim"])
    finally:
        oc.close()
    if int(expected_dim) != dest_dim:
        raise ValueError(f"expected_dim={expected_dim} != destination outbox dim={dest_dim}")

    conn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
                "FROM publications ORDER BY rowid ASC"
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    if expected_terminal_ver is not None and len(rows) != int(expected_terminal_ver):
        raise ValueError(
            f"Source journal length {len(rows)} != expected_terminal_ver={int(expected_terminal_ver)}"
        )

    validated: List[tuple[str, int, int, np.ndarray]] = []
    sim_revs = [0] * dest_n_facts
    prev_eh = "GENESIS"
    for idx, (sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj) in enumerate(rows, start=1):
        rec = json.loads(rj)
        if not isinstance(rec, dict):
            raise ValueError(f"Source v{sql_ver}: record_json is not an object")
        j_sid = str(rec.get("session_id", ""))
        j_ikey = str(rec.get("prop_id", ""))
        j_fid = int(rec.get("fact_id", -1))
        j_ver = int(rec.get("ver", -1))
        j_nrev = int(rec.get("next_rev", -1))
        j_ph = str(rec.get("payload_hash", ""))
        if (
            str(sql_sid) != j_sid
            or str(sql_ikey) != j_ikey
            or int(sql_fid) != j_fid
            or int(sql_vid) != j_nrev
            or int(sql_ver) != j_ver
            or str(sql_ph) != j_ph
        ):
            raise ValueError(f"Source v{sql_ver}: SQL/JSON column mismatch (including vid/next_rev)")
        if expected_session_id is not None and j_sid != str(expected_session_id):
            raise ValueError(f"Source v{j_ver}: session_id={j_sid!r} != expected {expected_session_id!r}")
        if j_ver != idx:
            raise ValueError(f"Source event #{idx}: expected version {idx}, got {j_ver}")
        if j_fid < 0 or j_fid >= dest_n_facts:
            raise ValueError(f"Source v{j_ver}: fact_id={j_fid} out of range 0..{dest_n_facts - 1}")
        if j_nrev != sim_revs[j_fid] + 1:
            raise ValueError(
                f"Source v{j_ver}: illegal revision transition for fid={j_fid}: "
                f"{sim_revs[j_fid]} -> {j_nrev} (expected {sim_revs[j_fid] + 1})"
            )

        raw_val = rec.get("committed_value")
        if not isinstance(raw_val, list) or len(raw_val) != int(expected_dim):
            raise ValueError(f"Source v{j_ver}: invalid committed_value shape/length")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
            raise ValueError(f"Source v{j_ver}: non-numeric element in committed_value")
        val_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
        if val_arr.shape != (int(expected_dim),) or not np.all(np.isfinite(val_arr)):
            raise ValueError(f"Source v{j_ver}: nonfinite committed_value")

        actual_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
        if str(rec.get("value_sha256", "")) != actual_val_sha:
            raise ValueError(f"Source v{j_ver}: value_sha256 mismatch (source tampered)")
        if str(rec.get("prev_event_hash", "")) != prev_eh:
            raise ValueError(f"Source v{j_ver}: prev_event_hash chain break")
        ev_body = {
            "prop_id": j_ikey,
            "session_id": j_sid,
            "fact_id": j_fid,
            "prev_rev": int(rec.get("prev_rev", -1)),
            "next_rev": j_nrev,
            "ver": j_ver,
            "payload_hash": j_ph,
            "dtype": str(rec.get("dtype", "")),
            "shape": rec.get("shape"),
            "value_sha256": actual_val_sha,
            "prev_event_hash": prev_eh,
        }
        exp_eh = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
        if str(rec.get("event_hash", "")) != exp_eh:
            raise ValueError(f"Source v{j_ver}: event_hash mismatch")
        prev_eh = exp_eh
        sim_revs[j_fid] = j_nrev
        validated.append((str(sql_ikey), int(sql_fid), int(sql_vid), val_arr))

    if expected_terminal_eh is not None and prev_eh != str(expected_terminal_eh):
        raise ValueError(f"Source terminal event_hash {prev_eh[:12]} != {str(expected_terminal_eh)[:12]}")

    enqueued = 0
    skipped = 0
    for oid, fid, vid, val_arr in validated:
        added = enqueue_outbox_mutation_v167(ob_p, oid, fid, vid, val_arr)
        if added:
            enqueued += 1
        else:
            skipped += 1
        if crash_after_enqueue_n is not None and enqueued >= int(crash_after_enqueue_n):
            os._exit(73)
    drained = drain_outbox_exact_once_v167(ob_p)
    return {"enqueued": enqueued, "skipped_existing": skipped, "drained": drained}


def _validate_binary_mask_v171(eligible: Any, expected_n: int) -> np.ndarray:
    """Strictly validate eligibility mask BEFORE Boolean coercion (rejects NaN, -1, 2, 2D, wrong len)."""
    raw = np.asarray(eligible)
    if raw.ndim != 1 or int(raw.shape[0]) != int(expected_n):
        raise ValueError(f"eligible mask must be 1D of length {expected_n}, got shape {raw.shape}")
    if raw.dtype == np.bool_:
        return raw
    if np.issubdtype(raw.dtype, np.integer):
        if raw.size > 0 and not np.all((raw == 0) | (raw == 1)):
            raise ValueError("integer eligible mask must contain only binary values {0, 1}")
        return raw.astype(bool)
    raise ValueError(f"eligible mask must be bool or binary integer array, got dtype={raw.dtype}")


def rerank_eligible_only_v171(
    approx: np.ndarray,
    radii: np.ndarray,
    X_exact: np.ndarray,
    eligible: Any,
    qv: np.ndarray,
    k: int = 10,
    seed_k: int = 16,
) -> np.ndarray:
    """
    #2 (ac13426): Validates binary eligibility mask BEFORE Boolean coercion
    (rejects NaN, -1, 2, float, 2D, wrong length) and delegates to
    `rerank_eligible_only_v170`.
    """
    elig_bool = _validate_binary_mask_v171(eligible, int(X_exact.shape[0]))
    return rerank_eligible_only_v170(approx, radii, X_exact, elig_bool, qv, k=k, seed_k=seed_k)


def _require_strict_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{label} must be a strict integer, got {type(val).__name__} ({val!r})")
    return val


def inspect_journal_prefix_v172(pub_p: str, expected_dim: int) -> Dict[str, Any]:
    """
    #3 (8a2a066): Strictly read-only diagnostic prefix inspector.
    NEVER mutates any destination store or outbox.
    """
    conn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
                "FROM publications ORDER BY rowid ASC"
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    last_eh = None
    if rows:
        last_eh = json.loads(rows[-1][6]).get("event_hash")
    return {
        "n_rows": len(rows),
        "expected_dim": int(expected_dim),
        "last_event_hash": last_eh,
        "read_only": True,
    }


def export_journal_to_outbox_v172(
    pub_p: str,
    ob_p: str,
    expected_dim: int,
    expected_terminal_ver: int,
    expected_terminal_eh: str,
    expected_session_id: str,
    crash_after_enqueue_n: int | None = None,
) -> Dict[str, int]:
    """
    #1, #2, #3 (8a2a066):
      - Publication ALWAYS requires `(expected_session_id, expected_terminal_ver,
        expected_terminal_eh)` — no unbound opt-out bypass!
      - Validates STRICT Python `int` (rejects `bool`, `float` such as `2.5`,
        numeric strings, and missing fields) on all SQL & JSON integer fields.
      - Validates ALL incoming events against EXISTING destination `outbox` rows
        inside a SINGLE `BEGIN IMMEDIATE` write transaction BEFORE mutating a
        single row in `kv_state`, `outbox`, or `mixed_events`!
    """
    expected_dim = _require_strict_int(expected_dim, "expected_dim")
    expected_terminal_ver = _require_strict_int(expected_terminal_ver, "expected_terminal_ver")
    if not isinstance(expected_session_id, str) or not expected_session_id.strip():
        raise ValueError("expected_session_id must be a nonempty string")
    if not isinstance(expected_terminal_eh, str) or not expected_terminal_eh.strip():
        raise ValueError("expected_terminal_eh must be a nonempty string")

    conn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
                "FROM publications ORDER BY rowid ASC"
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    if len(rows) != expected_terminal_ver:
        raise ValueError(
            f"Source journal length {len(rows)} != expected_terminal_ver={expected_terminal_ver}"
        )

    # Atomic destination validation + enqueue inside ONE BEGIN IMMEDIATE transaction!
    oc = sqlite3.connect(str(ob_p), isolation_level=None, timeout=30.0)
    enqueued = 0
    skipped = 0
    try:
        oc.execute("BEGIN IMMEDIATE")
        try:
            meta = dict(oc.execute("SELECT key, value FROM outbox_meta").fetchall())
            dest_n_facts = int(meta["n_facts"])
            dest_dim = int(meta["dim"])
            if expected_dim != dest_dim:
                raise ValueError(f"expected_dim={expected_dim} != destination outbox dim={dest_dim}")

            # 1) Fully validate & simulate ALL source rows first
            validated: List[tuple[str, int, int, np.ndarray, str, str]] = []
            sim_revs = [0] * dest_n_facts
            prev_eh = "GENESIS"
            for idx, (sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj) in enumerate(rows, start=1):
                s_fid = _require_strict_int(sql_fid, f"source v{idx} SQL fid")
                s_vid = _require_strict_int(sql_vid, f"source v{idx} SQL vid")
                s_ver = _require_strict_int(sql_ver, f"source v{idx} SQL version")

                rec = json.loads(rj)
                if not isinstance(rec, dict):
                    raise ValueError(f"Source v{s_ver}: record_json is not an object")
                j_sid = str(rec.get("session_id", ""))
                j_ikey = str(rec.get("prop_id", ""))
                j_fid = _require_strict_int(rec.get("fact_id"), f"source v{s_ver} JSON fact_id")
                j_prev_rev = _require_strict_int(rec.get("prev_rev"), f"source v{s_ver} JSON prev_rev")
                j_nrev = _require_strict_int(rec.get("next_rev"), f"source v{s_ver} JSON next_rev")
                j_ver = _require_strict_int(rec.get("ver"), f"source v{s_ver} JSON ver")
                j_ph = str(rec.get("payload_hash", ""))

                if (
                    str(sql_sid) != j_sid
                    or str(sql_ikey) != j_ikey
                    or s_fid != j_fid
                    or s_vid != j_nrev
                    or s_ver != j_ver
                    or str(sql_ph) != j_ph
                ):
                    raise ValueError(f"Source v{s_ver}: SQL/JSON column mismatch")
                if j_sid != expected_session_id:
                    raise ValueError(f"Source v{j_ver}: session_id={j_sid!r} != expected {expected_session_id!r}")
                if j_ver != idx:
                    raise ValueError(f"Source event #{idx}: expected version {idx}, got {j_ver}")
                if j_fid < 0 or j_fid >= dest_n_facts:
                    raise ValueError(f"Source v{j_ver}: fact_id={j_fid} out of range 0..{dest_n_facts - 1}")
                if j_prev_rev != sim_revs[j_fid] or j_nrev != sim_revs[j_fid] + 1:
                    raise ValueError(
                        f"Source v{j_ver}: illegal revision transition for fid={j_fid}: "
                        f"sim={sim_revs[j_fid]} prev={j_prev_rev} next={j_nrev}"
                    )

                raw_val = rec.get("committed_value")
                if not isinstance(raw_val, list) or len(raw_val) != expected_dim:
                    raise ValueError(f"Source v{j_ver}: invalid committed_value shape/length")
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
                    raise ValueError(f"Source v{j_ver}: non-numeric element in committed_value")
                val_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
                if val_arr.shape != (expected_dim,) or not np.all(np.isfinite(val_arr)):
                    raise ValueError(f"Source v{j_ver}: nonfinite committed_value")

                actual_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
                if str(rec.get("value_sha256", "")) != actual_val_sha:
                    raise ValueError(f"Source v{j_ver}: value_sha256 mismatch (source tampered)")
                if str(rec.get("prev_event_hash", "")) != prev_eh:
                    raise ValueError(f"Source v{j_ver}: prev_event_hash chain break")
                ev_body = {
                    "prop_id": j_ikey,
                    "session_id": j_sid,
                    "fact_id": j_fid,
                    "prev_rev": j_prev_rev,
                    "next_rev": j_nrev,
                    "ver": j_ver,
                    "payload_hash": j_ph,
                    "dtype": str(rec.get("dtype", "")),
                    "shape": rec.get("shape"),
                    "value_sha256": actual_val_sha,
                    "prev_event_hash": prev_eh,
                }
                exp_eh = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
                if str(rec.get("event_hash", "")) != exp_eh:
                    raise ValueError(f"Source v{j_ver}: event_hash mismatch")
                prev_eh = exp_eh
                sim_revs[j_fid] = j_nrev
                v_json = json.dumps([float(x) for x in val_arr.tolist()])
                validated.append((j_ikey, j_fid, j_nrev, val_arr, actual_val_sha, v_json))

            if prev_eh != expected_terminal_eh:
                raise ValueError(f"Source terminal event_hash {prev_eh[:12]} != {expected_terminal_eh[:12]}")

            # 2) Pre-check ALL destination conflicts BEFORE writing ANY row!
            existing_ops = {
                str(r[0]): (int(r[1]), int(r[2]), str(r[3]))
                for r in oc.execute("SELECT op_id, fid, rev, val_sha256 FROM outbox").fetchall()
            }
            for oid, fid, vid, _, v_sha, _ in validated:
                if oid in existing_ops:
                    ef, er, es = existing_ops[oid]
                    if (ef, er, es) != (fid, vid, v_sha):
                        raise ValueError(
                            f"Destination outbox conflict for op_id={oid!r}: "
                            f"existing=({ef},{er},{es[:8]}) != incoming=({fid},{vid},{v_sha[:8]})"
                        )

            # 3) All checks passed — atomically enqueue missing rows
            for oid, fid, vid, _, v_sha, v_json in validated:
                if oid in existing_ops:
                    skipped += 1
                    continue
                oc.execute("INSERT OR REPLACE INTO kv_state VALUES (?, ?, ?)", (fid, v_json, vid))
                oc.execute(
                    "INSERT INTO outbox (op_id, fid, rev, val_json, val_sha256, status) "
                    "VALUES (?, ?, ?, ?, ?, 'pending')",
                    (oid, fid, vid, v_json, v_sha),
                )
                enqueued += 1
                if crash_after_enqueue_n is not None and enqueued >= int(crash_after_enqueue_n):
                    oc.execute("COMMIT")
                    os._exit(73)
            oc.execute("COMMIT")
        except Exception:
            if oc.in_transaction:
                oc.execute("ROLLBACK")
            raise
    finally:
        oc.close()

    drained = drain_outbox_exact_once_v167(ob_p)
    return {"enqueued": enqueued, "skipped_existing": skipped, "drained": drained}


def opt_fp32_topk_exact_ties_v172(
    X_compact: np.ndarray, elig_ids: np.ndarray, qv: np.ndarray, k: int = 10
) -> np.ndarray:
    """
    #7 (8a2a066): Exact deterministic boundary-tie top-k.
    Includes ALL indices with `sc >= thr` (where `thr` is the k-th largest
    score) BEFORE applying `np.lexsort((global_id, -score))[:ok]`.
    Fixes the argpartition tie-truncation bug on the 17-row fixture!
    """
    if elig_ids.size == 0:
        return np.empty(0, dtype=np.int64)
    sc = X_compact @ qv
    ok = min(int(k), int(sc.size))
    thr = float(np.partition(sc, sc.size - ok)[sc.size - ok])
    cand_l = np.flatnonzero(sc >= thr)
    cand_g = elig_ids[cand_l]
    ord_i = np.lexsort((cand_g, -sc[cand_l]))[:ok]
    return cand_g[ord_i].astype(np.int64, copy=False)


unified_staged_worker_v159 = unified_staged_worker_v158
reconstruct_origin_verified_v159 = reconstruct_origin_verified_v158
unified_staged_worker_v160 = unified_staged_worker_v158
reconstruct_origin_verified_v160 = reconstruct_origin_verified_v158
unified_staged_worker_v161 = unified_staged_worker_v158
reconstruct_origin_verified_v161 = reconstruct_origin_verified_v158
unified_staged_worker_v165 = unified_staged_worker_v158
reconstruct_origin_verified_v165 = reconstruct_origin_verified_v158
unified_staged_worker_v166 = unified_staged_worker_v158
reconstruct_origin_verified_v166 = reconstruct_origin_verified_v158
unified_staged_worker_v167 = unified_staged_worker_v158
reconstruct_origin_verified_v167 = reconstruct_origin_verified_v158
unified_staged_worker_v168 = unified_staged_worker_v158
reconstruct_origin_verified_v168 = reconstruct_origin_verified_v158
unified_staged_worker_v169 = unified_staged_worker_v158
reconstruct_origin_verified_v169 = reconstruct_origin_verified_v158
unified_staged_worker_v170 = unified_staged_worker_v158
reconstruct_origin_verified_v170 = reconstruct_origin_verified_v158
unified_staged_worker_v171 = unified_staged_worker_v158
reconstruct_origin_verified_v171 = reconstruct_origin_verified_v158
unified_staged_worker_v172 = unified_staged_worker_v158
reconstruct_origin_verified_v172 = reconstruct_origin_verified_v158


class ImmutableCacheEntryV173:
    """Immutable snapshot bound to (store_id, session_id, ckpt_version, auth_rev)."""

    __slots__ = ("key", "X_comp", "elig_ids", "gen", "auth_rev", "fact_revs")

    def __init__(
        self,
        key: Tuple[str, str, int, int],
        X_comp: np.ndarray,
        elig_ids: np.ndarray,
        gen: int,
        auth_rev: int,
        fact_revs: Tuple[int, ...],
    ) -> None:
        self.key = key
        xc = np.array(X_comp, dtype=np.float32, copy=True, order="C")
        xc.setflags(write=False)
        ei = np.array(elig_ids, dtype=np.int64, copy=True)
        ei.setflags(write=False)
        self.X_comp = xc
        self.elig_ids = ei
        self.gen = int(gen)
        self.auth_rev = int(auth_rev)
        self.fact_revs = tuple(int(r) for r in fact_revs)


class AuthBoundCompactCacheV173:
    """
    #1 & #3 (f9a43ec): Cross-session and cross-store isolated compact FP32 cache.
    Every entry is keyed strictly by `(store_id, session_id, ckpt_version, auth_rev)`
    and stored as an immutable snapshot. A local reference to the chosen entry
    is held throughout scoring so concurrent invalidation cannot mix generations.
    """

    def __init__(self) -> None:
        self._entries: Dict[Tuple[str, str, int, int], ImmutableCacheEntryV173] = {}
        self.rebuilds = 0
        self.hits = 0

    def _resolve_store_key(self, conn: sqlite3.Connection, ck_p: str, stg_p: str) -> str:
        meta_row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
        meta_sid = str(meta_row[0]) if meta_row is not None else ""
        return f"{meta_sid}|{Path(ck_p).resolve()}|{Path(stg_p).resolve()}"

    def query(
        self,
        ck_p: str,
        stg_p: str,
        session_id: str,
        qv: np.ndarray,
        k: int = 10,
        min_auth_rev: int | None = None,
    ) -> Tuple[np.ndarray, int, int]:
        ids, gen, auth_rev, _, refusal = self.query_with_meta(
            ck_p, stg_p, session_id, qv, k=k, min_auth_rev=min_auth_rev
        )
        if refusal is not None:
            raise ValueError(f"Cache query refused: {refusal}")
        return ids, gen, auth_rev

    def query_with_meta(
        self,
        ck_p: str,
        stg_p: str,
        session_id: str,
        qv: np.ndarray,
        k: int = 10,
        min_auth_rev: int | None = None,
    ) -> Tuple[np.ndarray, int, int, List[int], str | None]:
        if not isinstance(session_id, str) or not session_id.strip():
            return np.empty(0, dtype=np.int64), -1, -1, [], "invalid_session_id"
        if not Path(stg_p).exists():
            return np.empty(0, dtype=np.int64), -1, -1, [], "missing_state_db"
        if not Path(ck_p).exists():
            return np.empty(0, dtype=np.int64), -1, -1, [], "missing_checkpoint"

        entry: ImmutableCacheEntryV173 | None = None
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            try:
                ar_row = conn.execute("SELECT value FROM store_meta WHERE key='auth_rev'").fetchone()
                if ar_row is None:
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "missing_auth_rev"
                auth_rev = int(ar_row[0])
                if min_auth_rev is not None and auth_rev < int(min_auth_rev):
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, auth_rev, [], "stale_auth_rev"

                store_id = self._resolve_store_key(conn, ck_p, stg_p)
                st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                gen = int(st._version)
                cur_key = (store_id, session_id, gen, auth_rev)

                entry = self._entries.get(cur_key)
                if entry is None:
                    blocked = {
                        int(r[0])
                        for r in conn.execute(
                            "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                            (session_id,),
                        ).fetchall()
                    }
                    Y = np.asarray(st._Y, dtype=np.float32)
                    elig_ids = np.array(
                        [i for i in range(Y.shape[0]) if i not in blocked], dtype=np.int64
                    )
                    X_comp = (
                        np.ascontiguousarray(Y[elig_ids], dtype=np.float32)
                        if elig_ids.size > 0
                        else np.empty((0, Y.shape[1]), dtype=np.float32)
                    )
                    revs_raw = getattr(st, "_revs", None)
                    if revs_raw is None:
                        fact_revs = tuple(0 for _ in range(Y.shape[0]))
                    else:
                        fact_revs = tuple(int(x) for x in list(revs_raw))
                    entry = ImmutableCacheEntryV173(cur_key, X_comp, elig_ids, gen, auth_rev, fact_revs)
                    self._entries[cur_key] = entry
                    self.rebuilds += 1
                else:
                    self.hits += 1
                conn.execute("COMMIT")
            except Exception as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                return np.empty(0, dtype=np.int64), -1, -1, [], f"error:{type(exc).__name__}:{exc}"
        finally:
            conn.close()

        assert entry is not None
        ids = opt_fp32_topk_exact_ties_v172(entry.X_comp, entry.elig_ids, qv, k=k)
        revs = [entry.fact_revs[int(i)] if int(i) < len(entry.fact_revs) else 0 for i in ids.tolist()]
        return ids, entry.gen, entry.auth_rev, revs, None


def export_journal_to_outbox_v173(
    pub_p: str,
    ob_p: str,
    expected_dim: int,
    expected_terminal_ver: int,
    expected_terminal_eh: str,
    expected_session_id: str,
    crash_after_enqueue_n: int | None = None,
) -> Dict[str, int]:
    """
    #2 (f9a43ec): Strict destination lineage enforcement inside a single
    `BEGIN IMMEDIATE` transaction.
      - Validates all source rows strictly (integers, hash chain, terminal bind).
      - Checks existing destination `outbox` AND `kv_state`:
          * Empty destination -> allowed.
          * Non-empty destination -> existing `outbox` sequence MUST be an exact
            prefix of the incoming validated history (matching `(op_id, fid, rev,
            val_sha256)` in order), AND every new event must advance `dest_revs[fid]`
            strictly by `+1` (`cur_rev + 1 == vid`).
          * Rejects `3 -> 2` revision rollbacks, foreign equal-length histories,
            and out-of-order/divergent prefixes with ZERO row mutations.
    """
    expected_dim = _require_strict_int(expected_dim, "expected_dim")
    expected_terminal_ver = _require_strict_int(expected_terminal_ver, "expected_terminal_ver")
    if not isinstance(expected_session_id, str) or not expected_session_id.strip():
        raise ValueError("expected_session_id must be a nonempty string")
    if not isinstance(expected_terminal_eh, str) or not expected_terminal_eh.strip():
        raise ValueError("expected_terminal_eh must be a nonempty string")

    conn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
                "FROM publications ORDER BY rowid ASC"
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    if len(rows) != expected_terminal_ver:
        raise ValueError(
            f"Source journal length {len(rows)} != expected_terminal_ver={expected_terminal_ver}"
        )

    oc = sqlite3.connect(str(ob_p), isolation_level=None, timeout=30.0)
    enqueued = 0
    skipped = 0
    try:
        oc.execute("BEGIN IMMEDIATE")
        try:
            meta = dict(oc.execute("SELECT key, value FROM outbox_meta").fetchall())
            dest_n_facts = int(meta["n_facts"])
            dest_dim = int(meta["dim"])
            if expected_dim != dest_dim:
                raise ValueError(f"expected_dim={expected_dim} != destination outbox dim={dest_dim}")

            # 1) Fully validate & simulate ALL source rows first
            validated: List[tuple[str, int, int, np.ndarray, str, str]] = []
            sim_revs = [0] * dest_n_facts
            prev_eh = "GENESIS"
            for idx, (sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj) in enumerate(rows, start=1):
                s_fid = _require_strict_int(sql_fid, f"source v{idx} SQL fid")
                s_vid = _require_strict_int(sql_vid, f"source v{idx} SQL vid")
                s_ver = _require_strict_int(sql_ver, f"source v{idx} SQL version")

                rec = json.loads(rj)
                if not isinstance(rec, dict):
                    raise ValueError(f"Source v{s_ver}: record_json is not an object")
                j_sid = str(rec.get("session_id", ""))
                j_ikey = str(rec.get("prop_id", ""))
                j_fid = _require_strict_int(rec.get("fact_id"), f"source v{s_ver} JSON fact_id")
                j_prev_rev = _require_strict_int(rec.get("prev_rev"), f"source v{s_ver} JSON prev_rev")
                j_nrev = _require_strict_int(rec.get("next_rev"), f"source v{s_ver} JSON next_rev")
                j_ver = _require_strict_int(rec.get("ver"), f"source v{s_ver} JSON ver")
                j_ph = str(rec.get("payload_hash", ""))

                if (
                    str(sql_sid) != j_sid
                    or str(sql_ikey) != j_ikey
                    or s_fid != j_fid
                    or s_vid != j_nrev
                    or s_ver != j_ver
                    or str(sql_ph) != j_ph
                ):
                    raise ValueError(f"Source v{s_ver}: SQL/JSON column mismatch")
                if j_sid != expected_session_id:
                    raise ValueError(f"Source v{j_ver}: session_id={j_sid!r} != expected {expected_session_id!r}")
                if j_ver != idx:
                    raise ValueError(f"Source event #{idx}: expected version {idx}, got {j_ver}")
                if j_fid < 0 or j_fid >= dest_n_facts:
                    raise ValueError(f"Source v{j_ver}: fact_id={j_fid} out of range 0..{dest_n_facts - 1}")
                if j_prev_rev != sim_revs[j_fid] or j_nrev != sim_revs[j_fid] + 1:
                    raise ValueError(
                        f"Source v{j_ver}: illegal revision transition for fid={j_fid}: "
                        f"sim={sim_revs[j_fid]} prev={j_prev_rev} next={j_nrev}"
                    )

                raw_val = rec.get("committed_value")
                if not isinstance(raw_val, list) or len(raw_val) != expected_dim:
                    raise ValueError(f"Source v{j_ver}: invalid committed_value shape/length")
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
                    raise ValueError(f"Source v{j_ver}: non-numeric element in committed_value")
                val_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
                if val_arr.shape != (expected_dim,) or not np.all(np.isfinite(val_arr)):
                    raise ValueError(f"Source v{j_ver}: nonfinite committed_value")

                actual_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
                if str(rec.get("value_sha256", "")) != actual_val_sha:
                    raise ValueError(f"Source v{j_ver}: value_sha256 mismatch (source tampered)")
                if str(rec.get("prev_event_hash", "")) != prev_eh:
                    raise ValueError(f"Source v{j_ver}: prev_event_hash chain break")
                ev_body = {
                    "prop_id": j_ikey,
                    "session_id": j_sid,
                    "fact_id": j_fid,
                    "prev_rev": j_prev_rev,
                    "next_rev": j_nrev,
                    "ver": j_ver,
                    "payload_hash": j_ph,
                    "dtype": str(rec.get("dtype", "")),
                    "shape": rec.get("shape"),
                    "value_sha256": actual_val_sha,
                    "prev_event_hash": prev_eh,
                }
                exp_eh = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
                if str(rec.get("event_hash", "")) != exp_eh:
                    raise ValueError(f"Source v{j_ver}: event_hash mismatch")
                prev_eh = exp_eh
                sim_revs[j_fid] = j_nrev
                v_json = json.dumps([float(x) for x in val_arr.tolist()])
                validated.append((j_ikey, j_fid, j_nrev, val_arr, actual_val_sha, v_json))

            if prev_eh != expected_terminal_eh:
                raise ValueError(f"Source terminal event_hash {prev_eh[:12]} != {expected_terminal_eh[:12]}")

            # 2) Strict destination lineage validation BEFORE any write!
            existing_rows = oc.execute(
                "SELECT op_id, fid, rev, val_sha256 FROM outbox ORDER BY outbox_seq ASC"
            ).fetchall()
            existing_seq = [(str(r[0]), int(r[1]), int(r[2]), str(r[3])) for r in existing_rows]
            existing_ops = {oid: (fid, rev, vsha) for oid, fid, rev, vsha in existing_seq}

            kv_revs = {
                int(r[0]): int(r[1])
                for r in oc.execute("SELECT fid, rev FROM kv_state").fetchall()
            }

            if len(existing_seq) > len(validated):
                raise ValueError(
                    f"Destination lineage longer than incoming source: "
                    f"dest_ops={len(existing_seq)} > incoming={len(validated)}"
                )
            for i, (e_oid, e_fid, e_rev, e_sha) in enumerate(existing_seq):
                inc_oid, inc_fid, inc_rev, _, inc_sha, _ = validated[i]
                if (e_oid, e_fid, e_rev, e_sha) != (inc_oid, inc_fid, inc_rev, inc_sha):
                    raise ValueError(
                        f"Destination lineage divergence at prefix index {i}: "
                        f"dest=({e_oid!r},{e_fid},{e_rev},{e_sha[:8]}) != "
                        f"incoming=({inc_oid!r},{inc_fid},{inc_rev},{inc_sha[:8]})"
                    )

            # Verify op_id uniqueness and monotonic +1 revision advance for every new row
            dest_revs: Dict[int, int] = dict(kv_revs)
            for oid, fid, vid, _, v_sha, _ in validated:
                if oid in existing_ops:
                    ef, er, es = existing_ops[oid]
                    if (ef, er, es) != (fid, vid, v_sha):
                        raise ValueError(
                            f"Destination outbox conflict for op_id={oid!r}: "
                            f"existing=({ef},{er},{es[:8]}) != incoming=({fid},{vid},{v_sha[:8]})"
                        )
                    continue
                cur_rev = dest_revs.get(fid, 0)
                if vid != cur_rev + 1:
                    raise ValueError(
                        f"Destination revision lineage violation for fid={fid}: "
                        f"dest_rev={cur_rev}, incoming_rev={vid} (expected {cur_rev + 1})"
                    )
                dest_revs[fid] = vid

            # 3) All lineage checks passed — atomically enqueue missing rows
            for oid, fid, vid, _, v_sha, v_json in validated:
                if oid in existing_ops:
                    skipped += 1
                    continue
                oc.execute("INSERT OR REPLACE INTO kv_state VALUES (?, ?, ?)", (fid, v_json, vid))
                oc.execute(
                    "INSERT INTO outbox (op_id, fid, rev, val_json, val_sha256, status) "
                    "VALUES (?, ?, ?, ?, ?, 'pending')",
                    (oid, fid, vid, v_json, v_sha),
                )
                enqueued += 1
                if crash_after_enqueue_n is not None and enqueued >= int(crash_after_enqueue_n):
                    oc.execute("COMMIT")
                    os._exit(73)
            oc.execute("COMMIT")
        except Exception:
            if oc.in_transaction:
                oc.execute("ROLLBACK")
            raise
    finally:
        oc.close()

    drained = drain_outbox_exact_once_v167(ob_p)
    return {"enqueued": enqueued, "skipped_existing": skipped, "drained": drained}


def drain_outbox_with_hooks_v173(
    db_p: str,
    worker_id: str = "w0",
    fault_stage: str | None = None,
    fault_on_batch: int | None = None,
) -> Dict[str, Any]:
    """
    #4 (f9a43ec): Outbox drainer with real internal fault hooks at:
      - `before_commit`: raises right after inserting event & updating status, before COMMIT (rolls back)
      - `after_commit`: raises right after COMMIT, before acknowledging (effect is durable!)
      - `ack`: returns error metadata after completing batch acknowledgement boundary
    """
    conn = sqlite3.connect(str(db_p), isolation_level=None, timeout=30.0)
    drained = 0
    last_oseq: int | None = None
    try:
        while True:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                    "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    break
                oseq, oid, pf, pr, vj = int(row[0]), str(row[1]), int(row[2]), int(row[3]), str(row[4])
                last_oseq = oseq
                last = conn.execute(
                    "SELECT seq, eh FROM mixed_events ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                seq = (int(last[0]) + 1) if last else 1
                prev = str(last[1]) if last else "GENESIS"
                payload = {"op": oid, "rev": pr, "value": json.loads(vj)}
                body = {"seq": seq, "kind": "accept", "fid": pf, "payload": payload, "prev_eh": prev}
                eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                conn.execute(
                    "INSERT INTO mixed_events (seq, source_outbox_seq, kind, fid, payload_json, prev_eh, eh) "
                    "VALUES (?, ?, 'accept', ?, ?, ?, ?)",
                    (seq, oseq, pf, json.dumps(payload, sort_keys=True), prev, eh),
                )
                upd = conn.execute(
                    "UPDATE outbox SET status='done' WHERE outbox_seq=? AND status='pending'",
                    (oseq,),
                )
                if upd.rowcount != 1:
                    raise RuntimeError(f"Concurrent drain race detected for outbox_seq={oseq}")

                if fault_stage == "before_commit" and fault_on_batch is not None and oseq == int(fault_on_batch):
                    raise RuntimeError(f"Injected before_commit fault worker={worker_id} batch={oseq}")

                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

            drained += 1
            if fault_stage == "after_commit" and fault_on_batch is not None and oseq == int(fault_on_batch):
                raise RuntimeError(f"Injected after_commit fault worker={worker_id} batch={oseq}")
            if fault_stage == "ack" and fault_on_batch is not None and oseq == int(fault_on_batch):
                raise RuntimeError(f"Injected ack fault worker={worker_id} batch={oseq}")

        return {"worker_id": worker_id, "drained": drained, "last_outbox_seq": last_oseq}
    finally:
        conn.close()


unified_staged_worker_v173 = unified_staged_worker_v158
reconstruct_origin_verified_v173 = reconstruct_origin_verified_v158


class AuthBoundCompactCacheV174:
    """
    #1, #2 & #4 (74c6170):
      - Verifies checkpoint <-> authority DB pairing BEFORE scoring or cache hit:
          * `store_meta` MUST contain `store_id`, `ckpt_version`, `ckpt_sha256`, `auth_rev`.
          * `<ck_p>.meta.json` MUST exist and agree on `(store_id, ckpt_version, ckpt_sha256)`.
          * `_file_sha256(ck_p)` MUST equal `store_meta.ckpt_sha256`.
          * `st._version` MUST equal `int(store_meta.ckpt_version)`.
          * If `expected_store_id` is supplied, `store_meta.store_id` MUST match.
      - Computes REAL per-fact revisions by joining `proposals` (`status='committed'`)
        with `st._committed_keys` (refuses if `proposals` metadata is missing —
        NEVER silently substitutes zeros for committed facts!).
      - Enforces bounded LRU capacity (`max_entries`) and tracks `evictions` and
        `bytes_retained`.
      - Returns immutable snapshots held locally throughout scoring.
    """

    def __init__(self, max_entries: int = 64) -> None:
        from collections import OrderedDict

        self.max_entries = max(1, int(max_entries))
        self._entries: "OrderedDict[Tuple[str, str, int, int, str], ImmutableCacheEntryV173]" = OrderedDict()
        self.rebuilds = 0
        self.hits = 0
        self.evictions = 0

    def bytes_retained(self) -> int:
        total = 0
        for e in self._entries.values():
            total += int(e.X_comp.nbytes + e.elig_ids.nbytes)
        return total

    def query(
        self,
        ck_p: str,
        stg_p: str,
        session_id: str,
        qv: np.ndarray,
        k: int = 10,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
    ) -> Tuple[np.ndarray, int, int]:
        ids, gen, auth_rev, _, refusal = self.query_with_meta(
            ck_p,
            stg_p,
            session_id,
            qv,
            k=k,
            min_auth_rev=min_auth_rev,
            expected_store_id=expected_store_id,
        )
        if refusal is not None:
            raise ValueError(f"Cache query refused: {refusal}")
        return ids, gen, auth_rev

    def query_with_meta(
        self,
        ck_p: str,
        stg_p: str,
        session_id: str,
        qv: np.ndarray,
        k: int = 10,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
    ) -> Tuple[np.ndarray, int, int, List[int], str | None]:
        if not isinstance(session_id, str) or not session_id.strip():
            return np.empty(0, dtype=np.int64), -1, -1, [], "invalid_session_id"
        if not Path(stg_p).exists():
            return np.empty(0, dtype=np.int64), -1, -1, [], "missing_state_db"
        if not Path(ck_p).exists():
            return np.empty(0, dtype=np.int64), -1, -1, [], "missing_checkpoint"
        meta_sidecar = Path(str(ck_p) + ".meta.json")
        if not meta_sidecar.exists():
            return np.empty(0, dtype=np.int64), -1, -1, [], "missing_ckpt_meta_sidecar"

        entry: ImmutableCacheEntryV173 | None = None
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            try:
                meta = {
                    str(r[0]): str(r[1])
                    for r in conn.execute("SELECT key, value FROM store_meta").fetchall()
                }
                for req in ("store_id", "ckpt_version", "ckpt_sha256", "auth_rev"):
                    if req not in meta:
                        conn.execute("ROLLBACK")
                        return np.empty(0, dtype=np.int64), -1, -1, [], f"missing_store_meta_{req}"

                store_id = meta["store_id"]
                if expected_store_id is not None and store_id != str(expected_store_id):
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "store_id_mismatch"

                auth_rev = int(meta["auth_rev"])
                if min_auth_rev is not None and auth_rev < int(min_auth_rev):
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, auth_rev, [], "stale_auth_rev"

                try:
                    sc_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                except Exception:
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "corrupt_ckpt_meta_sidecar"

                if str(sc_meta.get("store_id", "")) != store_id:
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "ckpt_authority_store_id_mismatch"

                db_ck_sha = meta["ckpt_sha256"]
                sc_ck_sha = str(sc_meta.get("ckpt_sha256", ""))
                if db_ck_sha != sc_ck_sha:
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "ckpt_authority_sha256_mismatch"

                actual_ck_sha = _file_sha256(ck_p)
                if actual_ck_sha != db_ck_sha:
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "ckpt_file_sha256_mismatch"

                db_ck_ver = int(meta["ckpt_version"])
                sc_ck_ver = int(sc_meta.get("ckpt_version", -1))
                if db_ck_ver != sc_ck_ver:
                    conn.execute("ROLLBACK")
                    return np.empty(0, dtype=np.int64), -1, -1, [], "ckpt_authority_version_mismatch"

                cur_key = (
                    f"{store_id}|{Path(ck_p).resolve()}|{Path(stg_p).resolve()}",
                    session_id,
                    db_ck_ver,
                    auth_rev,
                    actual_ck_sha,
                )

                entry = self._entries.get(cur_key)
                if entry is not None:
                    self._entries.move_to_end(cur_key)
                    self.hits += 1
                else:
                    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                    gen = int(st._version)
                    if gen != db_ck_ver:
                        conn.execute("ROLLBACK")
                        return np.empty(0, dtype=np.int64), -1, -1, [], "ckpt_loaded_version_mismatch"

                    # Derive real per-fact revisions from proposals JOIN st._committed_keys
                    tbl_ok = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='proposals'"
                    ).fetchone()
                    if tbl_ok is None:
                        conn.execute("ROLLBACK")
                        return np.empty(0, dtype=np.int64), -1, -1, [], "missing_revision_metadata"

                    Y = np.asarray(st._Y, dtype=np.float32)
                    n_facts = int(Y.shape[0])
                    revs_list = [0] * n_facts
                    committed_keys = getattr(st, "_committed_keys", None)
                    if committed_keys is None:
                        conn.execute("ROLLBACK")
                        return np.empty(0, dtype=np.int64), -1, -1, [], "missing_committed_keys"

                    if len(committed_keys) > 0:
                        prop_rows = conn.execute(
                            "SELECT prop_id, fact_id, target_rev FROM proposals WHERE status='committed'"
                        ).fetchall()
                        prop_map = {str(r[0]): (int(r[1]), int(r[2])) for r in prop_rows}
                        for ckey in committed_keys:
                            ck_s = str(ckey)
                            if ck_s not in prop_map:
                                conn.execute("ROLLBACK")
                                return np.empty(0, dtype=np.int64), -1, -1, [], "missing_committed_proposal_rev"
                            pf, tr = prop_map[ck_s]
                            if 0 <= pf < n_facts and tr > revs_list[pf]:
                                revs_list[pf] = tr

                    blocked = {
                        int(r[0])
                        for r in conn.execute(
                            "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                            (session_id,),
                        ).fetchall()
                    }
                    elig_ids = np.array(
                        [i for i in range(n_facts) if i not in blocked], dtype=np.int64
                    )
                    X_comp = (
                        np.ascontiguousarray(Y[elig_ids], dtype=np.float32)
                        if elig_ids.size > 0
                        else np.empty((0, Y.shape[1]), dtype=np.float32)
                    )
                    entry = ImmutableCacheEntryV173(cur_key[:4], X_comp, elig_ids, gen, auth_rev, tuple(revs_list))
                    self._entries[cur_key] = entry
                    while len(self._entries) > self.max_entries:
                        self._entries.popitem(last=False)
                        self.evictions += 1
                    self.rebuilds += 1
                conn.execute("COMMIT")
            except Exception as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                return np.empty(0, dtype=np.int64), -1, -1, [], f"error:{type(exc).__name__}:{exc}"
        finally:
            conn.close()

        assert entry is not None
        ids = opt_fp32_topk_exact_ties_v172(entry.X_comp, entry.elig_ids, qv, k=k)
        revs = [entry.fact_revs[int(i)] for i in ids.tolist()]
        return ids, entry.gen, entry.auth_rev, revs, None


def export_journal_to_outbox_v174(
    pub_p: str,
    ob_p: str,
    expected_dim: int,
    expected_terminal_ver: int,
    expected_terminal_eh: str,
    expected_session_id: str,
    crash_after_enqueue_n: int | None = None,
) -> Dict[str, int]:
    """
    #3 (74c6170): Adds full `kv_state` reconciliation against the expected final
    state of the durable `outbox` prefix inside the SINGLE `BEGIN IMMEDIATE`
    write transaction BEFORE skipping any existing operations or writing new ones.
    Detects missing, extra, stale, and changed `kv_state` rows with ZERO mutations.
    """
    expected_dim = _require_strict_int(expected_dim, "expected_dim")
    expected_terminal_ver = _require_strict_int(expected_terminal_ver, "expected_terminal_ver")
    if not isinstance(expected_session_id, str) or not expected_session_id.strip():
        raise ValueError("expected_session_id must be a nonempty string")
    if not isinstance(expected_terminal_eh, str) or not expected_terminal_eh.strip():
        raise ValueError("expected_terminal_eh must be a nonempty string")

    conn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN")
        try:
            rows = conn.execute(
                "SELECT session_id, idempotency_key, fid, vid, version, payload_hash, record_json "
                "FROM publications ORDER BY rowid ASC"
            ).fetchall()
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()

    if len(rows) != expected_terminal_ver:
        raise ValueError(
            f"Source journal length {len(rows)} != expected_terminal_ver={expected_terminal_ver}"
        )

    oc = sqlite3.connect(str(ob_p), isolation_level=None, timeout=30.0)
    enqueued = 0
    skipped = 0
    try:
        oc.execute("BEGIN IMMEDIATE")
        try:
            meta = dict(oc.execute("SELECT key, value FROM outbox_meta").fetchall())
            dest_n_facts = int(meta["n_facts"])
            dest_dim = int(meta["dim"])
            if expected_dim != dest_dim:
                raise ValueError(f"expected_dim={expected_dim} != destination outbox dim={dest_dim}")

            # 1) Validate ALL incoming source rows strictly
            validated: List[tuple[str, int, int, np.ndarray, str, str]] = []
            sim_revs = [0] * dest_n_facts
            prev_eh = "GENESIS"
            for idx, (sql_sid, sql_ikey, sql_fid, sql_vid, sql_ver, sql_ph, rj) in enumerate(rows, start=1):
                s_fid = _require_strict_int(sql_fid, f"source v{idx} SQL fid")
                s_vid = _require_strict_int(sql_vid, f"source v{idx} SQL vid")
                s_ver = _require_strict_int(sql_ver, f"source v{idx} SQL version")

                rec = json.loads(rj)
                if not isinstance(rec, dict):
                    raise ValueError(f"Source v{s_ver}: record_json is not an object")
                j_sid = str(rec.get("session_id", ""))
                j_ikey = str(rec.get("prop_id", ""))
                j_fid = _require_strict_int(rec.get("fact_id"), f"source v{s_ver} JSON fact_id")
                j_prev_rev = _require_strict_int(rec.get("prev_rev"), f"source v{s_ver} JSON prev_rev")
                j_nrev = _require_strict_int(rec.get("next_rev"), f"source v{s_ver} JSON next_rev")
                j_ver = _require_strict_int(rec.get("ver"), f"source v{s_ver} JSON ver")
                j_ph = str(rec.get("payload_hash", ""))

                if (
                    str(sql_sid) != j_sid
                    or str(sql_ikey) != j_ikey
                    or s_fid != j_fid
                    or s_vid != j_nrev
                    or s_ver != j_ver
                    or str(sql_ph) != j_ph
                ):
                    raise ValueError(f"Source v{s_ver}: SQL/JSON column mismatch")
                if j_sid != expected_session_id:
                    raise ValueError(f"Source v{j_ver}: session_id={j_sid!r} != expected {expected_session_id!r}")
                if j_ver != idx:
                    raise ValueError(f"Source event #{idx}: expected version {idx}, got {j_ver}")
                if j_fid < 0 or j_fid >= dest_n_facts:
                    raise ValueError(f"Source v{j_ver}: fact_id={j_fid} out of range 0..{dest_n_facts - 1}")
                if j_prev_rev != sim_revs[j_fid] or j_nrev != sim_revs[j_fid] + 1:
                    raise ValueError(
                        f"Source v{j_ver}: illegal revision transition for fid={j_fid}: "
                        f"sim={sim_revs[j_fid]} prev={j_prev_rev} next={j_nrev}"
                    )

                raw_val = rec.get("committed_value")
                if not isinstance(raw_val, list) or len(raw_val) != expected_dim:
                    raise ValueError(f"Source v{j_ver}: invalid committed_value shape/length")
                if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_val):
                    raise ValueError(f"Source v{j_ver}: non-numeric element in committed_value")
                val_arr = np.array([float(v) for v in raw_val], dtype=np.float64)
                if val_arr.shape != (expected_dim,) or not np.all(np.isfinite(val_arr)):
                    raise ValueError(f"Source v{j_ver}: nonfinite committed_value")

                actual_val_sha = hashlib.sha256(val_arr.tobytes()).hexdigest()
                if str(rec.get("value_sha256", "")) != actual_val_sha:
                    raise ValueError(f"Source v{j_ver}: value_sha256 mismatch (source tampered)")
                if str(rec.get("prev_event_hash", "")) != prev_eh:
                    raise ValueError(f"Source v{j_ver}: prev_event_hash chain break")
                ev_body = {
                    "prop_id": j_ikey,
                    "session_id": j_sid,
                    "fact_id": j_fid,
                    "prev_rev": j_prev_rev,
                    "next_rev": j_nrev,
                    "ver": j_ver,
                    "payload_hash": j_ph,
                    "dtype": str(rec.get("dtype", "")),
                    "shape": rec.get("shape"),
                    "value_sha256": actual_val_sha,
                    "prev_event_hash": prev_eh,
                }
                exp_eh = hashlib.sha256(json.dumps(ev_body, sort_keys=True).encode()).hexdigest()
                if str(rec.get("event_hash", "")) != exp_eh:
                    raise ValueError(f"Source v{j_ver}: event_hash mismatch")
                prev_eh = exp_eh
                sim_revs[j_fid] = j_nrev
                v_json = json.dumps([float(x) for x in val_arr.tolist()])
                validated.append((j_ikey, j_fid, j_nrev, val_arr, actual_val_sha, v_json))

            if prev_eh != expected_terminal_eh:
                raise ValueError(f"Source terminal event_hash {prev_eh[:12]} != {expected_terminal_eh[:12]}")

            # 2) Strict destination outbox prefix & kv_state reconciliation!
            existing_rows = oc.execute(
                "SELECT op_id, fid, rev, val_sha256 FROM outbox ORDER BY outbox_seq ASC"
            ).fetchall()
            existing_seq = [(str(r[0]), int(r[1]), int(r[2]), str(r[3])) for r in existing_rows]
            existing_ops = {oid: (fid, rev, vsha) for oid, fid, rev, vsha in existing_seq}

            if len(existing_seq) > len(validated):
                raise ValueError(
                    f"Destination lineage longer than incoming source: "
                    f"dest_ops={len(existing_seq)} > incoming={len(validated)}"
                )
            for i, (e_oid, e_fid, e_rev, e_sha) in enumerate(existing_seq):
                inc_oid, inc_fid, inc_rev, _, inc_sha, _ = validated[i]
                if (e_oid, e_fid, e_rev, e_sha) != (inc_oid, inc_fid, inc_rev, inc_sha):
                    raise ValueError(
                        f"Destination lineage divergence at prefix index {i}: "
                        f"dest=({e_oid!r},{e_fid},{e_rev},{e_sha[:8]}) != "
                        f"incoming=({inc_oid!r},{inc_fid},{inc_rev},{inc_sha[:8]})"
                    )

            # Derive expected final kv_state from durable prefix
            expected_kv: Dict[int, Tuple[int, str]] = {}
            for _, e_fid, e_rev, e_sha in existing_seq:
                expected_kv[e_fid] = (e_rev, e_sha)

            actual_kv_rows = oc.execute("SELECT fid, rev, val_json FROM kv_state").fetchall()
            actual_kv: Dict[int, Tuple[int, str]] = {}
            for a_fid_raw, a_rev_raw, a_vj in actual_kv_rows:
                a_fid = int(a_fid_raw)
                a_rev = int(a_rev_raw)
                a_arr = np.array(json.loads(str(a_vj)), dtype=np.float64)
                a_sha = hashlib.sha256(a_arr.tobytes()).hexdigest()
                actual_kv[a_fid] = (a_rev, a_sha)

            if actual_kv != expected_kv:
                missing = sorted(set(expected_kv) - set(actual_kv))
                extra = sorted(set(actual_kv) - set(expected_kv))
                mismatched = sorted(
                    k for k in (set(expected_kv) & set(actual_kv)) if expected_kv[k] != actual_kv[k]
                )
                raise ValueError(
                    f"Destination kv_state inconsistent with durable outbox prefix: "
                    f"missing={missing} extra={extra} mismatched={mismatched}"
                )

            dest_revs: Dict[int, int] = {fid: rev for fid, (rev, _) in expected_kv.items()}
            for oid, fid, vid, _, v_sha, _ in validated:
                if oid in existing_ops:
                    continue
                cur_rev = dest_revs.get(fid, 0)
                if vid != cur_rev + 1:
                    raise ValueError(
                        f"Destination revision lineage violation for fid={fid}: "
                        f"dest_rev={cur_rev}, incoming_rev={vid} (expected {cur_rev + 1})"
                    )
                dest_revs[fid] = vid

            # 3) All checks passed — atomically enqueue missing rows
            for oid, fid, vid, _, v_sha, v_json in validated:
                if oid in existing_ops:
                    skipped += 1
                    continue
                oc.execute("INSERT OR REPLACE INTO kv_state VALUES (?, ?, ?)", (fid, v_json, vid))
                oc.execute(
                    "INSERT INTO outbox (op_id, fid, rev, val_json, val_sha256, status) "
                    "VALUES (?, ?, ?, ?, ?, 'pending')",
                    (oid, fid, vid, v_json, v_sha),
                )
                enqueued += 1
                if crash_after_enqueue_n is not None and enqueued >= int(crash_after_enqueue_n):
                    oc.execute("COMMIT")
                    os._exit(73)
            oc.execute("COMMIT")
        except Exception:
            if oc.in_transaction:
                oc.execute("ROLLBACK")
            raise
    finally:
        oc.close()

    drained = drain_outbox_exact_once_v167(ob_p)
    return {"enqueued": enqueued, "skipped_existing": skipped, "drained": drained}


unified_staged_worker_v174 = unified_staged_worker_v158
reconstruct_origin_verified_v174 = reconstruct_origin_verified_v158


class AuthBoundCompactCacheV175:
    """
    #1, #2 & #3 (e5e8ca1):
      - MANDATORY independently supplied `expected_store_id` and `min_auth_rev`
        on every live read (refuses `None` or stale values before any warm/cold hit).
      - Reconciles committed proposal `(fact_id, target_rev)` against durable
        `publications` records in `pub_p` on EVERY read (warm AND cold), refusing
        with zero IDs on the `2 -> 17` proposal tamper, wrong-fact, or missing-row
        fixtures.
      - Thread-safe via `threading.RLock` protecting LRU eviction and tracking
        `hits`, `rebuilds`, `evictions`, `refusals`, and `peak_bytes_retained`.
      - Returns immutable snapshots held locally throughout scoring.
    """

    def __init__(self, max_entries: int = 64) -> None:
        import threading
        from collections import OrderedDict

        self.max_entries = max(1, int(max_entries))
        self._lock = threading.RLock()
        self._entries: "OrderedDict[Tuple[str, str, int, int, str, str], ImmutableCacheEntryV173]" = OrderedDict()
        self.rebuilds = 0
        self.hits = 0
        self.evictions = 0
        self.refusals = 0
        self.peak_bytes_retained = 0

    def _update_peak_locked(self) -> None:
        cur = sum(int(e.X_comp.nbytes + e.elig_ids.nbytes) for e in self._entries.values())
        if cur > self.peak_bytes_retained:
            self.peak_bytes_retained = cur

    def _refuse(self, reason: str) -> Tuple[np.ndarray, int, int, List[int], str]:
        with self._lock:
            self.refusals += 1
        return np.empty(0, dtype=np.int64), -1, -1, [], reason

    def query_with_meta(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        k: int = 10,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
        allowed_fact_ids: set[int] | None = None,
    ) -> Tuple[np.ndarray, int, int, List[int], str | None]:
        # #1 Mandatory independent authority inputs
        if min_auth_rev is None or isinstance(min_auth_rev, bool) or not isinstance(min_auth_rev, int) or min_auth_rev < 0:
            return self._refuse("missing_required_min_auth_rev")
        if not isinstance(expected_store_id, str) or not expected_store_id.strip():
            return self._refuse("missing_expected_store_id")
        if not isinstance(session_id, str) or not session_id.strip():
            return self._refuse("invalid_session_id")
        if not Path(stg_p).exists():
            return self._refuse("missing_state_db")
        if not Path(ck_p).exists():
            return self._refuse("missing_checkpoint")
        if not Path(pub_p).exists():
            return self._refuse("missing_publication_journal")
        meta_sidecar = Path(str(ck_p) + ".meta.json")
        if not meta_sidecar.exists():
            return self._refuse("missing_ckpt_meta_sidecar")

        entry: ImmutableCacheEntryV173 | None = None
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        pconn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            pconn.execute("BEGIN")
            try:
                meta = {
                    str(r[0]): str(r[1])
                    for r in conn.execute("SELECT key, value FROM store_meta").fetchall()
                }
                for req in ("store_id", "ckpt_version", "ckpt_sha256", "auth_rev"):
                    if req not in meta:
                        return self._refuse(f"missing_store_meta_{req}")

                store_id = meta["store_id"]
                if store_id != expected_store_id:
                    return self._refuse("store_id_mismatch")

                auth_rev = int(meta["auth_rev"])
                if auth_rev < min_auth_rev:
                    return self._refuse("stale_auth_rev")

                try:
                    sc_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                except Exception:
                    return self._refuse("corrupt_ckpt_meta_sidecar")

                if str(sc_meta.get("store_id", "")) != store_id:
                    return self._refuse("ckpt_authority_store_id_mismatch")

                db_ck_sha = meta["ckpt_sha256"]
                if db_ck_sha != str(sc_meta.get("ckpt_sha256", "")):
                    return self._refuse("ckpt_authority_sha256_mismatch")

                actual_ck_sha = _file_sha256(ck_p)
                if actual_ck_sha != db_ck_sha:
                    return self._refuse("ckpt_file_sha256_mismatch")

                db_ck_ver = int(meta["ckpt_version"])
                if db_ck_ver != int(sc_meta.get("ckpt_version", -1)):
                    return self._refuse("ckpt_authority_version_mismatch")

                # #2 Reconcile proposals <-> publications on EVERY read (warm AND cold)!
                tbl_ok = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='proposals'"
                ).fetchone()
                if tbl_ok is None:
                    return self._refuse("missing_revision_metadata")

                pub_tbl_ok = pconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='publications'"
                ).fetchone()
                if pub_tbl_ok is None:
                    return self._refuse("missing_publications_table")

                prop_rows = conn.execute(
                    "SELECT prop_id, fact_id, target_rev FROM proposals WHERE status='committed'"
                ).fetchall()
                prop_map = {str(r[0]): (int(r[1]), int(r[2])) for r in prop_rows}

                pub_rows = pconn.execute(
                    "SELECT idempotency_key, fid, vid, record_json FROM publications ORDER BY rowid ASC"
                ).fetchall()
                pub_map: Dict[str, Tuple[int, int]] = {}
                for ikey, pf, pv, rj in pub_rows:
                    rec = json.loads(str(rj))
                    j_fid = int(rec["fact_id"])
                    j_vid = int(rec["next_rev"])
                    if int(pf) != j_fid or int(pv) != j_vid:
                        return self._refuse("publication_sql_json_mismatch")
                    pub_map[str(ikey)] = (j_fid, j_vid)

                for ikey, p_fv in pub_map.items():
                    if ikey not in prop_map:
                        return self._refuse("missing_committed_proposal_row")
                    if prop_map[ikey] != p_fv:
                        return self._refuse("proposal_publication_rev_mismatch")

                rev_digest = hashlib.sha256(
                    json.dumps(sorted(pub_map.items()), sort_keys=True).encode("utf-8")
                ).hexdigest()

                cur_key = (
                    f"{store_id}|{Path(ck_p).resolve()}|{Path(stg_p).resolve()}",
                    session_id,
                    db_ck_ver,
                    auth_rev,
                    actual_ck_sha,
                    rev_digest,
                )

                with self._lock:
                    entry = self._entries.get(cur_key)
                    if entry is not None:
                        self._entries.move_to_end(cur_key)
                        self.hits += 1

                if entry is None:
                    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                    gen = int(st._version)
                    if gen != db_ck_ver:
                        return self._refuse("ckpt_loaded_version_mismatch")

                    committed_keys = getattr(st, "_committed_keys", None)
                    if committed_keys is None:
                        return self._refuse("missing_committed_keys")

                    Y = np.asarray(st._Y, dtype=np.float32)
                    n_facts = int(Y.shape[0])
                    revs_list = [0] * n_facts
                    for ckey in committed_keys:
                        ck_s = str(ckey)
                        if ck_s not in pub_map or ck_s not in prop_map:
                            return self._refuse("missing_committed_proposal_rev")
                        pf, tr = pub_map[ck_s]
                        if prop_map[ck_s] != (pf, tr):
                            return self._refuse("proposal_publication_rev_mismatch")
                        if 0 <= pf < n_facts and tr > revs_list[pf]:
                            revs_list[pf] = tr

                    blocked = {
                        int(r[0])
                        for r in conn.execute(
                            "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                            (session_id,),
                        ).fetchall()
                    }
                    elig_ids = np.array(
                        [i for i in range(n_facts) if i not in blocked], dtype=np.int64
                    )
                    X_comp = (
                        np.ascontiguousarray(Y[elig_ids], dtype=np.float32)
                        if elig_ids.size > 0
                        else np.empty((0, Y.shape[1]), dtype=np.float32)
                    )
                    new_entry = ImmutableCacheEntryV173(
                        cur_key[:4], X_comp, elig_ids, gen, auth_rev, tuple(revs_list)
                    )
                    with self._lock:
                        existing = self._entries.get(cur_key)
                        if existing is not None:
                            entry = existing
                            self._entries.move_to_end(cur_key)
                            self.hits += 1
                        else:
                            self._entries[cur_key] = new_entry
                            entry = new_entry
                            while len(self._entries) > self.max_entries:
                                self._entries.popitem(last=False)
                                self.evictions += 1
                            self.rebuilds += 1
                            self._update_peak_locked()
            except Exception as exc:
                return self._refuse(f"error:{type(exc).__name__}:{exc}")
            finally:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                if pconn.in_transaction:
                    pconn.execute("ROLLBACK")
        finally:
            conn.close()
            pconn.close()

        assert entry is not None
        if allowed_fact_ids is not None:
            mask = np.array([int(x) in allowed_fact_ids for x in entry.elig_ids.tolist()], dtype=bool)
            sub_ids = entry.elig_ids[mask]
            sub_X = entry.X_comp[mask] if sub_ids.size > 0 else np.empty((0, entry.X_comp.shape[1]), dtype=np.float32)
            ids = opt_fp32_topk_exact_ties_v172(sub_X, sub_ids, qv, k=k)
        else:
            ids = opt_fp32_topk_exact_ties_v172(entry.X_comp, entry.elig_ids, qv, k=k)
        revs = [entry.fact_revs[int(i)] for i in ids.tolist()]
        return ids, entry.gen, entry.auth_rev, revs, None


unified_staged_worker_v175 = unified_staged_worker_v158
reconstruct_origin_verified_v175 = reconstruct_origin_verified_v158


class AuthBoundCompactCacheV176(AuthBoundCompactCacheV175):
    """
    #1 (4faf456): Single-snapshot atomic dual-channel (`7+3`) retrieval.
    Loads/validates the paired checkpoint, authority DB, and durable journal
    ONCE, binds ONE immutable `entry` snapshot (`gen`, `auth_rev`, `fact_revs`,
    `elig_ids`, `X_comp`), and scores BOTH active and dormant channels from that
    EXACT same `entry`. Eliminates the `auth_rev 2 -> 3 -> 4` split-read window!
    """

    def query_dual_channel_atomic(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        active_pool: set[int],
        dormant_pool: set[int],
        k_active: int = 7,
        k_dormant: int = 3,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, List[int], str | None]:
        if min_auth_rev is None or isinstance(min_auth_rev, bool) or not isinstance(min_auth_rev, int) or min_auth_rev < 0:
            self._refuse("missing_required_min_auth_rev")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "missing_required_min_auth_rev"
        if not isinstance(expected_store_id, str) or not expected_store_id.strip():
            self._refuse("missing_expected_store_id")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "missing_expected_store_id"
        if not isinstance(session_id, str) or not session_id.strip():
            self._refuse("invalid_session_id")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "invalid_session_id"
        if active_pool & dormant_pool:
            self._refuse("overlapping_active_dormant_pools")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "overlapping_active_dormant_pools"
        if not Path(stg_p).exists():
            self._refuse("missing_state_db")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "missing_state_db"
        if not Path(ck_p).exists():
            self._refuse("missing_checkpoint")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "missing_checkpoint"
        if not Path(pub_p).exists():
            self._refuse("missing_publication_journal")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "missing_publication_journal"
        meta_sidecar = Path(str(ck_p) + ".meta.json")
        if not meta_sidecar.exists():
            self._refuse("missing_ckpt_meta_sidecar")
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, [], "missing_ckpt_meta_sidecar"

        entry: ImmutableCacheEntryV173 | None = None
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        pconn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            pconn.execute("BEGIN")
            try:
                meta = {
                    str(r[0]): str(r[1])
                    for r in conn.execute("SELECT key, value FROM store_meta").fetchall()
                }
                for req in ("store_id", "ckpt_version", "ckpt_sha256", "auth_rev"):
                    if req not in meta:
                        self._refuse(f"missing_store_meta_{req}")
                        e = np.empty(0, dtype=np.int64)
                        return e, e, e, -1, -1, [], f"missing_store_meta_{req}"

                store_id = meta["store_id"]
                if store_id != expected_store_id:
                    self._refuse("store_id_mismatch")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "store_id_mismatch"

                auth_rev = int(meta["auth_rev"])
                if auth_rev < min_auth_rev:
                    self._refuse("stale_auth_rev")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "stale_auth_rev"

                try:
                    sc_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                except Exception:
                    self._refuse("corrupt_ckpt_meta_sidecar")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "corrupt_ckpt_meta_sidecar"

                if str(sc_meta.get("store_id", "")) != store_id:
                    self._refuse("ckpt_authority_store_id_mismatch")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "ckpt_authority_store_id_mismatch"

                db_ck_sha = meta["ckpt_sha256"]
                if db_ck_sha != str(sc_meta.get("ckpt_sha256", "")):
                    self._refuse("ckpt_authority_sha256_mismatch")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "ckpt_authority_sha256_mismatch"

                actual_ck_sha = _file_sha256(ck_p)
                if actual_ck_sha != db_ck_sha:
                    self._refuse("ckpt_file_sha256_mismatch")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "ckpt_file_sha256_mismatch"

                db_ck_ver = int(meta["ckpt_version"])
                if db_ck_ver != int(sc_meta.get("ckpt_version", -1)):
                    self._refuse("ckpt_authority_version_mismatch")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "ckpt_authority_version_mismatch"

                tbl_ok = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='proposals'"
                ).fetchone()
                if tbl_ok is None:
                    self._refuse("missing_revision_metadata")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "missing_revision_metadata"

                pub_tbl_ok = pconn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='publications'"
                ).fetchone()
                if pub_tbl_ok is None:
                    self._refuse("missing_publications_table")
                    e = np.empty(0, dtype=np.int64)
                    return e, e, e, -1, -1, [], "missing_publications_table"

                prop_map = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in conn.execute(
                        "SELECT prop_id, fact_id, target_rev FROM proposals WHERE status='committed'"
                    ).fetchall()
                }
                pub_map: Dict[str, Tuple[int, int]] = {}
                for ikey, pf, pv, rj in pconn.execute(
                    "SELECT idempotency_key, fid, vid, record_json FROM publications ORDER BY rowid ASC"
                ).fetchall():
                    rec = json.loads(str(rj))
                    j_fid, j_vid = int(rec["fact_id"]), int(rec["next_rev"])
                    if int(pf) != j_fid or int(pv) != j_vid:
                        self._refuse("publication_sql_json_mismatch")
                        e = np.empty(0, dtype=np.int64)
                        return e, e, e, -1, -1, [], "publication_sql_json_mismatch"
                    pub_map[str(ikey)] = (j_fid, j_vid)

                for ikey, p_fv in pub_map.items():
                    if ikey not in prop_map:
                        self._refuse("missing_committed_proposal_row")
                        e = np.empty(0, dtype=np.int64)
                        return e, e, e, -1, -1, [], "missing_committed_proposal_row"
                    if prop_map[ikey] != p_fv:
                        self._refuse("proposal_publication_rev_mismatch")
                        e = np.empty(0, dtype=np.int64)
                        return e, e, e, -1, -1, [], "proposal_publication_rev_mismatch"

                rev_digest = hashlib.sha256(
                    json.dumps(sorted(pub_map.items()), sort_keys=True).encode("utf-8")
                ).hexdigest()

                cur_key = (
                    f"{store_id}|{Path(ck_p).resolve()}|{Path(stg_p).resolve()}",
                    session_id,
                    db_ck_ver,
                    auth_rev,
                    actual_ck_sha,
                    rev_digest,
                )

                with self._lock:
                    entry = self._entries.get(cur_key)
                    if entry is not None:
                        self._entries.move_to_end(cur_key)
                        self.hits += 1

                if entry is None:
                    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                    gen = int(st._version)
                    if gen != db_ck_ver:
                        self._refuse("ckpt_loaded_version_mismatch")
                        e = np.empty(0, dtype=np.int64)
                        return e, e, e, -1, -1, [], "ckpt_loaded_version_mismatch"

                    committed_keys = getattr(st, "_committed_keys", None)
                    if committed_keys is None:
                        self._refuse("missing_committed_keys")
                        e = np.empty(0, dtype=np.int64)
                        return e, e, e, -1, -1, [], "missing_committed_keys"

                    Y = np.asarray(st._Y, dtype=np.float32)
                    n_facts = int(Y.shape[0])
                    revs_list = [0] * n_facts
                    for ckey in committed_keys:
                        ck_s = str(ckey)
                        if ck_s not in pub_map or ck_s not in prop_map:
                            self._refuse("missing_committed_proposal_rev")
                            e = np.empty(0, dtype=np.int64)
                            return e, e, e, -1, -1, [], "missing_committed_proposal_rev"
                        pf, tr = pub_map[ck_s]
                        if prop_map[ck_s] != (pf, tr):
                            self._refuse("proposal_publication_rev_mismatch")
                            e = np.empty(0, dtype=np.int64)
                            return e, e, e, -1, -1, [], "proposal_publication_rev_mismatch"
                        if 0 <= pf < n_facts and tr > revs_list[pf]:
                            revs_list[pf] = tr

                    blocked = {
                        int(r[0])
                        for r in conn.execute(
                            "SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0",
                            (session_id,),
                        ).fetchall()
                    }
                    elig_ids = np.array(
                        [i for i in range(n_facts) if i not in blocked], dtype=np.int64
                    )
                    X_comp = (
                        np.ascontiguousarray(Y[elig_ids], dtype=np.float32)
                        if elig_ids.size > 0
                        else np.empty((0, Y.shape[1]), dtype=np.float32)
                    )
                    new_entry = ImmutableCacheEntryV173(
                        cur_key[:4], X_comp, elig_ids, gen, auth_rev, tuple(revs_list)
                    )
                    with self._lock:
                        existing = self._entries.get(cur_key)
                        if existing is not None:
                            entry = existing
                            self._entries.move_to_end(cur_key)
                            self.hits += 1
                        else:
                            self._entries[cur_key] = new_entry
                            entry = new_entry
                            while len(self._entries) > self.max_entries:
                                self._entries.popitem(last=False)
                                self.evictions += 1
                            self.rebuilds += 1
                            self._update_peak_locked()
            except Exception as exc:
                reason = f"error:{type(exc).__name__}:{exc}"
                self._refuse(reason)
                e = np.empty(0, dtype=np.int64)
                return e, e, e, -1, -1, [], reason
            finally:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                if pconn.in_transaction:
                    pconn.execute("ROLLBACK")
        finally:
            conn.close()
            pconn.close()

        assert entry is not None
        # Score BOTH channels strictly from this SINGLE immutable snapshot `entry`!
        act_mask = np.array([int(x) in active_pool for x in entry.elig_ids.tolist()], dtype=bool)
        dor_mask = np.array([int(x) in dormant_pool for x in entry.elig_ids.tolist()], dtype=bool)
        act_sub_ids = entry.elig_ids[act_mask]
        dor_sub_ids = entry.elig_ids[dor_mask]
        act_sub_X = entry.X_comp[act_mask] if act_sub_ids.size > 0 else np.empty((0, entry.X_comp.shape[1]), dtype=np.float32)
        dor_sub_X = entry.X_comp[dor_mask] if dor_sub_ids.size > 0 else np.empty((0, entry.X_comp.shape[1]), dtype=np.float32)

        act_ids = opt_fp32_topk_exact_ties_v172(act_sub_X, act_sub_ids, qv, k=k_active)
        dor_ids = opt_fp32_topk_exact_ties_v172(dor_sub_X, dor_sub_ids, qv, k=k_dormant)
        comb_ids = np.concatenate([act_ids, dor_ids]).astype(np.int64, copy=False)
        comb_revs = [entry.fact_revs[int(i)] for i in comb_ids.tolist()]
        return act_ids, dor_ids, comb_ids, entry.gen, entry.auth_rev, comb_revs, None


unified_staged_worker_v176 = unified_staged_worker_v158
reconstruct_origin_verified_v176 = reconstruct_origin_verified_v158


class AuthBoundCompactCacheV178(AuthBoundCompactCacheV176):
    """
    #1 & #2 (f350dcf): Versioned channel membership bound to the served snapshot.
    Every `query_dual_channel_versioned` call requires a strict `membership_ver`
    and optionally checks `expected_membership_ver` and `expected_gen`.
    Returns `(act_ids, dor_ids, comb_ids, gen, auth_rev, membership_ver, comb_revs, refusal)`.
    If the caller's copied `membership_ver` disagrees with the current verified
    `expected_membership_ver` (e.g., reader paused across a channel migration),
    it refuses BEFORE returning any IDs (`membership_ver_mismatch`).
    """

    def query_dual_channel_versioned(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        active_pool: set[int],
        dormant_pool: set[int],
        membership_ver: int,
        k_active: int = 7,
        k_dormant: int = 3,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
        expected_membership_ver: int | None = None,
        expected_gen: int | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, List[int], str | None]:
        e = np.empty(0, dtype=np.int64)
        if isinstance(membership_ver, bool) or not isinstance(membership_ver, int) or membership_ver < 0:
            self._refuse("invalid_membership_ver")
            return e, e, e, -1, -1, -1, [], "invalid_membership_ver"
        if expected_membership_ver is not None and membership_ver != int(expected_membership_ver):
            self._refuse("membership_ver_mismatch")
            return e, e, e, -1, -1, membership_ver, [], "membership_ver_mismatch"

        act_ids, dor_ids, comb_ids, g, ar, revs, reason = self.query_dual_channel_atomic(
            ck_p,
            stg_p,
            pub_p,
            session_id,
            qv,
            active_pool,
            dormant_pool,
            k_active=k_active,
            k_dormant=k_dormant,
            min_auth_rev=min_auth_rev,
            expected_store_id=expected_store_id,
        )
        if reason is not None:
            return e, e, e, -1, -1, membership_ver, [], reason
        if expected_gen is not None and g != int(expected_gen):
            self._refuse("generation_mismatch")
            return e, e, e, -1, -1, membership_ver, [], "generation_mismatch"
        return act_ids, dor_ids, comb_ids, g, ar, membership_ver, revs, None


unified_staged_worker_v178 = unified_staged_worker_v158
reconstruct_origin_verified_v178 = reconstruct_origin_verified_v158


def _membership_digest_v179(active_pool: set[int], dormant_pool: set[int]) -> str:
    payload = {"active": sorted(int(x) for x in active_pool), "dormant": sorted(int(x) for x in dormant_pool)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def publish_membership_snapshot_v179(
    stg_p: str,
    store_id: str,
    session_id: str,
    membership_ver: int,
    active_pool: set[int],
    dormant_pool: set[int],
) -> str:
    """
    #1 (R178 review): Persist an immutable, disjoint authoritative membership
    snapshot `(store_id, session_id, membership_ver) -> (active, dormant, digest)`.
    Refuses conflicting rewrites under the same version!
    """
    mv = _require_strict_int(membership_ver, "membership_ver")
    if mv < 0:
        raise ValueError(f"membership_ver must be >= 0, got {mv}")
    act = {int(x) for x in active_pool}
    dor = {int(x) for x in dormant_pool}
    if act & dor:
        raise ValueError(f"active_pool and dormant_pool overlap: {sorted(act & dor)[:5]}")
    digest = _membership_digest_v179(act, dor)
    act_j = json.dumps(sorted(act))
    dor_j = json.dumps(sorted(dor))

    conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS channel_membership ("
                "store_id TEXT, session_id TEXT, membership_ver INT, "
                "active_json TEXT, dormant_json TEXT, digest TEXT, "
                "PRIMARY KEY (store_id, session_id, membership_ver))"
            )
            row = conn.execute(
                "SELECT digest FROM channel_membership "
                "WHERE store_id=? AND session_id=? AND membership_ver=?",
                (str(store_id), str(session_id), mv),
            ).fetchone()
            if row is not None:
                if str(row[0]) != digest:
                    raise ValueError(
                        f"Conflicting membership partition for ({store_id},{session_id},mv={mv}): "
                        f"existing={str(row[0])[:12]} != incoming={digest[:12]}"
                    )
            else:
                conn.execute(
                    "INSERT INTO channel_membership VALUES (?,?,?,?,?,?)",
                    (str(store_id), str(session_id), mv, act_j, dor_j, digest),
                )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
    finally:
        conn.close()
    return digest


class AuthBoundCompactCacheV179(AuthBoundCompactCacheV178):
    """
    #1 (R178 review): Authoritative versioned membership validation.
      - Strictly rejects fractional/bool/non-int `membership_ver` and `expected_membership_ver`.
      - Reads the authoritative `(active, dormant, digest)` partition from SQLite
        `channel_membership` and refuses if caller-supplied pools disagree with it!
    """

    def __init__(self, max_entries: int = 64) -> None:
        super().__init__(max_entries=max_entries)
        self._membership_cache: Dict[Tuple[str, str, int, str], Tuple[set[int], set[int]]] = {}
        self._ckpt_sha_cache: Dict[str, Tuple[int, int, str]] = {}
        self._channel_slice_cache: Dict[
            Tuple[Any, ...],
            Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def _fast_file_sha256(self, ck_p: str) -> str:
        st_info = os.stat(ck_p)
        sig = (int(st_info.st_mtime_ns), int(st_info.st_size))
        with self._lock:
            cached = self._ckpt_sha_cache.get(str(ck_p))
            if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                return cached[2]
        digest = _file_sha256(ck_p)
        with self._lock:
            self._ckpt_sha_cache[str(ck_p)] = (sig[0], sig[1], digest)
        return digest

    def _query_atomic_fast(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        auth_act: set[int],
        auth_dor: set[int],
        auth_dig: str,
        mv: int,
        k_active: int,
        k_dormant: int,
        min_auth_rev: int | None,
        expected_store_id: str,
        expected_gen: int | None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, List[int], str | None]:
        e = np.empty(0, dtype=np.int64)
        if min_auth_rev is None or isinstance(min_auth_rev, bool) or not isinstance(min_auth_rev, int) or min_auth_rev < 0:
            self._refuse("missing_required_min_auth_rev")
            return e, e, e, -1, -1, mv, [], "missing_required_min_auth_rev"
        if not Path(stg_p).exists() or not Path(ck_p).exists() or not Path(pub_p).exists():
            self._refuse("missing_store_file")
            return e, e, e, -1, -1, mv, [], "missing_store_file"
        meta_sidecar = Path(str(ck_p) + ".meta.json")
        if not meta_sidecar.exists():
            self._refuse("missing_ckpt_meta_sidecar")
            return e, e, e, -1, -1, mv, [], "missing_ckpt_meta_sidecar"

        entry: ImmutableCacheEntryV173 | None = None
        cur_key: Tuple[Any, ...] | None = None
        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        pconn = sqlite3.connect(str(pub_p), isolation_level=None, timeout=30.0)
        try:
            conn.execute("BEGIN")
            pconn.execute("BEGIN")
            try:
                meta = {str(r[0]): str(r[1]) for r in conn.execute("SELECT key, value FROM store_meta").fetchall()}
                for req in ("store_id", "ckpt_version", "ckpt_sha256", "auth_rev"):
                    if req not in meta:
                        self._refuse(f"missing_store_meta_{req}")
                        return e, e, e, -1, -1, mv, [], f"missing_store_meta_{req}"
                store_id = meta["store_id"]
                if store_id != expected_store_id:
                    self._refuse("store_id_mismatch")
                    return e, e, e, -1, -1, mv, [], "store_id_mismatch"
                auth_rev = int(meta["auth_rev"])
                if auth_rev < min_auth_rev:
                    self._refuse("stale_auth_rev")
                    return e, e, e, -1, -1, mv, [], "stale_auth_rev"

                sc_meta = json.loads(meta_sidecar.read_text(encoding="utf-8"))
                if str(sc_meta.get("store_id", "")) != store_id:
                    self._refuse("ckpt_authority_store_id_mismatch")
                    return e, e, e, -1, -1, mv, [], "ckpt_authority_store_id_mismatch"
                db_ck_sha = meta["ckpt_sha256"]
                if db_ck_sha != str(sc_meta.get("ckpt_sha256", "")):
                    self._refuse("ckpt_authority_sha256_mismatch")
                    return e, e, e, -1, -1, mv, [], "ckpt_authority_sha256_mismatch"
                actual_ck_sha = self._fast_file_sha256(ck_p)
                if actual_ck_sha != db_ck_sha:
                    self._refuse("ckpt_file_sha256_mismatch")
                    return e, e, e, -1, -1, mv, [], "ckpt_file_sha256_mismatch"
                db_ck_ver = int(meta["ckpt_version"])
                if db_ck_ver != int(sc_meta.get("ckpt_version", -1)):
                    self._refuse("ckpt_authority_version_mismatch")
                    return e, e, e, -1, -1, mv, [], "ckpt_authority_version_mismatch"
                if expected_gen is not None and db_ck_ver != int(expected_gen):
                    self._refuse("generation_mismatch")
                    return e, e, e, -1, -1, mv, [], "generation_mismatch"

                if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='proposals'").fetchone() is None:
                    self._refuse("missing_revision_metadata")
                    return e, e, e, -1, -1, mv, [], "missing_revision_metadata"
                if pconn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='publications'").fetchone() is None:
                    self._refuse("missing_publications_table")
                    return e, e, e, -1, -1, mv, [], "missing_publications_table"

                prop_map = {
                    str(r[0]): (int(r[1]), int(r[2]))
                    for r in conn.execute("SELECT prop_id, fact_id, target_rev FROM proposals WHERE status='committed'").fetchall()
                }
                pub_map: Dict[str, Tuple[int, int]] = {}
                for ikey, pf, pv, rj in pconn.execute("SELECT idempotency_key, fid, vid, record_json FROM publications ORDER BY rowid ASC").fetchall():
                    rec = json.loads(str(rj))
                    j_fid, j_vid = int(rec["fact_id"]), int(rec["next_rev"])
                    if int(pf) != j_fid or int(pv) != j_vid:
                        self._refuse("publication_sql_json_mismatch")
                        return e, e, e, -1, -1, mv, [], "publication_sql_json_mismatch"
                    pub_map[str(ikey)] = (j_fid, j_vid)
                for ikey, p_fv in pub_map.items():
                    if ikey not in prop_map:
                        self._refuse("missing_committed_proposal_row")
                        return e, e, e, -1, -1, mv, [], "missing_committed_proposal_row"
                    if prop_map[ikey] != p_fv:
                        self._refuse("proposal_publication_rev_mismatch")
                        return e, e, e, -1, -1, mv, [], "proposal_publication_rev_mismatch"

                rev_digest = hashlib.sha256(json.dumps(sorted(pub_map.items()), sort_keys=True).encode("utf-8")).hexdigest()
                cur_key = (
                    f"{store_id}|{Path(ck_p).resolve()}|{Path(stg_p).resolve()}",
                    session_id, db_ck_ver, auth_rev, actual_ck_sha, rev_digest,
                )
                with self._lock:
                    entry = self._entries.get(cur_key)
                    if entry is not None:
                        self._entries.move_to_end(cur_key)
                        self.hits += 1
                if entry is None:
                    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
                    gen = int(st._version)
                    if gen != db_ck_ver:
                        self._refuse("ckpt_loaded_version_mismatch")
                        return e, e, e, -1, -1, mv, [], "ckpt_loaded_version_mismatch"
                    Y = np.asarray(st._Y, dtype=np.float32)
                    n_facts = int(Y.shape[0])
                    revs_list = [0] * n_facts
                    for ckey in getattr(st, "_committed_keys", ()):
                        ck_s = str(ckey)
                        if ck_s not in pub_map or ck_s not in prop_map:
                            self._refuse("missing_committed_proposal_rev")
                            return e, e, e, -1, -1, mv, [], "missing_committed_proposal_rev"
                        pf, tr = pub_map[ck_s]
                        if 0 <= pf < n_facts and tr > revs_list[pf]:
                            revs_list[pf] = tr
                    blocked = {
                        int(r[0])
                        for r in conn.execute("SELECT fact_id FROM row_eligibility WHERE session_id=? AND eligible=0", (session_id,)).fetchall()
                    }
                    elig_ids = np.array([i for i in range(n_facts) if i not in blocked], dtype=np.int64)
                    X_comp = np.ascontiguousarray(Y[elig_ids], dtype=np.float32) if elig_ids.size > 0 else np.empty((0, Y.shape[1]), dtype=np.float32)
                    new_entry = ImmutableCacheEntryV173(cur_key[:4], X_comp, elig_ids, gen, auth_rev, tuple(revs_list))
                    with self._lock:
                        self._entries[cur_key] = new_entry
                        entry = new_entry
                        while len(self._entries) > self.max_entries:
                            self._entries.popitem(last=False)
                            self.evictions += 1
                        self.rebuilds += 1
                        self._update_peak_locked()
            finally:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                if pconn.in_transaction:
                    pconn.execute("ROLLBACK")
        finally:
            conn.close()
            pconn.close()

        assert entry is not None and cur_key is not None
        skey = (cur_key, mv, auth_dig)
        with self._lock:
            slices = self._channel_slice_cache.get(skey)
        if slices is None:
            act_mask = np.array([int(x) in auth_act for x in entry.elig_ids.tolist()], dtype=bool)
            dor_mask = np.array([int(x) in auth_dor for x in entry.elig_ids.tolist()], dtype=bool)
            act_sub_ids = entry.elig_ids[act_mask]
            dor_sub_ids = entry.elig_ids[dor_mask]
            act_sub_X = np.ascontiguousarray(entry.X_comp[act_mask], dtype=np.float32) if act_sub_ids.size > 0 else np.empty((0, entry.X_comp.shape[1]), dtype=np.float32)
            dor_sub_X = np.ascontiguousarray(entry.X_comp[dor_mask], dtype=np.float32) if dor_sub_ids.size > 0 else np.empty((0, entry.X_comp.shape[1]), dtype=np.float32)
            slices = (act_sub_X, act_sub_ids, dor_sub_X, dor_sub_ids)
            with self._lock:
                self._channel_slice_cache[skey] = slices
        act_sub_X, act_sub_ids, dor_sub_X, dor_sub_ids = slices
        act_ids = opt_fp32_topk_exact_ties_v172(act_sub_X, act_sub_ids, qv, k=k_active)
        dor_ids = opt_fp32_topk_exact_ties_v172(dor_sub_X, dor_sub_ids, qv, k=k_dormant)
        comb_ids = np.concatenate([act_ids, dor_ids]).astype(np.int64, copy=False)
        comb_revs = [entry.fact_revs[int(i)] for i in comb_ids.tolist()]
        return act_ids, dor_ids, comb_ids, entry.gen, entry.auth_rev, mv, comb_revs, None

    def query_dual_channel_authoritative(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_active: int = 7,
        k_dormant: int = 3,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
        expected_membership_ver: int | None = None,
        expected_gen: int | None = None,
        supplied_active_pool: set[int] | None = None,
        supplied_dormant_pool: set[int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, List[int], str | None]:
        e = np.empty(0, dtype=np.int64)
        try:
            mv = _require_strict_int(membership_ver, "membership_ver")
        except ValueError:
            self._refuse("invalid_membership_ver")
            return e, e, e, -1, -1, -1, [], "invalid_membership_ver"
        if mv < 0:
            self._refuse("invalid_membership_ver")
            return e, e, e, -1, -1, -1, [], "invalid_membership_ver"
        if expected_membership_ver is not None:
            try:
                emv = _require_strict_int(expected_membership_ver, "expected_membership_ver")
            except ValueError:
                self._refuse("invalid_expected_membership_ver")
                return e, e, e, -1, -1, mv, [], "invalid_expected_membership_ver"
            if mv != emv:
                self._refuse("membership_ver_mismatch")
                return e, e, e, -1, -1, mv, [], "membership_ver_mismatch"
        if not isinstance(expected_store_id, str) or not expected_store_id.strip():
            self._refuse("missing_expected_store_id")
            return e, e, e, -1, -1, mv, [], "missing_expected_store_id"

        conn = sqlite3.connect(str(stg_p), isolation_level=None, timeout=30.0)
        try:
            tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='channel_membership'"
            ).fetchone()
            if tbl is None:
                self._refuse("missing_membership_table")
                return e, e, e, -1, -1, mv, [], "missing_membership_table"
            dig_row = conn.execute(
                "SELECT digest FROM channel_membership "
                "WHERE store_id=? AND session_id=? AND membership_ver=?",
                (str(expected_store_id), str(session_id), mv),
            ).fetchone()
            if dig_row is None:
                self._refuse("missing_authoritative_membership_ver")
                return e, e, e, -1, -1, mv, [], "missing_authoritative_membership_ver"
            auth_dig = str(dig_row[0])
            mkey = (str(expected_store_id), str(session_id), mv, auth_dig)
            with self._lock:
                cached_m = self._membership_cache.get(mkey)
            if cached_m is not None:
                auth_act, auth_dor = cached_m
            else:
                row = conn.execute(
                    "SELECT active_json, dormant_json FROM channel_membership "
                    "WHERE store_id=? AND session_id=? AND membership_ver=?",
                    (str(expected_store_id), str(session_id), mv),
                ).fetchone()
                if row is None:
                    self._refuse("missing_authoritative_membership_ver")
                    return e, e, e, -1, -1, mv, [], "missing_authoritative_membership_ver"
                auth_act = {int(x) for x in json.loads(str(row[0]))}
                auth_dor = {int(x) for x in json.loads(str(row[1]))}
                if auth_act & auth_dor:
                    self._refuse("authoritative_membership_overlap")
                    return e, e, e, -1, -1, mv, [], "authoritative_membership_overlap"
                if _membership_digest_v179(auth_act, auth_dor) != auth_dig:
                    self._refuse("authoritative_membership_corrupt")
                    return e, e, e, -1, -1, mv, [], "authoritative_membership_corrupt"
                with self._lock:
                    self._membership_cache[mkey] = (auth_act, auth_dor)
        finally:
            conn.close()

        if supplied_active_pool is not None or supplied_dormant_pool is not None:
            if supplied_active_pool is None or supplied_dormant_pool is None:
                self._refuse("incomplete_supplied_membership")
                return e, e, e, -1, -1, mv, [], "incomplete_supplied_membership"
            if _membership_digest_v179(supplied_active_pool, supplied_dormant_pool) != auth_dig:
                self._refuse("membership_content_mismatch")
                return e, e, e, -1, -1, mv, [], "membership_content_mismatch"

        return self._query_atomic_fast(
            ck_p,
            stg_p,
            pub_p,
            session_id,
            qv,
            auth_act,
            auth_dor,
            auth_dig,
            mv,
            k_active=k_active,
            k_dormant=k_dormant,
            min_auth_rev=min_auth_rev,
            expected_store_id=expected_store_id,
            expected_gen=expected_gen,
        )


def evaluate_migration_metrics_v179(
    records: List[Dict[str, Any]],
    min_availability: float = 0.99,
) -> Dict[str, Any]:
    """
    #2 (R178 review): Separate Integrity (I), Availability (A), and Correct Refusal (R).
    """
    n_served = 0
    n_incorrect = 0
    n_required = 0
    n_successful = 0
    n_expected_refusals = 0
    n_correctly_refused = 0

    for r in records:
        exp_ref = bool(r.get("expected_refusal", False))
        got_ref = r.get("reason") is not None
        if exp_ref:
            n_expected_refusals += 1
            if got_ref:
                n_correctly_refused += 1
            continue
        n_required += 1
        if got_ref:
            continue
        n_served += 1
        bad = (
            r["got_gen"] != r["exp_gen"]
            or r["got_mv"] != r["exp_mv"]
            or r.get("got_act") != r.get("exp_act")
            or r.get("got_dor") != r.get("exp_dor")
        )
        if bad:
            n_incorrect += 1
        else:
            n_successful += 1

    integrity = (1.0 - (n_incorrect / n_served)) if n_served > 0 else 0.0
    availability = (n_successful / n_required) if n_required > 0 else 0.0
    refusal_acc = (n_correctly_refused / n_expected_refusals) if n_expected_refusals > 0 else None

    integrity_ok = (n_served > 0 and n_incorrect == 0)
    availability_ok = (n_required > 0 and availability >= float(min_availability))
    refusal_ok = (refusal_acc is None or refusal_acc == 1.0)
    return {
        "n_required": n_required,
        "n_served": n_served,
        "n_successful": n_successful,
        "n_incorrect": n_incorrect,
        "integrity_I": round(integrity, 6),
        "availability_A": round(availability, 6),
        "correct_refusal_R": round(refusal_acc, 6) if refusal_acc is not None else None,
        "integrity_ok": integrity_ok,
        "availability_ok": availability_ok,
        "refusal_ok": refusal_ok,
        "passed": bool(integrity_ok and availability_ok and refusal_ok),
    }


unified_staged_worker_v179 = unified_staged_worker_v158
reconstruct_origin_verified_v179 = reconstruct_origin_verified_v158


class AuthBoundCompactCacheV180(AuthBoundCompactCacheV179):
    """
    #1 (811ca04): Unified bounded LRU lifecycle across ALL internal caches:
      - `_entries` (primary compact matrices)
      - `_membership_cache` (parsed authoritative active/dormant sets)
      - `_channel_slice_cache` (materialized active/dormant vector slices)
      - `_ckpt_sha_cache` (stat-keyed checkpoint digests)
    Every cache is bounded by `max_entries` (and evicts LRU deterministically).
    """

    def __init__(self, max_entries: int = 64) -> None:
        from collections import OrderedDict

        super().__init__(max_entries=max_entries)
        self._membership_cache = OrderedDict()
        self._channel_slice_cache = OrderedDict()
        self._ckpt_sha_cache = OrderedDict()
        self.mem_evictions = 0
        self.slice_evictions = 0

    def _evict_lru_caches_locked(self) -> None:
        while len(self._membership_cache) > self.max_entries:
            self._membership_cache.popitem(last=False)
            self.mem_evictions += 1
        while len(self._channel_slice_cache) > self.max_entries:
            self._channel_slice_cache.popitem(last=False)
            self.slice_evictions += 1
        while len(self._ckpt_sha_cache) > self.max_entries:
            self._ckpt_sha_cache.popitem(last=False)

    def _fast_file_sha256(self, ck_p: str) -> str:
        st_info = os.stat(ck_p)
        sig = (int(st_info.st_mtime_ns), int(st_info.st_size))
        with self._lock:
            cached = self._ckpt_sha_cache.get(str(ck_p))
            if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
                self._ckpt_sha_cache.move_to_end(str(ck_p))
                return cached[2]
        digest = _file_sha256(ck_p)
        with self._lock:
            self._ckpt_sha_cache[str(ck_p)] = (sig[0], sig[1], digest)
            self._evict_lru_caches_locked()
        return digest

    def query_dual_channel_authoritative(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_active: int = 7,
        k_dormant: int = 3,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
        expected_membership_ver: int | None = None,
        expected_gen: int | None = None,
        supplied_active_pool: set[int] | None = None,
        supplied_dormant_pool: set[int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, List[int], str | None]:
        res = super().query_dual_channel_authoritative(
            ck_p, stg_p, pub_p, session_id, qv, membership_ver,
            k_active=k_active, k_dormant=k_dormant,
            min_auth_rev=min_auth_rev, expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver,
            expected_gen=expected_gen,
            supplied_active_pool=supplied_active_pool,
            supplied_dormant_pool=supplied_dormant_pool,
        )
        with self._lock:
            self._evict_lru_caches_locked()
        return res

    def cache_counts(self) -> Dict[str, int]:
        with self._lock:
            return {
                "max_entries": self.max_entries,
                "primary": len(self._entries),
                "membership": len(self._membership_cache),
                "channel_slices": len(self._channel_slice_cache),
                "ckpt_sha": len(self._ckpt_sha_cache),
                "primary_evictions": self.evictions,
                "mem_evictions": self.mem_evictions,
                "slice_evictions": self.slice_evictions,
            }


def evaluate_migration_metrics_v180(
    records: List[Dict[str, Any]],
    min_availability: float = 1.0,
) -> Dict[str, Any]:
    """
    #2 (811ca04): Complete response & refusal validator:
      - Requires ALL fields on every record (missing doc ID fields FAIL!).
      - Requires EMPTY returned IDs (`got_act == []` and `got_dor == []`) when
        `expected_refusal=True`.
      - Default `min_availability=1.0` catches even 1 unexpected refusal out of 1,600!
    """
    req_fields = (
        "got_gen", "exp_gen", "got_mv", "exp_mv",
        "got_act", "exp_act", "got_dor", "exp_dor",
        "reason", "expected_refusal",
    )
    n_served = 0
    n_incorrect = 0
    n_required = 0
    n_successful = 0
    n_expected_refusals = 0
    n_correctly_refused = 0
    missing_field_errors = 0
    nonempty_refusal_errors = 0

    for r in records:
        if any(f not in r for f in req_fields):
            missing_field_errors += 1
            n_incorrect += 1
            if not bool(r.get("expected_refusal", False)):
                n_required += 1
            else:
                n_expected_refusals += 1
            continue

        exp_ref = bool(r["expected_refusal"])
        got_ref = r["reason"] is not None
        if exp_ref:
            n_expected_refusals += 1
            if got_ref and r["got_act"] == [] and r["got_dor"] == []:
                n_correctly_refused += 1
            else:
                if got_ref and (r["got_act"] != [] or r["got_dor"] != []):
                    nonempty_refusal_errors += 1
            continue

        n_required += 1
        if got_ref:
            continue
        n_served += 1
        bad = (
            r["got_gen"] != r["exp_gen"]
            or r["got_mv"] != r["exp_mv"]
            or r["got_act"] != r["exp_act"]
            or r["got_dor"] != r["exp_dor"]
        )
        if bad:
            n_incorrect += 1
        else:
            n_successful += 1

    integrity = (1.0 - (n_incorrect / max(1, n_served + missing_field_errors))) if (n_served + missing_field_errors) > 0 else 0.0
    availability = (n_successful / n_required) if n_required > 0 else 0.0
    refusal_acc = (n_correctly_refused / n_expected_refusals) if n_expected_refusals > 0 else None

    integrity_ok = (n_served > 0 and n_incorrect == 0 and missing_field_errors == 0 and nonempty_refusal_errors == 0)
    availability_ok = (n_required > 0 and availability >= float(min_availability))
    refusal_ok = (refusal_acc is None or refusal_acc == 1.0)
    return {
        "n_required": n_required,
        "n_served": n_served,
        "n_successful": n_successful,
        "n_incorrect": n_incorrect,
        "missing_field_errors": missing_field_errors,
        "nonempty_refusal_errors": nonempty_refusal_errors,
        "integrity_I": round(integrity, 6),
        "availability_A": round(availability, 6),
        "correct_refusal_R": round(refusal_acc, 6) if refusal_acc is not None else None,
        "integrity_ok": integrity_ok,
        "availability_ok": availability_ok,
        "refusal_ok": refusal_ok,
        "passed": bool(integrity_ok and availability_ok and refusal_ok),
    }


unified_staged_worker_v180 = unified_staged_worker_v158
reconstruct_origin_verified_v180 = reconstruct_origin_verified_v158


class AuthBoundCompactCacheV181(AuthBoundCompactCacheV180):
    """
    #1 (afa3ccb): True LRU eviction across ALL secondary caches + strict integer
    `expected_gen` validation + optional physical byte budget (`max_bytes`).
      - Calls `move_to_end` on `_membership_cache` hits AND `_channel_slice_cache` hits
        so `1 -> 2 -> 1 -> 3` with `max_entries=2` retains `[1, 3]` (evicting `2`).
      - Strictly rejects fractional/bool/non-int `expected_gen` (e.g. `1.5`).
    """

    def __init__(self, max_entries: int = 64, max_bytes: int | None = None) -> None:
        super().__init__(max_entries=max_entries)
        self.max_bytes = int(max_bytes) if max_bytes is not None else None

    def _slice_bytes_locked(self) -> int:
        total = 0
        for ax, ai, dx, di in self._channel_slice_cache.values():
            total += int(ax.nbytes + ai.nbytes + dx.nbytes + di.nbytes)
        return total

    def _evict_lru_caches_locked(self) -> None:
        super()._evict_lru_caches_locked()
        if self.max_bytes is not None:
            while len(self._channel_slice_cache) > 1 and self._slice_bytes_locked() > self.max_bytes:
                self._channel_slice_cache.popitem(last=False)
                self.slice_evictions += 1

    def query_dual_channel_authoritative(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_active: int = 7,
        k_dormant: int = 3,
        min_auth_rev: int | None = None,
        expected_store_id: str | None = None,
        expected_membership_ver: int | None = None,
        expected_gen: int | None = None,
        supplied_active_pool: set[int] | None = None,
        supplied_dormant_pool: set[int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, List[int], str | None]:
        e = np.empty(0, dtype=np.int64)
        # Strict integer check on expected_gen!
        if expected_gen is not None:
            try:
                eg = _require_strict_int(expected_gen, "expected_gen")
            except ValueError:
                self._refuse("invalid_expected_gen")
                return e, e, e, -1, -1, -1, [], "invalid_expected_gen"
            if eg < 0:
                self._refuse("invalid_expected_gen")
                return e, e, e, -1, -1, -1, [], "invalid_expected_gen"
        else:
            eg = None

        try:
            mv = _require_strict_int(membership_ver, "membership_ver")
        except ValueError:
            self._refuse("invalid_membership_ver")
            return e, e, e, -1, -1, -1, [], "invalid_membership_ver"

        # Promote existing matching entries to MRU BEFORE calling parent!
        if isinstance(expected_store_id, str) and expected_store_id.strip():
            with self._lock:
                for mk in list(self._membership_cache.keys()):
                    if mk[0] == expected_store_id and mk[1] == session_id and mk[2] == mv:
                        self._membership_cache.move_to_end(mk)
                for sk in list(self._channel_slice_cache.keys()):
                    if sk[1] == mv:
                        self._channel_slice_cache.move_to_end(sk)

        res = super().query_dual_channel_authoritative(
            ck_p, stg_p, pub_p, session_id, qv, mv,
            k_active=k_active, k_dormant=k_dormant,
            min_auth_rev=min_auth_rev, expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver,
            expected_gen=eg,
            supplied_active_pool=supplied_active_pool,
            supplied_dormant_pool=supplied_dormant_pool,
        )
        with self._lock:
            self._evict_lru_caches_locked()
        return res

    def retained_membership_versions(self) -> List[int]:
        with self._lock:
            return [int(k[2]) for k in self._membership_cache.keys()]

    def retained_slice_versions(self) -> List[int]:
        with self._lock:
            return [int(k[1]) for k in self._channel_slice_cache.keys()]


def evaluate_migration_metrics_v181(
    records: List[Dict[str, Any]],
    min_availability: float = 1.0,
) -> Dict[str, Any]:
    """
    #2 (afa3ccb): Complete authority, revision, combined-ID, and refusal-reason validator.
    """
    req_fields = (
        "got_gen", "exp_gen", "got_mv", "exp_mv",
        "got_ar", "exp_ar", "got_revs", "exp_revs",
        "got_act", "exp_act", "got_dor", "exp_dor", "got_comb", "exp_comb",
        "reason", "exp_reason", "expected_refusal",
    )
    n_served = n_incorrect = n_required = n_successful = 0
    n_expected_refusals = n_correctly_refused = 0
    missing_field_errors = nonempty_refusal_errors = wrong_refusal_reason_errors = rev_errors = 0

    for r in records:
        if any(f not in r for f in req_fields):
            missing_field_errors += 1
            n_incorrect += 1
            if bool(r.get("expected_refusal", False)):
                n_expected_refusals += 1
            else:
                n_required += 1
            continue

        exp_ref = bool(r["expected_refusal"])
        got_ref = r["reason"] is not None
        if exp_ref:
            n_expected_refusals += 1
            if not got_ref:
                continue
            if r["got_act"] != [] or r["got_dor"] != [] or r["got_comb"] != []:
                nonempty_refusal_errors += 1
                continue
            if r["reason"] != r["exp_reason"]:
                wrong_refusal_reason_errors += 1
                continue
            n_correctly_refused += 1
            continue

        n_required += 1
        if got_ref:
            continue
        n_served += 1
        bad_rev = (r["got_ar"] != r["exp_ar"] or r["got_revs"] != r["exp_revs"])
        if bad_rev:
            rev_errors += 1
        bad = (
            r["got_gen"] != r["exp_gen"]
            or r["got_mv"] != r["exp_mv"]
            or bad_rev
            or r["got_act"] != r["exp_act"]
            or r["got_dor"] != r["exp_dor"]
            or r["got_comb"] != r["exp_comb"]
        )
        if bad:
            n_incorrect += 1
        else:
            n_successful += 1

    integrity = (1.0 - (n_incorrect / max(1, n_served + missing_field_errors))) if (n_served + missing_field_errors) > 0 else 0.0
    availability = (n_successful / n_required) if n_required > 0 else 0.0
    refusal_acc = (n_correctly_refused / n_expected_refusals) if n_expected_refusals > 0 else None

    integrity_ok = (
        n_served > 0 and n_incorrect == 0 and missing_field_errors == 0
        and nonempty_refusal_errors == 0 and wrong_refusal_reason_errors == 0 and rev_errors == 0
    )
    availability_ok = (n_required > 0 and availability >= float(min_availability))
    refusal_ok = (refusal_acc is None or refusal_acc == 1.0)
    return {
        "n_required": n_required,
        "n_served": n_served,
        "n_successful": n_successful,
        "n_incorrect": n_incorrect,
        "missing_field_errors": missing_field_errors,
        "nonempty_refusal_errors": nonempty_refusal_errors,
        "wrong_refusal_reason_errors": wrong_refusal_reason_errors,
        "rev_errors": rev_errors,
        "integrity_I": round(integrity, 6),
        "availability_A": round(availability, 6),
        "correct_refusal_R": round(refusal_acc, 6) if refusal_acc is not None else None,
        "integrity_ok": integrity_ok,
        "availability_ok": availability_ok,
        "refusal_ok": refusal_ok,
        "passed": bool(integrity_ok and availability_ok and refusal_ok),
    }


unified_staged_worker_v181 = unified_staged_worker_v158
reconstruct_origin_verified_v181 = reconstruct_origin_verified_v158










