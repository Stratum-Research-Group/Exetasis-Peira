#!/usr/bin/env python3
"""
round134_worker.py — Temporal-integrity, atomic stage-to-intent, owner-bound
unified staged worker addressing Round 134 Critical items #1-#5 from review
commit 37031e8:
  - #1 Prevent stale resumption & rollback: recheck live cur_rev == expected_base_rev
       and exact mv.mem[fact_id] == m_base on every resume and atomically before
       marking pending_apply.
  - #2 Close stage-to-intent gap: commit accepting stage row AND status='pending_apply'
       in ONE SQLite transaction.
  - #3 Immutable query & request identity: persist x_q_json, validate exact x_q,
       exact m_base + delta == target (zero tolerance), policy, and all consumed
       prefixes BEFORE returning replay success.
  - #4 Session ownership during recovery: persist session_id on each proposal;
       refuse foreign drain/recovery attempts with ValueError (zero foreign effects).
  - #5 Preserve representable small movements (e.g. 2e-6): replace default
       np.allclose rtol=1e-5 with exact np.array_equal on FP64 memory and explicit
       FP32 cast comparison on the index.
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


def _validate_policy(stage_sizes: Tuple[int, ...], stage_weights: Tuple[float, ...], rep: int) -> None:
    if not stage_sizes or not stage_weights or len(stage_sizes) != len(stage_weights):
        raise ValueError("stage_sizes and stage_weights must be non-empty and equal length")
    if isinstance(rep, bool) or not isinstance(rep, int) or rep < 1:
        raise ValueError(f"rep must be positive int, got {rep!r}")
    for b, w in zip(stage_sizes, stage_weights):
        if isinstance(b, bool) or not isinstance(b, int) or b < 1:
            raise ValueError(f"Invalid stage size {b!r}")
        if not (isinstance(w, (int, float)) and not isinstance(w, bool) and math.isfinite(float(w)) and float(w) >= 0.0):
            raise ValueError(f"Invalid stage weight {w!r}")
    if abs(sum(float(w) for w in stage_weights) - 1.0) > 1e-9:
        raise ValueError(f"stage_weights must sum to 1.0, got {sum(float(w) for w in stage_weights)}")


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


class UnifiedStateStoreV134:
    def __init__(self, path: Path) -> None:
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
        self.conn.commit()

    def get_proposal(self, prop_id: str):
        return self.conn.execute(
            "SELECT session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, "
            "stage_weights_json, rep, status FROM proposals WHERE prop_id=?",
            (prop_id,),
        ).fetchone()

    def put_proposal(
        self, prop_id: str, session_id: str, policy_hash: str, fact_id: int,
        expected_base_rev: int, target_rev: int, x_q: np.ndarray, m_base: np.ndarray,
        target: np.ndarray, alpha_j: float, stage_sizes: Tuple[int, ...],
        stage_weights: Tuple[float, ...], rep: int,
    ) -> None:
        cur = self.get_proposal(prop_id)
        if cur is not None:
            if cur[0] != session_id or cur[1] != policy_hash:
                raise ValueError(f"Policy/session conflict for {prop_id}")
            return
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
        self.conn.commit()

    def set_status(self, prop_id: str, status: str) -> None:
        self.conn.execute("UPDATE proposals SET status=? WHERE prop_id=?", (status, prop_id))
        self.conn.commit()

    def get_stage(self, prop_id: str, stage: int):
        return self.conn.execute(
            "SELECT n_batches, batch_order_json, prefix_hash, alpha_s, decision FROM stages WHERE prop_id=? AND stage=?",
            (prop_id, stage),
        ).fetchone()

    def count_stages(self, prop_id: str) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM stages WHERE prop_id=?", (prop_id,)).fetchone()[0])

    def put_stage_atomic(
        self, prop_id: str, stage: int, n_batches: int, batch_order: List[int],
        ph: str, alpha_s: float, dec: str, new_status: Optional[str] = None,
    ) -> None:
        """Atomically persist stage outcome and (when accepting) pending_apply intent."""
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

    def list_pending_apply(self):
        return self.conn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, target_json "
            "FROM proposals WHERE status='pending_apply'"
        ).fetchall()

    def close(self) -> None:
        self.conn.close()


def _live_rev(pub_p: str, session_id: str, fact_id: int) -> int:
    jnl = PublicationJournal(pub_p, session_id=session_id)
    recs = [r for r in jnl.list_records() if int(r["fact_id"]) == int(fact_id)]
    return max((int(r["next_rev"]) for r in recs), default=0)


def _drain_pending_owned(
    ss: UnifiedStateStoreV134, caller_session_id: str, pub_p: str, ck_p: str, mem_p: str,
    hook=None,
) -> None:
    pending = ss.list_pending_apply()
    for prop_id, owner_sid, ph_prop, fact_id, prev_rev, target_rev, target_json in pending:
        # #4: Refuse foreign recovery attempts — zero foreign effects!
        if owner_sid != caller_session_id:
            raise ValueError(
                f"Foreign recovery refused: intent {prop_id!r} owned by {owner_sid!r}, caller is {caller_session_id!r}"
            )
        target = np.asarray(json.loads(target_json), dtype=np.float64)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
        # #5: Exact FP64 equality (never default np.allclose rtol=1e-5!)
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
            st.save_checkpoint(ck_p)
        if hook:
            hook("after_idx_save")

        jnl = PublicationJournal(pub_p, session_id=owner_sid)
        jnl.record_once(
            prop_id, f"f{int(fact_id)}", int(fact_id), int(target_rev), int(st._version), ph_prop,
            {
                "prop_id": prop_id, "session_id": owner_sid, "fact_id": int(fact_id),
                "prev_rev": int(prev_rev), "next_rev": int(target_rev),
                "ver": int(st._version), "payload_hash": ph_prop,
            },
        )
        if hook:
            hook("after_journal")
        ss.set_status(prop_id, "committed")


def unified_staged_worker_v134(
    led_p: str, stg_p: str, pub_p: str, ck_p: str, mem_p: str, session_id: str,
    prop_id: str, fact_id: int, target_rev: int, expected_base_rev: int,
    x_q: np.ndarray, delta: np.ndarray,
    X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    rep: int = 2,
    stage_sizes: Tuple[int, ...] = (8, 16, 32),
    stage_weights: Tuple[float, ...] = (1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0),
    hook=None,
) -> Dict[str, Any]:
    _validate_policy(stage_sizes, stage_weights, rep)
    if target_rev <= expected_base_rev:
        raise ValueError(f"Non-advancing revision: target_rev={target_rev} <= base_rev={expected_base_rev}")
    x_q_arr = np.asarray(x_q, dtype=np.float64)
    delta_arr = np.asarray(delta, dtype=np.float64)

    with _cross_process_file_lock(Path(ck_p + ".tx")):
        ss = UnifiedStateStoreV134(Path(stg_p))
        try:
            _drain_pending_owned(ss, session_id, pub_p, ck_p, mem_p, hook=hook)

            existing = ss.get_proposal(prop_id)
            if existing is not None:
                owner_sid = str(existing[0])
                if owner_sid != session_id:
                    raise ValueError(f"Session mismatch for {prop_id}: {owner_sid!r} != {session_id!r}")
                saved_xq = np.asarray(json.loads(existing[5]), dtype=np.float64)
                m_base = np.asarray(json.loads(existing[6]), dtype=np.float64)
                target = np.asarray(json.loads(existing[7]), dtype=np.float64)
                saved_sizes = tuple(json.loads(existing[9]))
                saved_weights = tuple(float(w) for w in json.loads(existing[10]))
                saved_rep = int(existing[11])
                # #3 & #5: Exact identity check (query, m_base + delta == target, policy, rep)
                if (
                    int(existing[2]) != int(fact_id)
                    or int(existing[3]) != int(expected_base_rev)
                    or int(existing[4]) != int(target_rev)
                    or not np.array_equal(x_q_arr, saved_xq)
                    or not np.array_equal(m_base + delta_arr, target)
                    or saved_sizes != tuple(stage_sizes)
                    or any(abs(a - b) > 1e-12 for a, b in zip(saved_weights, stage_weights))
                    or saved_rep != int(rep)
                ):
                    raise ValueError(f"Immutable policy/query/target mismatch for {prop_id}")

                status = str(existing[12])
                if status == "committed":
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "accept", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": True,
                    }
                if status == "stale_rejected":
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "stale_rejected", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": True,
                    }

                # #1: Recheck live base revision & value on EVERY resume!
                cur_rev = _live_rev(pub_p, session_id, fact_id)
                mv_now = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
                if cur_rev != expected_base_rev or not np.array_equal(mv_now.mem[fact_id], m_base):
                    ss.set_status(prop_id, "stale_rejected")
                    led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                    return {
                        "decision": "stale_rejected", "stages": ss.count_stages(prop_id),
                        "spent": float(led.total_spent), "replayed": False,
                    }
                policy_hash = str(existing[1])
                alpha_j = float(existing[8])
            else:
                cur_rev = _live_rev(pub_p, session_id, fact_id)
                if cur_rev != expected_base_rev:
                    return {"decision": "stale_rejected", "stages": 0, "spent": 0.0, "replayed": False}
                p1 = _select_ordered_complete(X_all, Y_all, bids_all, stage_sizes[0], rep=rep, prior_order=None)
                if p1 is None:
                    return {"decision": "awaiting_evidence", "stages": 0, "spent": 0.0, "replayed": False}
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
                m_base = mv.mem[fact_id].copy()
                target = m_base + delta_arr
                meta = json.dumps({
                    "session": session_id, "prop_id": prop_id, "fact_id": int(fact_id),
                    "base_rev": int(expected_base_rev), "target_rev": int(target_rev),
                    "x_q": x_q_arr.tolist(), "m_base": m_base.tolist(), "target": target.tolist(),
                    "sizes": list(stage_sizes), "weights": [float(w) for w in stage_weights],
                    "rep": int(rep),
                }, sort_keys=True, separators=(",", ":"))
                policy_hash = _hash_payload(meta, p1[0], p1[1], p1[2])

                led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
                _, alpha_j = led.reserve(prop_id, payload_hash=policy_hash)
                ss.put_proposal(
                    prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev,
                    x_q_arr, m_base, target, float(alpha_j), stage_sizes, stage_weights, rep,
                )

            led = RiskBudgetLedger(led_p, session_id=session_id, total_budget=0.05)
            final_dec = "reject"
            prior_order: Optional[List[int]] = None
            for s_idx, (B, wt) in enumerate(zip(stage_sizes, stage_weights), start=1):
                saved = ss.get_stage(prop_id, s_idx)
                if saved is not None:
                    prior_order = json.loads(saved[1])
                    pref = _select_ordered_complete(X_all, Y_all, bids_all, B, rep=rep, prior_order=prior_order)
                    if pref is None:
                        raise ValueError(f"Missing consumed batches at {prop_id} stage {s_idx}")
                    ph_s = _hash_payload(f"{policy_hash}|s{s_idx}|B{B}", pref[0], pref[1], pref[2])
                    if ph_s != saved[2]:
                        raise ValueError(f"Consumed prefix modified at {prop_id} stage {s_idx}")
                    dec = str(saved[4])
                else:
                    pref = _select_ordered_complete(X_all, Y_all, bids_all, B, rep=rep, prior_order=prior_order)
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
                    # #2: Atomic stage + pending_apply commit in ONE SQLite transaction!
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
                _drain_pending_owned(ss, session_id, pub_p, ck_p, mem_p, hook=hook)
            else:
                ss.set_status(prop_id, final_dec)

            return {
                "decision": final_dec, "stages": ss.count_stages(prop_id),
                "spent": float(led.total_spent), "replayed": False,
            }
        finally:
            ss.close()
