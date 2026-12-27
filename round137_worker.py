#!/usr/bin/env python3
"""
round137_worker.py — Round 137 unified staged worker addressing Critical items
#1-#3 from review commit 0a246b3:
  - #1 Migrate previously quarantined records (`status='invalid_quarantined'`)
       left behind by Round 135 before admitting new work.
  - #2 Exact FP64 committed-memory restoration: prefer the latest committed
       FP64 `target_json` from `proposals` (falling back to checkpoint FP32
       only when no committed FP64 record exists), preserving sub-1e-6 deltas.
  - #3 Separate retry validation from fresh target arithmetic: resolve existing
       request identity & consumed evidence BEFORE checking hypothetical new
       FP32 overflow (`mv_now.mem[fact_id] + delta_arr`), so valid large
       commits (±2e38) replay idempotently without overflow.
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


def _validate_policy_v137(stage_sizes: Tuple[int, ...], stage_weights: Tuple[float, ...], rep: int) -> None:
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


class UnifiedStateStoreV137:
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

    def latest_committed_fp64_target(self, session_id: str, fact_id: int) -> Optional[np.ndarray]:
        row = self.conn.execute(
            "SELECT target_json FROM proposals "
            "WHERE session_id=? AND fact_id=? AND status='committed' "
            "ORDER BY target_rev DESC LIMIT 1",
            (session_id, int(fact_id)),
        ).fetchone()
        if row is None:
            return None
        return np.asarray(json.loads(row[0]), dtype=np.float64)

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

    def list_pending_or_quarantined(self):
        # #1: Include prior Round 135 'invalid_quarantined' records for migration repair!
        return self.conn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, target_json, status "
            "FROM proposals WHERE status IN ('pending_apply', 'invalid_quarantined')"
        ).fetchall()

    def close(self) -> None:
        self.conn.close()


def _live_rev(pub_p: str, session_id: str, fact_id: int) -> int:
    jnl = PublicationJournal(pub_p, session_id=session_id)
    recs = [r for r in jnl.list_records() if int(r["fact_id"]) == int(fact_id)]
    return max((int(r["next_rev"]) for r in recs), default=0)


def _revalidate_consumed_stages(
    ss: UnifiedStateStoreV137, prop_id: str, policy_hash: str,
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


def _drain_pending_owned_v137(
    ss: UnifiedStateStoreV137, caller_session_id: str, pub_p: str, ck_p: str, mem_p: str,
    hook=None,
) -> int:
    quarantined = 0
    for prop_id, owner_sid, ph_prop, fact_id, prev_rev, target_rev, target_json, status in ss.list_pending_or_quarantined():
        if owner_sid != caller_session_id:
            raise ValueError(
                f"Foreign recovery refused: intent {prop_id!r} owned by {owner_sid!r}, caller is {caller_session_id!r}"
            )
        st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
        is_invalid = (
            status == "invalid_quarantined"
            or not isinstance(prop_id, str) or not prop_id.strip()
            or not isinstance(fact_id, int) or fact_id < 0
            or fact_id >= mv.mem.shape[0] or fact_id >= st._Y.shape[0]
        )
        if is_invalid:
            repair_row = fact_id if (isinstance(fact_id, int) and -mv.mem.shape[0] <= fact_id < mv.mem.shape[0]) else 0
            # #2: Prefer exact committed FP64 target from proposals before FP32 checkpoint fallback
            norm_row = repair_row if repair_row >= 0 else mv.mem.shape[0] + repair_row
            fp64_ref = ss.latest_committed_fp64_target(owner_sid, norm_row)
            restore_val = fp64_ref if fp64_ref is not None else st._Y[repair_row].astype(np.float64)
            if not np.array_equal(mv.mem[repair_row], restore_val):
                mv.mem[repair_row] = restore_val
                tmp = Path(mem_p + ".tmp")
                tmp.write_text(json.dumps(mv.save_state()))
                os.replace(tmp, mem_p)
            ss.set_status(prop_id, "invalid_quarantined_repaired")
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
    return quarantined


def unified_staged_worker_v137(
    led_p: str, stg_p: str, pub_p: str, ck_p: str, mem_p: str, session_id: str,
    prop_id: str, fact_id: int, target_rev: int, expected_base_rev: int,
    x_q: np.ndarray, delta: np.ndarray,
    X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    rep: int = 2,
    stage_sizes: Tuple[int, ...] = (8, 16, 32),
    stage_weights: Tuple[float, ...] = (1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0),
    hook=None,
) -> Dict[str, Any]:
    _validate_policy_v137(stage_sizes, stage_weights, rep)
    x_q_arr = np.asarray(x_q, dtype=np.float64)
    delta_arr = np.asarray(delta, dtype=np.float64)
    X_arr = np.asarray(X_all, dtype=np.float64)
    Y_arr = np.asarray(Y_all, dtype=np.float64)
    b_arr = np.asarray(bids_all)
    prop_id, fact_id, target_rev, expected_base_rev = _validate_request_inputs(
        prop_id, fact_id, target_rev, expected_base_rev, x_q_arr, delta_arr, X_arr, Y_arr, b_arr
    )

    with _cross_process_file_lock(Path(ck_p + ".tx")):
        ss = UnifiedStateStoreV137(Path(stg_p))
        try:
            _drain_pending_owned_v137(ss, session_id, pub_p, ck_p, mem_p, hook=hook)

            mv_now = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
            st_now = ImmutableIndexStoreV2.load_checkpoint(ck_p)
            if fact_id >= mv_now.mem.shape[0] or fact_id >= st_now._Y.shape[0]:
                raise IndexError(f"fact_id {fact_id} out of bounds for mem={mv_now.mem.shape[0]}, idx={st_now._Y.shape[0]}")
            if mv_now.mem.shape[1] != st_now._Y.shape[1] or delta_arr.shape[0] != mv_now.mem.shape[1]:
                raise ValueError(
                    f"Dimension mismatch: delta={delta_arr.shape[0]}, mem={mv_now.mem.shape[1]}, idx={st_now._Y.shape[1]}"
                )

            # #3: Resolve existing proposal FIRST — never run hypothetical fresh target
            # arithmetic (which would overflow ±2e38 on valid already-committed replays)!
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
                # Fresh proposal: validate FP32 range BEFORE reservation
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
                    "rep": rep,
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
                _drain_pending_owned_v137(ss, session_id, pub_p, ck_p, mem_p, hook=hook)
            else:
                ss.set_status(prop_id, final_dec)

            return {
                "decision": final_dec, "stages": ss.count_stages(prop_id),
                "spent": float(led.total_spent), "replayed": False,
            }
        finally:
            ss.close()
