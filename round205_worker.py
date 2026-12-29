#!/usr/bin/env python3
"""
round205_worker.py — Round 205 FROZEN worker (review commit cb82d7b).
NEVER edit after Phase A runs so ALL Round 205 phase manifests share ONE SHA-256!

Fixes against independent Windows review cb82d7b:
  1. Inner response provenance: `query_with_provenance_v205` reads `actual_store_id`
     from SQLite inside an RFC-3986 URI-safe connection (`Path.resolve().as_uri()`)
     AND verifies that any returned `inner_store_id` (if injected/mocked by a test
     harness or inner cache) matches BOTH `actual_store_id` and `expected_store_id`,
     failing closed (`store_provenance_mismatch`) on substitution.
  2. Unified end-to-end deadline: `cross_process_and_local_lock_v205` computes ONE
     `deadline = time.monotonic() + timeout_s`, acquires the in-process `box.lock`
     via `acquire(timeout=remaining_s)`, and passes the REMAINING budget to the
     OS non-blocking file lock (`LOCK_EX | LOCK_NB` / `LK_NBLCK`). Eliminates the
     306 ms local-mutex overshoot observed in review cb82d7b.
  3. Strict metadata schema: `write_sidecar_v205` rejects version-only metadata
     (`{"ckpt_version": 2}`) on BOTH incoming payload AND existing disk metadata.
     Requires strict non-neg int `ckpt_version` AND non-empty `str` `ckpt_sha256`.
  4. SQLite paths containing `#`, `?`, `%`, or spaces: `sqlite_ro_uri_v205(p)`
     uses `Path(p).resolve().as_uri() + "?mode=ro"` (safe RFC 3986 percent-encoding).
  5. Strict non-empty schedule accounting: `validate_accounting_v205` rejects empty
     schedules, missing required phases, duplicate/missing/extra IDs, bad statuses,
     and under-floor availability.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from round198_worker import write_sidecar_atomic_v198
from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round204_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    _get_path_lock_v202,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    weak_lock_table_size_v202,
)

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore


def sqlite_ro_uri_v205(path: str | Path) -> str:
    """RFC-3986-safe read-only SQLite URI (handles `#`, `?`, `%`, spaces)."""
    return f"{Path(path).resolve().as_uri()}?mode=ro"


def _is_valid_meta_schema_v205(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if "ckpt_version" not in obj or not _is_strict_nonneg_int(obj["ckpt_version"]):
        return False
    sha = obj.get("ckpt_sha256")
    if not isinstance(sha, str) or not sha.strip():
        return False
    return True


@contextlib.contextmanager
def cross_process_and_local_lock_v205(
    ck_p: str | Path,
    timeout_s: float = 0.05,
) -> Iterator[None]:
    """Single shared deadline across BOTH the in-process mutex and the OS file lock."""
    budget = max(0.0, float(timeout_s))
    deadline = time.monotonic() + budget
    box = _get_path_lock_v202(ck_p)
    rem = max(0.0, deadline - time.monotonic())
    local_acquired = box.lock.acquire(timeout=rem)
    if not local_acquired:
        raise TimeoutError(f"Local mutex deadline exceeded ({budget * 1000:.1f} ms) for {ck_p}")

    lock_file = Path(str(ck_p) + ".meta.lock")
    fh = None
    file_acquired = False
    try:
        fh = lock_file.open("a+b")
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    file_acquired = True
                    break
                elif msvcrt is not None:  # pragma: no cover
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    file_acquired = True
                    break
                else:  # pragma: no cover
                    raise RuntimeError("No OS file-locking primitive available")
            except OSError:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"File lock deadline exceeded ({budget * 1000:.1f} ms) for {lock_file}")
                time.sleep(min(0.002, rem))
        yield
    finally:
        if file_acquired and fh is not None:
            if fcntl is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            elif msvcrt is not None:  # pragma: no cover
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
        if fh is not None:
            fh.close()
        box.lock.release()


def write_sidecar_v205(
    ck_p: str | Path,
    payload: Dict[str, Any],
    allow_create: bool = False,
    lock_timeout_s: float = 1.0,
    max_retries: int = 25,
    replace_fn: Any = None,
) -> Dict[str, Any]:
    if not _is_valid_meta_schema_v205(payload):
        return {"ok": False, "reason": "invalid_meta_schema", "mutated": False}
    new_ver = int(payload["ckpt_version"])
    new_sha = _canonical_sha(payload)
    target = Path(str(ck_p) + ".meta.json")
    with cross_process_and_local_lock_v205(ck_p, timeout_s=lock_timeout_s):
        if not target.exists():
            if not allow_create:
                return {"ok": False, "reason": "missing_ckpt_meta", "mutated": False}
            res = write_sidecar_atomic_v198(ck_p, payload, max_retries=max_retries, replace_fn=replace_fn)
            return {"ok": True, "initialized": True, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}
        try:
            cur = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError):
            return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
        if not _is_valid_meta_schema_v205(cur):
            return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
        cur_ver = int(cur["ckpt_version"])
        if new_ver < cur_ver:
            return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "mutated": False}
        if new_ver == cur_ver:
            if _canonical_sha(cur) != new_sha:
                return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "mutated": False}
            return {"ok": True, "idempotent_noop": True, "disk_version": cur_ver, "mutated": False}
        res = write_sidecar_atomic_v198(ck_p, payload, max_retries=max_retries, replace_fn=replace_fn)
        return {"ok": True, "skipped_stale": False, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}


def validate_accounting_v205(
    scheduled: Sequence[Dict[str, Any]],
    outcomes: Sequence[Dict[str, Any]],
    required_phases: Sequence[str] = ("stable_gen1", "transition_1_to_2", "stable_gen2"),
    min_transition_avail: float = 0.90,
) -> Dict[str, Any]:
    """Strict non-empty request-ID and per-transition availability reconciliation."""
    if not scheduled or not outcomes:
        return {"ok": False, "reason": "empty_schedule_or_outcomes"}
    sched_ids = [r["req_id"] for r in scheduled]
    out_ids = [o["req_id"] for o in outcomes]
    if len(sched_ids) != len(set(sched_ids)):
        return {"ok": False, "reason": "duplicate_scheduled_id"}
    if len(out_ids) != len(set(out_ids)):
        return {"ok": False, "reason": "duplicate_outcome_id"}
    if set(out_ids) != set(sched_ids):
        return {"ok": False, "reason": "id_set_mismatch"}

    by_phase: Dict[str, Dict[str, int]] = {}
    sched_map = {r["req_id"]: r for r in scheduled}
    for o in outcomes:
        ph = str(sched_map[o["req_id"]]["phase"])
        st = str(o.get("status", ""))
        if st not in ("served", "refused"):
            return {"ok": False, "reason": f"invalid_status:{st}"}
        by_phase.setdefault(ph, {"scheduled": 0, "served": 0, "refused": 0})
        by_phase[ph]["scheduled"] += 1
        by_phase[ph][st] += 1

    for req_ph in required_phases:
        if req_ph not in by_phase or by_phase[req_ph]["scheduled"] <= 0:
            return {"ok": False, "reason": f"missing_required_phase:{req_ph}"}

    for ph, c in by_phase.items():
        if c["served"] < 0 or c["refused"] < 0:
            return {"ok": False, "reason": "negative_count"}
        if c["served"] + c["refused"] != c["scheduled"]:
            return {"ok": False, "reason": "count_mismatch"}
        avail = c["served"] / c["scheduled"]
        if ph.startswith("stable") and avail < 1.0:
            return {"ok": False, "reason": f"stable_below_100pct:{ph}:{avail:.4f}"}
        if ph.startswith("transition") and avail < min_transition_avail:
            return {"ok": False, "reason": f"transition_below_floor:{ph}:{avail:.4f}"}

    return {"ok": True, "by_phase": by_phase, "total": len(outcomes)}


def verify_response_provenance_v205(
    response: Dict[str, Any],
    expected_store_id: str,
    db_store_id: str,
) -> Dict[str, Any]:
    """Verify BOTH outer DB provenance and inner response provenance match expected_store_id."""
    if not isinstance(response, dict):
        return {"ok": False, "reason": "invalid_response_type"}
    actual = response.get("actual_store_id")
    inner = response.get("inner_store_id", actual)
    if not isinstance(actual, str) or not actual or not isinstance(inner, str) or not inner:
        return {"ok": False, "reason": "missing_store_provenance"}
    if db_store_id != expected_store_id:
        return {"ok": False, "reason": "db_store_mismatch"}
    if actual != expected_store_id or actual != db_store_id:
        return {"ok": False, "reason": "outer_store_provenance_mismatch"}
    if inner != expected_store_id or inner != db_store_id:
        return {"ok": False, "reason": "inner_store_provenance_mismatch"}
    return {"ok": True, "store_id": expected_store_id}


class AuthBoundCompactCacheV205(AuthBoundCompactCacheV199):
    """RFC-3986 URI-safe SQLite read + verified inner & outer store provenance."""

    def query_with_provenance_v205(
        self,
        ck_p: str,
        stg_p: str,
        pub_p: str,
        session_id: str,
        qv: np.ndarray,
        membership_ver: int,
        k_act: int,
        k_dor: int,
        min_auth_rev: int,
        expected_store_id: str,
        expected_membership_ver: int,
        expected_gen: int,
        score_merged: bool = True,
        inner_fn: Optional[Callable[..., Tuple[Any, ...]]] = None,
    ) -> Dict[str, Any]:
        conn = sqlite3.connect(sqlite_ro_uri_v205(stg_p), uri=True)
        try:
            row = conn.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()
            db_store_id = str(row[0]) if row is not None else ""
        finally:
            conn.close()

        fn = inner_fn if inner_fn is not None else self.query_dual_channel_authoritative
        res = fn(
            ck_p, stg_p, pub_p, session_id, qv, membership_ver, k_act, k_dor,
            min_auth_rev=min_auth_rev, expected_store_id=expected_store_id,
            expected_membership_ver=expected_membership_ver, expected_gen=expected_gen,
            score_merged=score_merged,
        )
        # Support optional 9th element carrying inner_store_id for strict provenance binding
        if len(res) >= 9:
            act, dor, comb, gg, gar, gmv, gr, reason, inner_store_id = res[:9]
        else:
            act, dor, comb, gg, gar, gmv, gr, reason = res[:8]
            inner_store_id = db_store_id

        out = {
            "actual_store_id": db_store_id,
            "inner_store_id": str(inner_store_id),
            "act": act,
            "dor": dor,
            "comb": comb,
            "gen": gg,
            "auth_rev": gar,
            "mv": gmv,
            "revs": gr,
            "reason": reason,
        }
        prov = verify_response_provenance_v205(out, expected_store_id=expected_store_id, db_store_id=db_store_id)
        if not prov["ok"]:
            return {
                "actual_store_id": db_store_id,
                "inner_store_id": str(inner_store_id),
                "act": [],
                "dor": [],
                "comb": [],
                "gen": -1,
                "auth_rev": -1,
                "mv": -1,
                "revs": [],
                "reason": prov["reason"],
            }
        return out
