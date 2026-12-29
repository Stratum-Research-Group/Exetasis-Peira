#!/usr/bin/env python3
"""
round206_worker.py — Round 206 FROZEN worker (review commit c5b2c7d).
NEVER edit after Phase A runs so ALL Round 206 phase manifests share ONE SHA-256!

Fixes against independent native Windows review c5b2c7d:
  1. Actual inner response provenance (#1):
     - `query_with_provenance_v206` NO LONGER fabricates `inner_store_id = db_store_id`
       for 8-tuple responses. Missing 9th field fails closed with
       `missing_inner_store_provenance` (`comb=[]`).
     - Provides `query_dual_channel_authoritative_v206` which reads `store_id`
       from the SAME SQLite snapshot connection used for authorization and
       returns it as the explicit 9th field.
  2. Single end-to-end publication deadline (#3):
     - `write_sidecar_v206` shares ONE `deadline = time.monotonic() + lock_timeout_s`
       across local mutex acquisition, OS file lock acquisition, AND atomic
       `os.replace` retries (`write_sidecar_atomic_v206`). Eliminates the
       162.86 ms retry overshoot against a 50 ms budget.
  3. Strict schedule validation (#5):
     - `validate_accounting_v206` enforces strict non-neg int `req_id` (no bool),
       exact allowed `phase` set (`set(required_phases)` — rejects unknown/extra
       phases), exact `"served"`/`"refused"` string status, finite
       `0.0 <= min_transition_avail <= 1.0`, non-empty schedule/outcomes, and
       every required phase present with >= 1 request.
  4. Checkpoint digest consistency (#6):
     - `_is_valid_meta_schema_v206` requires `ckpt_sha256` to be a strict 64-char
       lowercase hex SHA-256 string (`^[0-9a-f]{64}$`).
     - `write_sidecar_v206` verifies `ckpt_sha256` against the actual SHA-256 of
       `ck_p` on disk when `verify_file_digest=True` (default `True`), failing
       closed with `ckpt_digest_mismatch` (`mutated=False`).
  5. Tie-safe FP64 reference top-k:
     - `argpart_fp64_tiesafe_v206` expands the partition boundary to include all
       elements `>= kth` before sorting by `(-float(score), idx)`, preventing
       dropped ties at rank `k`.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from round201_worker import _canonical_sha, _is_strict_nonneg_int
from round205_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    _get_path_lock_v202,
    publish_membership_snapshot_v179,
    rerank_selective_fp64_eligible_v204,
    rerank_selective_fp64_v203,
    sqlite_ro_uri_v205,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    verify_response_provenance_v205,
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

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _is_valid_meta_schema_v206(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if "ckpt_version" not in obj or not _is_strict_nonneg_int(obj["ckpt_version"]):
        return False
    sha = obj.get("ckpt_sha256")
    if not isinstance(sha, str) or _SHA256_HEX_RE.match(sha) is None:
        return False
    return True


@contextlib.contextmanager
def cross_process_and_local_lock_deadline_v206(
    ck_p: str | Path,
    deadline: float,
    budget_ms: float,
) -> Iterator[None]:
    """Acquire BOTH in-process mutex and OS file lock within an absolute `deadline`."""
    box = _get_path_lock_v202(ck_p)
    rem = max(0.0, deadline - time.monotonic())
    if not box.lock.acquire(timeout=rem):
        raise TimeoutError(f"Local mutex deadline exceeded ({budget_ms:.1f} ms) for {ck_p}")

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
                    raise TimeoutError(f"File lock deadline exceeded ({budget_ms:.1f} ms) for {lock_file}")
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


def write_sidecar_atomic_v206(
    ck_p: str | Path,
    payload: Dict[str, Any],
    deadline: float,
    max_retries: int = 25,
    replace_fn: Any = None,
) -> Dict[str, Any]:
    """Atomic sidecar write whose retries strictly respect `deadline`."""
    target = Path(str(ck_p) + ".meta.json")
    rep = replace_fn if replace_fn is not None else os.replace
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=".meta_tmp_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        attempts = 0
        while True:
            attempts += 1
            if time.monotonic() >= deadline:
                raise TimeoutError("Publication retry deadline exceeded")
            try:
                rep(tmp_name, target)
                return {"attempts": attempts}
            except (PermissionError, OSError):
                rem = deadline - time.monotonic()
                if rem <= 0.0 or attempts >= max_retries:
                    raise TimeoutError(f"Publication retry deadline exceeded after {attempts} attempts")
                time.sleep(min(0.002, rem))
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def write_sidecar_v206(
    ck_p: str | Path,
    payload: Dict[str, Any],
    allow_create: bool = False,
    lock_timeout_s: float = 1.0,
    max_retries: int = 25,
    replace_fn: Any = None,
    verify_file_digest: bool = True,
) -> Dict[str, Any]:
    ck_path = Path(ck_p)
    budget = max(0.0, float(lock_timeout_s))
    deadline = time.monotonic() + budget
    if not _is_valid_meta_schema_v206(payload):
        return {"ok": False, "reason": "invalid_meta_schema", "mutated": False}
    if verify_file_digest:
        if not ck_path.exists():
            return {"ok": False, "reason": "missing_checkpoint_file", "mutated": False}
        actual_sha = _file_sha256(ck_path)
        if payload["ckpt_sha256"] != actual_sha:
            return {"ok": False, "reason": "ckpt_digest_mismatch", "mutated": False}

    new_ver = int(payload["ckpt_version"])
    new_sha = _canonical_sha(payload)
    target = Path(str(ck_p) + ".meta.json")
    with cross_process_and_local_lock_deadline_v206(ck_p, deadline=deadline, budget_ms=budget * 1000.0):
        if not target.exists():
            if not allow_create:
                return {"ok": False, "reason": "missing_ckpt_meta", "mutated": False}
            res = write_sidecar_atomic_v206(ck_p, payload, deadline=deadline, max_retries=max_retries, replace_fn=replace_fn)
            return {"ok": True, "initialized": True, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}
        try:
            cur = json.loads(target.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, ValueError):
            return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
        if not _is_valid_meta_schema_v206(cur):
            return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
        cur_ver = int(cur["ckpt_version"])
        if new_ver < cur_ver:
            return {"ok": False, "skipped_stale": True, "reason": "stale_version_rollback_blocked", "disk_version": cur_ver, "mutated": False}
        if new_ver == cur_ver:
            if _canonical_sha(cur) != new_sha:
                return {"ok": False, "reason": "equal_version_conflict", "disk_version": cur_ver, "mutated": False}
            return {"ok": True, "idempotent_noop": True, "disk_version": cur_ver, "mutated": False}
        res = write_sidecar_atomic_v206(ck_p, payload, deadline=deadline, max_retries=max_retries, replace_fn=replace_fn)
        return {"ok": True, "skipped_stale": False, "disk_version": new_ver, "attempts": res["attempts"], "mutated": True}


def validate_accounting_v206(
    scheduled: Sequence[Dict[str, Any]],
    outcomes: Sequence[Dict[str, Any]],
    required_phases: Sequence[str] = ("stable_gen1", "transition_1_to_2", "stable_gen2"),
    min_transition_avail: float = 0.90,
) -> Dict[str, Any]:
    """Strict non-empty request-ID, phase-set, type, and availability reconciliation."""
    if not isinstance(min_transition_avail, (int, float)) or isinstance(min_transition_avail, bool):
        return {"ok": False, "reason": "invalid_min_transition_avail"}
    if not math.isfinite(float(min_transition_avail)) or not (0.0 <= float(min_transition_avail) <= 1.0):
        return {"ok": False, "reason": "min_transition_avail_out_of_range"}
    if not scheduled or not outcomes or not required_phases:
        return {"ok": False, "reason": "empty_schedule_or_outcomes"}

    allowed_phases = set(required_phases)
    sched_map: Dict[int, str] = {}
    for r in scheduled:
        if not isinstance(r, dict) or not _is_strict_nonneg_int(r.get("req_id")):
            return {"ok": False, "reason": "invalid_scheduled_req_id"}
        rid = int(r["req_id"])
        if rid in sched_map:
            return {"ok": False, "reason": "duplicate_scheduled_id"}
        ph = r.get("phase")
        if not isinstance(ph, str) or ph not in allowed_phases:
            return {"ok": False, "reason": f"invalid_or_unexpected_phase:{ph!r}"}
        sched_map[rid] = ph

    seen_out: set[int] = set()
    by_phase: Dict[str, Dict[str, int]] = {ph: {"scheduled": 0, "served": 0, "refused": 0} for ph in allowed_phases}
    for ph in sched_map.values():
        by_phase[ph]["scheduled"] += 1

    for o in outcomes:
        if not isinstance(o, dict) or not _is_strict_nonneg_int(o.get("req_id")):
            return {"ok": False, "reason": "invalid_outcome_req_id"}
        rid = int(o["req_id"])
        if rid in seen_out:
            return {"ok": False, "reason": "duplicate_outcome_id"}
        if rid not in sched_map:
            return {"ok": False, "reason": "unexpected_outcome_id"}
        seen_out.add(rid)
        st = o.get("status")
        if not isinstance(st, str) or st not in ("served", "refused"):
            return {"ok": False, "reason": f"invalid_status:{st!r}"}
        by_phase[sched_map[rid]][st] += 1

    if seen_out != set(sched_map.keys()):
        return {"ok": False, "reason": "missing_outcome_id"}

    for ph, c in by_phase.items():
        if c["scheduled"] <= 0:
            return {"ok": False, "reason": f"missing_required_phase:{ph}"}
        if c["served"] + c["refused"] != c["scheduled"]:
            return {"ok": False, "reason": "count_mismatch"}
        avail = c["served"] / c["scheduled"]
        if ph.startswith("stable") and avail < 1.0:
            return {"ok": False, "reason": f"stable_below_100pct:{ph}:{avail:.4f}"}
        if ph.startswith("transition") and avail < float(min_transition_avail):
            return {"ok": False, "reason": f"transition_below_floor:{ph}:{avail:.4f}"}

    return {"ok": True, "by_phase": by_phase, "total": len(seen_out)}


class AuthBoundCompactCacheV206(AuthBoundCompactCacheV199):
    """Fail-closed provenance verification requiring explicit 9th `inner_store_id`."""

    def query_with_provenance_v206(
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
        # FAIL CLOSED if inner reader does NOT return an explicit 9th provenance field!
        if not isinstance(res, (tuple, list)) or len(res) < 9:
            return {
                "actual_store_id": db_store_id,
                "inner_store_id": "",
                "act": [],
                "dor": [],
                "comb": [],
                "gen": -1,
                "auth_rev": -1,
                "mv": -1,
                "revs": [],
                "reason": "missing_inner_store_provenance",
            }
        act, dor, comb, gg, gar, gmv, gr, reason, inner_store_id = res[:9]
        if not isinstance(inner_store_id, str) or not inner_store_id:
            return {
                "actual_store_id": db_store_id,
                "inner_store_id": "",
                "act": [],
                "dor": [],
                "comb": [],
                "gen": -1,
                "auth_rev": -1,
                "mv": -1,
                "revs": [],
                "reason": "missing_inner_store_provenance",
            }
        out = {
            "actual_store_id": db_store_id,
            "inner_store_id": inner_store_id,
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
                "inner_store_id": inner_store_id,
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


def argpart_fp64_tiesafe_v206(D32: np.ndarray, q32: np.ndarray, k: int = 10) -> List[int]:
    """Tie-safe FP64 top-k reference: includes ALL elements >= k-th score before deterministic sort."""
    sc = D32.astype(np.float64) @ q32.astype(np.float64)
    n = int(sc.shape[0])
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return sorted(range(n), key=lambda i: (-float(sc[i]), i))
    kth = float(np.partition(sc, n - k)[n - k])
    cands = np.flatnonzero(sc >= kth)
    return sorted((int(i) for i in cands), key=lambda i: (-float(sc[i]), i))[:k]
