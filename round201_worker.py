#!/usr/bin/env python3
"""
round201_worker.py — Round 201 Phase 1 critical fixes (review commit bbb41d9):
  - #1 Cross-process publication serialization (`write_sidecar_xproc_v201`):
       Uses `fcntl.flock` on POSIX AND `msvcrt.locking` on Windows (via a
       dedicated cross-platform context manager) + per-path `threading.Lock`
       so two independent processes on EITHER OS can NEVER race or roll back
       `.meta.json`!
  - #2 Unreadable metadata recovery:
       If `.meta.json` already exists on disk and cannot be parsed
       (`JSONDecodeError`/`OSError`/`ValueError`), **REFUSES to mutate disk**
       and returns `{"ok": False, "reason": "unreadable_existing_meta"}` —
       never coerces corrupt metadata to `cur_ver = -1`!
  - #3 Equal-version publication integrity:
       Strictly validates `ckpt_version` (non-bool, non-negative `int`).
       If `new_ver == cur_ver` with conflicting canonical payload / SHA-256,
       **REJECTS** (`{"ok": False, "reason": "equal_version_conflict"}`).
  - #6 Strict frozen schedule validator (`evaluate_frozen_schedule_v201`):
       Explicitly rejects EMPTY schedules (`total == 0`) AND incomplete
       schedules (`len(records) != len(schedule)`), while enforcing
       `100%` stable `must_serve` availability and `>= 0.90` transition
       availability!
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Sequence, Tuple

import numpy as np

from round200_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    _get_path_lock,
    accounting_report_v199,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
    write_sidecar_atomic_v198,
)

try:
    import fcntl  # type: ignore
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:  # pragma: no cover
    msvcrt = None  # type: ignore


def _is_strict_nonneg_int(val: Any) -> bool:
    if isinstance(val, (bool, np.bool_)):
        return False
    return (type(val) is int or isinstance(val, np.integer)) and int(val) >= 0


def _canonical_sha(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@contextlib.contextmanager
def _cross_process_file_lock(lock_file: Path, timeout_s: float = 10.0) -> Iterator[None]:
    """Cross-platform exclusive lock: `fcntl.flock` (POSIX) / `msvcrt.locking` (Windows)."""
    fh = lock_file.open("a+b")
    acquired = False
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            acquired = True
        elif msvcrt is not None:  # pragma: no cover
            deadline = time.monotonic() + timeout_s
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    acquired = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring lock {lock_file}")
                    time.sleep(0.002)
        else:  # pragma: no cover
            raise RuntimeError("No OS file-locking primitive available")
        yield
    finally:
        if acquired:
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
        fh.close()


def write_sidecar_xproc_v201(
    ck_p: str | Path,
    payload: Dict[str, Any],
    max_retries: int = 25,
    replace_fn: Any = None,
) -> Dict[str, Any]:
    if "ckpt_version" not in payload or not _is_strict_nonneg_int(payload["ckpt_version"]):
        return {"ok": False, "reason": "invalid_ckpt_version"}
    new_ver = int(payload["ckpt_version"])
    new_sha = _canonical_sha(payload)
    target = Path(str(ck_p) + ".meta.json")
    lock_file = Path(str(ck_p) + ".meta.lock")
    lk = _get_path_lock(target)
    with lk:
        with _cross_process_file_lock(lock_file):
            if target.exists():
                try:
                    cur = json.loads(target.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError, ValueError):
                    # #2 Never mutate disk when existing metadata is unreadable!
                    return {"ok": False, "reason": "unreadable_existing_meta", "mutated": False}
                if not isinstance(cur, dict) or not _is_strict_nonneg_int(cur.get("ckpt_version")):
                    return {"ok": False, "reason": "corrupt_existing_meta_schema", "mutated": False}
                cur_ver = int(cur["ckpt_version"])
                if new_ver < cur_ver:
                    return {
                        "ok": False,
                        "skipped_stale": True,
                        "reason": "stale_version_rollback_blocked",
                        "disk_version": cur_ver,
                        "attempted_version": new_ver,
                        "mutated": False,
                    }
                if new_ver == cur_ver:
                    if _canonical_sha(cur) != new_sha:
                        return {
                            "ok": False,
                            "reason": "equal_version_conflict",
                            "disk_version": cur_ver,
                            "mutated": False,
                        }
                    return {"ok": True, "idempotent_noop": True, "disk_version": cur_ver, "mutated": False}

            res = write_sidecar_atomic_v198(
                ck_p, payload, max_retries=max_retries, replace_fn=replace_fn
            )
            return {
                "ok": True,
                "skipped_stale": False,
                "disk_version": new_ver,
                "attempts": res["attempts"],
                "mutated": True,
            }


def evaluate_frozen_schedule_v201(
    expected_schedule: Dict[int, str],
    records: Sequence[Tuple[int, str]],
    min_transition_availability: float = 0.90,
) -> Dict[str, Any]:
    if not expected_schedule:
        return {"passed": False, "reason": "empty_schedule_rejected"}
    if len(records) != len(expected_schedule):
        return {"passed": False, "reason": "incomplete_schedule_rejected"}

    seen: set[int] = set()
    ms_total = ms_ok = tr_total = tr_ok = mr_total = mr_ok = errors = 0
    for req_id, tag in records:
        if not _is_strict_nonneg_int(req_id) or int(req_id) in seen or int(req_id) not in expected_schedule:
            return {"passed": False, "reason": "invalid_or_duplicate_req_id"}
        rid = int(req_id)
        seen.add(rid)
        cls = expected_schedule[rid]
        if cls == "must_serve":
            ms_total += 1
            if tag == "served_ok":
                ms_ok += 1
            else:
                errors += 1
        elif cls == "may_transient":
            tr_total += 1
            if tag == "served_ok":
                tr_ok += 1
            elif tag == "transient_refusal_ok":
                pass
            else:
                errors += 1
        elif cls == "must_refuse":
            mr_total += 1
            if tag == "expected_refusal_ok":
                mr_ok += 1
            else:
                errors += 1
        else:
            return {"passed": False, "reason": "unknown_schedule_class"}

    ms_avail = (ms_ok / ms_total) if ms_total > 0 else 1.0
    tr_avail = (tr_ok / tr_total) if tr_total > 0 else 1.0
    mr_acc = (mr_ok / mr_total) if mr_total > 0 else 1.0
    ok = (
        errors == 0
        and ms_avail == 1.0
        and tr_avail >= min_transition_availability
        and mr_acc == 1.0
    )
    return {
        "total_scheduled": len(expected_schedule),
        "must_serve_availability": round(ms_avail, 6),
        "transition_availability": round(tr_avail, 6),
        "must_refuse_accuracy": round(mr_acc, 6),
        "errors": errors,
        "passed": bool(ok),
    }


def unique_touched_bytes_2d_v201(arrs: Sequence[np.ndarray]) -> Dict[str, int]:
    """
    #8 Exact unique touched-byte accounting across overlapping strided views
    sharing an underlying buffer (computes exact byte offset set!).
    """
    touched_by_base: Dict[int, set[int]] = {}
    for a in arrs:
        base = a
        while isinstance(base.base, np.ndarray):
            base = base.base
        base_ptr = int(base.__array_interface__["data"][0])
        bid = id(base)
        s = touched_by_base.setdefault(bid, set())
        it = np.nditer(a, flags=["multi_index"])
        itemsize = int(a.itemsize)
        a_ptr = int(a.__array_interface__["data"][0])
        for _ in it:
            off = (a_ptr - base_ptr) + sum(idx * st for idx, st in zip(it.multi_index, a.strides))
            for b in range(itemsize):
                s.add(off + b)
    total_unique = sum(len(v) for v in touched_by_base.values())
    naive_sum = sum(int(a.nbytes) for a in arrs)
    return {"exact_unique_touched_bytes": total_unique, "naive_nbytes_sum": naive_sum}
