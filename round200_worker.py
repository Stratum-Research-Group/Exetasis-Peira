#!/usr/bin/env python3
"""
round200_worker.py — Round 200 fixes (review commit b7ec5ae):
  - #1 Eliminate concurrent two-writer metadata rollback
       (`write_sidecar_monotonic_v200`):
       Acquires a per-path mutex lock (plus `fcntl.flock` when available on
       POSIX), reads the live `.meta.json` version on disk, and refuses to
       overwrite a newer `ckpt_version` with an older one (`skipped_stale=True`).
       Then publishes via bounded-retry `write_sidecar_atomic_v198`.
  - #3 Per-transition availability enforcement (`evaluate_per_transition_v200`):
       Requires `availability >= min_availability` INDIVIDUALLY for every
       generation/transition in the schedule — rejecting aggregate passes that
       hide a dead transition (e.g., `gen=2` at 0% served)!
  - #4 Strided-view touched-byte vs hull-span accounting
       (`strided_coverage_bytes_v200`):
       Separates bounding-hull byte span from exact touched element bytes on
       strided views (e.g., `arr[::2]` on 1,024 B -> hull=`1,024 B`, touched=`512 B`).
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from round199_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    accounting_report_v199,
    publish_gen_with_retry_v199,
    publish_membership_snapshot_v179,
    summarize_validated_latency_v199,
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

_LOCK_TABLE_GUARD = threading.Lock()
_PATH_LOCKS: Dict[str, threading.Lock] = {}


def _get_path_lock(target: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(str(target)))
    with _LOCK_TABLE_GUARD:
        lk = _PATH_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _PATH_LOCKS[key] = lk
        return lk


def write_sidecar_monotonic_v200(
    ck_p: str | Path,
    payload: Dict[str, Any],
    max_retries: int = 25,
    replace_fn: Any = None,
) -> Dict[str, Any]:
    """
    Monotonic compare-and-swap sidecar publisher:
      - Never allows an older `ckpt_version` to overwrite a newer one on disk!
      - Protected by per-path `threading.Lock` + POSIX `fcntl.flock` when available.
      - Uses bounded-retry `write_sidecar_atomic_v198` for Windows sharing safety.
    """
    target = Path(str(ck_p) + ".meta.json")
    lock_file = Path(str(ck_p) + ".meta.lock")
    new_ver = int(payload.get("ckpt_version", -1))
    lk = _get_path_lock(target)
    with lk:
        lf_fh = lock_file.open("a+b")
        try:
            if fcntl is not None:
                fcntl.flock(lf_fh.fileno(), fcntl.LOCK_EX)
            cur_ver = -1
            if target.exists():
                try:
                    cur = json.loads(target.read_text(encoding="utf-8"))
                    cur_ver = int(cur.get("ckpt_version", -1))
                except (json.JSONDecodeError, OSError, ValueError):
                    cur_ver = -1
            if new_ver < cur_ver:
                return {
                    "ok": False,
                    "skipped_stale": True,
                    "disk_version": cur_ver,
                    "attempted_version": new_ver,
                }
            res = write_sidecar_atomic_v198(
                ck_p, payload, max_retries=max_retries, replace_fn=replace_fn
            )
            return {
                "ok": True,
                "skipped_stale": False,
                "disk_version": new_ver,
                "attempts": res["attempts"],
            }
        finally:
            if fcntl is not None:
                try:
                    fcntl.flock(lf_fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
            lf_fh.close()


def evaluate_per_transition_v200(
    gen_records: Dict[int, Sequence[str]],
    min_availability_per_gen: float = 0.50,
) -> Dict[str, Any]:
    per_gen: Dict[str, Any] = {}
    all_ok = True
    for gen, tags in sorted(gen_records.items()):
        total = len(tags)
        served = sum(1 for t in tags if t == "served_ok")
        errors = sum(1 for t in tags if t in ("oracle_error", "disclosure"))
        avail = (served / total) if total > 0 else 0.0
        g_ok = (total > 0 and errors == 0 and avail >= min_availability_per_gen)
        if not g_ok:
            all_ok = False
        per_gen[str(gen)] = {
            "total": total,
            "served_ok": served,
            "errors": errors,
            "availability": round(avail, 6),
            "passed": bool(g_ok),
        }
    return {"per_gen": per_gen, "passed": bool(all_ok)}


def strided_coverage_bytes_v200(arr: np.ndarray) -> Dict[str, int]:
    """Separates bounding-hull byte span from exact touched element bytes."""
    if arr.size == 0:
        return {"hull_span_bytes": 0, "touched_bytes": 0}
    min_off = 0
    max_off = int(arr.itemsize)
    for dim_len, stride in zip(arr.shape, arr.strides):
        if dim_len > 1:
            delta = (dim_len - 1) * stride
            if delta >= 0:
                max_off += delta
            else:
                min_off += delta
    hull = int(max_off - min_off)
    # Exact touched bytes equals nbytes for non-broadcast views (unique element stride)
    has_zero_stride = any(dim_len > 1 and stride == 0 for dim_len, stride in zip(arr.shape, arr.strides))
    touched = int(arr.itemsize * np.prod([d for d, s in zip(arr.shape, arr.strides) if s != 0] or [1])) if has_zero_stride else int(arr.nbytes)
    return {"hull_span_bytes": hull, "touched_bytes": touched}
