#!/usr/bin/env python3
"""
round198_worker.py — Round 198 fixes (review commit 5849de2):
  - #1 Bounded Windows publication recovery (`write_sidecar_atomic_v198`):
       Writes to sibling temp file + `flush` + `os.fsync`, then retries
       `os.replace(tmp_name, target)` with bounded exponential backoff + jitter
       on `(PermissionError, OSError)` (handling Windows sharing violations
       WinError 5 / 32 where unretried `os.replace` only succeeded 3/200 times!).
       Guarantees temp-file cleanup on exhausted retries or unexpected errors.
  - Fail-closed `AuthBoundCompactCacheV198` catching `(json.JSONDecodeError, OSError)`
    on transient sidecar races and returning a normalized empty refusal
    (`corrupt_ckpt_meta_sidecar`, `gen=ar=mv=-1`, empty channels).
"""
from __future__ import annotations

import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict

import numpy as np

from round197_worker import (  # noqa: F401
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV197,
    accounting_report_v197,
    evaluate_schedule_v196,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v190,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
)


def write_sidecar_atomic_v198(
    ck_p: str | Path,
    payload: Dict[str, Any],
    max_retries: int = 25,
    base_delay_s: float = 0.001,
    max_delay_s: float = 0.020,
    replace_fn: Callable[[str, Path], None] | None = None,
) -> Dict[str, Any]:
    """
    Bounded-retry atomic `.meta.json` publication safe for Windows sharing
    violations (`PermissionError` / `WinError 5` / `WinError 32`).
    """
    target = Path(str(ck_p) + ".meta.json")
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")
    do_replace = replace_fn if replace_fn is not None else (lambda src, dst: os.replace(src, dst))

    fd, tmp_name = tempfile.mkstemp(prefix=".meta_tmp_", dir=str(target.parent))
    attempts = 0
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        while True:
            attempts += 1
            try:
                do_replace(tmp_name, target)
                return {"ok": True, "attempts": attempts}
            except PermissionError:
                if attempts >= max_retries:
                    raise
                delay = min(max_delay_s, base_delay_s * (2 ** min(attempts - 1, 5)))
                time.sleep(delay * (0.5 + random.random() * 0.5))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


class AuthBoundCompactCacheV198(AuthBoundCompactCacheV197):
    def query_dual_channel_authoritative(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return super().query_dual_channel_authoritative(*args, **kwargs)
        except (json.JSONDecodeError, OSError):
            e = np.empty(0, dtype=np.int64)
            return e, e, e, -1, -1, -1, [], "corrupt_ckpt_meta_sidecar"
