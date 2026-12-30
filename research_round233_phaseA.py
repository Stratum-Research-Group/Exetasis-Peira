#!/usr/bin/env python3
"""
research_round233_phaseA.py — Round 233 Phase A (#4 closed in writer path)
referencing frozen `round233_worker.py`.
Verifies:
  - Continuous background watcher checks `os.replace is orig_replace` across
    2, 8, and 32 simultaneous `unified_staged_worker_v233` publications:
    REQUIRES ZERO mid-execution mismatches!
  - Transient PermissionError retry succeeds inside actual writer path.
  - Persistent PermissionError timeout returns `ckpt_replace_permission_timeout`
    with `mutated=False` and preserves predecessor checkpoint bytes.
  - Conflicting idempotent retry rejected (`idempotency_conflict`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round233_worker import unified_staged_worker_v233

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round233_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _watch_os_replace(orig: Any, stop_evt: threading.Event, stats: Dict[str, int]) -> None:
    while not stop_evt.is_set():
        stats["samples"] += 1
        if os.replace is not orig:
            stats["mismatches"] += 1


def _run_concurrent(n_stores: int) -> Dict[str, Any]:
    orig = os.replace
    z0 = np.eye(4, dtype=np.float64)[0]
    stop = threading.Event()
    stats = {"samples": 0, "mismatches": 0}
    watcher = threading.Thread(target=_watch_os_replace, args=(orig, stop, stats), daemon=True)
    with tempfile.TemporaryDirectory() as td:
        stores = [_setup_store(Path(td), f"s{i}", f"st-{i}", origin=0.0, n_facts=4) for i in range(n_stores)]
        watcher.start()
        def _pub(i: int) -> bool:
            a, ids, X, Y, *_ = stores[i]
            r = unified_staged_worker_v233(*a, "S", f"p{i}", 0, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=1)
            return bool(r.get("ok"))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_stores) as ex:
            oks = list(ex.map(_pub, range(n_stores)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stop.set()
        watcher.join(timeout=2.0)
    return {
        "n_stores": n_stores,
        "all_writes_ok": all(oks),
        "elapsed_ms": round(elapsed_ms, 2),
        "identity_samples": stats["samples"],
        "identity_mismatches_during_exec": stats["mismatches"],
        "restored_after_exec": (os.replace is orig),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    orig = os.replace
    conc = [_run_concurrent(n) for n in (2, 8, 32)]

    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        # Transient PermissionError retry
        a, ids, X, Y, *_ = _setup_store(Path(td), "tr", "st-tr", origin=0.0, n_facts=4)
        cnt = {"n": 0}
        def _flaky(s: Any, d: Any) -> None:
            if cnt["n"] < 2:
                cnt["n"] += 1
                raise PermissionError("transient lock")
            orig(s, d)
        r_retry = unified_staged_worker_v233(*a, "S", "pr1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1, replace_fn=_flaky, lock_timeout_s=1.0)
        # Conflicting idempotent retry
        r_conflict = unified_staged_worker_v233(*a, "S", "pr1", 1, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=2)

        # Persistent PermissionError timeout preserves predecessor
        a2, ids2, X2, Y2, *_ = _setup_store(Path(td), "to", "st-to", origin=0.0, n_facts=4)
        before_sha = _sha256_file(Path(a2[3]))
        def _fail(_s: Any, _d: Any) -> None:
            raise PermissionError("persistent lock")
        r_to = unified_staged_worker_v233(*a2, "S", "pt1", 0, 1, 0, z0, 0.2 * z0, X2, Y2, ids2, ckpt_version=1, replace_fn=_fail, lock_timeout_s=0.05)
        after_sha = _sha256_file(Path(a2[3]))
        timeout_ok = (r_to.get("ok") is False and r_to.get("reason") == "ckpt_replace_permission_timeout" and r_to.get("mutated") is False and before_sha == after_sha)

    conc_ok = all(r["all_writes_ok"] and r["identity_mismatches_during_exec"] == 0 and r["restored_after_exec"] for r in conc)
    retry_ok = bool(r_retry.get("ok") is True and cnt["n"] == 2)
    conflict_ok = bool(r_conflict.get("ok") is False and r_conflict.get("reason") == "idempotency_conflict")
    all_ok = bool(conc_ok and retry_ok and conflict_ok and timeout_ok)

    payload: Dict[str, Any] = {
        "round": "233_phaseA",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round233_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "concurrent_stores": conc,
        "transient_retry_ok": retry_ok,
        "conflict_rejected_ok": conflict_ok,
        "timeout_preserves_predecessor": timeout_ok,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in conc:
        print(f"[R233 n={r['n_stores']:>2d}] ok={r['all_writes_ok']} samples={r['identity_samples']} mid_swap_mm={r['identity_mismatches_during_exec']} elapsed={r['elapsed_ms']}ms")
    print(f"R233 PhaseA ok={all_ok} retry={retry_ok} conflict={conflict_ok} timeout={timeout_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
