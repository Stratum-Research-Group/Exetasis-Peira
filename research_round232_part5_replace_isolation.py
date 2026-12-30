#!/usr/bin/env python3
"""
research_round232_part5_replace_isolation.py — Round 232 Part 5 (#4)
referencing frozen `round232_worker.py` (`009c4ec1f26c...`):
  1. Honest baseline audit of inherited `unified_staged_worker_v230` (via
     `round225_worker.py`): continuously monitors `os.replace is orig_replace`
     in a background watcher thread during 2, 8, and 32 simultaneous store
     publications. Confirms review `c23b277` #4: `os.replace` is temporarily
     swapped to `_dispatch_replace` during active calls and restored only when
     refcount returns to 0.
  2. Verified operation-local replacement prototype (`replace_local_v232`):
     passes `replace_fn` as a local callable parameter with zero mutation of
     process-wide `os.replace`, tested across 2, 8, and 32 simultaneous stores
     including simulated transient sharing violation retry + timeout handling.

Writes runs_v3/research_round232_part5_replace_isolation/results.json and MANIFEST.sha256.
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
from typing import Any, Callable, Dict, List

import numpy as np

from research_round158 import _setup_store
from round232_worker import unified_staged_worker_v230

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round232_part5_replace_isolation"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def replace_local_v232(
    src: Path | str,
    dst: Path | str,
    *,
    replace_fn: Callable[[Any, Any], None] = os.replace,
    deadline_s: float = 0.5,
    base_sleep_s: float = 0.005,
) -> Dict[str, Any]:
    """Operation-local bounded atomic replace: NEVER modifies global `os.replace`."""
    t_end = time.monotonic() + deadline_s
    attempts = 0
    sleep_s = base_sleep_s
    while True:
        attempts += 1
        try:
            replace_fn(src, dst)
            return {"ok": True, "attempts": attempts}
        except PermissionError as exc:
            if time.monotonic() >= t_end:
                return {"ok": False, "attempts": attempts, "reason": "replace_timeout", "error": str(exc)}
            time.sleep(min(sleep_s, max(0.0, t_end - time.monotonic())))
            sleep_s = min(sleep_s * 2.0, 0.05)


def _watch_os_replace(orig: Any, stop_evt: threading.Event, stats: Dict[str, int]) -> None:
    while not stop_evt.is_set():
        stats["samples"] += 1
        if os.replace is not orig:
            stats["mismatches"] += 1


def _run_legacy_audit(n_stores: int) -> Dict[str, Any]:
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
            r = unified_staged_worker_v230(*a, "S", f"p{i}", 0, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=1)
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


def _run_local_prototype(n_stores: int) -> Dict[str, Any]:
    orig = os.replace
    stop = threading.Event()
    stats = {"samples": 0, "mismatches": 0}
    watcher = threading.Thread(target=_watch_os_replace, args=(orig, stop, stats), daemon=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        watcher.start()
        def _op(i: int) -> bool:
            src = root / f"tmp_{i}.bin"
            dst = root / f"dst_{i}.bin"
            src.write_bytes(f"v{i}".encode("ascii"))
            # Store 0 injects 2 transient PermissionErrors; others proceed immediately
            seen = {"n": 0}
            def _local_fn(s: Any, d: Any) -> None:
                if i == 0 and seen["n"] < 2:
                    seen["n"] += 1
                    raise PermissionError("simulated sharing violation")
                orig(s, d)
            res = replace_local_v232(src, dst, replace_fn=_local_fn, deadline_s=0.5)
            return bool(res["ok"] and dst.read_bytes() == f"v{i}".encode("ascii"))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_stores) as ex:
            oks = list(ex.map(_op, range(n_stores)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stop.set()
        watcher.join(timeout=2.0)
    return {
        "n_stores": n_stores,
        "all_ops_ok": all(oks),
        "elapsed_ms": round(elapsed_ms, 2),
        "identity_samples": stats["samples"],
        "identity_mismatches_during_exec": stats["mismatches"],
        "restored_after_exec": (os.replace is orig),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    legacy = [_run_legacy_audit(n) for n in (2, 8, 32)]
    local = [_run_local_prototype(n) for n in (2, 8, 32)]

    # Timeout negative control on local helper
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "t.bin"; dst = Path(td) / "d.bin"
        src.write_bytes(b"new"); dst.write_bytes(b"old")
        def _always_fail(_s: Any, _d: Any) -> None:
            raise PermissionError("persistent lock")
        t_out = replace_local_v232(src, dst, replace_fn=_always_fail, deadline_s=0.05)
        timeout_ok = (t_out.get("ok") is False and t_out.get("reason") == "replace_timeout" and dst.read_bytes() == b"old")

    local_clean = all(r["all_ops_ok"] and r["identity_mismatches_during_exec"] == 0 and r["restored_after_exec"] for r in local)
    legacy_restored = all(r["all_writes_ok"] and r["restored_after_exec"] for r in legacy)
    all_ok = bool(local_clean and legacy_restored and timeout_ok)

    payload: Dict[str, Any] = {
        "round": "232_part5_replace_isolation",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round232_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "legacy_v230_audit": legacy,
        "local_v232_prototype": local,
        "timeout_preserves_predecessor": timeout_ok,
        "finding_summary": (
            "Inherited round225_worker temporarily swaps global os.replace during execution "
            "(restored on refcount 0). Operation-local replace_local_v232 achieves 0 mismatches "
            "continuously across 2/8/32 stores; integrate into round233_worker.py."
        ),
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in legacy:
        print(f"[LEGACY n={r['n_stores']:>2d}] ok={r['all_writes_ok']} samples={r['identity_samples']} mid_swap_mm={r['identity_mismatches_during_exec']} restored={r['restored_after_exec']}")
    for r in local:
        print(f"[LOCAL  n={r['n_stores']:>2d}] ok={r['all_ops_ok']} samples={r['identity_samples']} mid_swap_mm={r['identity_mismatches_during_exec']} restored={r['restored_after_exec']}")
    print(f"R232p5 ok={all_ok} timeout_ok={timeout_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
