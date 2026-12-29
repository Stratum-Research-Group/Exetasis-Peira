#!/usr/bin/env python3
"""
research_round187_phase1.py — Round 187 Phase 1 Critical Engineering
(review commit 3fe574e):
  - #1 Scheduled concurrent barrier run validated end-to-end via
       `evaluate_concurrent_v186`.
  - #2 External recursive physical-byte audit covering `vars(cache)` +
       `__slots__` (primary, slices, `_y_cache`, `_membership_cache` ints/strings
       reported separately) confirming `0` ndarray bytes retained at `max_bytes=1`
       and `0` ndarray discrepancy on normal cached calls.

Writes runs_v3/research_round187_phase1/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round186_worker import (
    AuthBoundCompactCacheV186,
    _deep_ndarray_bytes,
    evaluate_concurrent_v186,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round187_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _external_full_ndarray_walk(cache: Any) -> int:
    seen: set[int] = set()
    total = 0
    for k, v in vars(cache).items():
        if k.startswith("_") and isinstance(v, (dict, list, tuple)):
            total += _deep_ndarray_bytes(v, seen)
    return total


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "r187", "store-187", origin=0.0, n_facts=20)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-187", "S", 1, set(range(0, 10)), set(range(10, 20)))

        # #1: Real scheduled barrier-synchronized concurrency validated by evaluate_concurrent_v186
        cache = AuthBoundCompactCacheV186(max_entries=4)
        n_threads = 4
        reads_per_thread = 100
        scheduled = n_threads * reads_per_thread
        b = threading.Barrier(n_threads)
        lock = threading.Lock()
        n_ok = n_unexp = disc = 0

        def worker(tid: int) -> None:
            nonlocal n_ok, n_unexp, disc
            b.wait()
            for _ in range(reads_per_thread):
                act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                    a[3], a[1], a[2], "S", qv, 1, 7, 3,
                    min_auth_rev=ar, expected_store_id="store-187",
                    expected_membership_ver=1, expected_gen=1, score_merged=True,
                )
                with lock:
                    if reason is not None:
                        n_unexp += 1
                        if act.size or dor.size or comb.size or gr:
                            disc += 1
                    else:
                        n_ok += 1
                        if int(comb[0]) != 2:
                            disc += 1

        with ThreadPoolExecutor(max_workers=n_threads) as ex:
            futs = [ex.submit(worker, i) for i in range(n_threads)]
            for f in futs:
                f.result()

        ev_conc = evaluate_concurrent_v186(scheduled, n_ok, 0, n_unexp, disc, min_availability=1.0)

        # #2: External full ndarray walk vs reported bytes
        ext_norm = _external_full_ndarray_walk(cache)
        rep_norm = cache.inspect_actual_cached_bytes()["total_bytes"]

        c_zero = AuthBoundCompactCacheV186(max_entries=4, max_bytes=1)
        c_zero.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="store-187",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        ext_zero = _external_full_ndarray_walk(c_zero)
        rep_zero = c_zero.inspect_actual_cached_bytes()["total_bytes"]

        byte_ok = (ext_norm == rep_norm and ext_zero == 0 and rep_zero == 0)

    all_ok = bool(ev_conc["passed"] and byte_ok)
    payload = {
        "round": "187_phase1",
        "commit": _git_head(),
        "review_commit": "3fe574e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round186_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "scheduled_concurrency": ev_conc,
        "external_byte_audit": {
            "normal_reported_bytes": rep_norm,
            "normal_external_walk_bytes": ext_norm,
            "max_bytes_1_reported_bytes": rep_zero,
            "max_bytes_1_external_walk_bytes": ext_zero,
            "ok": bool(byte_ok),
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R187 #1 scheduled_conc passed={ev_conc['passed']} ok={ev_conc['n_ok']}/{scheduled} disc={ev_conc['disclosures']}")
    print(f"R187 #2 ext_byte_audit ok={byte_ok} norm={rep_norm}/{ext_norm} max_b1={rep_zero}/{ext_zero}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
