#!/usr/bin/env python3
"""
research_round204_lock_stress.py — Follow-up 2:
  Multi-process contention test hammering `cross_process_lock_deadline_v204`
  and `write_sidecar_v204` from the FROZEN round204_worker.py across concurrent
  Linux processes:
    1. Deadline storm: 1 parent holds lock for 250 ms while 12 child processes
       simultaneously request `timeout_s=0.05` (50 ms). Verifies ALL 12 raise
       `TimeoutError` promptly (bounded elapsed ms) and zero crash/hang.
    2. Contended monotonic advance: 8 concurrent processes each attempt 25
       monotonic writes (`allow_create=False` after v1 seed) with generous
       deadline (`timeout_s=2.0`). Verifies zero corrupt JSON, zero stale
       rollbacks, final disk version equals max attempted version, and zero
       retained weak-ref lock table entries.

Writes runs_v3/research_round204_lock_stress/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

from round204_worker import (
    cross_process_lock_deadline_v204,
    weak_lock_table_size_v202,
    write_sidecar_v204,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round204_lock_stress"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _deadline_contender(lock_str: str, timeout_s: float, q: mp.Queue) -> None:
    t0 = time.perf_counter()
    timed_out = False
    err = ""
    try:
        with cross_process_lock_deadline_v204(Path(lock_str), timeout_s=timeout_s):
            pass
    except TimeoutError:
        timed_out = True
    except Exception as exc:  # pragma: no cover
        err = repr(exc)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    q.put({"timed_out": timed_out, "elapsed_ms": elapsed_ms, "err": err})


def _writer_worker(ck_str: str, worker_id: int, n_iters: int, q: mp.Queue) -> None:
    ok_writes = 0
    stale_blocked = 0
    corrupt_seen = 0
    errors: List[str] = []
    ck = Path(ck_str)
    for step in range(1, n_iters + 1):
        ver = 1 + step  # all workers race across versions 2..n_iters+1
        payload = {"ckpt_version": ver, "ckpt_sha256": f"v{ver}_sha"}
        try:
            r = write_sidecar_v204(ck, payload, allow_create=False, lock_timeout_s=2.0)
            if r.get("ok"):
                ok_writes += 1
            elif r.get("skipped_stale"):
                stale_blocked += 1
            elif r.get("reason") in ("unreadable_existing_meta", "corrupt_existing_meta_schema"):
                corrupt_seen += 1
            else:
                errors.append(str(r))
        except Exception as exc:
            errors.append(repr(exc))
    q.put({
        "worker_id": worker_id,
        "ok_writes": ok_writes,
        "stale_blocked": stale_blocked,
        "corrupt_seen": corrupt_seen,
        "errors": errors,
    })


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")

    # 1. Deadline storm: 12 concurrent contenders vs 50 ms deadline while locked
    with tempfile.TemporaryDirectory() as td:
        lock_p = Path(td) / "storm.meta.lock"
        q1: mp.Queue = ctx.Queue()
        procs: List[mp.Process] = []
        with cross_process_lock_deadline_v204(lock_p, timeout_s=1.0):
            for _ in range(12):
                p = ctx.Process(target=_deadline_contender, args=(str(lock_p), 0.05, q1))
                p.start()
                procs.append(p)
            time.sleep(0.25)
        for p in procs:
            p.join(timeout=5.0)
        res1 = [q1.get(timeout=2.0) for _ in procs]

    n_to = sum(1 for r in res1 if r["timed_out"])
    max_ms = max(r["elapsed_ms"] for r in res1)
    min_ms = min(r["elapsed_ms"] for r in res1)
    storm_ok = (n_to == 12) and all(r["err"] == "" for r in res1) and (max_ms < 200.0)

    # 2. Contended monotonic advance: 8 processes x 25 iterations
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "idx.npz"
        ck.write_bytes(b"stub")
        meta_p = Path(str(ck) + ".meta.json")
        seed_res = write_sidecar_v204(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"}, allow_create=True)
        assert seed_res["ok"]

        q2: mp.Queue = ctx.Queue()
        procs2 = [ctx.Process(target=_writer_worker, args=(str(ck), wid, 25, q2)) for wid in range(8)]
        for p in procs2:
            p.start()
        for p in procs2:
            p.join(timeout=20.0)
        res2 = [q2.get(timeout=2.0) for _ in procs2]
        final_obj = json.loads(meta_p.read_text(encoding="utf-8"))
        final_ver = int(final_obj["ckpt_version"])

    gc.collect()
    retained = int(weak_lock_table_size_v202())
    total_corrupt = sum(r["corrupt_seen"] for r in res2)
    total_errs = sum(len(r["errors"]) for r in res2)
    total_ok = sum(r["ok_writes"] for r in res2)
    total_stale = sum(r["stale_blocked"] for r in res2)
    race_ok = (final_ver == 26) and (total_corrupt == 0) and (total_errs == 0) and (retained == 0)

    all_ok = storm_ok and race_ok
    payload: Dict[str, Any] = {
        "round": "204_lock_deadline_stress",
        "commit": _git_head(),
        "review_commit": "ccfb892",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round204_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deadline_storm": {
            "contenders": 12,
            "timeout_ms": 50.0,
            "timed_out_count": n_to,
            "min_elapsed_ms": min_ms,
            "max_elapsed_ms": max_ms,
            "ok": bool(storm_ok),
        },
        "concurrent_monotonic_advance": {
            "processes": 8,
            "iters_per_process": 25,
            "final_version": final_ver,
            "total_ok_or_idempotent": total_ok,
            "total_stale_blocked": total_stale,
            "total_corrupt_seen": total_corrupt,
            "total_errors": total_errs,
            "retained_lock_entries": retained,
            "ok": bool(race_ok),
        },
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R204 lock stress ok={all_ok} storm={n_to}/12 [{min_ms:.1f},{max_ms:.1f}]ms "
        f"final_v={final_ver} corrupt={total_corrupt} errs={total_errs} retained={retained}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
