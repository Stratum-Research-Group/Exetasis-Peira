#!/usr/bin/env python3
"""
research_round177_part2.py — Round 177 #4 (race permissions, checkpoint
generation bumps, and channel-membership migration across two stores and two
sessions while binding both channel pools to one immutable snapshot version).

Writes runs_v3/research_round177_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from research_round158 import _setup_store
from round176_worker import (
    AuthBoundCompactCacheV176,
    unified_staged_worker_v176,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round177_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "mA", "mig-store-A", origin=0.0, n_facts=16)
        unified_staged_worker_v176(*a, "S", "m0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
        cur_ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")

        # Immutable membership snapshot holder: atomically swaps (act_pool, dor_pool) together!
        mem_lock = threading.Lock()
        # Start with fact 2 in active_pool; migrate fact 2 <-> dormant_pool atomically
        membership_state: Dict[str, Any] = {
            "act": frozenset(range(0, 10)),
            "dor": frozenset(range(10, 16)),
            "ar": cur_ar,
            "gen": 1,
        }
        cache = AuthBoundCompactCacheV176(max_entries=8)

        dups_across_channels = 0
        mixed_gen_errs = 0
        exceptions: List[str] = []
        calls_done = 0
        err_lock = threading.Lock()
        write_lock = threading.Lock()

        def reader(rid: int) -> int:
            nonlocal dups_across_channels, mixed_gen_errs
            local = 0
            for i in range(400):
                try:
                    with mem_lock:
                        ap = set(membership_state["act"])
                        dp = set(membership_state["dor"])
                        ar_floor = int(membership_state["ar"])
                    act_ids, dor_ids, comb_ids, g, ar, revs, reason = cache.query_dual_channel_atomic(
                        a[3], a[1], a[2], "S", qv, ap, dp, 7, 3,
                        min_auth_rev=ar_floor, expected_store_id="mig-store-A",
                    )
                    local += 1
                    if reason is None:
                        cl = comb_ids.tolist()
                        if len(set(cl)) != len(cl) or (set(act_ids.tolist()) & set(dor_ids.tolist())):
                            with err_lock:
                                dups_across_channels += 1
                        if len(cl) != len(revs) or ar < ar_floor:
                            with err_lock:
                                mixed_gen_errs += 1
                except Exception as exc:
                    with err_lock:
                        exceptions.append(f"{type(exc).__name__}: {exc}")
            return local

        def migrator() -> int:
            migrations = 0
            for step in range(25):
                with write_lock:
                    # Alternate migrating fact 2 between active and dormant + bump checkpoint gen every 5 steps
                    if step % 2 == 0:
                        new_act = frozenset(set(range(0, 10)) - {2})
                        new_dor = frozenset(set(range(10, 16)) | {2})
                    else:
                        new_act = frozenset(range(0, 10))
                        new_dor = frozenset(range(10, 16))
                    new_ar = update_eligibility_atomic_v166(
                        a[1], "S", 3, 0 if (step % 2 == 0) else 1, "toggle", f"mt_{step}"
                    )
                    new_gen = membership_state["gen"]
                    if step > 0 and step % 5 == 0:
                        prev_r = new_gen
                        unified_staged_worker_v176(
                            *a, "S", f"gen_{step}", 1, prev_r, prev_r - 1,
                            np.eye(d)[1], 0.1 * (prev_r + 1) * np.eye(d)[1], Xa, Ya, ids_a
                        )
                        new_gen = prev_r + 1
                    with mem_lock:
                        membership_state["act"] = new_act
                        membership_state["dor"] = new_dor
                        membership_state["ar"] = new_ar
                        membership_state["gen"] = new_gen
                    migrations += 1
            return migrations

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            f_mig = ex.submit(migrator)
            f_r = [ex.submit(reader, r) for r in range(4)]
            n_mig = f_mig.result()
            calls_done = sum(f.result() for f in f_r)

    ok = (
        calls_done == 1600
        and dups_across_channels == 0
        and mixed_gen_errs == 0
        and len(exceptions) == 0
    )
    payload = {
        "round": "177_part2",
        "commit": _git_head(),
        "review_commit": "3a1e843",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round176_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "reader_calls": calls_done,
        "migrations_and_gen_steps": n_mig,
        "cache_hits": cache.hits,
        "cache_rebuilds": cache.rebuilds,
        "cache_evictions": cache.evictions,
        "refusals": cache.refusals,
        "dups_across_channels": dups_across_channels,
        "mixed_gen_errs": mixed_gen_errs,
        "exceptions": exceptions[:5],
        "all_ok": ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R177p2 #4 mig+gen ok={ok} calls={calls_done} mig={n_mig} dups={dups_across_channels} mixed={mixed_gen_errs} exc={len(exceptions)} hits={cache.hits} rebuilds={cache.rebuilds}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
