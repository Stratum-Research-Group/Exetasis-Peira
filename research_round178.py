#!/usr/bin/env python3
"""
research_round178.py — Round 178 Critical investigations #1 & #2 from review commit f350dcf:
  - #1 Versioned channel membership: pause reader after copying old pools (`mv=1`),
       complete migration to `mv=2`, resume reader -> MUST refuse with
       `membership_ver_mismatch` and zero returned IDs!
  - #2 Reliable migration failure detection: independent validator checking exact
       `gen`, `membership_ver`, and `successful_reads > 0` across 1,600 concurrent
       calls with forced `+1,000` generation control AND forced `100%` refusal control!

Writes runs_v3/research_round178/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round178_worker import (
    AuthBoundCompactCacheV178,
    unified_staged_worker_v178,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round178"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _validate_migration_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Strict independent validator separating integrity, availability, and execution."""
    served = 0
    refused = 0
    gen_mismatches = 0
    mv_mismatches = 0
    for r in records:
        if r["reason"] is not None:
            refused += 1
            continue
        served += 1
        if r["got_gen"] != r["exp_gen"]:
            gen_mismatches += 1
        if r["got_mv"] != r["exp_mv"]:
            mv_mismatches += 1
    integrity_ok = (gen_mismatches == 0 and mv_mismatches == 0)
    availability_ok = (served > 0)
    return {
        "served": served,
        "refused": refused,
        "gen_mismatches": gen_mismatches,
        "mv_mismatches": mv_mismatches,
        "integrity_ok": integrity_ok,
        "availability_ok": availability_ok,
        "passed": bool(integrity_ok and availability_ok),
    }


def test_item1_paused_reader_migration(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "mv1", "mv-store", origin=0.0, n_facts=16)
    unified_staged_worker_v178(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    cache = AuthBoundCompactCacheV178(max_entries=8)

    # Reader copies old pools at membership_ver=1
    old_act = set(range(0, 10))
    old_dor = set(range(10, 16))
    old_mv = 1

    # Migration advances membership_ver to 2 (moves fact 2 from active -> dormant)
    new_act = old_act - {2}
    new_dor = old_dor | {2}
    new_mv = 2

    # Paused reader resumes with old_mv=1 against current expected_membership_ver=2 -> MUST REFUSE!
    sa, sd, sc, _, _, got_mv, _, ref_stale = cache.query_dual_channel_versioned(
        a[3], a[1], a[2], "S", qv, old_act, old_dor, old_mv, 7, 3,
        min_auth_rev=ar, expected_store_id="mv-store",
        expected_membership_ver=new_mv, expected_gen=1,
    )
    # Retry with current version 2 -> SUCCEEDS with fact 2 in dormant channel!
    na, nd, nc, ng, nar, nmv, _, ref_new = cache.query_dual_channel_versioned(
        a[3], a[1], a[2], "S", qv, new_act, new_dor, new_mv, 7, 3,
        min_auth_rev=ar, expected_store_id="mv-store",
        expected_membership_ver=new_mv, expected_gen=1,
    )
    ok = (
        ref_stale == "membership_ver_mismatch" and sc.size == 0
        and ref_new is None and nmv == 2 and 2 not in na.tolist()
    )
    return {
        "stale_reader_refusal": ref_stale,
        "stale_reader_zero_ids": bool(sc.size == 0),
        "retry_current_mv_ok": bool(ref_new is None and nmv == 2),
        "ok": bool(ok),
    }


def test_item2_migration_failure_detection(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "mv2", "mv2-store", origin=0.0, n_facts=16)
    unified_staged_worker_v178(*a, "S", "m0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    cur_ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    cache = AuthBoundCompactCacheV178(max_entries=8)

    act_pool = set(range(0, 10))
    dor_pool = set(range(10, 16))
    records: List[Dict[str, Any]] = []
    rec_lock = threading.Lock()

    def reader() -> None:
        for _ in range(400):
            _, _, _, g, _, mv, _, reason = cache.query_dual_channel_versioned(
                a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 1, 7, 3,
                min_auth_rev=cur_ar, expected_store_id="mv2-store",
                expected_membership_ver=1, expected_gen=1,
            )
            with rec_lock:
                records.append({
                    "got_gen": g, "exp_gen": 1,
                    "got_mv": mv, "exp_mv": 1,
                    "reason": reason,
                })

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda _: reader(), range(4)))

    clean_v = _validate_migration_records(records)

    # Forced +1,000 generation control -> validator MUST detect all 1,600 mismatches!
    plus1k = [dict(r, got_gen=(r["got_gen"] + 1000 if r["reason"] is None else r["got_gen"])) for r in records]
    plus1k_v = _validate_migration_records(plus1k)

    # Forced 100% refusal control -> validator MUST fail availability!
    all_ref = [dict(r, reason="forced_refusal") for r in records]
    all_ref_v = _validate_migration_records(all_ref)

    ok = (
        clean_v["passed"]
        and (not plus1k_v["passed"]) and plus1k_v["gen_mismatches"] == clean_v["served"]
        and (not all_ref_v["passed"]) and all_ref_v["served"] == 0
    )
    return {
        "clean": clean_v,
        "forced_plus_1000_gen": plus1k_v,
        "forced_100pct_refusal": all_ref_v,
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res1 = test_item1_paused_reader_migration(root)
        res2 = test_item2_migration_failure_detection(root)

    all_ok = bool(res1["ok"] and res2["ok"])
    payload = {
        "round": "178",
        "commit": _git_head(),
        "review_commit": "f350dcf",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round178_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_versioned_membership": res1,
        "item2_migration_failure_detection": res2,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R178 #1 versioned_membership ok={res1['ok']} stale={res1['stale_reader_refusal']}")
    print(f"R178 #2 migration_fail_detect ok={res2['ok']} clean_served={res2['clean']['served']} plus1k_mm={res2['forced_plus_1000_gen']['gen_mismatches']} all_ref_passed={res2['forced_100pct_refusal']['passed']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
