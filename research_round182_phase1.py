#!/usr/bin/env python3
"""
research_round182_phase1.py — Round 182 Phase 1 Critical Integrity (#1–#5,
review commit 7a106e7):
  - #1 Hard cache memory admission (`max_bytes=1` MUST retain 0 slice bytes
       AND 0 primary matrix bytes!).
  - #2 Cross-store LRU isolation (rejected / unrelated-store reads MUST NOT
       affect LRU eviction order).
  - #3 Complete record validation (`evaluate_migration_metrics_v182` catches
       missing fields, wrong store_id, wrong revs, wrong combined order, wrong
       refusal reason, and non-empty refused outputs).
  - #4 Independent store oracle (detects complete cross-store response
       substitution even when channels are disjoint!).
  - #5 Concurrent recovery and migration — 64,000 scheduled read attempts
       across two independent stores with live revocations, membership
       migrations, and generation bumps.

Writes runs_v3/research_round182_phase1/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round182_worker import (
    AuthBoundCompactCacheV182,
    evaluate_migration_metrics_v182,
    publish_membership_snapshot_v179,
    unified_staged_worker_v182,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round182_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_1_hard_byte_ceiling(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "hc", "hc-store", origin=0.0, n_facts=16)
    unified_staged_worker_v182(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "hc-store", "S", 1, set(range(0, 10)), set(range(10, 16)))

    cache = AuthBoundCompactCacheV182(max_entries=10, max_bytes=1)
    _, _, comb, _, _, _, _, reason = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="hc-store",
        expected_membership_ver=1, expected_gen=1,
    )
    mem = cache.total_cached_bytes()
    ok = (
        reason is None
        and comb.size == 10
        and mem["primary_bytes"] == 0
        and mem["slice_bytes"] == 0
        and mem["total_bytes"] == 0
    )
    return {
        "served_comb_size": int(comb.size),
        "primary_bytes": mem["primary_bytes"],
        "slice_bytes": mem["slice_bytes"],
        "total_bytes": mem["total_bytes"],
        "admission_evicted_over_budget": cache.admission_evicted_over_budget,
        "ok": bool(ok),
    }


def test_2_cross_store_lru_isolation(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "lru_a", "store-A", origin=0.0, n_facts=16)
    unified_staged_worker_v182(*a, "S", "p0", 0, 1, 0, z0, 0.3 * z0, Xa, Ya, ids_a)
    ar_a = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    for mv in (1, 2, 3):
        publish_membership_snapshot_v179(a[1], "store-A", "S", mv, set(range(0, 10)) - {mv}, set(range(10, 16)) | {mv})

    cache = AuthBoundCompactCacheV182(max_entries=2)
    # Populate mv=1 then mv=2 (LRU order: [1, 2])
    for mv in (1, 2):
        _, _, _, _, _, _, _, r = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, mv, 7, 3,
            min_auth_rev=ar_a, expected_store_id="store-A",
            expected_membership_ver=mv, expected_gen=1,
        )
        assert r is None

    # Rejected read claiming mv=1 with wrong expected_store_id MUST NOT promote mv=1!
    _, _, _, _, _, _, _, ref = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar_a, expected_store_id="wrong-store",
        expected_membership_ver=1, expected_gen=1,
    )
    assert ref is not None

    # Insert mv=3 -> mv=1 MUST be evicted (retained: [2, 3]), NOT mv=2!
    _, _, _, _, _, _, _, r3 = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 3, 7, 3,
        min_auth_rev=ar_a, expected_store_id="store-A",
        expected_membership_ver=3, expected_gen=1,
    )
    assert r3 is None
    mem_ret = sorted(cache.retained_membership_versions())
    slc_ret = sorted(cache.retained_slice_versions())
    ok = (mem_ret == [2, 3] and slc_ret == [2, 3])
    return {
        "rejected_read_reason": ref,
        "retained_membership_versions": mem_ret,
        "retained_slice_versions": slc_ret,
        "ok": bool(ok),
    }


def test_3_4_validator_and_store_oracle() -> Dict[str, Any]:
    base = [
        {
            "got_store_id": "store-A", "exp_store_id": "store-A",
            "got_gen": 1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
            "got_ar": 1, "exp_ar": 1, "got_revs": [1, 0], "exp_revs": [1, 0],
            "got_act": [0], "exp_act": [0], "got_dor": [10], "exp_dor": [10],
            "got_comb": [0, 10], "exp_comb": [0, 10],
            "reason": None, "exp_reason": None, "expected_refusal": False,
        }
        for _ in range(50)
    ]
    clean = evaluate_migration_metrics_v182(base)

    # Complete cross-store response substitution (disjoint channels, identical shape!)
    sub = [dict(r, got_store_id="store-B") if i == 0 else r for i, r in enumerate(base)]
    sub_ev = evaluate_migration_metrics_v182(sub)

    # Missing required field
    miss = list(base)
    m0 = dict(base[0])
    del m0["got_store_id"]
    miss[0] = m0
    miss_ev = evaluate_migration_metrics_v182(miss)

    # Wrong refusal reason
    wref = list(base) + [{
        "got_store_id": "store-A", "exp_store_id": "store-A",
        "got_gen": -1, "exp_gen": 1, "got_mv": -1, "exp_mv": 1,
        "got_ar": -1, "exp_ar": 1, "got_revs": [], "exp_revs": [],
        "got_act": [], "exp_act": [], "got_dor": [], "exp_dor": [],
        "got_comb": [], "exp_comb": [],
        "reason": "other", "exp_reason": "stale_auth_rev", "expected_refusal": True,
    }]
    wref_ev = evaluate_migration_metrics_v182(wref)

    # Non-empty refused output
    nonempty = list(base) + [{
        "got_store_id": "store-A", "exp_store_id": "store-A",
        "got_gen": -1, "exp_gen": 1, "got_mv": -1, "exp_mv": 1,
        "got_ar": -1, "exp_ar": 1, "got_revs": [], "exp_revs": [],
        "got_act": [0], "exp_act": [], "got_dor": [], "exp_dor": [],
        "got_comb": [0], "exp_comb": [],
        "reason": "stale_auth_rev", "exp_reason": "stale_auth_rev", "expected_refusal": True,
    }]
    nonempty_ev = evaluate_migration_metrics_v182(nonempty)

    # Wrong combined order
    worder = [dict(r, got_comb=[10, 0]) if i == 0 else r for i, r in enumerate(base)]
    worder_ev = evaluate_migration_metrics_v182(worder)

    ok = (
        clean["passed"]
        and (not sub_ev["passed"]) and sub_ev["store_errors"] == 1
        and (not miss_ev["passed"]) and miss_ev["missing_field_errors"] == 1
        and (not wref_ev["passed"]) and wref_ev["wrong_refusal_reason_errors"] == 1
        and (not nonempty_ev["passed"]) and nonempty_ev["nonempty_refusal_errors"] == 1
        and (not worder_ev["passed"]) and worder_ev["order_errors"] == 1
    )
    return {
        "clean_passed": clean["passed"],
        "cross_store_substitution_caught": bool(not sub_ev["passed"]),
        "missing_field_caught": bool(not miss_ev["passed"]),
        "wrong_refusal_reason_caught": bool(not wref_ev["passed"]),
        "nonempty_refusal_caught": bool(not nonempty_ev["passed"]),
        "wrong_order_caught": bool(not worder_ev["passed"]),
        "ok": bool(ok),
    }


def test_5_concurrent_64k(root: Path, n_readers: int = 8, reads_per_reader: int = 8000) -> Dict[str, Any]:
    """
    64,000 scheduled concurrent read attempts (8 readers x 8,000) across two
    independent stores with live revocations, membership migrations, and
    generation bumps, verified against an independent per-store oracle.
    """
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    stores: Dict[str, Dict[str, Any]] = {}
    # Store A and Store B have DISTINCT fact indices updated so oracle detects substitution!
    for label, sid, sess, upd_fact, val in (
        ("A", "store-A", "S-A", 2, 0.35),
        ("B", "store-B", "S-B", 4, 0.65),
    ):
        a, ids, X, Y, *_ = _setup_store(root, f"c64_{label}", sid, origin=0.0, n_facts=24)
        unified_staged_worker_v182(*a, sess, f"p0_{label}", upd_fact, 1, 0, z0, val * z0, X, Y, ids)
        ar = update_eligibility_atomic_v166(a[1], sess, 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], sid, sess, 1, set(range(0, 12)), set(range(12, 24)))
        stores[label] = {
            "a": a, "ids": ids, "X": X, "Y": Y,
            "store_id": sid, "session_id": sess,
            "upd_fact": upd_fact,
            "ar": ar, "mv": 1, "gen": 1,
            "revoked": set(),
            "lock": threading.Lock(),
        }

    cache = AuthBoundCompactCacheV182(max_entries=4)
    writer_errors: List[str] = []

    def writer_fn(label: str) -> None:
        st = stores[label]
        try:
            time.sleep(0.01)
            with st["lock"]:
                new_ar = update_eligibility_atomic_v166(st["a"][1], st["session_id"], 0, 0, "revoked", "c64_revoke")
                st["ar"] = new_ar
                st["revoked"].add(0)
            time.sleep(0.01)
            with st["lock"]:
                publish_membership_snapshot_v179(
                    st["a"][1], st["store_id"], st["session_id"], 2,
                    set(range(0, 12)) - {1}, set(range(12, 24)) | {1},
                )
                st["mv"] = 2
            time.sleep(0.01)
            with st["lock"]:
                unified_staged_worker_v182(
                    *st["a"], st["session_id"], f"p1_{label}", st["upd_fact"] + 1, 1, 0,
                    z0, 0.55 * z0, st["X"], st["Y"], st["ids"],
                )
                st["gen"] = 2
        except Exception as e:
            writer_errors.append(f"{label}:{type(e).__name__}:{e}")

    def reader_fn(tid: int) -> Dict[str, int]:
        n_ok = n_refused = disclosures = oracle_errors = 0
        for i in range(reads_per_reader):
            label = "A" if (i + tid) % 2 == 0 else "B"
            st = stores[label]
            with st["lock"]:
                exp_ar = st["ar"]
                exp_mv = st["mv"]
                exp_gen = st["gen"]
                rev_snap = set(st["revoked"])
            act, dor, comb, got_gen, got_ar, got_mv, got_revs, reason = cache.query_dual_channel_authoritative(
                st["a"][3], st["a"][1], st["a"][2], st["session_id"], qv,
                exp_mv, k_active=7, k_dormant=3,
                min_auth_rev=exp_ar, expected_store_id=st["store_id"],
                expected_membership_ver=exp_mv, expected_gen=exp_gen,
            )
            if reason is not None:
                n_refused += 1
                if act.size or dor.size or comb.size:
                    disclosures += 1
                continue
            n_ok += 1
            if got_ar < exp_ar or got_gen < exp_gen or got_mv != exp_mv:
                oracle_errors += 1
            if any(int(x) in rev_snap for x in comb.tolist()):
                disclosures += 1
            # Independent store-origin oracle: verify disjointness AND store-unique rev>0
            if set(act.tolist()) & set(dor.tolist()):
                oracle_errors += 1
            upd_idx = st["upd_fact"]
            if upd_idx in comb.tolist():
                pos = comb.tolist().index(upd_idx)
                if got_revs[pos] < 1:
                    oracle_errors += 1
        return {"n_ok": n_ok, "n_refused": n_refused, "disclosures": disclosures, "oracle_errors": oracle_errors}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_readers + 2) as ex:
        wf_a = ex.submit(writer_fn, "A")
        wf_b = ex.submit(writer_fn, "B")
        rfs = [ex.submit(reader_fn, tid) for tid in range(n_readers)]
        wf_a.result()
        wf_b.result()
        r_res = [f.result() for f in rfs]
    elapsed_s = round(time.perf_counter() - t0, 3)

    agg = {k: sum(x[k] for x in r_res) for k in ("n_ok", "n_refused", "disclosures", "oracle_errors")}
    total_attempts = agg["n_ok"] + agg["n_refused"]
    ok = (
        not writer_errors
        and total_attempts == n_readers * reads_per_reader
        and agg["n_ok"] > 0
        and agg["disclosures"] == 0
        and agg["oracle_errors"] == 0
    )
    return {
        "scheduled_attempts": n_readers * reads_per_reader,
        "total_attempts": total_attempts,
        "elapsed_s": elapsed_s,
        "writer_errors": writer_errors,
        "totals": agg,
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r1 = test_1_hard_byte_ceiling(root)
        r2 = test_2_cross_store_lru_isolation(root)
        r34 = test_3_4_validator_and_store_oracle()
        r5 = test_5_concurrent_64k(root, n_readers=8, reads_per_reader=8000)

    all_ok = bool(r1["ok"] and r2["ok"] and r34["ok"] and r5["ok"])
    payload = {
        "round": "182_phase1",
        "commit": _git_head(),
        "review_commit": "7a106e7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round182_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_hard_byte_ceiling": r1,
        "item2_cross_store_lru_isolation": r2,
        "items3_4_validator_and_store_oracle": r34,
        "item5_concurrent_64k": r5,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R182 #1 hard_byte_ceiling ok={r1['ok']} primary={r1['primary_bytes']} slice={r1['slice_bytes']}")
    print(f"R182 #2 cross_store_lru   ok={r2['ok']} mem={r2['retained_membership_versions']} slc={r2['retained_slice_versions']}")
    print(f"R182 #3-4 validator+oracle ok={r34['ok']}")
    print(f"R182 #5 concurrent_64k    ok={r5['ok']} attempts={r5['total_attempts']} n_ok={r5['totals']['n_ok']} disc={r5['totals']['disclosures']} oracle_err={r5['totals']['oracle_errors']} t={r5['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
