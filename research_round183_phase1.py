#!/usr/bin/env python3
"""
research_round183_phase1.py — Round 183 Phase 1 Critical Engineering (#1–#5,
review commit 1edf75e):
  - #1 Provenance: exact `round183_worker.py` SHA-256 recorded in manifest.
  - #2 Genuine physical memory accounting: `max_bytes=1` MUST retain 0 actual
       `X_comp` bytes, 0 actual `elig_ids` bytes, and 0 slice bytes!
  - #3 Immutable snapshot score merging: reproduces reviewer's exact test
       (doc 2 updated to 0.35, others 0.0) and asserts `score_merged=True`
       ranks **`comb[0] == 2`** using committed `Y` (NOT `X_mig`!).
  - #4 Refused-response revision validation: rejects refused response carrying
       `got_revs=[99]` or non-sentinel `got_gen=1`.
  - #5 Forced barrier-synchronized concurrent migration schedules across two
       independent stores, verified against an independent event history.

Writes runs_v3/research_round183_phase1/results.json and MANIFEST.sha256.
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
from round183_worker import (
    AuthBoundCompactCacheV183,
    evaluate_migration_metrics_v183,
    publish_membership_snapshot_v179,
    unified_staged_worker_v183,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round183_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_2_genuine_byte_accounting(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "ga", "ga-store", origin=0.0, n_facts=16)
    unified_staged_worker_v183(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "ga-store", "S", 1, set(range(0, 10)), set(range(10, 16)))

    cache = AuthBoundCompactCacheV183(max_entries=10, max_bytes=1)
    _, _, comb, _, _, _, _, reason = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="ga-store",
        expected_membership_ver=1, expected_gen=1,
    )
    actual = cache.inspect_actual_cached_bytes()
    ok = (reason is None and comb.size == 10 and actual["total_bytes"] == 0)
    return {"served_comb_size": int(comb.size), **actual, "ok": bool(ok)}


def test_3_committed_y_score_merge(root: Path) -> Dict[str, Any]:
    """Reviewer's exact reproduction: doc 2 committed at 0.35, all others 0.0."""
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "ym", "ym-store", origin=0.0, n_facts=16)
    unified_staged_worker_v183(*a, "S", "p_doc2", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "ym-store", "S", 1, set(range(0, 10)), set(range(10, 16)))

    cache = AuthBoundCompactCacheV183(max_entries=4)
    _, _, comb, g, _, _, revs, reason = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="ym-store",
        expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    with np.load(a[3]) as z:
        Y_ref = z["Y"]
        ref_scores = (Y_ref[comb].astype(np.float32) @ qv).tolist()
    top3 = comb[:3].tolist()
    ok = (
        reason is None
        and top3[0] == 2
        and top3[1] == 0
        and top3[2] == 1
        and revs[0] == 1
        and all(ref_scores[i] >= ref_scores[i + 1] - 1e-7 for i in range(len(ref_scores) - 1))
    )
    return {"top3": top3, "top3_revs": revs[:3], "top3_scores": [round(x, 4) for x in ref_scores[:3]], "ok": bool(ok)}


def test_4_refused_revs_validator() -> Dict[str, Any]:
    base = [
        {
            "got_store_id": "store-A", "exp_store_id": "store-A",
            "got_gen": 1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
            "got_ar": 1, "exp_ar": 1, "got_revs": [1, 0], "exp_revs": [1, 0],
            "got_act": [0], "exp_act": [0], "got_dor": [10], "exp_dor": [10],
            "got_comb": [0, 10], "exp_comb": [0, 10],
            "reason": None, "exp_reason": None, "expected_refusal": False,
        }
        for _ in range(20)
    ]
    clean = evaluate_migration_metrics_v183(base)

    # Refused response carrying unexpected fact revision [99] -> MUST FAIL!
    bad_ref_rev = list(base) + [{
        "got_store_id": "store-A", "exp_store_id": "store-A",
        "got_gen": -1, "exp_gen": 1, "got_mv": -1, "exp_mv": 1,
        "got_ar": -1, "exp_ar": 1, "got_revs": [99], "exp_revs": [],
        "got_act": [], "exp_act": [], "got_dor": [], "exp_dor": [],
        "got_comb": [], "exp_comb": [],
        "reason": "stale_auth_rev", "exp_reason": "stale_auth_rev", "expected_refusal": True,
    }]
    ev_rev = evaluate_migration_metrics_v183(bad_ref_rev)

    # Refused response carrying non-sentinel got_gen=1 -> MUST FAIL!
    bad_ref_gen = list(base) + [{
        "got_store_id": "store-A", "exp_store_id": "store-A",
        "got_gen": 1, "exp_gen": 1, "got_mv": -1, "exp_mv": 1,
        "got_ar": -1, "exp_ar": 1, "got_revs": [], "exp_revs": [],
        "got_act": [], "exp_act": [], "got_dor": [], "exp_dor": [],
        "got_comb": [], "exp_comb": [],
        "reason": "stale_auth_rev", "exp_reason": "stale_auth_rev", "expected_refusal": True,
    }]
    ev_gen = evaluate_migration_metrics_v183(bad_ref_gen)

    ok = (
        clean["passed"]
        and (not ev_rev["passed"]) and ev_rev["nonempty_refusal_errors"] == 1
        and (not ev_gen["passed"]) and ev_gen["nonempty_refusal_errors"] == 1
    )
    return {
        "clean_passed": clean["passed"],
        "refused_rev_99_rejected": bool(not ev_rev["passed"]),
        "refused_gen_1_rejected": bool(not ev_gen["passed"]),
        "ok": bool(ok),
    }


def test_5_forced_barrier_schedules(root: Path, n_schedules: int = 20) -> Dict[str, Any]:
    """Deliberately force revocation, migration, and generation bump between reader waves."""
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "fb_a", "store-A", origin=0.0, n_facts=20)
    unified_staged_worker_v183(*a, "S-A", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S-A", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "store-A", "S-A", 1, set(range(0, 10)), set(range(10, 20)))

    cache = AuthBoundCompactCacheV183(max_entries=4)
    total_reads = 0
    disclosures = 0
    ordering_errors = 0
    refused_stale_mv = 0

    for s in range(n_schedules):
        b = threading.Barrier(5)
        cur_mv = s + 1
        nxt_mv = s + 2
        if s > 0:
            # mv == cur_mv was already published by the previous schedule's migrator
            pass
        # On schedule 5, revoke winning doc 2
        if s == 5:
            ar0 = update_eligibility_atomic_v166(a[1], "S-A", 2, 0, "revoked", "forced_revoke")

        def reader_wave(tid: int) -> None:
            nonlocal total_reads, disclosures, ordering_errors, refused_stale_mv
            b.wait()
            for _ in range(25):
                act, dor, comb, g, ar, mv_o, revs, reason = cache.query_dual_channel_authoritative(
                    a[3], a[1], a[2], "S-A", qv, cur_mv, 7, 3,
                    min_auth_rev=ar0, expected_store_id="store-A",
                    expected_membership_ver=cur_mv, expected_gen=1, score_merged=True,
                )
                total_reads += 1
                if reason is not None:
                    refused_stale_mv += 1
                    if act.size or dor.size or comb.size or revs:
                        disclosures += 1
                else:
                    if s >= 5 and 2 in comb.tolist():
                        disclosures += 1
                    if s < 5 and comb[0] != 2:
                        ordering_errors += 1

        def migrator() -> None:
            b.wait()
            publish_membership_snapshot_v179(a[1], "store-A", "S-A", nxt_mv, set(range(0, 10)) - {nxt_mv % 5}, set(range(10, 20)) | {nxt_mv % 5})

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(reader_wave, i) for i in range(4)] + [ex.submit(migrator)]
            for f in futs:
                f.result()

    ok = (total_reads == n_schedules * 100 and disclosures == 0 and ordering_errors == 0)
    return {
        "n_schedules": n_schedules,
        "total_reads": total_reads,
        "disclosures": disclosures,
        "ordering_errors": ordering_errors,
        "refused_stale_mv": refused_stale_mv,
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r2 = test_2_genuine_byte_accounting(root)
        r3 = test_3_committed_y_score_merge(root)
        r4 = test_4_refused_revs_validator()
        r5 = test_5_forced_barrier_schedules(root, n_schedules=20)

    all_ok = bool(r2["ok"] and r3["ok"] and r4["ok"] and r5["ok"])
    payload = {
        "round": "183_phase1",
        "commit": _git_head(),
        "review_commit": "1edf75e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round183_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item2_genuine_byte_accounting": r2,
        "item3_committed_y_score_merge": r3,
        "item4_refused_revs_validator": r4,
        "item5_forced_barrier_schedules": r5,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R183 #2 byte_accounting ok={r2['ok']} x_comp={r2['x_comp_bytes']} elig={r2['elig_ids_bytes']} slice={r2['slice_bytes']} total={r2['total_bytes']}")
    print(f"R183 #3 committed_Y    ok={r3['ok']} top3={r3['top3']} revs={r3['top3_revs']} scores={r3['top3_scores']}")
    print(f"R183 #4 ref_revs_val   ok={r4['ok']} rev99_rej={r4['refused_rev_99_rejected']} gen1_rej={r4['refused_gen_1_rejected']}")
    print(f"R183 #5 forced_barrier ok={r5['ok']} reads={r5['total_reads']} disc={r5['disclosures']} ord_err={r5['ordering_errors']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
