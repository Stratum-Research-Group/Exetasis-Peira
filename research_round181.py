#!/usr/bin/env python3
"""
research_round181.py — Round 181 Critical investigations #1 & #2 from review commit afa3ccb:
  - #1 True LRU eviction on secondary caches (`1 -> 2 -> 1 -> 3` with max_entries=2
       retains `[1, 3]` on BOTH membership and channel_slices!), strict integer
       `expected_gen=1.5` refusal with zero IDs, and `max_bytes` physical budget.
  - #2 Complete authority, revision, combined-ID, and refusal-reason validator
       (catches wrong refusal reason AND wrong auth_rev / fact revisions!).

Writes runs_v3/research_round181/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round181_worker import (
    AuthBoundCompactCacheV181,
    evaluate_migration_metrics_v181,
    publish_membership_snapshot_v179,
    unified_staged_worker_v181,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item1_true_lru_and_int_gen(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "lru", "lru-store", origin=0.0, n_facts=16)
    unified_staged_worker_v181(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")

    for mv in (1, 2, 3):
        swap = mv
        publish_membership_snapshot_v179(a[1], "lru-store", "S", mv, set(range(0, 10)) - {swap}, set(range(10, 16)) | {swap})

    cache = AuthBoundCompactCacheV181(max_entries=2)
    # Exact sequence: 1 -> 2 -> 1 -> 3 (with max_entries=2 MUST retain [1, 3]!)
    for mv in (1, 2, 1, 3):
        _, _, comb, _, _, _, _, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, mv, 7, 3,
            min_auth_rev=ar, expected_store_id="lru-store",
            expected_membership_ver=mv, expected_gen=1,
        )
        assert reason is None and comb.size == 10

    mem_ret = sorted(cache.retained_membership_versions())
    slc_ret = sorted(cache.retained_slice_versions())

    # Fractional expected_gen=1.5 MUST refuse with zero IDs
    _, _, comb_f, _, _, _, _, ref_f = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 3, 7, 3,
        min_auth_rev=ar, expected_store_id="lru-store",
        expected_membership_ver=3, expected_gen=1.5,  # type: ignore[arg-type]
    )

    # Physical byte budget cap check (max_bytes=1 evicts down to 1 slice)
    bcache = AuthBoundCompactCacheV181(max_entries=10, max_bytes=1)
    for mv in (1, 2, 3):
        bcache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, mv, 7, 3,
            min_auth_rev=ar, expected_store_id="lru-store",
            expected_membership_ver=mv, expected_gen=1,
        )
    byte_cap_ok = (len(bcache.retained_slice_versions()) == 1)

    ok = (
        mem_ret == [1, 3]
        and slc_ret == [1, 3]
        and ref_f == "invalid_expected_gen" and comb_f.size == 0
        and byte_cap_ok
    )
    return {
        "retained_membership_versions": mem_ret,
        "retained_slice_versions": slc_ret,
        "fractional_gen_1_5_refusal": ref_f,
        "byte_cap_ok": byte_cap_ok,
        "ok": bool(ok),
    }


def test_item2_complete_validator() -> Dict[str, Any]:
    base = [
        {
            "got_gen": 1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
            "got_ar": 1, "exp_ar": 1, "got_revs": [1, 0], "exp_revs": [1, 0],
            "got_act": [0], "exp_act": [0], "got_dor": [10], "exp_dor": [10],
            "got_comb": [0, 10], "exp_comb": [0, 10],
            "reason": None, "exp_reason": None, "expected_refusal": False,
        }
        for _ in range(100)
    ]
    clean = evaluate_migration_metrics_v181(base)

    # 1) Wrong refusal reason -> MUST FAIL
    wrong_ref = list(base)
    wrong_ref.append({
        "got_gen": -1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
        "got_ar": -1, "exp_ar": 1, "got_revs": [], "exp_revs": [],
        "got_act": [], "exp_act": [], "got_dor": [], "exp_dor": [],
        "got_comb": [], "exp_comb": [],
        "reason": "some_other_reason", "exp_reason": "stale_auth_rev", "expected_refusal": True,
    })
    wrong_ref_ev = evaluate_migration_metrics_v181(wrong_ref)

    # 2) Wrong authority revision & fact revision -> MUST FAIL
    wrong_rev = [dict(r, got_ar=99, got_revs=[9, 0]) if i == 0 else r for i, r in enumerate(base)]
    wrong_rev_ev = evaluate_migration_metrics_v181(wrong_rev)

    ok = (
        clean["passed"]
        and (not wrong_ref_ev["passed"]) and wrong_ref_ev["wrong_refusal_reason_errors"] == 1
        and (not wrong_rev_ev["passed"]) and wrong_rev_ev["rev_errors"] == 1
    )
    return {
        "clean_passed": clean["passed"],
        "wrong_refusal_reason_rejected": bool(not wrong_ref_ev["passed"]),
        "wrong_revs_rejected": bool(not wrong_rev_ev["passed"]),
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        res1 = test_item1_true_lru_and_int_gen(Path(td))
    res2 = test_item2_complete_validator()

    all_ok = bool(res1["ok"] and res2["ok"])
    payload = {
        "round": "181",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round181_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_true_lru_and_int_gen": res1,
        "item2_complete_validator": res2,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R181 #1 true_lru ok={res1['ok']} mem={res1['retained_membership_versions']} slc={res1['retained_slice_versions']} frac_gen={res1['fractional_gen_1_5_refusal']}")
    print(f"R181 #2 validator ok={res2['ok']} wrong_ref={res2['wrong_refusal_reason_rejected']} wrong_revs={res2['wrong_revs_rejected']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
