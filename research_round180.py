#!/usr/bin/env python3
"""
research_round180.py — Round 180 Critical investigations #1 & #2 from review commit 811ca04:
  - #1 Bounded cache lifecycle: 1,000 membership rotations with `max_entries=2`,
       verifying primary <= 2, membership <= 2, channel_slices <= 2, ckpt_sha <= 2!
  - #2 Complete response & refusal validation:
       * Missing actual/expected document ID fields -> FAIL
       * Expected refusal containing returned document IDs -> FAIL
       * 1,599 successes + 1 unexpected refusal -> FAIL (default min_availability=1.0)
       * Clean 1,600/1,600 -> PASS

Writes runs_v3/research_round180/results.json and MANIFEST.sha256.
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
from round180_worker import (
    AuthBoundCompactCacheV180,
    evaluate_migration_metrics_v180,
    publish_membership_snapshot_v179,
    unified_staged_worker_v180,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item1_bounded_cache_1000_rotations(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "bc1", "bc-store", origin=0.0, n_facts=16)
    unified_staged_worker_v180(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    cache = AuthBoundCompactCacheV180(max_entries=2)

    for mv in range(1, 1001):
        swap = mv % 6
        act = set(range(0, 10)) - {swap}
        dor = set(range(10, 16)) | {swap}
        publish_membership_snapshot_v179(a[1], "bc-store", "S", mv, act, dor)
        _, _, comb, _, _, got_mv, _, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, mv, 7, 3,
            min_auth_rev=ar, expected_store_id="bc-store",
            expected_membership_ver=mv, expected_gen=1,
        )
        assert reason is None and got_mv == mv and comb.size == 10

    counts = cache.cache_counts()
    ok = (
        counts["primary"] <= 2
        and counts["membership"] <= 2
        and counts["channel_slices"] <= 2
        and counts["ckpt_sha"] <= 2
        and counts["mem_evictions"] == 998
        and counts["slice_evictions"] == 998
    )
    return {"rotations": 1000, "cache_counts": counts, "ok": bool(ok)}


def test_item2_complete_validator() -> Dict[str, Any]:
    base = [
        {
            "got_gen": 1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
            "got_act": [0, 1], "exp_act": [0, 1], "got_dor": [10], "exp_dor": [10],
            "reason": None, "expected_refusal": False,
        }
        for _ in range(1600)
    ]
    clean = evaluate_migration_metrics_v180(base)

    # 1) Missing actual/expected doc ID fields -> MUST FAIL
    miss = [dict(r) for r in base]
    del miss[0]["got_act"]
    del miss[0]["exp_act"]
    miss_ev = evaluate_migration_metrics_v180(miss)

    # 2) Expected refusal containing returned doc IDs -> MUST FAIL
    nonempty = list(base)
    nonempty.append({
        "got_gen": 1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
        "got_act": [0], "exp_act": [], "got_dor": [], "exp_dor": [],
        "reason": "stale_auth_rev", "expected_refusal": True,
    })
    nonempty_ev = evaluate_migration_metrics_v180(nonempty)

    # 3) 1,599 successes + 1 unexpected refusal -> MUST FAIL under default min_availability=1.0
    one_ref = [dict(r, reason="unexpected" if i == 0 else None) for i, r in enumerate(base)]
    one_ref_ev = evaluate_migration_metrics_v180(one_ref)

    ok = (
        clean["passed"]
        and (not miss_ev["passed"]) and miss_ev["missing_field_errors"] == 1
        and (not nonempty_ev["passed"]) and nonempty_ev["nonempty_refusal_errors"] == 1
        and (not one_ref_ev["passed"]) and (not one_ref_ev["availability_ok"])
    )
    return {
        "clean_passed": clean["passed"],
        "missing_fields_rejected": bool(not miss_ev["passed"] and miss_ev["missing_field_errors"] == 1),
        "nonempty_refusal_rejected": bool(not nonempty_ev["passed"] and nonempty_ev["nonempty_refusal_errors"] == 1),
        "one_unexpected_refusal_rejected": bool(not one_ref_ev["passed"]),
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        res1 = test_item1_bounded_cache_1000_rotations(Path(td))
    res2 = test_item2_complete_validator()

    all_ok = bool(res1["ok"] and res2["ok"])
    payload = {
        "round": "180",
        "commit": _git_head(),
        "review_commit": "811ca04",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round180_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_bounded_cache_1000": res1,
        "item2_complete_validator": res2,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R180 #1 bounded_cache ok={res1['ok']} counts={res1['cache_counts']}")
    print(f"R180 #2 validator ok={res2['ok']} miss={res2['missing_fields_rejected']} nonempty={res2['nonempty_refusal_rejected']} one_ref={res2['one_unexpected_refusal_rejected']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
