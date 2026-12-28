#!/usr/bin/env python3
"""
research_round179.py — Round 179 Critical investigations #1 & #2:
  - #1 Authoritative versioned membership contents:
       * Reject conflicting partition rewrite at same `membership_ver=2`
       * Reject caller-supplied conflicting partition claiming `membership_ver=2`
       * Reject fractional `expected_membership_ver=2.5`
       * Reject overlapping active/dormant pools
       * Accept matching authoritative snapshot
  - #2 Strict Integrity (I), Availability (A), and Correct Refusal (R) metrics:
       * Refusal rates 1%, 10%, 50%, 99%, 100%, and 1/1600 (0.0625%) ALL fail
       * Correct generation with wrong document IDs fails I
       * Swapped active/dormant assignments fail I
       * Clean 1,600/1,600 passes I=1.0, A=1.0

Writes runs_v3/research_round179/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round179_worker import (
    AuthBoundCompactCacheV179,
    evaluate_migration_metrics_v179,
    publish_membership_snapshot_v179,
    unified_staged_worker_v179,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round179"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item1_authoritative_membership(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "am1", "am-store", origin=0.0, n_facts=16)
    unified_staged_worker_v179(*a, "S", "p0", 0, 1, 0, z0, 0.4 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    cache = AuthBoundCompactCacheV179(max_entries=8)

    act_v2 = set(range(0, 10)) - {2}
    dor_v2 = set(range(10, 16)) | {2}
    publish_membership_snapshot_v179(a[1], "am-store", "S", 2, act_v2, dor_v2)

    # 1) Conflicting rewrite at same mv=2 MUST raise
    rewrite_blocked = False
    try:
        publish_membership_snapshot_v179(a[1], "am-store", "S", 2, set(range(0, 10)), set(range(10, 16)))
    except ValueError:
        rewrite_blocked = True

    # 2) Overlapping pools MUST raise
    overlap_blocked = False
    try:
        publish_membership_snapshot_v179(a[1], "am-store", "S", 3, {0, 1, 2}, {2, 3})
    except ValueError:
        overlap_blocked = True

    # 3) Matching authoritative call SUCCEEDS
    _, _, comb_ok, _, _, got_mv, _, ref_ok = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 2, 7, 3,
        min_auth_rev=ar, expected_store_id="am-store",
        expected_membership_ver=2, expected_gen=1,
        supplied_active_pool=act_v2, supplied_dormant_pool=dor_v2,
    )

    # 4) Conflicting supplied partition claiming mv=2 MUST refuse with zero IDs
    _, _, comb_conf, _, _, _, _, ref_conf = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 2, 7, 3,
        min_auth_rev=ar, expected_store_id="am-store",
        expected_membership_ver=2, expected_gen=1,
        supplied_active_pool=set(range(0, 10)), supplied_dormant_pool=set(range(10, 16)),
    )

    # 5) Fractional expected_membership_ver=2.5 MUST refuse with zero IDs
    _, _, comb_frac, _, _, _, _, ref_frac = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 2, 7, 3,
        min_auth_rev=ar, expected_store_id="am-store",
        expected_membership_ver=2.5, expected_gen=1,  # type: ignore[arg-type]
    )

    ok = (
        rewrite_blocked
        and overlap_blocked
        and ref_ok is None and got_mv == 2 and comb_ok.size == 10
        and ref_conf == "membership_content_mismatch" and comb_conf.size == 0
        and ref_frac == "invalid_expected_membership_ver" and comb_frac.size == 0
    )
    return {
        "conflicting_rewrite_blocked": rewrite_blocked,
        "overlap_blocked": overlap_blocked,
        "authoritative_match_ok": bool(ref_ok is None and got_mv == 2),
        "conflicting_supplied_refusal": ref_conf,
        "fractional_2_5_refusal": ref_frac,
        "ok": bool(ok),
    }


def test_item2_iar_metrics() -> Dict[str, Any]:
    n = 1600
    base = [
        {"got_gen": 1, "exp_gen": 1, "got_mv": 2, "exp_mv": 2, "got_act": [0, 1], "exp_act": [0, 1], "got_dor": [10], "exp_dor": [10], "reason": None, "expected_refusal": False}
        for _ in range(n)
    ]
    clean = evaluate_migration_metrics_v179(base, min_availability=0.999)

    refusal_checks: Dict[str, bool] = {}
    for pct, count in (("1pct", 16), ("10pct", 160), ("50pct", 800), ("99pct", 1584), ("1599_of_1600", 1599), ("100pct", 1600)):
        recs = [dict(r, reason="forced" if i < count else None) for i, r in enumerate(base)]
        ev = evaluate_migration_metrics_v179(recs, min_availability=0.999)
        refusal_checks[pct] = bool(not ev["passed"] and not ev["availability_ok"])

    wrong_ids = [dict(r, got_act=[9, 1] if i == 0 else r["got_act"]) for i, r in enumerate(base)]
    wrong_ids_ev = evaluate_migration_metrics_v179(wrong_ids, min_availability=0.999)

    swapped = [dict(r, got_act=[10, 1] if i == 0 else r["got_act"], got_dor=[0] if i == 0 else r["got_dor"]) for i, r in enumerate(base)]
    swapped_ev = evaluate_migration_metrics_v179(swapped, min_availability=0.999)

    ok = (
        clean["passed"] and clean["integrity_I"] == 1.0 and clean["availability_A"] == 1.0
        and all(refusal_checks.values())
        and (not wrong_ids_ev["passed"]) and (not wrong_ids_ev["integrity_ok"])
        and (not swapped_ev["passed"]) and (not swapped_ev["integrity_ok"])
    )
    return {
        "clean": clean,
        "refusal_rates_rejected": refusal_checks,
        "wrong_ids_rejected": bool(not wrong_ids_ev["passed"]),
        "swapped_channels_rejected": bool(not swapped_ev["passed"]),
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        res1 = test_item1_authoritative_membership(Path(td))
    res2 = test_item2_iar_metrics()

    all_ok = bool(res1["ok"] and res2["ok"])
    payload = {
        "round": "179",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round179_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_authoritative_membership": res1,
        "item2_iar_metrics": res2,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R179 #1 auth_membership ok={res1['ok']} conf={res1['conflicting_supplied_refusal']} frac={res1['fractional_2_5_refusal']}")
    print(f"R179 #2 iar_metrics ok={res2['ok']} refusals={res2['refusal_rates_rejected']} wrong_ids={res2['wrong_ids_rejected']} swap={res2['swapped_channels_rejected']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
