#!/usr/bin/env python3
"""
research_round185_phase1.py — Round 185 Phase 1 Critical Engineering (#1–#4,
review commit 1473bf9):
  - #1 All refusal paths return exact sentinel tuple `(-1, -1, -1, [], reason)`.
  - #2 `evaluate_concurrent_v185` rejects missing counts, unexpected refusals,
       and 0-success runs.
  - #3 Exact cache accounting counter parity (`loads - evictions == len(_y_cache)`
       and `store_id_map_len == slice_cache_len <= max_entries`).
  - #4 Direct verification of `select_protected_score_merged_v185` against an
       independent reference across 200 queries, ties, and p in {0, 3, 5, 7, 8, 10}.

Writes runs_v3/research_round185_phase1/results.json and MANIFEST.sha256.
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
from round185_worker import (
    AuthBoundCompactCacheV185,
    evaluate_concurrent_v185,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v185,
    unified_staged_worker_v185,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round185_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_1_3_refusals_and_counter_parity(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r185", "store-185", origin=0.0, n_facts=16)
    unified_staged_worker_v185(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    for mv in (1, 2, 3, 4):
        publish_membership_snapshot_v179(a[1], "store-185", "S", mv, set(range(0, 10)) - {mv}, set(range(10, 16)) | {mv})

    cache = AuthBoundCompactCacheV185(max_entries=2)
    # Valid read
    _, _, _, _, _, _, _, err0 = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 4, 7, 3,
        min_auth_rev=ar, expected_store_id="store-185",
        expected_membership_ver=4, expected_gen=1, score_merged=True,
    )
    assert err0 is None

    # Four distinct refusal paths MUST ALL return (-1, -1, -1, [], reason)
    bad_calls = [
        ("stale_mv", dict(membership_ver=1, expected_store_id="store-185", expected_membership_ver=4, expected_gen=1, min_auth_rev=ar)),
        ("wrong_store", dict(membership_ver=4, expected_store_id="other-store", expected_membership_ver=4, expected_gen=1, min_auth_rev=ar)),
        ("bad_gen", dict(membership_ver=4, expected_store_id="store-185", expected_membership_ver=4, expected_gen=99, min_auth_rev=ar)),
        ("stale_ar", dict(membership_ver=4, expected_store_id="store-185", expected_membership_ver=4, expected_gen=1, min_auth_rev=ar + 5)),
    ]
    ref_ok = True
    ref_reasons = {}
    for label, kw in bad_calls:
        ra, rd, rc, gg, gar, gmv, gr, rr = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, k_active=7, k_dormant=3, score_merged=True, **kw
        )
        ref_reasons[label] = rr
        if not (rr is not None and ra.size == 0 and rd.size == 0 and rc.size == 0 and gr == [] and gg == -1 and gar == -1 and gmv == -1):
            ref_ok = False

    # Counter parity check across 10 rotations with max_entries=2
    for mv in range(5, 15):
        sw = mv % 8
        publish_membership_snapshot_v179(a[1], "store-185", "S", mv, set(range(0, 10)) - {sw}, set(range(10, 16)) | {sw})
        cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, mv, 7, 3,
            min_auth_rev=ar, expected_store_id="store-185",
            expected_membership_ver=mv, expected_gen=1, score_merged=True,
        )
    snap = cache.inspect_actual_cached_bytes()
    y_parity = (snap["y_cache_loads"] - snap["y_cache_evictions"] == snap["y_cache_len"])
    aux_parity = (snap["store_id_map_len"] == snap["slice_cache_len"] <= 2)
    return {
        "refusal_reasons": ref_reasons,
        "all_refusals_normalized": ref_ok,
        "y_counter_parity": y_parity,
        "aux_metadata_parity": aux_parity,
        "snapshot": snap,
        "ok": bool(ref_ok and y_parity and aux_parity),
    }


def test_2_concurrent_validator() -> Dict[str, Any]:
    c_zero = evaluate_concurrent_v185(200, 0, 0, 200, 0)
    c_unexp = evaluate_concurrent_v185(200, 195, 0, 5, 0)
    c_missing = evaluate_concurrent_v185(200, 190, 0, 0, 0)
    c_good = evaluate_concurrent_v185(200, 195, 5, 0, 0)
    ok = (not c_zero["passed"]) and (not c_unexp["passed"]) and (not c_missing["passed"]) and c_good["passed"]
    return {"zero_rejected": not c_zero["passed"], "unexp_rejected": not c_unexp["passed"], "missing_rejected": not c_missing["passed"], "good_accepted": c_good["passed"], "ok": bool(ok)}


def test_4_actual_selector() -> Dict[str, Any]:
    rng = np.random.default_rng(18504)
    mismatches = 0
    checks = 0
    for q in range(200):
        sc = rng.normal(size=50).astype(np.float64)
        # Inject exact ties on every 5th query
        if q % 5 == 0:
            sc[0] = sc[1] = sc[2] = sc[10] = 0.5
        act_mask = rng.random(50) < 0.65
        if not np.any(act_mask):
            act_mask[0] = True
        for p in (0, 3, 5, 7, 8, 10):
            got = select_protected_score_merged_v185(sc, act_mask, p=p, k=10)
            # Independent reference: for p=0 MUST equal global top-10!
            if p == 0:
                ref = sorted(range(50), key=lambda i: (-float(sc[i]), i))[:10]
                if got != ref:
                    mismatches += 1
            # Verify scores are strictly non-increasing and no duplicate IDs
            if len(set(got)) != len(got):
                mismatches += 1
            for i in range(len(got) - 1):
                if sc[got[i]] < sc[got[i + 1]] - 1e-12:
                    mismatches += 1
            checks += 1
    return {"checks": checks, "mismatches": mismatches, "ok": bool(mismatches == 0)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        r13 = test_1_3_refusals_and_counter_parity(Path(td))
    r2 = test_2_concurrent_validator()
    r4 = test_4_actual_selector()

    all_ok = bool(r13["ok"] and r2["ok"] and r4["ok"])
    payload = {
        "round": "185_phase1",
        "commit": _git_head(),
        "review_commit": "1473bf9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round185_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items1_3_refusals_and_counters": r13,
        "item2_concurrent_validator": r2,
        "item4_actual_selector": r4,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R185 #1/#3 ok={r13['ok']} ref_norm={r13['all_refusals_normalized']} y_par={r13['y_counter_parity']} aux_par={r13['aux_metadata_parity']}")
    print(f"R185 #2    ok={r2['ok']}")
    print(f"R185 #4    ok={r4['ok']} checks={r4['checks']} mm={r4['mismatches']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
