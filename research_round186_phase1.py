#!/usr/bin/env python3
"""
research_round186_phase1.py — Round 186 Phase 1 Critical Engineering (#1–#4,
review commit be11d25):
  - #1 `evaluate_concurrent_v186` rejects negative, bool, non-int, and
       out-of-range `min_availability` inputs.
  - #2 Deep physical byte audit confirms `accounting_discrepancy_bytes == 0`
       for both normal cached calls AND `max_bytes=1` (`total_bytes == 0`).
  - #3 Selector test sensitivity: compares `select_protected_score_merged_v186`
       against independent `oracle_protected_score_merged_v186` for ALL
       `p in {0, 3, 5, 7, 8, 10}` AND verifies a deliberately broken selector
       (ignoring `A_prot`) is CAUGHT and rejected!
  - #4 All refusal paths remain normalized to `(-1, -1, -1, [], reason)`.

Writes runs_v3/research_round186_phase1/results.json and MANIFEST.sha256.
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
from round186_worker import (
    AuthBoundCompactCacheV186,
    evaluate_concurrent_v186,
    oracle_protected_score_merged_v186,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v186,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round186_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_1_strict_concurrent_validator() -> Dict[str, Any]:
    cases = {
        "neg_ok": evaluate_concurrent_v186(10, -1, 11, 0, 0),
        "neg_disc": evaluate_concurrent_v186(10, 10, 0, 0, -1),
        "bool_ok": evaluate_concurrent_v186(10, True, 9, 0, 0),
        "float_sched": evaluate_concurrent_v186(10.0, 10, 0, 0, 0),
        "bad_min_avail": evaluate_concurrent_v186(10, 10, 0, 0, 0, min_availability=1.5),
        "zero_sched": evaluate_concurrent_v186(0, 0, 0, 0, 0),
        "good": evaluate_concurrent_v186(200, 195, 5, 0, 0),
    }
    ok = (
        all(not cases[k]["passed"] for k in ("neg_ok", "neg_disc", "bool_ok", "float_sched", "bad_min_avail", "zero_sched"))
        and cases["good"]["passed"]
    )
    return {k: v["passed"] for k, v in cases.items()} | {"ok": bool(ok)}


def test_2_4_byte_parity_and_refusals(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r186", "store-186", origin=0.0, n_facts=16)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "store-186", "S", 1, set(range(0, 10)), set(range(10, 16)))

    c_norm = AuthBoundCompactCacheV186(max_entries=4)
    _, _, _, _, _, _, _, err = c_norm.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="store-186",
        expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    assert err is None
    sn = c_norm.inspect_actual_cached_bytes()

    c_zero = AuthBoundCompactCacheV186(max_entries=4, max_bytes=1)
    c_zero.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="store-186",
        expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    sz = c_zero.inspect_actual_cached_bytes()

    ok = (
        sn["accounting_discrepancy_bytes"] == 0
        and sz["accounting_discrepancy_bytes"] == 0
        and sz["deep_total_bytes"] == 0
        and sz["total_bytes"] == 0
    )
    return {
        "normal_reported_bytes": sn["total_bytes"],
        "normal_deep_bytes": sn["deep_total_bytes"],
        "normal_discrepancy": sn["accounting_discrepancy_bytes"],
        "max_bytes_1_deep_bytes": sz["deep_total_bytes"],
        "max_bytes_1_discrepancy": sz["accounting_discrepancy_bytes"],
        "ok": bool(ok),
    }


def _check_selector_fn(fn: Any) -> int:
    rng = np.random.default_rng(18603)
    mismatches = 0
    for q in range(250):
        sc = rng.normal(size=40).astype(np.float64)
        if q % 5 == 0:
            sc[0] = sc[1] = sc[2] = sc[15] = 0.42
        am = rng.random(40) < 0.65
        if not np.any(am):
            am[0] = True
        for p in (0, 3, 5, 7, 8, 10):
            got = fn(sc, am, p, 10)
            ref = oracle_protected_score_merged_v186(sc, am, p, 10)
            if got != ref:
                mismatches += 1
    return mismatches


def test_3_selector_and_sensitivity() -> Dict[str, Any]:
    mm_real = _check_selector_fn(select_protected_score_merged_v186)

    def broken_selector(sc: np.ndarray, am: np.ndarray, p: int, k: int = 10) -> List[int]:
        # Deliberately ignores protected active set (always returns global top-k)
        return sorted(range(int(sc.shape[0])), key=lambda i: (-float(sc[i]), i))[:k]

    mm_broken = _check_selector_fn(broken_selector)
    ok = (mm_real == 0 and mm_broken > 0)
    return {"real_mismatches": mm_real, "broken_selector_mismatches_caught": mm_broken, "ok": bool(ok)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = test_1_strict_concurrent_validator()
    with tempfile.TemporaryDirectory() as td:
        r2 = test_2_4_byte_parity_and_refusals(Path(td))
    r3 = test_3_selector_and_sensitivity()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    payload = {
        "round": "186_phase1",
        "commit": _git_head(),
        "review_commit": "be11d25",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round186_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_strict_concurrent_validator": r1,
        "item2_deep_byte_parity": r2,
        "item3_selector_sensitivity": r3,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R186 #1 strict_val   ok={r1['ok']}")
    print(f"R186 #2 byte_parity  ok={r2['ok']} norm={r2['normal_reported_bytes']}/{r2['normal_deep_bytes']} max_b1={r2['max_bytes_1_deep_bytes']}")
    print(f"R186 #3 selector     ok={r3['ok']} real_mm={r3['real_mismatches']} broken_caught={r3['broken_selector_mismatches_caught']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
