#!/usr/bin/env python3
"""
research_round227_phaseA.py — Round 227 Phase A verification of ALL 5 P0
critical correctness fixes against frozen `round227_worker.py`:
  - #1 Empty, active-only, dormant-only & sparse memberships (0,1,3,7,9,10 docs)
  - #2 Fail-closed authority validation (missing `row_eligibility` / `channel_membership`)
  - #3 Deterministic global-ID tie resolution (`[0, 1, 64, 65]`, NOT `[64, 65, 0, 1]`)
  - #4 Truthful outcome classification (`unchanged` | `committed` | `indeterminate`)
  - #5 Independent response-oracle reconstruction (`validate_response_oracle_v227`)

Writes runs_v3/research_round227_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round227_worker import (
    AuthBoundCompactCacheV227,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v227,
    update_eligibility_atomic_v166,
    validate_response_oracle_v227,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round227_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_item1_empty_and_sparse() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV227()
    results = {}
    all_ok = True
    configs = [
        ("empty_0", set(), set(), 0),
        ("active_1", {0}, set(), 1),
        ("dormant_3", set(), {0, 1, 2}, 3),
        ("sparse_7", {0, 1, 2, 3}, {4, 5, 6}, 7),
        ("sparse_9", {0, 1, 2, 3, 4, 5}, {6, 7, 8}, 9),
        ("sparse_10", {0, 1, 2, 3, 4, 5, 6}, {7, 8, 9}, 10),
    ]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "em", "st-em", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        mv = 0
        for label, act_s, dor_s, exp_n in configs:
            mv += 1
            publish_membership_snapshot_v179(a[1], "st-em", "S", mv, act_s, dor_s)
            resp = cache.query_single_lock_snapshot_v227(a[3], a[1], qv, "S", 7, 3, "st-em", 1, mv, expected_ckpt_sha256=r0["ckpt_sha256"])
            ok = (resp.get("reason") is None) and (len(resp["comb"]) == exp_n)
            results[label] = {"ok": ok, "n_comb": len(resp["comb"]), "expected": exp_n}
            all_ok = all_ok and ok
    return {"ok": all_ok, "cases": results}


def _test_item2_fail_closed_authority() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV227()
    out = {}
    all_ok = True
    for drop_tbl in ("row_eligibility", "channel_membership"):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), "au", "st-au", origin=0.0, n_facts=16)
            r0 = unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
            assert r0["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], "st-au", "S", 1, {0, 1}, {2, 3})
            c = sqlite3.connect(str(a[1]))
            c.execute(f"DROP TABLE {drop_tbl}")
            c.commit(); c.close()
            resp = cache.query_single_lock_snapshot_v227(a[3], a[1], qv, "S", 7, 3, "st-au", 1, 1)
            ok = (resp.get("reason") == "missing_authority_metadata") and (resp.get("comb") == [])
            out[drop_tbl] = {"ok": ok, "reason": resp.get("reason")}
            all_ok = all_ok and ok
    return {"ok": all_ok, "cases": out}


def _test_item3_global_id_ties() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV227()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "tie", "st-tie", origin=0.0, n_facts=70)
        # All facts have identical zero vectors -> exact tie across {0, 1, 64, 65}!
        r0 = unified_staged_worker_v227(*a, "S", "p0", 10, 1, 0, z0, 0.05 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-tie", "S", 1, {0, 1}, {64, 65})
        resp = cache.query_single_lock_snapshot_v227(a[3], a[1], qv, "S", 2, 2, "st-tie", 1, 1, expected_ckpt_sha256=r0["ckpt_sha256"])
        expected = [0, 1, 64, 65]
        ok = (resp.get("reason") is None) and (resp["comb"] == expected)
        return {"ok": ok, "comb": resp.get("comb"), "expected": expected}


def _test_item4_truthful_outcomes() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "oc", "st-oc", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v227(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        hold = threading.Event(); rel = threading.Event()
        def _holder() -> None:
            with cross_process_and_local_lock_deadline_v206(Path(a[3]), deadline=time.monotonic() + 5.0, budget_ms=5000.0):
                hold.set(); rel.wait(timeout=2.0)
        th = threading.Thread(target=_holder); th.start()
        assert hold.wait(timeout=2.0)
        try:
            r_to = unified_staged_worker_v227(*a, "S", "p1", 2, 2, 1, z0, 0.1 * z0, X, Y, ids, ckpt_version=2, lock_timeout_s=0.05)
        finally:
            rel.set(); th.join(timeout=2.0)
        ok = (r0.get("outcome") == "committed" and r0.get("mutated") is True) and (r_to.get("outcome") == "unchanged" and r_to.get("mutated") is False)
        return {"ok": ok, "r0_outcome": r0.get("outcome"), "r_to_outcome": r_to.get("outcome"), "r_to_mutated": r_to.get("mutated")}


def _test_item5_oracle_v227() -> Dict[str, Any]:
    sha = "a" * 64
    good = {"actual_store_id": "sA", "inner_store_id": "sA", "ckpt_sha256": sha, "act": [0, 1], "dor": [64, 65], "comb": [0, 1, 64, 65], "gen": 1, "auth_rev": 1, "mv": 1, "revs": [0, 0, 0, 0], "reason": None}
    c_ok = validate_response_oracle_v227(good, "sA", 1, 1, expected_ckpt_sha256=sha, expected_comb=[0, 1, 64, 65], expected_revs=[0, 0, 0, 0])
    c_bad_sha = validate_response_oracle_v227(good, "sA", 1, 1, expected_ckpt_sha256="b" * 64)
    c_bad_order = validate_response_oracle_v227({**good, "comb": [64, 65, 0, 1]}, "sA", 1, 1, expected_comb=[0, 1, 64, 65])
    c_bad_revs = validate_response_oracle_v227({**good, "revs": [1, 0, 0, 0]}, "sA", 1, 1, expected_revs=[0, 0, 0, 0])
    ok = c_ok["ok"] and (not c_bad_sha["ok"]) and (not c_bad_order["ok"]) and (not c_bad_revs["ok"])
    return {"ok": ok, "bad_sha": c_bad_sha.get("reason"), "bad_order": c_bad_order.get("reason"), "bad_revs": c_bad_revs.get("reason")}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = _test_item1_empty_and_sparse()
    r2 = _test_item2_fail_closed_authority()
    r3 = _test_item3_global_id_ties()
    r4 = _test_item4_truthful_outcomes()
    r5 = _test_item5_oracle_v227()
    all_ok = all(r["ok"] for r in (r1, r2, r3, r4, r5))
    payload: Dict[str, Any] = {
        "round": "227_phaseA",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round227_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_empty_and_sparse": r1,
        "item2_fail_closed_authority": r2,
        "item3_global_id_ties": r3,
        "item4_truthful_outcomes": r4,
        "item5_oracle_v227": r5,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R227 PhaseA ok={all_ok} #1={r1['ok']} #2={r2['ok']} #3={r3['ok']} #4={r4['ok']} #5={r5['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
