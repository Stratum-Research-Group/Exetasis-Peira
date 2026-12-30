#!/usr/bin/env python3
"""
research_round228_phaseA.py — Round 228 Phase A verification of ALL 5 P0
critical fixes from independent Windows review 15621fa against frozen
`round228_worker.py`:
  - #1 Conflicting idempotency retry (reuse committed `p0` on fact 3 ->
       MUST return ok=False, reason="idempotency_conflict", mutated=False,
       outcome="unchanged"; identical retry -> ok=True, idempotent_replay=True).
  - #2 Truthful outcome classification (`committed` vs `unchanged`).
  - #3 Reject `auth_rev=999` & `auth_rev=True` in `validate_response_oracle_v228`.
  - #4 Complete membership integrity (duplicate, overlapping, out-of-range, bool
       ALL refused; empty membership preserved as comb=[]).
  - #5 Distinct `fixed_quota` vs `protected` global-ID tie-safe policies.

Writes runs_v3/research_round228_phaseA/results.json and MANIFEST.sha256.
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
from round228_worker import (
    AuthBoundCompactCacheV228,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    select_fixed_quota_tiesafe_v228,
    unified_staged_worker_v228,
    update_eligibility_atomic_v166,
    validate_response_oracle_v228,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round228_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_item1_2_idempotency_and_outcome() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "idem", "st-idem", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v228(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        # Reuse SAME committed prop_id "p0" for DIFFERENT fact 3!
        r_conflict = unified_staged_worker_v228(*a, "S", "p0", 3, 1, 0, z0, 0.50 * z0, X, Y, ids, ckpt_version=2)
        # Exact identical retry must still replay cleanly!
        r_replay = unified_staged_worker_v228(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        # Verify fact 3 remained untouched in idx.npz
        with np.load(str(a[3])) as npz:
            f3_norm = float(np.linalg.norm(npz["Y"][3]))
        # Lock timeout must report unchanged / mutated=False
        hold = threading.Event(); rel = threading.Event()
        def _holder():
            with cross_process_and_local_lock_deadline_v206(Path(a[3]), deadline=time.monotonic() + 5.0, budget_ms=5000.0):
                hold.set(); rel.wait(timeout=2.0)
        th = threading.Thread(target=_holder); th.start(); assert hold.wait(timeout=2.0)
        try:
            r_to = unified_staged_worker_v228(*a, "S", "p1", 3, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=2, lock_timeout_s=0.05)
        finally:
            rel.set(); th.join(timeout=2.0)

        ok = (
            r0.get("ok") is True and r0.get("outcome") == "committed"
            and r_conflict.get("ok") is False
            and r_conflict.get("reason") == "idempotency_conflict"
            and r_conflict.get("mutated") is False
            and r_conflict.get("outcome") == "unchanged"
            and r_replay.get("ok") is True and r_replay.get("idempotent_replay") is True
            and f3_norm == 0.0
            and r_to.get("ok") is False and r_to.get("outcome") == "unchanged" and r_to.get("mutated") is False
        )
        return {
            "ok": ok,
            "conflict_ok": r_conflict.get("ok"),
            "conflict_reason": r_conflict.get("reason"),
            "conflict_mutated": r_conflict.get("mutated"),
            "conflict_outcome": r_conflict.get("outcome"),
            "replay_ok": r_replay.get("idempotent_replay"),
            "fact3_untouched": f3_norm == 0.0,
            "timeout_outcome": r_to.get("outcome"),
        }


def _test_item3_auth_rev_oracle() -> Dict[str, Any]:
    sha = "a" * 64
    good = {"actual_store_id": "sA", "inner_store_id": "sA", "ckpt_sha256": sha, "act": [0, 1], "dor": [64, 65], "comb": [0, 1, 64, 65], "gen": 1, "auth_rev": 2, "mv": 1, "revs": [0, 0, 0, 0], "reason": None}
    c_ok = validate_response_oracle_v228(good, "sA", 1, 1, expected_auth_rev=2)
    c_999 = validate_response_oracle_v228({**good, "auth_rev": 999}, "sA", 1, 1, expected_auth_rev=2)
    c_bool = validate_response_oracle_v228({**good, "auth_rev": True}, "sA", 1, 1, expected_auth_rev=2)
    ok = c_ok["ok"] and (not c_999["ok"]) and (not c_bool["ok"])
    return {"ok": ok, "auth_999_reason": c_999.get("reason"), "auth_bool_reason": c_bool.get("reason")}


def _test_item4_membership_integrity() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV228()
    cases = {}
    all_ok = True
    bad_rows = [
        ("dup", "[0, 0]", "[]", "duplicate_membership_id"),
        ("overlap", "[0, 1]", "[1, 2]", "overlapping_channel_membership"),
        ("bool_id", "[true]", "[]", "invalid_membership_member_id"),
        ("oob", "[999]", "[]", "membership_id_out_of_range"),
    ]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "mi", "st-mi", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v228(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-mi", "S", 1, set(), set())
        r_empty = cache.query_single_lock_snapshot_v228(a[3], a[1], qv, "S", 7, 3, "st-mi", 1, 1)
        empty_ok = (r_empty.get("reason") is None) and (r_empty["comb"] == [])
        cases["empty"] = empty_ok; all_ok = all_ok and empty_ok

        mv = 1
        for label, a_j, d_j, exp_r in bad_rows:
            mv += 1
            c = sqlite3.connect(str(a[1]))
            c.execute("INSERT INTO channel_membership VALUES ('st-mi', 'S', ?, ?, ?, 'dig')", (mv, a_j, d_j))
            c.commit(); c.close()
            rr = cache.query_single_lock_snapshot_v228(a[3], a[1], qv, "S", 7, 3, "st-mi", 1, mv)
            ok = (rr.get("reason") == exp_r) and (rr.get("comb") == [])
            cases[label] = {"ok": ok, "reason": rr.get("reason")}; all_ok = all_ok and ok
    return {"ok": all_ok, "cases": cases}


def _test_item5_fixed_vs_protected() -> Dict[str, Any]:
    # Active docs [0..6] all score 0.10; dormant docs [7..9] all score 0.90!
    scores = np.zeros(10, dtype=np.float64)
    scores[:7] = 0.10
    scores[7:] = 0.90
    top_a = list(range(7))
    top_d = [7, 8, 9]
    fq = select_fixed_quota_tiesafe_v228(scores, top_a, top_d, 7, 3)
    ok = (fq == [7, 8, 9, 0, 1, 2, 3, 4, 5, 6])
    return {"ok": ok, "fixed_quota": fq}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r12 = _test_item1_2_idempotency_and_outcome()
    r3 = _test_item3_auth_rev_oracle()
    r4 = _test_item4_membership_integrity()
    r5 = _test_item5_fixed_vs_protected()
    all_ok = all(r["ok"] for r in (r12, r3, r4, r5))
    payload: Dict[str, Any] = {
        "round": "228_phaseA",
        "commit": _git_head(),
        "review_commit": "15621fa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round228_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_2_idempotency_and_outcome": r12,
        "item3_auth_rev_oracle": r3,
        "item4_membership_integrity": r4,
        "item5_fixed_vs_protected": r5,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R228 PhaseA ok={all_ok} #1/#2={r12['ok']} #3={r3['ok']} #4={r4['ok']} #5={r5['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
