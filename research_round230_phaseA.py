#!/usr/bin/env python3
"""
research_round230_phaseA.py — Round 230 Phase A verification of ALL 5 P0
critical fixes from independent Windows review b23edc5 against frozen
`round230_worker.py`:
  - #1/#2/#3 ALL 4 reproduced Windows validator controls (swapped channels,
       overlapping channels, float IDs, boolean revisions) + independent positive
       with NO expected values copied from the response!
  - #4 Single-transaction outcome reconciliation (`p1` pending vs `other` unchanged).
  - #5 Persisted `channel_membership.digest` verification (tampered digest
       refused closed; valid empty membership preserved).

Writes runs_v3/research_round230_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round225_worker import record_op_generation_binding_v223
from round230_worker import (
    AuthBoundCompactCacheV230,
    publish_membership_snapshot_v179,
    unified_staged_worker_v230,
    update_eligibility_atomic_v166,
    validate_response_oracle_v230,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round230_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_items_1_2_3_validator_controls() -> Dict[str, Any]:
    sha = "a" * 64
    exp_act = [0, 1, 2, 3, 4, 5, 6]
    exp_dor = [12, 13, 14]
    exp_comb = [2, 0, 1, 3, 4, 5, 6, 12, 13, 14]
    exp_revs = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    good = {
        "actual_store_id": "sA", "inner_store_id": "sA", "ckpt_sha256": sha,
        "act": list(exp_act), "dor": list(exp_dor), "comb": list(exp_comb),
        "gen": 1, "auth_rev": 1, "mv": 1, "revs": list(exp_revs), "reason": None,
    }
    kw = dict(
        expected_store_id="sA", expected_gen=1, expected_mv=1, expected_auth_rev=1,
        expected_ckpt_sha256=sha, expected_comb=exp_comb, expected_revs=exp_revs,
        expected_act=exp_act, expected_dor=exp_dor,
    )
    c_pos = validate_response_oracle_v230(good, **kw)
    c_swap = validate_response_oracle_v230({**good, "act": list(exp_dor), "dor": list(exp_act)}, **kw)
    c_ovlp = validate_response_oracle_v230({**good, "dor": [0, 13, 14]}, **kw)
    c_flt = validate_response_oracle_v230({**good, "act": [0.0, 1, 2, 3, 4, 5, 6]}, **kw)
    c_bool = validate_response_oracle_v230({**good, "revs": [True, 0, 0, 0, 0, 0, 0, 0, 0, 0]}, **kw)
    ok = c_pos["ok"] and all(not c["ok"] for c in (c_swap, c_ovlp, c_flt, c_bool))
    return {
        "ok": ok,
        "positive": c_pos,
        "swapped": c_swap,
        "overlap": c_ovlp,
        "float_ids": c_flt,
        "bool_revs": c_bool,
    }


def _test_item4_outcome_reconciliation() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "o4", "st-o4", origin=0.0, n_facts=16)
        assert unified_staged_worker_v230(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
        assert record_op_generation_binding_v223(a[1], "p1", "s_p1", 2, "e" * 64, "st-o4", "S", 1)["ok"]
        c = sqlite3.connect(str(a[1]))
        c.execute("INSERT INTO pending_ckpt_intents (op_id, next_ver, next_sha) VALUES ('p1', 2, ?)", ("e" * 64,))
        c.commit(); c.close()
        r_other = unified_staged_worker_v230(*a, "S", "other", 3, 1, 0, z0, 0.20 * z0, X, Y, ids, ckpt_version=2)
        ok = (
            r_other.get("ok") is False
            and r_other.get("reason") == "immutable_generation_binding_conflict"
            and r_other.get("mutated") is False
            and r_other.get("outcome") == "unchanged"
        )
        return {"ok": ok, "other_outcome": r_other.get("outcome"), "other_mutated": r_other.get("mutated")}


def _test_item5_membership_digest() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV230()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "md", "st-md", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v230(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-md", "S", 1, set(), set())
        r_empty = cache.query_single_lock_snapshot_v230(a[3], a[1], qv, "S", 7, 3, "st-md", 1, 1)
        empty_ok = (r_empty.get("reason") is None) and (r_empty["comb"] == [])

        publish_membership_snapshot_v179(a[1], "st-md", "S", 2, {0, 1, 2}, {3, 4})
        c = sqlite3.connect(str(a[1]))
        c.execute("UPDATE channel_membership SET digest='0000bad' WHERE membership_ver=2")
        c.commit(); c.close()
        r_bad = cache.query_single_lock_snapshot_v230(a[3], a[1], qv, "S", 7, 3, "st-md", 1, 2)
        bad_ok = (r_bad.get("reason") == "membership_digest_mismatch") and (r_bad.get("comb") == [])
        return {"ok": empty_ok and bad_ok, "empty_ok": empty_ok, "tampered_reason": r_bad.get("reason")}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r123 = _test_items_1_2_3_validator_controls()
    r4 = _test_item4_outcome_reconciliation()
    r5 = _test_item5_membership_digest()
    all_ok = r123["ok"] and r4["ok"] and r5["ok"]
    payload: Dict[str, Any] = {
        "round": "230_phaseA",
        "commit": _git_head(),
        "review_commit": "b23edc5",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round230_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_1_2_3_validator_controls": r123,
        "item4_outcome_reconciliation": r4,
        "item5_membership_digest": r5,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R230 PhaseA ok={all_ok} #1/#2/#3={r123['ok']} #4={r4['ok']} #5={r5['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
