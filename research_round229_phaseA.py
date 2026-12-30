#!/usr/bin/env python3
"""
research_round229_phaseA.py — Round 229 Phase A verification of ALL 5 P0
critical fixes from independent Windows review cf36a5a against frozen
`round229_worker.py`:
  - #1 Permanent idempotency regression matrix (changed fact/payload/rev/replay)
  - #2 Exact Windows `p1` vs `other` pending-operation ownership reproduction
       (`p1` pending -> unrelated `other` MUST return mutated=False, outcome="unchanged")
  - #3 Strict mandatory oracle `validate_response_oracle_v229`
  - #4 Complete membership integrity (incl. malformed JSON)
  - #5 Exact protected global-fill across ALL 4 Windows controls +
       10,000/10,000 randomized full-pool FP64 reference comparisons!

Writes runs_v3/research_round229_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round225_worker import record_op_generation_binding_v223
from round229_worker import (
    AuthBoundCompactCacheV229,
    _select_global_id_tiesafe_v227,
    publish_membership_snapshot_v179,
    unified_staged_worker_v229,
    update_eligibility_atomic_v166,
    validate_response_oracle_v229,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round229_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ref_protected(scores: np.ndarray, act: List[int], dor: List[int], p: int, k: int = 10) -> List[int]:
    a_s = sorted(act, key=lambda g: (-float(scores[g]), int(g)))
    a_p = a_s[: min(len(a_s), max(0, p), k)]
    a_p_set = set(a_p)
    rem = sorted(set(act) | set(dor) - a_p_set, key=lambda g: (-float(scores[g]), int(g)))
    rem = [g for g in rem if g not in a_p_set]
    out = a_p + rem[: max(0, k - len(a_p))]
    out.sort(key=lambda g: (-float(scores[g]), int(g)))
    return out


def _test_item1_idempotency_matrix() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "im", "st-im", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v229(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        r_fact = unified_staged_worker_v229(*a, "S", "p0", 3, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=2)
        r_pay = unified_staged_worker_v229(*a, "S", "p0", 2, 1, 0, z0, 0.99 * z0, X, Y, ids, ckpt_version=2)
        r_rev = unified_staged_worker_v229(*a, "S", "p0", 2, 2, 1, z0, 0.35 * z0, X, Y, ids, ckpt_version=2)
        r_rep = unified_staged_worker_v229(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        ok = (
            r0["ok"]
            and all((not r["ok"] and r["reason"] == "idempotency_conflict" and r["mutated"] is False and r["outcome"] == "unchanged") for r in (r_fact, r_pay, r_rev))
            and (r_rep["ok"] and r_rep.get("idempotent_replay") is True)
        )
        return {"ok": ok}


def _test_item2_p1_vs_other() -> Dict[str, Any]:
    """Exact Windows reproduction from review cf36a5a."""
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "po", "st-po", origin=0.0, n_facts=16)
        assert unified_staged_worker_v229(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
        # Bind p1 at gen 2 and insert pending_ckpt_intents for p1 (simulating p1 in flight)
        assert record_op_generation_binding_v223(a[1], "p1", "s_p1", 2, "e" * 64, "st-po", "S", 1)["ok"]
        c = sqlite3.connect(str(a[1]))
        c.execute("INSERT INTO pending_ckpt_intents (op_id, next_ver, next_sha) VALUES ('p1', 2, ?)", ("e" * 64,))
        c.commit(); c.close()

        # Unrelated operation `other` attempts gen 2 -> MUST be unchanged, NOT pending!
        r_other = unified_staged_worker_v229(*a, "S", "other", 3, 1, 0, z0, 0.20 * z0, X, Y, ids, ckpt_version=2)
        ok = (
            r_other.get("ok") is False
            and r_other.get("reason") == "immutable_generation_binding_conflict"
            and r_other.get("mutated") is False
            and r_other.get("outcome") == "unchanged"
        )
        return {
            "ok": ok,
            "other_reason": r_other.get("reason"),
            "other_mutated": r_other.get("mutated"),
            "other_outcome": r_other.get("outcome"),
        }


def _test_item4_malformed_membership() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV229()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "mf", "st-mf", origin=0.0, n_facts=16)
        assert unified_staged_worker_v229(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-mf", "S", 1, set(), set())
        c = sqlite3.connect(str(a[1]))
        c.execute("UPDATE channel_membership SET active_json='not_json' WHERE membership_ver=1")
        c.commit(); c.close()
        r = cache.query_single_lock_snapshot_v229(a[3], a[1], qv, "S", 7, 3, "st-mf", 1, 1)
        ok = (r.get("reason") == "invalid_membership_schema") and (r.get("comb") == [])
        return {"ok": ok, "reason": r.get("reason")}


def _test_item5_live_protected_and_10k() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV229()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "pr", "st-pr", origin=0.0, n_facts=24)
        r0 = unified_staged_worker_v229(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")

        # Empty dormant channel with 12 active docs (k_act=7, k_dor=3 -> k_total=10!)
        publish_membership_snapshot_v179(a[1], "st-pr", "S", 1, set(range(12)), set())
        r_fq = cache.query_single_lock_snapshot_v229(a[3], a[1], qv, "S", 7, 3, "st-pr", 1, 1, policy="fixed_quota")
        r_p7 = cache.query_single_lock_snapshot_v229(a[3], a[1], qv, "S", 7, 3, "st-pr", 1, 1, policy="protected", p_protect=7)
        r_p9 = cache.query_single_lock_snapshot_v229(a[3], a[1], qv, "S", 7, 3, "st-pr", 1, 1, policy="protected", p_protect=9)
        empty_dor_ok = (len(r_fq["comb"]) == 7) and (len(r_p7["comb"]) == 10) and (len(r_p9["comb"]) == 10)

        # Populated channels: compare live v229 against independent full-pool FP64 ref
        publish_membership_snapshot_v179(a[1], "st-pr", "S", 2, set(range(12)), set(range(12, 24)))
        with np.load(str(a[3])) as npz:
            sc_vec = np.asarray(npz["Y"], dtype=np.float64) @ qv.astype(np.float64)
        pop_ok = True
        for pv in (7, 9):
            rl = cache.query_single_lock_snapshot_v229(a[3], a[1], qv, "S", 7, 3, "st-pr", 1, 2, policy="protected", p_protect=pv)
            ref = _ref_protected(sc_vec, list(range(12)), list(range(12, 24)), pv, 10)
            pop_ok = pop_ok and (rl["comb"] == ref)
            # #3 Strict mandatory oracle check
            orc = validate_response_oracle_v229(rl, "st-pr", 1, 2, expected_auth_rev=rl["auth_rev"], expected_ckpt_sha256=r0["ckpt_sha256"], expected_comb=ref, expected_revs=rl["revs"])
            pop_ok = pop_ok and bool(orc["ok"])

    # 10,000 randomized full-pool FP64 comparisons across p=0..10, empty/sparse, ties
    rng = np.random.default_rng(22905)
    mm = 0
    for t in range(10_000):
        n = int(rng.integers(5, 30))
        sc = rng.standard_normal(n).astype(np.float64)
        if t % 5 == 0:
            sc = np.round(sc, 1)  # force exact ties!
        n_a = int(rng.integers(0, n + 1))
        perm = rng.permutation(n).tolist()
        act = perm[:n_a]; dor = perm[n_a:]
        p = int(t % 11)
        pool_a = sorted(act, key=lambda g: (-float(sc[g]), int(g)))[:10]
        pool_d = sorted(dor, key=lambda g: (-float(sc[g]), int(g)))[:10]
        got = _select_global_id_tiesafe_v227(sc, pool_a, pool_d, p, 10)
        ref = _ref_protected(sc, act, dor, p, 10)
        if got != ref:
            mm += 1

    ok = empty_dor_ok and pop_ok and (mm == 0)
    return {
        "ok": ok,
        "empty_dor_fq_len": len(r_fq["comb"]),
        "empty_dor_p7_len": len(r_p7["comb"]),
        "empty_dor_p9_len": len(r_p9["comb"]),
        "populated_exact_and_oracle_ok": pop_ok,
        "randomized_10k_mismatches": mm,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = _test_item1_idempotency_matrix()
    r2 = _test_item2_p1_vs_other()
    r4 = _test_item4_malformed_membership()
    r5 = _test_item5_live_protected_and_10k()
    all_ok = r1["ok"] and r2["ok"] and r4["ok"] and r5["ok"]
    payload: Dict[str, Any] = {
        "round": "229_phaseA",
        "commit": _git_head(),
        "review_commit": "cf36a5a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round229_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_idempotency_matrix": r1,
        "item2_p1_vs_other": r2,
        "item4_malformed_membership": r4,
        "item5_live_protected_and_10k": r5,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R229 PhaseA ok={all_ok} #1={r1['ok']} #2={r2['ok']} #4={r4['ok']} #5={r5['ok']} (mm={r5['randomized_10k_mismatches']}/10000) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
