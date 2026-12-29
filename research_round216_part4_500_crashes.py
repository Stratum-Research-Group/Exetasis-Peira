#!/usr/bin/env python3
"""
research_round216_part4_500_crashes.py — Round 216 Part 4 (#10):
  500 genuine interrupted-publication & recovery trials (100 independent seeds
  x 5 boundaries) against FROZEN `round216_worker.py` (review baseline 146c86a):
    - after_mem_replace
    - before_ckpt_replace
    - before_ckpt_meta
    - after_idx_save
    - after_journal
  Every trial runs:
    1. Seed real reference proposal row matching uninterrupted execution.
    2. Simulate interrupted durable state against real SQLite `pub.db`.
    3. Pre-recovery visibility check when `pending_ckpt_intents` is non-empty.
    4. Recovery call #1, retry if `requires_retry=True`, recovery call #2
       (must be `idempotent_noop=True, mutated=False`).
    5. Strict terminal replay over `publications` ordered by `rowid` (no dedup):
       exact `[1, 2]` version sequence, `prev_event_hash` chain, float64
       `value_sha256`, and bit-for-bit `event_hash` parity.
    6. Reconcile `db_ver == meta_ver == 2`, `db_sha == meta_sha == actual_sha`,
       `pending_ckpt_intents == 0`, and post-recovery coherent read schema OK.

Writes runs_v3/research_round216_part4_500_crashes/results.json and MANIFEST.sha256.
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
from round216_worker import (
    AuthBoundCompactCacheV213,
    _file_sha256,
    _op_digest,
    canonical_event_record_v216,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v216,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round216_part4_500_crashes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _strict_terminal_replay(pub_p: Path, session_id: str) -> Dict[str, Any]:
    pconn = sqlite3.connect(str(pub_p))
    try:
        rows = pconn.execute(
            "SELECT version, record_json FROM publications "
            "WHERE session_id=? ORDER BY rowid ASC",
            (session_id,),
        ).fetchall()
    finally:
        pconn.close()

    versions: List[int] = []
    prev_eh = "GENESIS"
    for ver, rec_json in rows:
        versions.append(int(ver))
        rec = json.loads(rec_json)
        if int(rec.get("ver", -1)) != int(ver) or rec.get("prev_event_hash") != prev_eh:
            return {"ok": False, "versions": versions, "error": "chain_mismatch"}
        rebuilt = canonical_event_record_v216(
            prop_id=rec["prop_id"],
            session_id=rec["session_id"],
            fact_id=rec["fact_id"],
            prev_rev=rec["prev_rev"],
            next_rev=rec["next_rev"],
            ver=rec["ver"],
            payload_hash=rec["payload_hash"],
            target_val=rec["committed_value"],
            prev_event_hash=rec["prev_event_hash"],
        )
        if rebuilt["value_sha256"] != rec.get("value_sha256") or rebuilt["event_hash"] != rec.get("event_hash"):
            return {"ok": False, "versions": versions, "error": "hash_mismatch"}
        prev_eh = rec.get("event_hash", "")
    ok = (versions == [1, 2])
    return {"ok": ok, "versions": versions, "error": None if ok else f"bad_versions:{versions}"}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV213()
    n_seeds = 100
    boundaries = (
        "after_mem_replace",
        "before_ckpt_replace",
        "before_ckpt_meta",
        "after_idx_save",
        "after_journal",
    )

    # Build reference proposal row ONCE
    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-216", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*ar, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xr, Yr, ids_r, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*ar, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xr, Yr, ids_r, ckpt_version=2)["ok"]
        rconn = sqlite3.connect(ar[1])
        prow_ref = rconn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep "
            "FROM proposals WHERE prop_id='p_v2'"
        ).fetchone()
        rconn.close()

    per_boundary: Dict[str, Any] = {}
    total_trials = 0
    total_passed = 0
    failures: List[Dict[str, Any]] = []

    for bname in boundaries:
        b_pass = 0
        b_replay_ok = 0
        b_pre_blocked = 0
        for seed in range(n_seeds):
            total_trials += 1
            with tempfile.TemporaryDirectory() as td:
                a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"s{seed}", "store-216", origin=0.0, n_facts=n_facts)
                assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
                update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
                publish_membership_snapshot_v179(a[1], "store-216", "S", 1, set(range(32)), set(range(32, n_facts)))

                op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
                orig_sha = _op_digest(op_args, {})
                ck_p = Path(a[3])
                pub_p = Path(a[2])
                sha_v1 = _file_sha256(ck_p)

                conn = sqlite3.connect(a[1])
                conn.execute(
                    "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
                    "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
                    prow_ref,
                )
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
                if bname in ("before_ckpt_meta", "after_idx_save"):
                    conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (sha_v1,))
                elif bname == "after_journal":
                    Path(str(ck_p) + ".meta.json").write_text(
                        json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_v1, "store_id": "store-216", "session_id": "S"}),
                        encoding="utf-8",
                    )
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_v1,))
                conn.commit()
                conn.close()

                pre_ok = True
                if bname in ("before_ckpt_meta", "after_idx_save"):
                    r_pre = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-216", 2, 1)
                    pre_ok = (r_pre.get("reason") == "incomplete_publication_pending_intent")
                    if pre_ok:
                        b_pre_blocked += 1

                rec1 = recover_and_reconcile_v216(a[1], a[3], journal_p=pub_p)
                retried_ok = True
                if rec1.get("requires_retry"):
                    retried_ok = bool(unified_staged_worker_v214(*op_args, ckpt_version=2).get("ok"))
                rec2 = recover_and_reconcile_v216(a[1], a[3], journal_p=pub_p)

                replay = _strict_terminal_replay(pub_p, "S")
                if replay["ok"]:
                    b_replay_ok += 1

                conn = sqlite3.connect(a[1])
                db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
                db_sha = str(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()[0])
                intents_left = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
                conn.close()
                meta = json.loads(Path(str(ck_p) + ".meta.json").read_text(encoding="utf-8"))
                actual_sha = _file_sha256(ck_p)
                r_post = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-216", 2, 1)
                schema_ok = bool(validate_response_schema_v212(r_post)["ok"])

                ok = (
                    pre_ok
                    and bool(rec1.get("ok"))
                    and bool(rec2.get("ok"))
                    and bool(rec2.get("idempotent_noop"))
                    and rec2.get("mutated") is False
                    and retried_ok
                    and replay["ok"]
                    and db_ver == 2
                    and int(meta["ckpt_version"]) == 2
                    and db_sha == meta["ckpt_sha256"] == actual_sha
                    and intents_left == 0
                    and r_post.get("reason") is None
                    and schema_ok
                )
                if ok:
                    b_pass += 1
                    total_passed += 1
                elif len(failures) < 10:
                    failures.append({"boundary": bname, "seed": seed, "replay": replay, "pre_ok": pre_ok, "db_ver": db_ver, "intents_left": intents_left})

        per_boundary[bname] = {
            "trials": n_seeds,
            "passed": b_pass,
            "strict_replay_ok": b_replay_ok,
            "pre_recovery_blocked": b_pre_blocked if bname in ("before_ckpt_meta", "after_idx_save") else None,
        }

    all_ok = (total_passed == total_trials == 500)
    payload: Dict[str, Any] = {
        "round": "216_part4_500_crashes",
        "commit": _git_head(),
        "review_commit": "146c86a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round216_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_trials": total_trials,
        "total_passed": total_passed,
        "per_boundary": per_boundary,
        "failures": failures,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R216p4 ok={all_ok} passed={total_passed}/{total_trials} elapsed={payload['elapsed_s']}s worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
