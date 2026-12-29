#!/usr/bin/env python3
"""
research_round216_part3_recovery_matrix.py — Round 216 Part 3 (#1, #3, #4, #7, #8, #9):
  Exercises FROZEN `round216_worker.py` (review baseline 146c86a) on:
    - #1 Five-boundary strict terminal replay (no dedup, full event_hash &
         value_sha256 chain parity across all 5 boundaries).
    - #3 Complete journal continuity & existing-event validation negative
         controls (duplicate version, conflicting idempotency_key at target
         version, non-SQLite journal, missing journal_p).
    - #4 Independent fact-revision vs checkpoint-generation tracking
         (fact_id=3 rev 0->1 at ckpt_version=3).
    - #7 Checkpoint & committed-value consistency (unrelated corruption
         rejected with mutated=False, both with and without pending intent).
    - #8 Intact predecessor classification (after_mem_replace: ckpt=1,
         proposal target_rev=2 -> predecessor_intact=True, requires_retry=True,
         mutated=False, journal=[1]).
    - #9 Pre-recovery publication visibility (read refused with
         incomplete_publication_pending_intent before recovery; served after).

Writes runs_v3/research_round216_part3_recovery/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round216_part3_recovery"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _strict_terminal_replay(pub_p: Path, session_id: str) -> Dict[str, Any]:
    """Replay SQLite journal in rowid order with zero deduplication."""
    pconn = sqlite3.connect(str(pub_p))
    try:
        rows = pconn.execute(
            "SELECT version, idempotency_key, record_json FROM publications "
            "WHERE session_id=? ORDER BY rowid ASC",
            (session_id,),
        ).fetchall()
    finally:
        pconn.close()

    versions: List[int] = []
    prev_eh = "GENESIS"
    errors: List[str] = []
    for idx, (ver, idem_key, rec_json) in enumerate(rows):
        versions.append(int(ver))
        rec = json.loads(rec_json)
        if int(rec.get("ver", -1)) != int(ver):
            errors.append(f"row_{idx}_ver_mismatch:{rec.get('ver')}!={ver}")
        if rec.get("prev_event_hash") != prev_eh:
            errors.append(f"row_{idx}_prev_eh_mismatch")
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
        if rebuilt["value_sha256"] != rec.get("value_sha256"):
            errors.append(f"row_{idx}_value_sha_mismatch")
        if rebuilt["event_hash"] != rec.get("event_hash"):
            errors.append(f"row_{idx}_event_hash_mismatch")
        prev_eh = rec.get("event_hash", "")

    if len(versions) != len(set(versions)):
        errors.append(f"duplicate_versions:{versions}")
    return {"ok": len(errors) == 0, "versions": versions, "errors": errors, "terminal_event_hash": prev_eh}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV213()

    # #1 Five-boundary strict terminal replay (+ #8 intact predecessor + #9 pre-recovery read gate)
    boundaries = (
        "after_mem_replace",
        "before_ckpt_replace",
        "before_ckpt_meta",
        "after_idx_save",
        "after_journal",
    )
    b_results: Dict[str, Any] = {}
    pre_recovery_gate_ok = True
    predecessor_ok = False

    for bname in boundaries:
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r216p3_{bname}", "store-216", origin=0.0, n_facts=n_facts)
            assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], "store-216", "S", 1, set(range(32)), set(range(32, n_facts)))

            op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
            orig_sha = _op_digest(op_args, {})
            ck_p = Path(a[3])
            pub_p = Path(a[2])
            sha_v1 = _file_sha256(ck_p)

            # Seed a REAL reference proposal row matching uninterrupted execution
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

            # #9 Pre-recovery visibility check when pending_ckpt_intents is present
            pre_reason = None
            if bname in ("before_ckpt_meta", "after_idx_save"):
                r_pre = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-216", 2, 1)
                pre_reason = r_pre.get("reason")
                if pre_reason != "incomplete_publication_pending_intent":
                    pre_recovery_gate_ok = False

            rec1 = recover_and_reconcile_v216(a[1], a[3], journal_p=pub_p)
            if bname == "after_mem_replace":
                pconn = sqlite3.connect(str(pub_p))
                j_pre = [int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id='S' ORDER BY rowid ASC").fetchall()]
                pconn.close()
                predecessor_ok = (
                    rec1.get("ok") is True
                    and rec1.get("predecessor_intact") is True
                    and rec1.get("requires_retry") is True
                    and rec1.get("mutated") is False
                    and int(rec1.get("ckpt_version", -1)) == 1
                    and j_pre == [1]
                )

            retried_ok = True
            if rec1.get("requires_retry"):
                rep = unified_staged_worker_v214(*op_args, ckpt_version=2)
                retried_ok = bool(rep.get("ok"))
                rec2 = recover_and_reconcile_v216(a[1], a[3], journal_p=pub_p)
            else:
                rec2 = recover_and_reconcile_v216(a[1], a[3], journal_p=pub_p)

            replay = _strict_terminal_replay(pub_p, "S")
            conn = sqlite3.connect(a[1])
            db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
            db_sha = str(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()[0])
            intents_left = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
            conn.close()
            meta = json.loads(Path(str(ck_p) + ".meta.json").read_text(encoding="utf-8"))
            actual_sha = _file_sha256(ck_p)
            r_post = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-216", 2, 1)
            schema_ok = bool(validate_response_schema_v212(r_post)["ok"])

            b_ok = (
                bool(rec1.get("ok"))
                and bool(rec2.get("ok"))
                and bool(rec2.get("idempotent_noop"))
                and rec2.get("mutated") is False
                and retried_ok
                and replay["ok"]
                and replay["versions"] == [1, 2]
                and db_ver == 2
                and int(meta["ckpt_version"]) == 2
                and db_sha == meta["ckpt_sha256"] == actual_sha
                and intents_left == 0
                and r_post.get("reason") is None
                and schema_ok
            )
            b_results[bname] = {
                "ok": b_ok,
                "replay_ok": replay["ok"],
                "replay_versions": replay["versions"],
                "replay_errors": replay["errors"],
                "pre_recovery_reason": pre_reason,
                "rec1_requires_retry": bool(rec1.get("requires_retry")),
                "rec2_idempotent_noop": bool(rec2.get("idempotent_noop")),
                "db_ver": db_ver,
                "meta_ver": int(meta["ckpt_version"]),
                "intents_left": intents_left,
                "post_read_schema_ok": schema_ok,
            }

    # #3 Journal continuity & existing-event validation negative controls
    j_controls: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r216p3_jctrl", "store-216", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        ck_sha = _file_sha256(Path(a[3]))

        # 3a. Missing journal_p
        r_miss = recover_and_reconcile_v216(a[1], a[3], journal_p=None)
        j_controls["missing_journal"] = {
            "ok": r_miss.get("ok") is False and r_miss.get("reason") == "missing_authoritative_journal" and r_miss.get("mutated") is False,
            "reason": r_miss.get("reason"),
        }

        # 3b. Non-SQLite file
        bad_j = Path(td) / "not_sqlite.json"
        bad_j.write_text("[1, 2]", encoding="utf-8")
        r_nonsql = recover_and_reconcile_v216(a[1], a[3], journal_p=bad_j)
        j_controls["non_sqlite_journal"] = {
            "ok": r_nonsql.get("ok") is False and r_nonsql.get("reason") == "missing_authoritative_journal" and r_nonsql.get("mutated") is False,
            "reason": r_nonsql.get("reason"),
        }

        # 3c. Existing row at target version with different idempotency_key
        pconn = sqlite3.connect(a[2])
        pconn.execute(
            "INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
            "VALUES ('S', 'other_key_v2', 'f2', 2, 1, 2, 'h', '{}')"
        )
        pconn.commit()
        pconn.close()
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (ck_sha,))
        conn.commit()
        conn.close()
        r_conflict = recover_and_reconcile_v216(a[1], a[3], journal_p=a[2])
        conn = sqlite3.connect(a[1])
        db_v_c = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        conn.close()
        meta_v_c = int(json.loads(Path(str(a[3]) + ".meta.json").read_text(encoding="utf-8"))["ckpt_version"])
        j_controls["conflicting_target_version"] = {
            "ok": r_conflict.get("ok") is False and r_conflict.get("reason") == "duplicate_journal_version" and r_conflict.get("mutated") is False and db_v_c == 1 and meta_v_c == 1,
            "reason": r_conflict.get("reason"),
            "db_ver": db_v_c,
            "meta_ver": meta_v_c,
        }

    # #4 Independent fact-revision vs checkpoint-generation tracking
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r216p3_revgen", "store-216", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p1", 2, 2, 1, z0, 0.45 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p2", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a, ckpt_version=3)["ok"]
        pconn = sqlite3.connect(a[2])
        rec2 = json.loads(pconn.execute("SELECT record_json FROM publications WHERE idempotency_key='p2'").fetchone()[0])
        pconn.close()
        replay4 = _strict_terminal_replay(Path(a[2]), "S")
        rev_gen_ok = (
            rec2["fact_id"] == 3
            and rec2["prev_rev"] == 0
            and rec2["next_rev"] == 1
            and rec2["ver"] == 3
            and rec2["next_rev"] != rec2["ver"]
            and replay4["ok"]
            and replay4["versions"] == [1, 2, 3]
        )

    # #7 Unrelated checkpoint corruption rejected without mutation (with and without pending intent)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r216p3_corrupt", "store-216", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        Path(a[3]).write_bytes(b"CORRUPTED_BYTES")
        r_c_nointent = recover_and_reconcile_v216(a[1], a[3], journal_p=a[2])
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", ("a" * 64,))
        conn.commit()
        conn.close()
        r_c_intent = recover_and_reconcile_v216(a[1], a[3], journal_p=a[2])
        corrupt_ok = (
            r_c_nointent.get("ok") is False
            and r_c_nointent.get("reason") == "unrelated_checkpoint_corruption"
            and r_c_nointent.get("mutated") is False
            and r_c_intent.get("ok") is False
            and r_c_intent.get("reason") == "unrelated_checkpoint_corruption"
            and r_c_intent.get("mutated") is False
        )

    all_ok = (
        all(v["ok"] for v in b_results.values())
        and all(v["ok"] for v in j_controls.values())
        and rev_gen_ok
        and corrupt_ok
        and predecessor_ok
        and pre_recovery_gate_ok
    )
    payload: Dict[str, Any] = {
        "round": "216_part3_recovery_matrix",
        "commit": _git_head(),
        "review_commit": "146c86a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round216_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_five_boundary_strict_replay": b_results,
        "item3_journal_controls": j_controls,
        "item4_rev_vs_gen_tracking": {"ok": bool(rev_gen_ok), "fact_id": rec2["fact_id"], "prev_rev": rec2["prev_rev"], "next_rev": rec2["next_rev"], "ver": rec2["ver"]},
        "item7_unrelated_corruption": {"ok": bool(corrupt_ok), "no_intent": r_c_nointent.get("reason"), "with_intent": r_c_intent.get("reason")},
        "item8_intact_predecessor": {"ok": bool(predecessor_ok)},
        "item9_pre_recovery_gate": {"ok": bool(pre_recovery_gate_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    b_pass = sum(1 for v in b_results.values() if v["ok"])
    j_pass = sum(1 for v in j_controls.values() if v["ok"])
    print(f"R216p3 ok={all_ok} #1={b_pass}/5 #3={j_pass}/3 #4={rev_gen_ok} #7={corrupt_ok} #8={predecessor_ok} #9={pre_recovery_gate_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
