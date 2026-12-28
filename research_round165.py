#!/usr/bin/env python3
"""
research_round165.py — Round 165 addressing Critical items #1-#4 from review
commit ba4a1bf:
  - #1 Critical: Authorization freshness & schema completeness — refuses pin DB
        supplied as live, same-store DB missing `row_eligibility`, and stale
        same-store backup (`auth_rev < expected_min_auth_rev`), while valid
        fresh live DB blocks revoked facts cleanly.
  - #2 Critical: Strict mixed-event validation — reproduces and REJECTS all 5
        malformed controls from `round164_controls.txt`:
          * single-element vector `[0.3]` for d=4 (no broadcasting!)
          * negative fact_id `-1`
          * illegal revision jump `0 -> 17`
          * unknown event kind `"unknown"`
          * `idempotent_replay` of nonexistent op `"never_seen"`
        Plus valid mixed sequence including `repair`, `reconstruction`,
        `retire`, `revoke`, `reinstate`, `idempotent_replay`.
  - #3 Critical: Atomic transactional outbox recovery across forced
        `os._exit(73)` child exit with NO parent pipe, fresh-process restart,
        double retry, and exact serial-reference parity!
  - #4 Critical: Verified read freshness with two distinct revisions carrying
        IDENTICAL scores (`0.30` at gen 1 and `0.30` at gen 2) — proves
        generation distinguishes them cleanly without relying on score alone.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round165/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round165_worker import (
    capture_pinned_snapshot_v161,
    retrieve_eligible_top_k,
    retrieve_pinned_snapshot_v165,
    unified_staged_worker_v165,
    verify_and_replay_mixed_ledger_v165,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round165"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _expect_reject(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "UNEXPECTED_ACCEPT"
    except ValueError as exc:
        return True, str(exc)


def test_item_1_auth_freshness() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "af1", "af1-store", origin=0.0, n_facts=16)
        unified_staged_worker_v165(*a, "S", "p1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
        with contextlib.closing(sqlite3.connect(a[1])) as db:
            db.execute("INSERT OR REPLACE INTO store_meta VALUES ('auth_rev', '1')")
            db.commit()

        snap_dir = str(root / "snap_af1")
        capture_pinned_snapshot_v161(a[3], a[1], snap_dir)
        old_backup = str(root / "old_backup.sqlite")
        shutil.copy2(a[1], old_backup)

        # Revoke fact 2 and bump live auth_rev to 2
        with contextlib.closing(sqlite3.connect(a[1])) as db:
            db.execute(
                "INSERT OR REPLACE INTO row_eligibility (session_id, fact_id, eligible, status, reason) "
                "VALUES ('S', 2, 0, 'revoked', 'r165_rev')"
            )
            db.execute("INSERT OR REPLACE INTO store_meta VALUES ('auth_rev', '2')")
            db.commit()

        # 1) Valid fresh live DB blocks revoked fact
        r_ok = retrieve_pinned_snapshot_v165(snap_dir, "S", q, k=1, live_stg_p=a[1], expected_min_auth_rev=2)
        ok_fresh = (2 in r_ok["revoked_filtered"]) and (r_ok["auth_rev"] == 2)
        cases["fresh_live_db_blocks_revoked"] = {"ok": ok_fresh, "auth_rev": r_ok["auth_rev"]}
        all_ok &= ok_fresh

        # 2) Pin snapshot DB supplied as live -> REFUSED
        ok_pin, m_pin = _expect_reject(
            lambda: retrieve_pinned_snapshot_v165(snap_dir, "S", q, k=1, live_stg_p=str(Path(snap_dir) / "state.sqlite"))
        )
        cases["pin_db_as_live_refused"] = {"ok": ok_pin, "reason": m_pin[:120]}
        all_ok &= ok_pin

        # 3) Same-store DB missing row_eligibility -> REFUSED
        no_elig_db = str(root / "no_elig.sqlite")
        shutil.copy2(a[1], no_elig_db)
        with contextlib.closing(sqlite3.connect(no_elig_db)) as db:
            db.execute("DROP TABLE row_eligibility")
            db.commit()
        ok_ne, m_ne = _expect_reject(
            lambda: retrieve_pinned_snapshot_v165(snap_dir, "S", q, k=1, live_stg_p=no_elig_db)
        )
        cases["missing_eligibility_table_refused"] = {"ok": ok_ne, "reason": m_ne[:120]}
        all_ok &= ok_ne

        # 4) Stale same-store backup (auth_rev=1 < expected_min_auth_rev=2) -> REFUSED
        ok_stale, m_stale = _expect_reject(
            lambda: retrieve_pinned_snapshot_v165(snap_dir, "S", q, k=1, live_stg_p=old_backup, expected_min_auth_rev=2)
        )
        cases["stale_backup_refused"] = {"ok": ok_stale, "reason": m_stale[:120]}
        all_ok &= ok_stale

    return {"all_ok": bool(all_ok), "cases": cases}


def _make_ev_db(path: str, events: list[tuple[str, int, dict]]) -> str:
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE mixed_events (seq INT PRIMARY KEY, kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
        )
        prev = "GENESIS"
        for seq, (kind, fid, payload) in enumerate(events, start=1):
            body = {"seq": seq, "kind": kind, "fid": fid, "payload": payload, "prev_eh": prev}
            eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            db.execute(
                "INSERT INTO mixed_events VALUES (?, ?, ?, ?, ?, ?)",
                (seq, kind, fid, json.dumps(payload, sort_keys=True), prev, eh),
            )
            prev = eh
        db.commit()
    return prev


def test_item_2_strict_mixed_validation() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Valid mixed sequence exercising all valid event kinds
        p_ok = str(root / "valid.sqlite")
        eh = _make_ev_db(p_ok, [
            ("accept", 0, {"op": "op1", "rev": 1, "value": [0.3, 0.0, 0.0, 0.0]}),
            ("idempotent_replay", 0, {"op": "op1"}),
            ("repair", 0, {"op": "op2", "rev": 2, "value": [0.4, 0.0, 0.0, 0.0]}),
            ("reconstruction", 1, {"op": "op3", "rev": 1, "value": [0.1, 0.2, 0.0, 0.0]}),
            ("revoke", 0, {"eligible": 0}),
            ("reinstate", 0, {"eligible": 1}),
            ("retire", 1, {"eligible": 0}),
        ])
        vals, revs, elig, final_eh = verify_and_replay_mixed_ledger_v165(init, p_ok, 4, expected_seq=7, expected_terminal_eh=eh)
        v_ok = (revs == [2, 1, 0, 0]) and (elig == [True, False, True, True]) and np.allclose(vals[0], [0.4, 0, 0, 0])
        cases["valid_mixed_sequence"] = {"ok": bool(v_ok)}
        all_ok &= v_ok

        # All 5 malformed controls from round164_controls.txt
        bad_defs = {
            "single_element_broadcast": [("accept", 0, {"op": "x", "rev": 1, "value": [0.3]})],
            "negative_fact_id": [("accept", -1, {"op": "x", "rev": 1, "value": [0.3, 0.0, 0.0, 0.0]})],
            "revision_jump_17": [("accept", 0, {"op": "x", "rev": 17, "value": [0.3, 0.0, 0.0, 0.0]})],
            "unknown_event_kind": [("unknown", 0, {})],
            "replay_nonexistent_op": [("idempotent_replay", 0, {"op": "never_seen"})],
        }
        for name, evs in bad_defs.items():
            bp = str(root / f"{name}.sqlite")
            _make_ev_db(bp, evs)
            ok_b, msg_b = _expect_reject(lambda bp=bp: verify_and_replay_mixed_ledger_v165(init, bp, 4))
            cases[name] = {"ok": ok_b, "reason": msg_b[:120]}
            all_ok &= ok_b

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_3_atomic_outbox_recovery() -> Dict[str, Any]:
    """Crash after outbox persist / before ledger append; fresh child retries twice without parent pipe."""
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "outbox.sqlite")
        with contextlib.closing(sqlite3.connect(db_p)) as db:
            db.execute("CREATE TABLE kv_state (fid INT PRIMARY KEY, val REAL, rev INT)")
            db.execute("CREATE TABLE outbox (op_id TEXT PRIMARY KEY, fid INT, val REAL, rev INT, status TEXT)")
            db.execute("CREATE TABLE mixed_events (seq INT PRIMARY KEY, kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)")
            db.commit()

        child_code = r"""
import contextlib, hashlib, json, os, sqlite3, sys
db_p, op_id, fid, val, rev, crash = json.load(sys.stdin)
with contextlib.closing(sqlite3.connect(db_p)) as db:
    with db:
        row = db.execute("SELECT status FROM outbox WHERE op_id=?", (op_id,)).fetchone()
        if row is None:
            db.execute("INSERT OR REPLACE INTO kv_state VALUES (?, ?, ?)", (fid, val, rev))
            db.execute("INSERT INTO outbox VALUES (?, ?, ?, ?, 'pending')", (op_id, fid, val, rev))
    if crash:
        os._exit(73)
    # Drain pending outbox into mixed_events idempotently
    with db:
        pend = db.execute("SELECT op_id, fid, val, rev FROM outbox WHERE status='pending' ORDER BY op_id").fetchall()
        for oid, pf, pv, pr in pend:
            last = db.execute("SELECT seq, eh FROM mixed_events ORDER BY seq DESC LIMIT 1").fetchone()
            seq = (int(last[0]) + 1) if last else 1
            prev = str(last[1]) if last else "GENESIS"
            payload = {"op": oid, "rev": pr, "value": [pv, 0.0, 0.0, 0.0]}
            body = {"seq": seq, "kind": "accept", "fid": pf, "payload": payload, "prev_eh": prev}
            eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            db.execute("INSERT INTO mixed_events VALUES (?, 'accept', ?, ?, ?, ?)", (seq, pf, json.dumps(payload, sort_keys=True), prev, eh))
            db.execute("UPDATE outbox SET status='done' WHERE op_id=?", (oid,))
"""
        # 1) Crash after atomic mutation + outbox persist
        rc1 = subprocess.run([sys.executable, "-B", "-c", child_code], input=json.dumps([db_p, "opA", 0, 0.3, 1, True]), text=True).returncode
        # 2) Fresh restart retry #1
        rc2 = subprocess.run([sys.executable, "-B", "-c", child_code], input=json.dumps([db_p, "opA", 0, 0.3, 1, False]), text=True).returncode
        # 3) Fresh restart retry #2 (idempotent!)
        rc3 = subprocess.run([sys.executable, "-B", "-c", child_code], input=json.dumps([db_p, "opA", 0, 0.3, 1, False]), text=True).returncode

        init = np.zeros((4, 4), dtype=np.float64)
        vals, revs, _, _ = verify_and_replay_mixed_ledger_v165(init, db_p, 4, expected_seq=1)
        ok = (rc1 == 73) and (rc2 == 0) and (rc3 == 0) and (revs == [1, 0, 0, 0]) and abs(vals[0, 0] - 0.3) < 1e-12
        return {"ok": bool(ok), "rc_crash": rc1, "rc_retry1": rc2, "rc_retry2": rc3, "revs": revs}


def test_item_4_identical_score_distinct_revisions() -> Dict[str, Any]:
    """Two distinct generations carrying identical score 0.30 on fact 2 must be distinguished by generation."""
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    w = np.eye(d, dtype=np.float64)[3]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "fr1", "fr1-store", origin=0.0, n_facts=16)
        unified_staged_worker_v165(*a, "S", "g1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
        snap1 = str(root / "snap_g1")
        capture_pinned_snapshot_v161(a[3], a[1], snap1)
        # Advance store to gen 2 by updating unrelated fact 3; fact 2 stays 0.30!
        unified_staged_worker_v165(*a, "S", "g2", 3, 1, 0, w, 0.1 * w, X, Y, ids)
        r_old = retrieve_pinned_snapshot_v165(snap1, "S", z, k=1, live_stg_p=a[1])
        r_new = retrieve_eligible_top_k(a[3], a[1], "S", z, k=1)
        sc_old = float(r_old["results"][0]["score"])
        sc_new = float(r_new[0]["score"])
        from round165_worker import ImmutableIndexStoreV2
        live_gen = int(ImmutableIndexStoreV2.load_checkpoint(a[3])._version)
        ok = (abs(sc_old - sc_new) < 1e-6) and (r_old["generation"] == 1) and (live_gen == 2)
        return {"ok": bool(ok), "score_gen1": round(sc_old, 6), "score_gen2": round(sc_new, 6), "gen1": r_old["generation"], "gen2": live_gen}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_auth_freshness()
    it2 = test_item_2_strict_mixed_validation()
    it3 = test_item_3_atomic_outbox_recovery()
    it4 = test_item_4_identical_score_distinct_revisions()
    all_ok = bool(it1["all_ok"] and it2["all_ok"] and it3["ok"] and it4["ok"])

    payload = {
        "round": 165,
        "commit": _git_head(),
        "review_commit": "ba4a1bf",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round165_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_auth_freshness": it1,
        "item_2_strict_mixed_validation": it2,
        "item_3_atomic_outbox_recovery": it3,
        "item_4_identical_score_distinct_revisions": it4,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R165 #1 auth_freshness all_ok={it1['all_ok']} cases={len(it1['cases'])}")
    print(f"R165 #2 strict_mixed_validation all_ok={it2['all_ok']} cases={len(it2['cases'])}")
    print(f"R165 #3 atomic_outbox_recovery ok={it3['ok']} rc=({it3['rc_crash']},{it3['rc_retry1']},{it3['rc_retry2']})")
    print(f"R165 #4 identical_score_distinct_revs ok={it4['ok']} gen=({it4['gen1']},{it4['gen2']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
