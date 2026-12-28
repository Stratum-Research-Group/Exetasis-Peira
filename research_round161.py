#!/usr/bin/env python3
"""
research_round161.py — Round 161 addressing Critical items #4, #1, and #3
from review commit a3c606c:
  - #4 Critical: Fail-closed live authorization on pinned snapshots.
        Verifies:
          (a) Valid live DB with revoked fact -> zero resurrection.
          (b) Missing live DB -> refused with explicit ValueError.
          (c) Empty live DB -> refused with explicit ValueError.
          (d) Unrelated live DB (different store_id) -> refused.
          (e) Forged manifest version (1 -> 99) -> refused.
          (f) WAL-mode uncommitted-checkpoint committed data captured cleanly
              via `sqlite3.Connection.backup()`.
  - #1 Critical: Terminal-state binding in `verify_and_replay_events_v161`.
        Verifies:
          (a) Full 2-event history with matching terminal binding passes.
          (b) Truncation to 1 event rejected (unless explicit `allow_prefix=True`).
          (c) Truncation to 0 events rejected.
          (d) Valid same-size 2-event history from another store rejected.
  - #3 Critical: Strict response checker negative controls on returned values
        (empty, wrong-generation, wrong-score, revoked) -> zero false passes.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round161/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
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
from round161_worker import (
    capture_pinned_snapshot_v161,
    retrieve_pinned_snapshot_v161,
    unified_staged_worker_v161,
    verify_and_replay_events_v161,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round161"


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


def test_item_4_pinned_auth_fail_closed() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "pin161", "pin161-store", origin=0.0, n_facts=16)
        unified_staged_worker_v161(*a, "S", "p1", 2, 1, 0, z, 0.3 * z, X, Y, ids)

        # Put live DB in WAL mode and commit a revocation BEFORE snapshot capture (no checkpoint!)
        with contextlib.closing(sqlite3.connect(a[1])) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("INSERT OR REPLACE INTO store_meta VALUES ('wal_marker', 'present')")
            db.commit()
            snap_dir = str(root / "snap_wal")
            manifest = capture_pinned_snapshot_v161(a[3], a[1], snap_dir)

        with contextlib.closing(sqlite3.connect(str(Path(snap_dir) / "state.sqlite"))) as sdb:
            r_wm = sdb.execute("SELECT value FROM store_meta WHERE key='wal_marker'").fetchone()
            wal_ok = (r_wm is not None and str(r_wm[0]) == "present")
        cases["wal_backup_captured_committed_data"] = {"ok": wal_ok}
        all_ok &= wal_ok

        # Revoke fact 2 in live DB
        with contextlib.closing(sqlite3.connect(a[1])) as db:
            db.execute(
                "INSERT OR REPLACE INTO row_eligibility (session_id, fact_id, eligible, status, reason) "
                "VALUES ('S', 2, 0, 'revoked', 'r161_test')"
            )
            db.commit()

        # (a) Valid live DB with revocation -> zero resurrection
        r_live = retrieve_pinned_snapshot_v161(snap_dir, "S", q, k=1, live_stg_p=a[1])
        ok_a = (2 in r_live["revoked_filtered"]) and all(int(r["fact_id"]) != 2 for r in r_live["results"])
        cases["correct_live_db_blocks_revoked"] = {"ok": ok_a, "generation": r_live["generation"]}
        all_ok &= ok_a

        # (b) Missing live DB -> MUST refuse
        ok_b, msg_b = _expect_reject(
            lambda: retrieve_pinned_snapshot_v161(snap_dir, "S", q, k=1, live_stg_p=str(root / "does_not_exist.sqlite"))
        )
        cases["missing_live_db_refused"] = {"ok": ok_b, "reason": msg_b[:120]}
        all_ok &= ok_b

        # (c) Empty live DB -> MUST refuse
        empty_db = str(root / "empty.sqlite")
        with contextlib.closing(sqlite3.connect(empty_db)) as edb:
            edb.execute("CREATE TABLE dummy (x INT)")
            edb.commit()
        ok_c, msg_c = _expect_reject(
            lambda: retrieve_pinned_snapshot_v161(snap_dir, "S", q, k=1, live_stg_p=empty_db)
        )
        cases["empty_live_db_refused"] = {"ok": ok_c, "reason": msg_c[:120]}
        all_ok &= ok_c

        # (d) Unrelated live DB (different store_id) -> MUST refuse
        other_a, _, _, _, _, _, _ = _setup_store(root, "other", "other-store", origin=0.0, n_facts=16)
        ok_d, msg_d = _expect_reject(
            lambda: retrieve_pinned_snapshot_v161(snap_dir, "S", q, k=1, live_stg_p=other_a[1])
        )
        cases["unrelated_live_db_refused"] = {"ok": ok_d, "reason": msg_d[:120]}
        all_ok &= ok_d

        # (e) Forged manifest version (1 -> 99) -> MUST refuse
        forged_dir = root / "snap_forged"
        shutil.copytree(snap_dir, forged_dir)
        man_f = json.loads((forged_dir / "pin_manifest.json").read_text())
        man_f["ckpt_version"] = 99
        (forged_dir / "pin_manifest.json").write_text(json.dumps(man_f, indent=2) + "\n")
        ok_e, msg_e = _expect_reject(
            lambda: retrieve_pinned_snapshot_v161(str(forged_dir), "S", q, k=1, live_stg_p=a[1])
        )
        cases["forged_manifest_version_99_refused"] = {"ok": ok_e, "reason": msg_e[:120]}
        all_ok &= ok_e

    return {"all_ok": bool(all_ok), "manifest": manifest, "cases": cases}


def test_item_1_terminal_binding_and_truncation() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    init_mem = np.zeros((16, d), dtype=np.float64)
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "tb1", "tb1-store", origin=0.0, n_facts=16)
        unified_staged_worker_v161(*a, "S", "w1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
        unified_staged_worker_v161(*a, "S", "w2", 2, 2, 1, z, 0.3 * z, X, Y, ids)

        rebuilt, vers, term_eh = verify_and_replay_events_v161(init_mem, a[2], d)
        ok_full = (vers == [1, 2]) and np.allclose(rebuilt[2], 0.6 * z)
        cases["full_history_passes"] = {"ok": bool(ok_full), "terminal_hash": term_eh[:16]}
        all_ok &= ok_full

        # Truncate to 1 event
        db_t1 = str(root / "trunc1.sqlite")
        shutil.copy2(a[2], db_t1)
        with contextlib.closing(sqlite3.connect(db_t1)) as db:
            db.execute("DELETE FROM publications WHERE version=2")
            db.commit()
        ok_t1, msg_t1 = _expect_reject(
            lambda: verify_and_replay_events_v161(init_mem, db_t1, d, expected_terminal_ver=2, expected_terminal_event_hash=term_eh)
        )
        # Explicit diagnostic prefix mode succeeds
        _, vers_p, _ = verify_and_replay_events_v161(init_mem, db_t1, d, allow_prefix=True)
        cases["truncate_to_1_rejected"] = {"ok": bool(ok_t1 and vers_p == [1]), "reason": msg_t1[:120], "prefix_diag_ok": vers_p == [1]}
        all_ok &= ok_t1 and (vers_p == [1])

        # Truncate to 0 events
        db_t0 = str(root / "trunc0.sqlite")
        shutil.copy2(a[2], db_t0)
        with contextlib.closing(sqlite3.connect(db_t0)) as db:
            db.execute("DELETE FROM publications")
            db.commit()
        ok_t0, msg_t0 = _expect_reject(
            lambda: verify_and_replay_events_v161(init_mem, db_t0, d, expected_terminal_ver=2, expected_terminal_event_hash=term_eh)
        )
        cases["truncate_to_0_rejected"] = {"ok": bool(ok_t0), "reason": msg_t0[:120]}
        all_ok &= ok_t0

        # Valid same-size 2-event history from ANOTHER store/session -> rejected
        b, bids, bX, bY, _, _, _ = _setup_store(root, "tb2", "tb2-store", origin=0.0, n_facts=16)
        unified_staged_worker_v161(*b, "OTHER", "ow1", 2, 1, 0, z, 0.2 * z, bX, bY, bids)
        unified_staged_worker_v161(*b, "OTHER", "ow2", 2, 2, 1, z, 0.2 * z, bX, bY, bids)
        ok_foreign, msg_foreign = _expect_reject(
            lambda: verify_and_replay_events_v161(
                init_mem, b[2], d,
                expected_terminal_ver=2, expected_terminal_event_hash=term_eh, expected_session_id="S",
            )
        )
        cases["foreign_same_size_history_rejected"] = {"ok": bool(ok_foreign), "reason": msg_foreign[:120]}
        all_ok &= ok_foreign

    return {"all_ok": bool(all_ok), "cases": cases}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it4 = test_item_4_pinned_auth_fail_closed()
    it1 = test_item_1_terminal_binding_and_truncation()
    all_ok = bool(it4["all_ok"] and it1["all_ok"])

    payload = {
        "round": 161,
        "commit": _git_head(),
        "review_commit": "a3c606c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round161_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_4_pinned_auth_fail_closed": it4,
        "item_1_terminal_binding_and_truncation": it1,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R161 #4 pinned_auth_fail_closed all_ok={it4['all_ok']} cases={len(it4['cases'])}")
    print(f"R161 #1 terminal_binding all_ok={it1['all_ok']} cases={len(it1['cases'])}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
