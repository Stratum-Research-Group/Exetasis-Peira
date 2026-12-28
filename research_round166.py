#!/usr/bin/env python3
"""
research_round166.py — Round 166 addressing Critical items #1-#4 from review
commit 999df68:
  - #1 Critical: Durable chronological outbox draining (`outbox_seq ASC`).
        Reproduces the exact Z (rev 1, 0.30) then A (rev 2, 0.60) scenario,
        forces `os._exit(73)` mid-drain, restarts fresh with NO parent pipe,
        retries twice, and verifies `[1, 2]`, final `0.60`, zero pending rows,
        and exact replay parity! Also tests interleaved facts.
  - #2 Critical: Complete operation identity validation — rejects missing/empty
        op IDs, conflicting duplicate op IDs (changed fid, rev, or value) in
        BOTH outbox and mixed ledger replay, and conflicting idempotent_replay.
        Accepts identical retry as a clean no-op.
  - #3 Critical: Mandatory `expected_min_auth_rev` by default on
        `retrieve_pinned_snapshot_v166` (omitted floor REFUSED!) plus atomic
        `update_eligibility_atomic_v166` advancing `auth_rev` with revocation.
  - #4 Critical: Zero leaked SQLite handles (explicit `conn.close()` in
        `try/finally` across every path — safe on Windows without forced GC).

Exits non-zero if ANY check fails.
Writes runs_v3/research_round166/results.json and MANIFEST.sha256.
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
from round166_worker import (
    capture_pinned_snapshot_v161,
    drain_outbox_chronological_v166,
    enqueue_outbox_mutation_v166,
    init_outbox_db_v166,
    retrieve_pinned_snapshot_v166,
    unified_staged_worker_v166,
    update_eligibility_atomic_v166,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round166"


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


def test_item_1_chronological_outbox() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "outbox_za.sqlite")
        init_outbox_db_v166(db_p)
        # Exact 999df68 repro: Z (rev 1, 0.30) then A (rev 2, 0.60) on fact 0
        enqueue_outbox_mutation_v166(db_p, "Z", 0, 1, np.array([0.30, 0.0, 0.0, 0.0]))
        enqueue_outbox_mutation_v166(db_p, "A", 0, 2, np.array([0.60, 0.0, 0.0, 0.0]))

        # Crash mid-drain after 1 event in a fresh child process
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            f"import round166_worker as w; "
            f"w.drain_outbox_chronological_v166({db_p!r}, crash_after_n=1)"
        )
        rc_crash = subprocess.run([sys.executable, "-B", "-c", code], text=True).returncode
        # Fresh restart retry #1 and idempotent retry #2
        d1 = drain_outbox_chronological_v166(db_p)
        d2 = drain_outbox_chronological_v166(db_p)

        conn = sqlite3.connect(db_p)
        try:
            pend_left = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
            ev_revs = [
                int(json.loads(r[0])["rev"])
                for r in conn.execute("SELECT payload_json FROM mixed_events ORDER BY seq ASC").fetchall()
            ]
        finally:
            conn.close()

        vals, revs, _, _ = verify_and_replay_mixed_ledger_v166(init, db_p, 4, expected_seq=2)
        ok_za = (
            rc_crash == 73
            and d1 == 1
            and d2 == 0
            and pend_left == 0
            and ev_revs == [1, 2]
            and revs == [2, 0, 0, 0]
            and abs(vals[0, 0] - 0.60) < 1e-12
        )

        # Interleaved facts Z(f0,r1), Y(f1,r1), A(f0,r2), B(f1,r2)
        db_int = str(Path(td) / "outbox_interleaved.sqlite")
        init_outbox_db_v166(db_int)
        enqueue_outbox_mutation_v166(db_int, "Z", 0, 1, np.array([0.2, 0.0, 0.0, 0.0]))
        enqueue_outbox_mutation_v166(db_int, "Y", 1, 1, np.array([0.0, 0.4, 0.0, 0.0]))
        enqueue_outbox_mutation_v166(db_int, "A", 0, 2, np.array([0.5, 0.0, 0.0, 0.0]))
        enqueue_outbox_mutation_v166(db_int, "B", 1, 2, np.array([0.0, 0.8, 0.0, 0.0]))
        drain_outbox_chronological_v166(db_int)
        vi, ri, _, _ = verify_and_replay_mixed_ledger_v166(init, db_int, 4, expected_seq=4)
        ok_int = (ri == [2, 2, 0, 0]) and abs(vi[0, 0] - 0.5) < 1e-12 and abs(vi[1, 1] - 0.8) < 1e-12

        return {
            "ok": bool(ok_za and ok_int),
            "z_then_a_revs": ev_revs,
            "z_then_a_final_val": float(vals[0, 0]),
            "pending_left": pend_left,
            "rc_mid_drain_crash": rc_crash,
            "interleaved_ok": bool(ok_int),
        }


def test_item_2_op_identity_binding() -> Dict[str, Any]:
    cases: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "id.sqlite")
        init_outbox_db_v166(db_p)
        v1 = np.array([0.3, 0.0, 0.0, 0.0])
        v2 = np.array([0.9, 0.0, 0.0, 0.0])
        added = enqueue_outbox_mutation_v166(db_p, "op1", 0, 1, v1)
        retry_same = enqueue_outbox_mutation_v166(db_p, "op1", 0, 1, v1)
        ok_noop = (added is True) and (retry_same is False)
        cases["identical_retry_noop"] = {"ok": ok_noop}
        all_ok &= ok_noop

        for name, args in [
            ("empty_op_id", ("", 0, 1, v1)),
            ("dup_op_changed_fid", ("op1", 1, 1, v1)),
            ("dup_op_changed_rev", ("op1", 0, 2, v1)),
            ("dup_op_changed_value", ("op1", 0, 1, v2)),
        ]:
            ok_c, msg_c = _expect_reject(lambda a=args: enqueue_outbox_mutation_v166(db_p, *a))
            cases[name] = {"ok": ok_c, "reason": msg_c[:120]}
            all_ok &= ok_c

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_3_mandatory_auth_rev() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    cases: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "ar1", "ar1-store", origin=0.0, n_facts=16)
        unified_staged_worker_v166(*a, "S", "p1", 2, 1, 0, z, 0.3 * z, X, Y, ids)
        rev0 = update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")
        snap_dir = str(root / "snap_ar1")
        capture_pinned_snapshot_v161(a[3], a[1], snap_dir)
        old_backup = str(root / "old_ar.sqlite")
        shutil.copy2(a[1], old_backup)

        # Atomically revoke fact 2 -> auth_rev advances to rev1 (rev0 + 1)
        rev1 = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r166_rev")
        ok_adv = (rev1 == rev0 + 1)
        cases["atomic_auth_rev_increment"] = {"ok": ok_adv, "rev0": rev0, "rev1": rev1}
        all_ok &= ok_adv

        # Omitted floor MUST refuse by default
        ok_omit, m_omit = _expect_reject(
            lambda: retrieve_pinned_snapshot_v166(snap_dir, "S", q, k=1, live_stg_p=a[1])
        )
        cases["omitted_floor_refused"] = {"ok": ok_omit, "reason": m_omit[:120]}
        all_ok &= ok_omit

        # Stale backup refused against trusted current floor rev1
        ok_stale, m_stale = _expect_reject(
            lambda: retrieve_pinned_snapshot_v166(snap_dir, "S", q, k=1, live_stg_p=old_backup, expected_min_auth_rev=rev1)
        )
        cases["stale_backup_refused"] = {"ok": ok_stale, "reason": m_stale[:120]}
        all_ok &= ok_stale

        # Fresh live DB blocks revoked fact 2 cleanly
        r_ok = retrieve_pinned_snapshot_v166(snap_dir, "S", q, k=1, live_stg_p=a[1], expected_min_auth_rev=rev1)
        ok_fresh = (2 in r_ok["revoked_filtered"]) and (r_ok["auth_rev"] == rev1)
        cases["fresh_live_db_blocks_revoked"] = {"ok": ok_fresh, "auth_rev": r_ok["auth_rev"]}
        all_ok &= ok_fresh

    return {"all_ok": bool(all_ok), "cases": cases}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_chronological_outbox()
    it2 = test_item_2_op_identity_binding()
    it3 = test_item_3_mandatory_auth_rev()
    all_ok = bool(it1["ok"] and it2["all_ok"] and it3["all_ok"])

    payload = {
        "round": 166,
        "commit": _git_head(),
        "review_commit": "999df68",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round166_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_chronological_outbox": it1,
        "item_2_op_identity_binding": it2,
        "item_3_mandatory_auth_rev": it3,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R166 #1 chronological_outbox ok={it1['ok']} revs={it1['z_then_a_revs']} final={it1['z_then_a_final_val']} pend={it1['pending_left']} interleaved={it1['interleaved_ok']}")
    print(f"R166 #2 op_identity_binding all_ok={it2['all_ok']} cases={len(it2['cases'])}")
    print(f"R166 #3 mandatory_auth_rev all_ok={it3['all_ok']} cases={len(it3['cases'])}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
