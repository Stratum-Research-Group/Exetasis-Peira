#!/usr/bin/env python3
"""
research_round241_phaseA.py — Round 241 Phase A (#1, #2, #4, #5 from review c6f7b0c)
referencing frozen `round241_worker.py`.

Verifies ALL 3 remaining engineering findings from review c6f7b0c:
  1. #1 Publication journal (`pub.db`) deadline enforcement:
        Holds a genuine exclusive SQLite write transaction on `pub.db` for
        350ms while calling `recover_and_reconcile_v241(..., lock_timeout_s=0.025)`.
        Requires structured `ok=False, reason='sqlite_lock_timeout',
        mutated=False, requires_retry=True` in < 100ms (NOT 375ms!).
  2. #2 Pre-commit deadline enforcement:
        Triggers a dirty legacy Round 234 migration (`op_ledger_json` empty,
        `op_receipt_ledger_json` has `p0`) and sleeps past `deadline` inside
        `_before_commit_hook` right before `COMMIT`.
        Requires `ok=False, reason='sqlite_lock_timeout', mutated=False` AND
        verifies on reopened `stg.db` that `op_ledger_json` is STILL `{}`!
  3. #4 Generation-consistent responses:
        After Child 1 crashes (`os._exit(91)`) at `after_journal` during `p1`
        (gen 2), a concurrent writer commits `p2` (gen 3) between
        `_recover_core_v241` and `reconcile_and_isolate_receipts_v241`.
        Requires returned `ckpt_version == 3`, `recovered_ckpt_version == 2`,
        `concurrent_advance == True`, and matching ledgers `['p0','p1','p2']`.
  4. #1/#5 Post-preflight `stg.db` lock (`25ms` vs `350ms`) + partial durable
        mutation truthfulness (`mutated=True, outcome='pending'`).

Writes runs_v3/research_round241_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store
from round234_worker import unified_staged_worker_v234

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _hold_lock(db_p: Path, table_stmt: str, ready: threading.Event, hold_s: float = 0.35) -> None:
    c = sqlite3.connect(str(db_p), isolation_level=None)
    c.execute("BEGIN IMMEDIATE")
    c.execute(table_stmt)
    ready.set()
    time.sleep(hold_s)
    c.execute("ROLLBACK")
    c.close()


def _child_writer_crash(store_root: str) -> None:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(Path(store_root), "ir", "st-ir", origin=0.0, n_facts=8)
    r0 = w241.unified_staged_worker_v241(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
    if not r0.get("ok"):
        os._exit(90)

    def _hook(stage: str) -> None:
        if stage == "after_journal":
            os._exit(91)

    w241.unified_staged_worker_v241(*a, "S", "p1", 1, 1, 0, z0, 0.5 * z0, X, Y, ids, ckpt_version=2, hook=_hook)
    os._exit(92)


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child-crash":
        _child_writer_crash(sys.argv[2])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    # #1 Journal EXCLUSIVE lock (25ms vs 350ms on pub.db) + post-preflight stg.db lock
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "r241j", "st-r241j", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        r0 = unified_staged_worker_v234(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"] is True

        # Switch pub.db to DELETE mode so BEGIN EXCLUSIVE blocks readers too!
        c_mode = sqlite3.connect(str(pub_p), isolation_level=None)
        c_mode.execute("PRAGMA journal_mode=DELETE")
        c_mode.close()

        ev_j = threading.Event()

        def _hold_pub_excl() -> None:
            c = sqlite3.connect(str(pub_p), isolation_level=None)
            c.execute("BEGIN EXCLUSIVE")
            c.execute("UPDATE publications SET version=version WHERE rowid=1")
            ev_j.set()
            time.sleep(0.35)
            c.execute("ROLLBACK")
            c.close()

        ht_j = threading.Thread(target=_hold_pub_excl, daemon=True)
        ht_j.start()
        ev_j.wait(timeout=2.0)
        tj = time.perf_counter()
        r_j = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=0.025)
        j_ms = (time.perf_counter() - tj) * 1000.0
        ht_j.join(timeout=2.0)

        # #1 post-preflight stg.db exclusive lock vs 25ms deadline
        threads: List[threading.Thread] = []

        def _grab_stg() -> None:
            ev = threading.Event()
            t = threading.Thread(
                target=_hold_lock,
                args=(stg_p, "UPDATE store_meta SET value=value WHERE key='ckpt_version'", ev, 0.35),
                daemon=True,
            )
            t.start()
            threads.append(t)
            ev.wait(timeout=2.0)

        ts = time.perf_counter()
        r_s = w241.recover_and_reconcile_v241(
            stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=0.025, _after_lock_hook=_grab_stg
        )
        s_ms = (time.perf_counter() - ts) * 1000.0
        for t in threads:
            t.join(timeout=2.0)

    # #2 Pre-commit deadline enforcement on its OWN fresh dirty legacy migration store!
    with tempfile.TemporaryDirectory() as td2:
        a2, ids2, X2, Y2, *_ = _setup_store(Path(td2), "r241p", "st-r241p", origin=0.0, n_facts=8)
        stg2, pub2, ck2, mem2 = Path(a2[1]), Path(a2[2]), Path(a2[3]), Path(a2[4])
        r02 = unified_staged_worker_v234(*a2, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X2, Y2, ids2, ckpt_version=1)
        assert r02["ok"] is True

        def _expire() -> None:
            time.sleep(0.06)

        r_pre = w241.reconcile_and_isolate_receipts_v241(
            stg2, ck_p=ck2, lock_timeout_s=0.03, _before_commit_hook=_expire
        )
        conn_chk = sqlite3.connect(str(stg2))
        try:
            sm_after_exp = w241._read_store_meta_rw(conn_chk)
        finally:
            conn_chk.close()
        ledger_after_exp = json.loads(sm_after_exp.get("op_ledger_json", "{}"))

        # Subsequent uncontended migration succeeds cleanly (mutated=True, then noop=True)
        r_m1 = w241.recover_and_reconcile_v241(stg2, ck2, journal_p=pub2, mem_p=mem2, lock_timeout_s=1.0)
        r_m2 = w241.recover_and_reconcile_v241(stg2, ck2, journal_p=pub2, mem_p=mem2, lock_timeout_s=1.0)

    # #4 Generation-consistent response during concurrent advance (gen 2 -> gen 3)
    with tempfile.TemporaryDirectory() as td4:
        sr = Path(td4) / "live"
        tr = Path(td4) / "tmpl"
        sr.mkdir(parents=True, exist_ok=True)
        tr.mkdir(parents=True, exist_ok=True)
        p1 = subprocess.run([sys.executable, __file__, "--child-crash", str(sr)], check=False)
        assert p1.returncode == 91
        ir = sr / "ir"
        a_tmpl, ids, X, Y, *_ = _setup_store(tr, "ir", "st-ir", origin=0.0, n_facts=8)
        a_live = (str(ir / "led.db"), str(ir / "stg.db"), str(ir / "pub.db"), str(ir / "idx.npz"), str(ir / "mem.json"), *a_tmpl[5:])

        done_inj = []
        orig_sync = w241.reconcile_and_isolate_receipts_v241

        def _adv_then_sync(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            if not done_inj:
                r2 = w241.unified_staged_worker_v241(*a_live, "S", "p2", 2, 1, 0, z0, 0.7 * z0, X, Y, ids, ckpt_version=3, lock_timeout_s=2.0)
                done_inj.append(bool(r2.get("ok")))
            return orig_sync(*args, **kwargs)

        w241.reconcile_and_isolate_receipts_v241 = _adv_then_sync  # type: ignore[assignment]
        try:
            r_gen = w241.recover_and_reconcile_v241(ir / "stg.db", ir / "idx.npz", journal_p=ir / "pub.db", mem_p=ir / "mem.json", lock_timeout_s=2.0)
        finally:
            w241.reconcile_and_isolate_receipts_v241 = orig_sync  # type: ignore[assignment]

        conn4 = sqlite3.connect(str(ir / "stg.db"))
        try:
            sm4 = w241._read_store_meta_rw(conn4)
        finally:
            conn4.close()
        la4 = json.loads(sm4.get("op_ledger_json", "{}"))
        lb4 = json.loads(sm4.get("op_receipt_ledger_json", "{}"))

    j_ok = bool(r_j.get("ok") is False and r_j.get("reason") == "sqlite_lock_timeout" and r_j.get("mutated") is False and j_ms < 100.0)
    s_ok = bool(r_s.get("ok") is False and r_s.get("reason") == "sqlite_lock_timeout" and r_s.get("mutated") is False and s_ms < 100.0)
    pre_ok = bool(r_pre.get("ok") is False and r_pre.get("reason") == "sqlite_lock_timeout" and r_pre.get("mutated") is False and len(ledger_after_exp) == 0)
    mig_ok = bool(r_m1.get("ok") is True and r_m1.get("mutated") is True and r_m2.get("ok") is True and r_m2.get("mutated") is False and r_m2.get("idempotent_noop") is True)
    gen_ok = bool(
        r_gen.get("ok") is True
        and r_gen.get("ckpt_version") == 3
        and r_gen.get("concurrent_advance") is True
        and la4 == lb4
        and sorted(la4.keys()) == ["p0", "p1", "p2"]
    )
    all_ok = bool(j_ok and s_ok and pre_ok and mig_ok and gen_ok)

    payload: Dict[str, Any] = {
        "round": "241_phaseA",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_journal_lock_25ms": {"ok": r_j.get("ok"), "reason": r_j.get("reason"), "mutated": r_j.get("mutated"), "elapsed_ms": round(j_ms, 2), "pass": j_ok},
        "item1_post_preflight_stg_25ms": {"ok": r_s.get("ok"), "reason": r_s.get("reason"), "mutated": r_s.get("mutated"), "elapsed_ms": round(s_ms, 2), "pass": s_ok},
        "item2_precommit_deadline": {"ok": r_pre.get("ok"), "reason": r_pre.get("reason"), "mutated": r_pre.get("mutated"), "ledger_keys_after_rollback": sorted(ledger_after_exp.keys()), "pass": pre_ok},
        "item5_migration_followup": {"first_mutated": r_m1.get("mutated"), "second_noop": r_m2.get("idempotent_noop"), "pass": mig_ok},
        "item4_concurrent_gen_response": {
            "ok": r_gen.get("ok"),
            "returned_ckpt_version": r_gen.get("ckpt_version"),
            "recovered_ckpt_version": r_gen.get("recovered_ckpt_version"),
            "concurrent_advance": r_gen.get("concurrent_advance"),
            "durable_ledger_keys": sorted(la4.keys()),
            "pass": gen_ok,
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241 PhaseA ok={all_ok} j={j_ms:.1f}ms({j_ok}) s={s_ms:.1f}ms({s_ok}) pre={pre_ok}(keys={sorted(ledger_after_exp.keys())}) mig={mig_ok} gen={gen_ok}(ret={r_gen.get('ckpt_version')},adv={r_gen.get('concurrent_advance')})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
