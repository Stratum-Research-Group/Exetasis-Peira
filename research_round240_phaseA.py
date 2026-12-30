#!/usr/bin/env python3
"""
research_round240_phaseA.py — Round 240 Phase A (#1, #2, #3, #4 from review 9652adc)
referencing frozen `round240_worker.py`.

Verifies:
  1. #1/#2 Post-preflight SQLite contention (exact reviewer race!):
        Acquires an exclusive SQLite write lock for 350ms inside
        `_after_lock_hook` (right after lock acquisition, before `stg.db`
        connect). Calls `recover_and_reconcile_v240(..., lock_timeout_s=0.025)`.
        Requires structured `ok=False, reason='sqlite_lock_timeout',
        mutated=False, requires_retry=True` in < 100ms (NOT 375ms!).
  2. #1/#2 Existing SQLite contention (25ms vs 350ms exclusive lock).
  3. #3 Legacy receipt migration mutation reporting (1st mutated=True,
        2nd idempotent_noop=True).
  4. #3 Strict 5x2 genuine OS process-exit interrupted recovery matrix:
        ALL 10/10 cases must return explicit `idempotent_noop=True,
        mutated=False, requires_retry` (bool) on 2nd recovery AND match
        uninterrupted baseline exactly.
  5. #4 Partial durable mutation reporting:
        Recovery mutates at `after_journal`, then ledger sync fails with
        `sqlite_lock_timeout` -> MUST report `ok=False, mutated=True,
        idempotent_noop=False, requires_retry=True, outcome='pending'`.

Writes runs_v3/research_round240_phaseA/results.json and MANIFEST.sha256.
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

import round240_worker as w240
from research_round158 import _setup_store
from round234_worker import unified_staged_worker_v234

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round240_phaseA"

BOUNDARIES = (
    "after_mem_replace",
    "before_ckpt_replace",
    "before_ckpt_meta",
    "after_idx_save",
    "after_journal",
)
RECOVERY_CUTS = ("before_ledger_commit", "after_ledger_commit")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _child_writer_crash(store_root: str, boundary: str) -> None:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(Path(store_root), "ir", "st-ir", origin=0.0, n_facts=8)
    r0 = w240.unified_staged_worker_v240(
        *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1
    )
    if not r0.get("ok"):
        os._exit(90)

    def _hook(stage: str) -> None:
        if stage == boundary:
            os._exit(91)

    w240.unified_staged_worker_v240(
        *a, "S", "p1", 1, 1, 0, z0, 0.5 * z0, X, Y, ids,
        ckpt_version=2, hook=_hook,
    )
    os._exit(92)


def _child_recovery_kill(store_root: str, cut: str) -> None:
    ir = Path(store_root) / "ir"
    stg_p, pub_p, ck_p, mem_p = ir / "stg.db", ir / "pub.db", ir / "idx.npz", ir / "mem.json"
    if cut == "before_ledger_commit":
        def _kill_before(conn: sqlite3.Connection) -> Dict[str, Any]:
            _ = conn
            os._exit(77)
        w240._reconcile_receipts_diff_in_txn = _kill_before  # type: ignore[assignment]
    elif cut == "after_ledger_commit":
        orig_rec = w240.reconcile_and_isolate_receipts_v240

        def _kill_after(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            res = orig_rec(*args, **kwargs)
            os._exit(78 if res.get("ok") else 79)

        w240.reconcile_and_isolate_receipts_v240 = _kill_after  # type: ignore[assignment]

    w240.recover_and_reconcile_v240(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
    os._exit(80)


def _snapshot_store(stg_p: Path, ck_p: Path) -> Dict[str, Any]:
    conn = sqlite3.connect(str(stg_p))
    try:
        sm = w240._read_store_meta_rw(conn)
    finally:
        conn.close()
    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    pend = json.loads(sm.get("pending_op_digests_json", "{}"))
    return {
        "ckpt_version": int(sm["ckpt_version"]) if "ckpt_version" in sm else -1,
        "ckpt_sha256": _sha256_file(ck_p) if ck_p.exists() else "",
        "ledgers_equal": (la == lb),
        "ledger_keys": sorted(la.keys()),
        "pending_count": len(pend),
    }


def _run_interrupted_case(boundary: str, cut: str | None) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        store_root = Path(td) / "live"
        tmpl_root = Path(td) / "tmpl"
        store_root.mkdir(parents=True, exist_ok=True)
        tmpl_root.mkdir(parents=True, exist_ok=True)

        p1 = subprocess.run([sys.executable, __file__, "--child-writer", str(store_root), boundary], check=False)
        rec_rc = None
        if cut is not None:
            p2 = subprocess.run([sys.executable, __file__, "--child-recovery", str(store_root), cut], check=False)
            rec_rc = int(p2.returncode)

        ir = store_root / "ir"
        led_p, stg_p, pub_p, ck_p, mem_p = ir / "led.db", ir / "stg.db", ir / "pub.db", ir / "idx.npz", ir / "mem.json"
        a_tmpl, ids, X, Y, *_ = _setup_store(tmpl_root, "ir", "st-ir", origin=0.0, n_facts=8)
        a_live = (str(led_p), str(stg_p), str(pub_p), str(ck_p), str(mem_p), *a_tmpl[5:])

        r1 = w240.recover_and_reconcile_v240(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
        r2 = w240.recover_and_reconcile_v240(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
        snap = _snapshot_store(stg_p, ck_p)

        rp0 = w240.unified_staged_worker_v240(*a_live, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        rp1 = w240.unified_staged_worker_v240(*a_live, "S", "p1", 1, 1, 0, z0, 0.5 * z0, X, Y, ids, ckpt_version=2)
        snap_after = _snapshot_store(stg_p, ck_p)

        return {
            "boundary": boundary,
            "recovery_cut": cut or "uninterrupted",
            "writer_rc": int(p1.returncode),
            "rec_kill_rc": rec_rc,
            "rec1_ok": bool(r1.get("ok")),
            "rec1_mutated": r1.get("mutated"),
            "rec2_ok": bool(r2.get("ok")),
            "rec2_mutated": r2.get("mutated"),
            "rec2_noop": r2.get("idempotent_noop"),
            "rec2_requires_retry": r2.get("requires_retry"),
            "rec2_outcome": r2.get("outcome"),
            "retry_p0_ok": bool(rp0.get("ok")),
            "retry_p1_ok": bool(rp1.get("ok")),
            "ckpt_version": snap["ckpt_version"],
            "ckpt_sha256": snap["ckpt_sha256"],
            "ledgers_equal": snap["ledgers_equal"],
            "ledger_keys": snap["ledger_keys"],
            "pending_count": snap["pending_count"],
            "post_ver": snap_after["ckpt_version"],
            "post_sha": snap_after["ckpt_sha256"],
            "post_keys": snap_after["ledger_keys"],
            "post_ledgers_equal": snap_after["ledgers_equal"],
            "post_pending": snap_after["pending_count"],
        }


def _hold_exclusive_lock(stg_p: Path, ready: threading.Event, hold_s: float = 0.35) -> None:
    c = sqlite3.connect(str(stg_p), isolation_level=None)
    c.execute("BEGIN IMMEDIATE")
    c.execute("UPDATE store_meta SET value=value WHERE key='ckpt_version'")
    ready.set()
    time.sleep(hold_s)
    c.execute("ROLLBACK")
    c.close()


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--child-writer":
        _child_writer_crash(sys.argv[2], sys.argv[3])
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "--child-recovery":
        _child_recovery_kill(sys.argv[2], sys.argv[3])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    # 1 & 2 & 3: Post-preflight contention, existing contention, legacy migration
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "r240", "st-r240", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        r0 = unified_staged_worker_v234(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"] is True

        # Test #1: Post-preflight lock acquired inside _after_lock_hook!
        threads: List[threading.Thread] = []

        def _grab_after_lock() -> None:
            ev = threading.Event()
            t = threading.Thread(target=_hold_exclusive_lock, args=(stg_p, ev, 0.35), daemon=True)
            t.start()
            threads.append(t)
            ev.wait(timeout=2.0)

        t_pp = time.perf_counter()
        r_pp = w240.recover_and_reconcile_v240(
            stg_p, ck_p, journal_p=pub_p, mem_p=mem_p,
            lock_timeout_s=0.025, _after_lock_hook=_grab_after_lock,
        )
        pp_ms = (time.perf_counter() - t_pp) * 1000.0
        for t in threads:
            t.join(timeout=2.0)

        # Test #2: Already-held exclusive SQLite lock
        ev2 = threading.Event()
        ht2 = threading.Thread(target=_hold_exclusive_lock, args=(stg_p, ev2, 0.35), daemon=True)
        ht2.start()
        ev2.wait(timeout=2.0)
        t_ex = time.perf_counter()
        r_ex = w240.recover_and_reconcile_v240(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=0.025)
        ex_ms = (time.perf_counter() - t_ex) * 1000.0
        ht2.join(timeout=2.0)

        # Test #3: Legacy migration mutation reporting
        r_m1 = w240.recover_and_reconcile_v240(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)
        r_m2 = w240.recover_and_reconcile_v240(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)

    # Test #4: Partial durable mutation reporting
    with tempfile.TemporaryDirectory() as td4:
        sr4 = Path(td4) / "live"
        sr4.mkdir(parents=True, exist_ok=True)
        p_c = subprocess.run([sys.executable, __file__, "--child-writer", str(sr4), "after_journal"], check=False)
        assert p_c.returncode == 91
        ir4 = sr4 / "ir"
        orig_sync = w240.reconcile_and_isolate_receipts_v240

        def _fail_sync(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            _ = (args, kwargs)
            return {"ok": False, "reason": "sqlite_lock_timeout", "mutated": False, "idempotent_noop": False, "requires_retry": True, "outcome": "unchanged"}

        w240.reconcile_and_isolate_receipts_v240 = _fail_sync  # type: ignore[assignment]
        try:
            r_part = w240.recover_and_reconcile_v240(ir4 / "stg.db", ir4 / "idx.npz", journal_p=ir4 / "pub.db", mem_p=ir4 / "mem.json", lock_timeout_s=2.0)
        finally:
            w240.reconcile_and_isolate_receipts_v240 = orig_sync  # type: ignore[assignment]

    # Test #5: Strict 5x2 genuine interrupted recovery matrix
    cases: List[Dict[str, Any]] = []
    strict_passed = 0
    strict_total = 0
    EARLY = ("after_mem_replace", "before_ckpt_replace")
    for b in BOUNDARIES:
        exp_pre_pending = 1 if b in EARLY else 0
        base = _run_interrupted_case(b, None)
        base_ok = bool(
            base["writer_rc"] == 91 and base["rec1_ok"] and base["rec2_ok"]
            and base["rec2_mutated"] is False and base["rec2_noop"] is True
            and base["rec2_requires_retry"] is (b in EARLY)
            and base["ledgers_equal"] and base["pending_count"] == exp_pre_pending
            and base["post_ledgers_equal"] and base["post_pending"] == 0
        )
        base["parity"] = True
        base["pass"] = base_ok
        cases.append(base)
        for cut in RECOVERY_CUTS:
            strict_total += 1
            exp_rc = 77 if cut == "before_ledger_commit" else 78
            res = _run_interrupted_case(b, cut)
            parity = bool(
                res["ckpt_version"] == base["ckpt_version"]
                and res["ckpt_sha256"] == base["ckpt_sha256"]
                and res["ledger_keys"] == base["ledger_keys"]
                and res["post_ver"] == base["post_ver"]
                and res["post_sha"] == base["post_sha"]
                and res["post_keys"] == base["post_keys"]
                and res["retry_p0_ok"] == base["retry_p0_ok"]
                and res["retry_p1_ok"] == base["retry_p1_ok"]
            )
            ok = bool(
                base_ok and res["writer_rc"] == 91 and res["rec_kill_rc"] == exp_rc
                and res["rec1_ok"] and res["rec2_ok"]
                and res["rec2_mutated"] is False and res["rec2_noop"] is True
                and res["rec2_requires_retry"] is (b in EARLY)
                and res["ledgers_equal"] and res["pending_count"] == exp_pre_pending
                and res["post_ledgers_equal"] and res["post_pending"] == 0
                and parity
            )
            res["parity"] = parity
            res["pass"] = ok
            if ok:
                strict_passed += 1
            cases.append(res)

    pp_ok = bool(r_pp.get("ok") is False and r_pp.get("reason") == "sqlite_lock_timeout" and r_pp.get("mutated") is False and r_pp.get("requires_retry") is True and pp_ms < 100.0)
    ex_ok = bool(r_ex.get("ok") is False and r_ex.get("reason") == "sqlite_lock_timeout" and r_ex.get("mutated") is False and ex_ms < 100.0)
    m1_ok = bool(r_m1.get("ok") is True and r_m1.get("mutated") is True and r_m1.get("idempotent_noop") is False)
    m2_ok = bool(r_m2.get("ok") is True and r_m2.get("mutated") is False and r_m2.get("idempotent_noop") is True)
    part_ok = bool(r_part.get("ok") is False and r_part.get("mutated") is True and r_part.get("idempotent_noop") is False and r_part.get("requires_retry") is True and r_part.get("outcome") == "pending")
    ir_ok = bool(strict_passed == strict_total == 10)
    all_ok = bool(pp_ok and ex_ok and m1_ok and m2_ok and part_ok and ir_ok)

    payload: Dict[str, Any] = {
        "round": "240_phaseA",
        "commit": _git_head(),
        "review_commit": "9652adc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round240_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "post_preflight_25ms_vs_350ms": {"ok": r_pp.get("ok"), "reason": r_pp.get("reason"), "mutated": r_pp.get("mutated"), "requires_retry": r_pp.get("requires_retry"), "elapsed_ms": round(pp_ms, 2), "pass": pp_ok},
        "existing_lock_25ms_vs_350ms": {"ok": r_ex.get("ok"), "reason": r_ex.get("reason"), "mutated": r_ex.get("mutated"), "elapsed_ms": round(ex_ms, 2), "pass": ex_ok},
        "legacy_migration_first": {"ok": r_m1.get("ok"), "mutated": r_m1.get("mutated"), "idempotent_noop": r_m1.get("idempotent_noop"), "pass": m1_ok},
        "legacy_migration_second": {"ok": r_m2.get("ok"), "mutated": r_m2.get("mutated"), "idempotent_noop": r_m2.get("idempotent_noop"), "pass": m2_ok},
        "partial_durable_mutation": {"ok": r_part.get("ok"), "reason": r_part.get("reason"), "mutated": r_part.get("mutated"), "idempotent_noop": r_part.get("idempotent_noop"), "requires_retry": r_part.get("requires_retry"), "outcome": r_part.get("outcome"), "pass": part_ok},
        "interrupted_recovery_strict": {"passed": strict_passed, "total": strict_total, "pass": ir_ok, "cases": cases},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R240 PhaseA ok={all_ok} pp={pp_ms:.1f}ms({pp_ok}) ex={ex_ms:.1f}ms({ex_ok}) mig=({m1_ok},{m2_ok}) part={part_ok} ir={strict_passed}/{strict_total}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
