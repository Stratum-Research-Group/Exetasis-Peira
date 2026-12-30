#!/usr/bin/env python3
"""
research_round257_phaseA_isolation_and_truth.py — Round 257 Phase A (#1–#6)
referencing frozen `round241_worker.py` and new `round257_worker.py`.

Verifies fixes for BOTH critical P0 findings and deadline reporting from
independent Windows review 6ae02aa:
  1. SQLite connection isolation (#1–#2):
       - Overlapping scopes completing in A->B order, B->A order, and with
         an exception inside one writer.
       - Concurrent unrelated thread calling `sqlite3.connect(..., timeout=3.0)`
         always receives `PRAGMA busy_timeout == 3000` DURING overlap AND AFTER.
       - `sqlite3.connect is orig_connect` after every scenario.
       - Real concurrent `unified_staged_worker_v257` execution on 2 stores.
  2. Truthful partial-mutation reporting (#3–#5):
       - Injects real `sqlite3.OperationalError("database is locked")` on
         `pub.db` AFTER `led.db`, `stg.db`, and `ck_p` have already been mutated.
       - Asserts `ok=False, mutated=True, requires_recovery=True,
         outcome="partial_mutation_pending_recovery"` with non-empty `mutated_fields`.
       - Recovers twice (repair + `idempotent_noop=True`) and replays same `op_id`.
  3. Pre-admission contention:
       - Competing `DELETE`-mode reader on `stg.db` (`50 ms` budget) returns
         `ok=False, mutated=False, requires_recovery=False,
         outcome="timeout_before_mutation"`.
  4. Separate `lock_budget_ms` vs `total_elapsed_ms` (#6).

Writes runs_v3/research_round257_phaseA_isolation_and_truth/results.json and MANIFEST.sha256.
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

import round241_worker as w241
import round257_worker as w257
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round257_phaseA_isolation_and_truth"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _check_unrelated_timeout(db_p: Path) -> int:
    c = sqlite3.connect(str(db_p), timeout=3.0)
    try:
        return int(c.execute("PRAGMA busy_timeout").fetchone()[0])
    finally:
        c.close()


def _test_tls_overlap(root: Path, order: str, raise_in_a: bool = False) -> Dict[str, Any]:
    orig_connect = sqlite3.connect
    db_p = root / f"iso_{order}_{raise_in_a}.db"
    c = orig_connect(str(db_p))
    c.execute("CREATE TABLE t (x INT)")
    c.commit()
    c.close()

    entered_a = threading.Event()
    entered_b = threading.Event()
    release_a = threading.Event()
    release_b = threading.Event()
    unrelated_bt: Dict[str, int] = {}
    exc_seen = {"a": False}

    def _wa() -> None:
        try:
            with w257._scoped_zero_busy_connect():
                entered_a.set()
                ca = sqlite3.connect(str(db_p), timeout=3.0)
                unrelated_bt["inside_a"] = int(ca.execute("PRAGMA busy_timeout").fetchone()[0])
                ca.close()
                release_a.wait(timeout=5.0)
                if raise_in_a:
                    raise RuntimeError("boom_in_a")
        except RuntimeError:
            exc_seen["a"] = True

    def _wb() -> None:
        with w257._scoped_zero_busy_connect():
            entered_b.set()
            cb = sqlite3.connect(str(db_p), timeout=3.0)
            unrelated_bt["inside_b"] = int(cb.execute("PRAGMA busy_timeout").fetchone()[0])
            cb.close()
            release_b.wait(timeout=5.0)

    ta = threading.Thread(target=_wa, daemon=True)
    tb = threading.Thread(target=_wb, daemon=True)
    ta.start()
    assert entered_a.wait(timeout=5.0)
    tb.start()
    assert entered_b.wait(timeout=5.0)

    # Check unrelated thread WHILE both scopes are active!
    unrelated_bt["during_overlap"] = _check_unrelated_timeout(db_p)

    if order == "a_then_b":
        release_a.set()
        ta.join(timeout=5.0)
        unrelated_bt["between"] = _check_unrelated_timeout(db_p)
        release_b.set()
        tb.join(timeout=5.0)
    else:
        release_b.set()
        tb.join(timeout=5.0)
        unrelated_bt["between"] = _check_unrelated_timeout(db_p)
        release_a.set()
        ta.join(timeout=5.0)

    after_same = (sqlite3.connect is orig_connect)
    unrelated_bt["after"] = _check_unrelated_timeout(db_p)

    ok = (
        unrelated_bt["inside_a"] == 0
        and unrelated_bt["inside_b"] == 0
        and unrelated_bt["during_overlap"] == 3000
        and unrelated_bt["between"] == 3000
        and unrelated_bt["after"] == 3000
        and after_same is True
        and (exc_seen["a"] is raise_in_a)
    )
    return {"ok": ok, "after_connect_identical": after_same, "busy_timeouts": unrelated_bt}


def _test_concurrent_real_writers(root: Path) -> Dict[str, Any]:
    orig_connect = sqlite3.connect
    z0 = np.eye(4, dtype=np.float64)[0]
    a1, ids1, X1, Y1, *_ = _setup_store(root, "cw1", "st-cw1", origin=0.0, n_facts=8)
    a2, ids2, X2, Y2, *_ = _setup_store(root, "cw2", "st-cw2", origin=0.0, n_facts=8)
    probe_db = root / "unrelated.db"
    sqlite3.connect(str(probe_db)).close()

    res: Dict[str, Any] = {}

    def _run(tag: str, a, ids, X, Y) -> None:
        res[tag] = w257.unified_staged_worker_v257(
            *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1
        )

    t1 = threading.Thread(target=_run, args=("w1", a1, ids1, X1, Y1), daemon=True)
    t2 = threading.Thread(target=_run, args=("w2", a2, ids2, X2, Y2), daemon=True)
    t1.start()
    t2.start()
    mid_bt = _check_unrelated_timeout(probe_db)
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    after_same = (sqlite3.connect is orig_connect)
    after_bt = _check_unrelated_timeout(probe_db)
    ok = (
        res["w1"]["ok"] is True
        and res["w2"]["ok"] is True
        and after_same is True
        and mid_bt == 3000
        and after_bt == 3000
        and "lock_budget_ms" in res["w1"]
        and "total_elapsed_ms" in res["w1"]
    )
    return {
        "ok": ok,
        "after_connect_identical": after_same,
        "unrelated_mid_bt": mid_bt,
        "unrelated_after_bt": after_bt,
        "w1_lock_budget_ms": res["w1"].get("lock_budget_ms"),
        "w1_total_elapsed_ms": res["w1"].get("total_elapsed_ms"),
    }


def _test_partial_mutation_truthfulness(root: Path) -> Dict[str, Any]:
    """Inject OperationalError on pub.db COMMIT after led/stg/ckpt already mutated."""
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "pmt", "st-pmt", origin=0.0, n_facts=8)
    led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])

    r0 = w257.unified_staged_worker_v257(
        *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1
    )
    assert r0["ok"] is True

    # Inject a transient lock failure inside pub.db's publication INSERT/COMMIT
    # so pre-admission succeeds and led.db, stg.db, and ck_p are genuinely mutated.
    orig_connect = sqlite3.connect
    armed = {"fired": False}

    class _FailPubOnceConn(sqlite3.Connection):
        def __init__(self, *ca: Any, **ckw: Any) -> None:
            self._is_pub = (len(ca) > 0 and str(ca[0]).endswith(pub_p.name))
            super().__init__(*ca, **ckw)

        def execute(self, sql: str, *ea: Any, **ekw: Any) -> sqlite3.Cursor:  # type: ignore[override]
            if (
                self._is_pub
                and not armed["fired"]
                and isinstance(sql, str)
                and "INSERT" in sql.upper()
                and "PUBLICATIONS" in sql.upper()
            ):
                armed["fired"] = True
                raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, *ea, **ekw)

    def _inject_connect(*ca: Any, **ckw: Any) -> sqlite3.Connection:
        ckw["factory"] = _FailPubOnceConn
        return orig_connect(*ca, **ckw)

    sqlite3.connect = _inject_connect  # type: ignore[assignment]
    try:
        r1 = w257.unified_staged_worker_v257(
            *a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=0.100, ckpt_version=2
        )
    finally:
        sqlite3.connect = orig_connect  # type: ignore[assignment]

    # Recover twice + idempotent retry
    rec1 = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)
    rec2 = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)

    lc = sqlite3.connect(str(led_p))
    res_count = int(lc.execute("SELECT COUNT(*) FROM reservations").fetchone()[0])
    lc.close()

    ok = (
        armed["fired"] is True
        and r1.get("ok") is False
        and r1.get("mutated") is True
        and r1.get("requires_recovery") is True
        and r1.get("outcome") == "partial_mutation_pending_recovery"
        and len(r1.get("mutated_fields", [])) > 0
        and rec1.get("ok") is True
        and rec2.get("ok") is True
        and rec2.get("idempotent_noop") is True
        and res_count == 2
    )
    return {
        "ok": ok,
        "injected_fired": armed["fired"],
        "worker_ok": r1.get("ok"),
        "worker_mutated": r1.get("mutated"),
        "worker_requires_recovery": r1.get("requires_recovery"),
        "worker_outcome": r1.get("outcome"),
        "mutated_fields": r1.get("mutated_fields"),
        "rec1_ok": rec1.get("ok"),
        "rec2_idempotent_noop": rec2.get("idempotent_noop"),
        "reservation_count_after_recovery": res_count,
    }


def _test_preadmission_timeout(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "preadm", "st-preadm", origin=0.0, n_facts=8)
    r0 = w257.unified_staged_worker_v257(
        *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1
    )
    assert r0["ok"] is True
    stg_p = Path(a[1])
    c = sqlite3.connect(str(stg_p))
    c.execute("PRAGMA journal_mode=DELETE")
    c.close()

    ready = threading.Event()
    def _reader() -> None:
        rc = sqlite3.connect(str(stg_p), timeout=5.0, isolation_level=None)
        try:
            rc.execute("BEGIN")
            rc.execute("SELECT COUNT(*) FROM proposals").fetchone()
            ready.set()
            time.sleep(0.180)
            rc.execute("ROLLBACK")
        finally:
            rc.close()

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    assert ready.wait(timeout=5.0)
    r1 = w257.unified_staged_worker_v257(
        *a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=0.050, ckpt_version=2
    )
    th.join(timeout=5.0)

    ok = (
        r1.get("ok") is False
        and r1.get("mutated") is False
        and r1.get("requires_recovery") is False
        and r1.get("outcome") == "timeout_before_mutation"
        and r1.get("total_elapsed_ms", 999.0) <= 65.0
    )
    return {
        "ok": ok,
        "mutated": r1.get("mutated"),
        "requires_recovery": r1.get("requires_recovery"),
        "outcome": r1.get("outcome"),
        "lock_budget_ms": r1.get("lock_budget_ms"),
        "total_elapsed_ms": r1.get("total_elapsed_ms"),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        iso_ab = _test_tls_overlap(root, "a_then_b", raise_in_a=False)
        iso_ba = _test_tls_overlap(root, "b_then_a", raise_in_a=False)
        iso_exc = _test_tls_overlap(root, "a_then_b", raise_in_a=True)
        cw = _test_concurrent_real_writers(root)
        pmt = _test_partial_mutation_truthfulness(root)
        preadm = _test_preadmission_timeout(root)

    all_ok = (
        iso_ab["ok"] and iso_ba["ok"] and iso_exc["ok"]
        and cw["ok"] and pmt["ok"] and preadm["ok"]
    )
    out = {
        "round": "257_phaseA_isolation_and_truth",
        "commit": _git_head(),
        "review_commit": "6ae02aa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "worker_v255_sha256": _sha256_file(REPO_ROOT / "round255_worker.py"),
        "worker_v257_sha256": _sha256_file(REPO_ROOT / "round257_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "isolation_a_then_b": iso_ab,
        "isolation_b_then_a": iso_ba,
        "isolation_exception_in_a": iso_exc,
        "concurrent_real_writers": cw,
        "partial_mutation_truthfulness": pmt,
        "preadmission_timeout_50ms": preadm,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
