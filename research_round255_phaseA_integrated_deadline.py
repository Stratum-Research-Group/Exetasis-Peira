#!/usr/bin/env python3
"""
research_round255_phaseA_integrated_deadline.py — Round 255 Phase A (#1–#6)
referencing frozen `round241_worker.py`, `round254_worker.py`, `round254b_worker.py`,
and new `round255_worker.py`.

Exercises all 6 Phase A acceptance tests from independent Windows review 00f3849:
  1. 48-trial bounded SQLite deadline matrix using `time.perf_counter()`
     (`{25, 50, 100, 200} ms × {DELETE, WAL} × {reader, writer} × 3`).
  2. Slow callback (`90 ms`) with `50 ms` budget -> must ROLLBACK and return
     `deadline_expired_before_commit` with `0` rows committed.
  3. Controlled mid-callback lock error after `INSERT` -> must ROLLBACK partial
     write before retrying, committing EXACTLY `1` row (zero duplicates).
  4. Real `unified_staged_worker_v255` under competing `DELETE`-mode reader on
     `pub.db`, `led.db`, and `stg.db` (`50 ms` budget) -> structured timeout,
     ZERO unhandled `OperationalError`, durable state unchanged.
  5. Clean commit + idempotent replay under `unified_staged_worker_v255`.

Writes runs_v3/research_round255_phaseA_integrated_deadline/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

import round255_worker as w255
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round255_phaseA_integrated_deadline"

BUDGETS_MS = [25, 50, 100, 200]
JOURNALS = ["DELETE", "WAL"]
MODES = ["reader", "writer"]
REPS = 3


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _hold_blocker(db_p: Path, mode: str, hold_s: float, ready: threading.Event) -> None:
    c = sqlite3.connect(str(db_p), timeout=5.0, isolation_level=None)
    try:
        if mode == "reader":
            c.execute("BEGIN")
            c.execute("SELECT COUNT(*) FROM t").fetchone()
        else:
            c.execute("BEGIN IMMEDIATE")
            c.execute("UPDATE t SET v = v + 1 WHERE id = 1")
        ready.set()
        time.sleep(hold_s)
        if mode == "writer":
            c.execute("COMMIT")
        else:
            c.execute("ROLLBACK")
    finally:
        c.close()


def _run_matrix_48(root: Path) -> Dict[str, Any]:
    counts = {"timely_commit": 0, "late_commit": 0, "timely_timeout": 0, "late_timeout": 0}
    max_overshoot_ms = 0.0
    # Margin allows small OS scheduling jitter while flagging real busy_timeout overruns.
    jitter_tol_ms = 15.0
    idx = 0
    for jmode in JOURNALS:
        for bmode in MODES:
            for bms in BUDGETS_MS:
                for _ in range(REPS):
                    idx += 1
                    db_p = root / f"mx_{idx}.db"
                    c = sqlite3.connect(str(db_p))
                    c.execute(f"PRAGMA journal_mode={jmode}")
                    c.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
                    c.execute("INSERT INTO t VALUES (1, 0)")
                    c.commit()
                    c.close()

                    hold_s = (bms + 80.0) / 1000.0
                    ready = threading.Event()
                    th = threading.Thread(target=_hold_blocker, args=(db_p, bmode, hold_s, ready), daemon=True)
                    th.start()
                    assert ready.wait(timeout=5.0)

                    t0 = time.perf_counter()
                    deadline = t0 + (bms / 1000.0)
                    res = w255.bounded_sqlite_tx_v255(
                        db_p,
                        deadline,
                        lambda conn: conn.execute("UPDATE t SET v = v + 10 WHERE id = 1"),
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    th.join(timeout=5.0)

                    late = elapsed_ms > (bms + jitter_tol_ms)
                    overshoot = max(0.0, elapsed_ms - bms)
                    if overshoot > max_overshoot_ms:
                        max_overshoot_ms = overshoot
                    if res["committed"]:
                        counts["late_commit" if late else "timely_commit"] += 1
                    else:
                        counts["late_timeout" if late else "timely_timeout"] += 1
    return {"counts": counts, "max_overshoot_ms": round(max_overshoot_ms, 3)}


def _test_slow_callback(root: Path) -> Dict[str, Any]:
    db_p = root / "slow_cb.db"
    c = sqlite3.connect(str(db_p))
    c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, tag TEXT)")
    c.commit()
    c.close()

    def _cb(conn: sqlite3.Connection) -> str:
        conn.execute("INSERT INTO items(tag) VALUES ('slow')")
        time.sleep(0.090)
        return "done"

    t0 = time.perf_counter()
    res = w255.bounded_sqlite_tx_v255(db_p, t0 + 0.050, _cb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    c = sqlite3.connect(str(db_p))
    n_rows = int(c.execute("SELECT COUNT(*) FROM items").fetchone()[0])
    c.close()
    ok = (
        res["ok"] is False
        and res["committed"] is False
        and res["reason"] == "deadline_expired_before_commit"
        and n_rows == 0
    )
    return {"ok": ok, "reason": res["reason"], "n_rows": n_rows, "elapsed_ms": round(elapsed_ms, 3)}


def _test_exactly_once_retry(root: Path) -> Dict[str, Any]:
    db_p = root / "retry_once.db"
    c = sqlite3.connect(str(db_p))
    c.execute("CREATE TABLE items (id INTEGER PRIMARY KEY AUTOINCREMENT, tag TEXT)")
    c.commit()
    c.close()

    state = {"calls": 0}

    def _cb(conn: sqlite3.Connection) -> str:
        state["calls"] += 1
        conn.execute("INSERT INTO items(tag) VALUES ('once')")
        if state["calls"] == 1:
            raise sqlite3.OperationalError("database is locked")
        return "ok"

    t0 = time.perf_counter()
    res = w255.bounded_sqlite_tx_v255(db_p, t0 + 0.200, _cb)
    c = sqlite3.connect(str(db_p))
    n_rows = int(c.execute("SELECT COUNT(*) FROM items").fetchone()[0])
    c.close()
    ok = (
        res["ok"] is True
        and res["committed"] is True
        and res["fn_attempts"] == 2
        and n_rows == 1
    )
    return {"ok": ok, "fn_attempts": res["fn_attempts"], "n_rows": n_rows}


def _test_worker_reader_contention(root: Path, target_idx: int, label: str) -> Dict[str, Any]:
    a, ids, X, Y, *_ = _setup_store(root, f"wc_{label}", f"st-{label}", origin=0.0, n_facts=8)
    z0 = np.eye(4, dtype=np.float64)[0]
    r0 = w255.unified_staged_worker_v255(
        *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1
    )
    assert r0["ok"] is True, r0
    target_db = Path(a[target_idx])

    # Ensure DELETE mode so reader genuinely blocks writers on both Linux & Windows
    c = sqlite3.connect(str(target_db))
    c.execute("PRAGMA journal_mode=DELETE")
    tbl = c.execute("SELECT name FROM sqlite_master WHERE type='table' LIMIT 1").fetchone()[0]
    c.close()

    ready = threading.Event()

    def _reader() -> None:
        rc = sqlite3.connect(str(target_db), timeout=5.0, isolation_level=None)
        try:
            rc.execute("BEGIN")
            rc.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
            ready.set()
            time.sleep(0.180)
            rc.execute("ROLLBACK")
        finally:
            rc.close()

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    assert ready.wait(timeout=5.0)

    t0 = time.perf_counter()
    unhandled = None
    res: Dict[str, Any] = {}
    try:
        res = w255.unified_staged_worker_v255(
            *a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=0.050, ckpt_version=2
        )
    except Exception as exc:
        unhandled = f"{type(exc).__name__}: {exc}"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    th.join(timeout=5.0)

    # Confirm p1 did NOT commit
    pub_c = sqlite3.connect(str(a[2]))
    vers = [r[0] for r in pub_c.execute("SELECT version FROM publications ORDER BY version").fetchall()]
    pub_c.close()

    ok = (
        unhandled is None
        and res.get("ok") is False
        and res.get("committed") is False
        and res.get("reason") == "sqlite_lock_timeout"
        and elapsed_ms <= 80.0
        and vers == [1]
    )
    return {
        "ok": ok,
        "unhandled": unhandled,
        "reason": res.get("reason"),
        "committed": res.get("committed"),
        "elapsed_ms": round(elapsed_ms, 3),
        "pub_versions_after": vers,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mx = _run_matrix_48(root)
        slow_cb = _test_slow_callback(root)
        retry_once = _test_exactly_once_retry(root)
        pub_cont = _test_worker_reader_contention(root, 2, "pub")
        led_cont = _test_worker_reader_contention(root, 0, "led")
        stg_cont = _test_worker_reader_contention(root, 1, "stg")

    all_ok = (
        mx["counts"]["late_commit"] == 0
        and mx["counts"]["late_timeout"] == 0
        and slow_cb["ok"] is True
        and retry_once["ok"] is True
        and pub_cont["ok"] is True
        and led_cont["ok"] is True
        and stg_cont["ok"] is True
    )

    out = {
        "round": "255_phaseA_integrated_deadline",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "worker_v254_sha256": _sha256_file(REPO_ROOT / "round254_worker.py"),
        "worker_v254b_sha256": _sha256_file(REPO_ROOT / "round254b_worker.py"),
        "worker_v255_sha256": _sha256_file(REPO_ROOT / "round255_worker.py"),
        "sqlite_version": sqlite3.sqlite_version,
        "clock_domain": "time.perf_counter",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deadline_matrix_48": mx,
        "slow_callback_90ms_vs_50ms": slow_cb,
        "exactly_once_retry_after_partial_insert": retry_once,
        "worker_contention_50ms": {
            "pub_reader": pub_cont,
            "led_reader": led_cont,
            "stg_reader": stg_cont,
        },
        "all_ok": all_ok,
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
