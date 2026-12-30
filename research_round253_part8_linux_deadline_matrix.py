#!/usr/bin/env python3
"""
research_round253_part8_linux_deadline_matrix.py — Round 253 Part 8 (#7)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Executes the exact 48-trial SQLite contention deadline matrix matching
  independent Windows review 2844ff1 on Linux:
    - Budgets:   `{25, 50, 100, 200}` ms
    - Modes:     `{DELETE, WAL}`
    - Blockers:  `{reader, writer}` (held for `budget + 50 ms`)
    - Trials:    3 per cell (48 total, NO injected precommit delays)
  Classifies every trial as `timely_commit`, `late_commit`,
  `timely_timeout`, or `late_timeout` using a single monotonic remaining-time
  retry helper (zero busy_timeout floor above remaining budget!).

Writes runs_v3/research_round253_part8_linux_deadline_matrix/results.json and MANIFEST.sha256.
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

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round253_part8_linux_deadline_matrix"

BUDGETS_MS = [25, 50, 100, 200]
MODES = ["DELETE", "WAL"]
BLOCKERS = ["reader", "writer"]
TRIALS = 3


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _bounded_write(db_p: Path, mode: str, val: str, budget_ms: int) -> tuple[bool, float, str]:
    t0 = time.monotonic()
    deadline = t0 + budget_ms / 1000.0
    conn = sqlite3.connect(str(db_p), timeout=0.0, isolation_level=None)
    try:
        conn.execute("PRAGMA busy_timeout=0")
        in_tx = False
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                if in_tx:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                return False, (time.monotonic() - t0) * 1000.0, "timeout"
            try:
                if not in_tx:
                    conn.execute("BEGIN IMMEDIATE")
                    in_tx = True
                    conn.execute("INSERT INTO kv VALUES (?)", (val,))
                conn.execute("COMMIT")
                return True, (time.monotonic() - t0) * 1000.0, "committed"
            except sqlite3.OperationalError as e:
                if "locked" not in str(e).lower() and "busy" not in str(e).lower():
                    raise
                sleep_s = min(0.002, max(0.0, deadline - time.monotonic()))
                if sleep_s <= 0.0:
                    if in_tx:
                        try:
                            conn.execute("ROLLBACK")
                        except Exception:
                            pass
                    return False, (time.monotonic() - t0) * 1000.0, "timeout"
                time.sleep(sleep_s)
    finally:
        conn.close()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {"timely_commit": 0, "late_commit": 0, "timely_timeout": 0, "late_timeout": 0}
    cells: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for budget in BUDGETS_MS:
            hold_s = (budget + 50) / 1000.0
            for mode in MODES:
                for blocker in BLOCKERS:
                    outcomes = []
                    elapseds = []
                    for tr in range(TRIALS):
                        db_p = root / f"m_{budget}_{mode}_{blocker}_{tr}.db"
                        c0 = sqlite3.connect(str(db_p))
                        c0.execute(f"PRAGMA journal_mode={mode}")
                        c0.execute("CREATE TABLE kv (v TEXT)")
                        c0.execute("INSERT INTO kv VALUES ('init')")
                        c0.commit()
                        c0.close()

                        ready = threading.Event()

                        def _hold() -> None:
                            ch = sqlite3.connect(str(db_p), timeout=5.0, isolation_level=None)
                            try:
                                if blocker == "reader":
                                    ch.execute("BEGIN")
                                    ch.execute("SELECT COUNT(*) FROM kv").fetchone()
                                else:
                                    ch.execute("BEGIN IMMEDIATE")
                                    ch.execute("INSERT INTO kv VALUES ('blk')")
                                ready.set()
                                time.sleep(hold_s)
                                ch.execute("COMMIT" if blocker == "writer" else "ROLLBACK")
                            finally:
                                ch.close()

                        th = threading.Thread(target=_hold, daemon=True)
                        th.start()
                        ready.wait(timeout=2.0)

                        ok, el_ms, status = _bounded_write(db_p, mode, f"w{tr}", budget)
                        th.join(timeout=2.0)
                        timely = el_ms <= (budget + 5.0)
                        cls = (
                            ("timely_commit" if timely else "late_commit")
                            if status == "committed"
                            else ("timely_timeout" if timely else "late_timeout")
                        )
                        counts[cls] += 1
                        outcomes.append(cls)
                        elapseds.append(round(el_ms, 2))
                    cells.append({
                        "budget_ms": budget, "mode": mode, "blocker": blocker,
                        "elapsed_ms": elapseds, "outcomes": outcomes,
                    })
                    print(f"  [{budget:3d}ms|{mode:6s}|{blocker:6s}] {elapseds} -> {outcomes}")

    all_ok = bool(counts["late_commit"] == 0 and counts["late_timeout"] == 0)
    payload: Dict[str, Any] = {
        "round": "253_part8_linux_deadline_matrix",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "sqlite_version": sqlite3.sqlite_version,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_trials": sum(counts.values()),
        "counts": counts,
        "cells": cells,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R253p8 ok={all_ok} sqlite={sqlite3.sqlite_version} counts={counts}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
