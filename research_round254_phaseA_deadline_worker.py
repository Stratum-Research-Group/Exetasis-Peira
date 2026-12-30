#!/usr/bin/env python3
"""
research_round254_phaseA_deadline_worker.py — Round 254 Phase A (#6–#7)
Verifies versioned `round254_worker.py` (leaving `round241_worker.py` frozen!):
  1. 48-trial `bounded_sqlite_tx_v254` contention matrix:
     `{25, 50, 100, 200} ms x {DELETE, WAL} x {reader, writer} x 3`
     Requires `0` late commits and `0` late timeouts!
  2. Live `unified_staged_worker_v254` clean commit + replay idempotency
     + contended `pub.db` writer timeout (25 ms budget vs 200 ms holder)
     returning structured `sqlite_lock_timeout` with `mutated=False`!

Writes runs_v3/research_round254_phaseA_deadline_worker/results.json and MANIFEST.sha256.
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

import round254_worker as w254
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round254_phaseA_deadline_worker"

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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = {"timely_commit": 0, "late_commit": 0, "timely_timeout": 0, "late_timeout": 0}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for budget in BUDGETS_MS:
            hold_s = (budget + 50) / 1000.0
            for mode in MODES:
                for blocker in BLOCKERS:
                    for tr in range(TRIALS):
                        db_p = root / f"w254_{budget}_{mode}_{blocker}_{tr}.db"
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

                        dl = time.monotonic() + budget / 1000.0
                        res = w254.bounded_sqlite_tx_v254(
                            db_p, dl, lambda c: c.execute("INSERT INTO kv VALUES (?)", (f"w{tr}",))
                        )
                        th.join(timeout=2.0)
                        timely = float(res["elapsed_ms"]) <= (budget + 5.0)
                        cls = (
                            ("timely_commit" if timely else "late_commit")
                            if res["ok"]
                            else ("timely_timeout" if timely else "late_timeout")
                        )
                        counts[cls] += 1

        # 2. Live worker commit + replay + contended pub.db timeout
        z0 = np.eye(4, dtype=np.float64)[0]
        a, ids, X, Y, *_ = _setup_store(root, "w254live", "st-w254", origin=0.0, n_facts=8)
        r_ok = w254.unified_staged_worker_v254(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        r_rep = w254.unified_staged_worker_v254(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)

        pub_p = Path(a[2])
        ready_p = threading.Event()

        def _hold_pub() -> None:
            ch = sqlite3.connect(str(pub_p), timeout=5.0, isolation_level=None)
            try:
                ch.execute("BEGIN IMMEDIATE")
                ready_p.set()
                time.sleep(0.20)
                ch.execute("ROLLBACK")
            finally:
                ch.close()

        thp = threading.Thread(target=_hold_pub, daemon=True)
        thp.start()
        ready_p.wait(timeout=2.0)
        ts = time.monotonic()
        r_to = w254.unified_staged_worker_v254(
            *a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids,
            lock_timeout_s=0.025, ckpt_version=2,
        )
        to_ms = round((time.monotonic() - ts) * 1000.0, 2)
        thp.join(timeout=2.0)

    worker_checks = {
        "clean_commit_ok": bool(r_ok.get("ok") is True and r_ok.get("committed") is True),
        "idempotent_replay_ok": bool(r_rep.get("ok") is True and r_rep.get("mutated") is False),
        "contended_pub_timeout_ok": bool(
            r_to.get("ok") is False
            and r_to.get("reason") == "sqlite_lock_timeout"
            and r_to.get("mutated") is False
            and to_ms <= 35.0
        ),
        "contended_pub_elapsed_ms": to_ms,
    }
    all_ok = bool(
        counts["late_commit"] == 0
        and counts["late_timeout"] == 0
        and worker_checks["clean_commit_ok"]
        and worker_checks["idempotent_replay_ok"]
        and worker_checks["contended_pub_timeout_ok"]
    )

    payload: Dict[str, Any] = {
        "round": "254_phaseA_deadline_worker",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "worker_v254_sha256": _sha256_file(REPO_ROOT / "round254_worker.py"),
        "sqlite_version": sqlite3.sqlite_version,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deadline_matrix_counts": counts,
        "worker_checks": worker_checks,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R254 PhaseA ok={all_ok} counts={counts} worker={worker_checks}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
