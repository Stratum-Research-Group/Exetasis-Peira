#!/usr/bin/env python3
"""
research_round241_part4_timeouts_dirty_crash.py — Round 241 Part 4 (#3 & #6)
referencing frozen `round241_worker.py` (`11382e622462...`):
  - #3 Timeout distributions across 25 / 50 / 100 ms contention budgets
       (20 trials each against a 350 ms held exclusive SQLite lock on
       `stg.db` AND `pub.db`). Reports p50, p95, max, and overshoot ms.
  - #6 Dirty-transaction crash recovery:
       Child executes genuine uncommitted receipt-ledger SQLite writes
       inside `BEGIN IMMEDIATE` and exits `os._exit(77)` inside
       `_before_commit_hook` before `COMMIT`. Parent verifies atomic
       rollback (`op_ledger_json == {}`), then verifies recovery succeeds
       (`mutated=True` then `idempotent_noop=True`).

Writes runs_v3/research_round241_part4_timeouts_dirty_crash/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part4_timeouts_dirty_crash"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _child_dirty_kill(stg_p: str, ck_p: str) -> None:
    def _kill() -> None:
        os._exit(77)

    w241.reconcile_and_isolate_receipts_v241(
        stg_p, ck_p=ck_p, lock_timeout_s=2.0, _before_commit_hook=_kill
    )
    os._exit(78)


def _bench_budget(stg_p: Path, pub_p: Path, ck_p: Path, mem_p: Path, target_db: Path, stmt: str, budget_ms: int, trials: int = 20) -> Dict[str, Any]:
    lats: List[float] = []
    structured_ok = 0
    for _ in range(trials):
        ready = threading.Event()
        stop = threading.Event()

        def _hold() -> None:
            c = sqlite3.connect(str(target_db), isolation_level=None)
            c.execute("BEGIN EXCLUSIVE")
            c.execute(stmt)
            ready.set()
            stop.wait(timeout=1.0)
            c.execute("ROLLBACK")
            c.close()

        ht = threading.Thread(target=_hold, daemon=True)
        ht.start()
        ready.wait(timeout=2.0)
        t0 = time.perf_counter()
        r = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=budget_ms / 1000.0)
        ms = (time.perf_counter() - t0) * 1000.0
        stop.set()
        ht.join(timeout=2.0)
        lats.append(ms)
        if r.get("ok") is False and r.get("reason") == "sqlite_lock_timeout" and r.get("mutated") is False:
            structured_ok += 1

    arr = np.array(lats, dtype=np.float64)
    p50 = float(np.median(arr))
    p95 = float(np.quantile(arr, 0.95))
    mx = float(np.max(arr))
    return {
        "target": target_db.name,
        "budget_ms": budget_ms,
        "trials": trials,
        "structured_timeouts": structured_ok,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(mx, 2),
        "p95_overshoot_ms": round(p95 - budget_ms, 2),
        "ok": bool(structured_ok == trials and mx < budget_ms + 75.0),
    }


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--child-dirty":
        _child_dirty_kill(sys.argv[2], sys.argv[3])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    # #3 Timeout distributions across 25 / 50 / 100 ms on stg.db and pub.db
    dist_rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "t241", "st-t241", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        r0 = w241.unified_staged_worker_v241(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"] is True
        c_m = sqlite3.connect(str(pub_p), isolation_level=None)
        c_m.execute("PRAGMA journal_mode=DELETE")
        c_m.close()

        for bms in (25, 50, 100):
            dist_rows.append(_bench_budget(stg_p, pub_p, ck_p, mem_p, stg_p, "UPDATE store_meta SET value=value WHERE key='ckpt_version'", bms, trials=20))
            dist_rows.append(_bench_budget(stg_p, pub_p, ck_p, mem_p, pub_p, "UPDATE publications SET version=version WHERE rowid=1", bms, trials=20))

    # #6 Dirty-transaction crash recovery
    with tempfile.TemporaryDirectory() as td6:
        a6, ids6, X6, Y6, *_ = _setup_store(Path(td6), "d241", "st-d241", origin=0.0, n_facts=8)
        stg6, pub6, ck6, mem6 = Path(a6[1]), Path(a6[2]), Path(a6[3]), Path(a6[4])
        r06 = unified_staged_worker_v234(*a6, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X6, Y6, ids6, ckpt_version=1)
        assert r06["ok"] is True

        p_kill = subprocess.run([sys.executable, __file__, "--child-dirty", str(stg6), str(ck6)], check=False)
        conn_c = sqlite3.connect(str(stg6))
        try:
            sm_rb = w241._read_store_meta_rw(conn_c)
        finally:
            conn_c.close()
        rb_keys = sorted(json.loads(sm_rb.get("op_ledger_json", "{}")).keys())

        r_rec1 = w241.recover_and_reconcile_v241(stg6, ck6, journal_p=pub6, mem_p=mem6, lock_timeout_s=2.0)
        r_rec2 = w241.recover_and_reconcile_v241(stg6, ck6, journal_p=pub6, mem_p=mem6, lock_timeout_s=2.0)
        conn_f = sqlite3.connect(str(stg6))
        try:
            sm_f = w241._read_store_meta_rw(conn_f)
        finally:
            conn_f.close()
        la_f = json.loads(sm_f.get("op_ledger_json", "{}"))
        lb_f = json.loads(sm_f.get("op_receipt_ledger_json", "{}"))

        dirty_ok = bool(
            p_kill.returncode == 77
            and rb_keys == []
            and r_rec1.get("ok") is True and r_rec1.get("mutated") is True and r_rec1.get("idempotent_noop") is False
            and r_rec2.get("ok") is True and r_rec2.get("mutated") is False and r_rec2.get("idempotent_noop") is True
            and la_f == lb_f and sorted(la_f.keys()) == ["p0"]
        )

    dist_ok = all(r["ok"] for r in dist_rows)
    all_ok = bool(dist_ok and dirty_ok)
    payload: Dict[str, Any] = {
        "round": "241_part4_timeouts_dirty_crash",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item3_timeout_distributions": dist_rows,
        "item6_dirty_txn_crash_recovery": {
            "kill_rc": int(p_kill.returncode),
            "ledger_keys_after_crash_rollback": rb_keys,
            "rec1_mutated": r_rec1.get("mutated"),
            "rec2_noop": r_rec2.get("idempotent_noop"),
            "final_ledger_keys": sorted(la_f.keys()),
            "ledgers_equal": (la_f == lb_f),
            "ok": dirty_ok,
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p4 ok={all_ok} dist_ok={dist_ok} dirty_ok={dirty_ok}(rb={rb_keys},final={sorted(la_f.keys())})")
    for r in dist_rows:
        print(f"  {r['target']:6s} {r['budget_ms']:3d}ms: ok={r['structured_timeouts']}/{r['trials']} p50={r['p50_ms']}ms p95={r['p95_ms']}ms max={r['max_ms']}ms (ov95={r['p95_overshoot_ms']:+.2f}ms)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
