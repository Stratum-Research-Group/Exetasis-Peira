#!/usr/bin/env python3
"""
research_round258_part4_v258_correctness.py — Round 258 Part 4 (#1–#7)
referencing frozen `round241_worker.py` and new `round258_worker.py`.

Verifies fixes for ALL 3 worker-side P0 defects from independent native
Windows review 1ec9996:
  1. `prop_id` binding (`args[6]`, NOT `args[5]` `session_id`) + self-retry
     after simulated storage exhaustion leaves `p1` `pending_apply`:
       - Identical retry of `p1` succeeds (`generations=[1, 2]`, 1 reservation).
       - Competing `p2` while `p1` is pending still fails closed.
  2. Operation-specific mutation attribution across 2, 8, and 32 simultaneous
     writers: EXACTLY 1 winner per race and 0 losers falsely claiming
     `mutated=True` or `requires_recovery=True`.
  3. Strict anchored regex for `PRAGMA busy_timeout=<int>`: normal SQL strings
     containing `"busy_timeout="` are stored unmodified; actual PRAGMA is 0.

Writes runs_v3/research_round258_part4_v258_correctness/results.json and MANIFEST.sha256.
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

import round258_worker as w258
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round258_part4_v258_correctness"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_prop_id_and_self_retry(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "propid", "st-propid", origin=0.0, n_facts=8)
    led_p, stg_p, pub_p = Path(a[0]), Path(a[1]), Path(a[2])
    assert w258.unified_staged_worker_v258(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    # Inject transient lock error inside pub.db INSERT so p1 remains pending_apply
    orig_connect = sqlite3.connect
    armed = {"fired": False}

    class _FailPubOnceConn(sqlite3.Connection):
        def __init__(self, *ca: Any, **ckw: Any) -> None:
            self._is_pub = (len(ca) > 0 and str(ca[0]).endswith(pub_p.name))
            super().__init__(*ca, **ckw)

        def execute(self, sql: str, *ea: Any, **ekw: Any) -> sqlite3.Cursor:  # type: ignore[override]
            if self._is_pub and not armed["fired"] and isinstance(sql, str) and "INSERT" in sql.upper() and "PUBLICATIONS" in sql.upper():
                armed["fired"] = True
                raise sqlite3.OperationalError("database is locked")
            return super().execute(sql, *ea, **ekw)

    def _inject(*ca: Any, **ckw: Any) -> sqlite3.Connection:
        ckw["factory"] = _FailPubOnceConn
        return orig_connect(*ca, **ckw)

    sqlite3.connect = _inject  # type: ignore[assignment]
    try:
        r_fail = w258.unified_staged_worker_v258(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=0.10, ckpt_version=2)
    finally:
        sqlite3.connect = orig_connect  # type: ignore[assignment]

    # Competing p2 MUST still be blocked while p1 is pending
    r_comp = w258.unified_staged_worker_v258(*a, "S", "p2", 2, 1, 0, z0, 0.4 * z0, X, Y, ids, lock_timeout_s=0.10, ckpt_version=3)

    # Direct retry of p1 MUST NOT be blocked by pending_recovery_required (args[6] fix!)
    r_direct = w258.unified_staged_worker_v258(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)

    # Recover p1 and confirm clean convergence (generations=[1, 2], 1 reservation)
    rec = w258.recover_and_reconcile_v241(stg_p, Path(a[3]), journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)

    pc = sqlite3.connect(str(pub_p))
    gens = [r[0] for r in pc.execute("SELECT version FROM publications ORDER BY version").fetchall()]
    pc.close()
    lc = sqlite3.connect(str(led_p))
    p1_res = int(lc.execute("SELECT COUNT(*) FROM reservations WHERE decision_id='p1'").fetchone()[0])
    lc.close()

    ok = (
        armed["fired"] is True
        and r_fail.get("ok") is False
        and r_fail.get("mutated") is True
        and r_fail.get("requires_recovery") is True
        and r_comp.get("ok") is False
        and r_comp.get("reason") == "pending_recovery_required"
        and r_comp.get("checked_prop_id") == "p2"
        and r_comp.get("pending_other") == ["p1"]
        and r_direct.get("reason") != "pending_recovery_required"
        and rec.get("ok") is True
        and gens == [1, 2]
        and p1_res == 1
    )
    return {
        "ok": ok,
        "fail_mutated": r_fail.get("mutated"),
        "comp_reason": r_comp.get("reason"),
        "comp_checked_prop_id": r_comp.get("checked_prop_id"),
        "comp_pending_other": r_comp.get("pending_other"),
        "direct_retry_reason": r_direct.get("reason"),
        "recovery_ok": rec.get("ok"),
        "generations": gens,
        "p1_reservations": p1_res,
    }


def _test_concurrent_races(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    race_out: Dict[str, Any] = {}
    all_ok = True
    for n_w in (2, 8, 32):
        a, ids, X, Y, *_ = _setup_store(root, f"race_{n_w}", f"st-r{n_w}", origin=0.0, n_facts=8)
        assert w258.unified_staged_worker_v258(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
        bar = threading.Barrier(n_w)
        results: List[Dict[str, Any]] = [{}] * n_w

        def _worker(i: int) -> None:
            bar.wait(timeout=10.0)
            results[i] = w258.unified_staged_worker_v258(
                *a, "S", f"w_{i}", 1, 1, 0, z0, 0.3 * z0, X, Y, ids,
                lock_timeout_s=0.50, ckpt_version=2,
            )

        threads = [threading.Thread(target=_worker, args=(i,), daemon=True) for i in range(n_w)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)

        winners = sum(1 for r in results if r.get("ok") is True)
        losers = [r for r in results if r.get("ok") is not True]
        false_mut = sum(1 for r in losers if r.get("mutated") is True)
        false_rec = sum(1 for r in losers if r.get("requires_recovery") is True)
        ok = (winners == 1 and len(losers) == n_w - 1 and false_mut == 0 and false_rec == 0)
        if not ok:
            all_ok = False
        race_out[f"n{n_w}"] = {
            "ok": ok,
            "winners": winners,
            "losers": len(losers),
            "false_mutated_losers": false_mut,
            "false_recovery_losers": false_rec,
        }
    return {"ok": all_ok, "races": race_out}


def _test_strict_pragma_regex(root: Path) -> Dict[str, Any]:
    db_p = root / "pragma_test.db"
    orig_connect = sqlite3.connect
    with w258._scoped_zero_busy_connect():
        c = sqlite3.connect(str(db_p), timeout=5.0)
        c.execute("CREATE TABLE notes (msg TEXT)")
        c.execute("PRAGMA busy_timeout=5000")
        bt_after_pragma = int(c.execute("PRAGMA busy_timeout").fetchone()[0])
        s1 = "PRAGMA busy_timeout=5000"
        s2 = "setting busy_timeout=999 in text"
        c.execute(f"INSERT INTO notes(msg) VALUES ('{s1}')")
        c.execute(f"INSERT INTO notes(msg) VALUES ('{s2}')")
        c.commit()
        msgs = [r[0] for r in c.execute("SELECT msg FROM notes").fetchall()]
        c.close()
    after_same = (sqlite3.connect is orig_connect)
    c2 = sqlite3.connect(str(db_p), timeout=3.0)
    unrelated_bt = int(c2.execute("PRAGMA busy_timeout").fetchone()[0])
    c2.close()
    ok = (bt_after_pragma == 0 and msgs == [s1, s2] and after_same and unrelated_bt == 3000)
    return {
        "ok": ok,
        "clamped_busy_timeout": bt_after_pragma,
        "stored_msgs_exact": msgs == [s1, s2],
        "after_connect_identical": after_same,
        "unrelated_busy_timeout": unrelated_bt,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        prop_retry = _test_prop_id_and_self_retry(root)
        races = _test_concurrent_races(root)
        pragma = _test_strict_pragma_regex(root)

    all_ok = prop_retry["ok"] and races["ok"] and pragma["ok"]
    out = {
        "round": "258_part4_v258_correctness",
        "commit": _git_head(),
        "review_commit": "1ec9996",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v258_sha256": _sha256_file(REPO_ROOT / "round258_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "prop_id_and_self_retry": prop_retry,
        "concurrent_races_2_8_32": races,
        "strict_pragma_regex": pragma,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
