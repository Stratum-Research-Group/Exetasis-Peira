#!/usr/bin/env python3
"""
research_round260_phaseA_v260_fixes.py — Round 260 Phase A (#1–#6)
referencing frozen `round241_worker.py` and new `round260_worker.py`.

Verifies ALL 4 worker-side findings from independent native Windows review 0753a84:
  1. Conflicting retry preserves original pending digest (#1–#2):
       - Injects `OSError(ENOSPC)` on checkpoint `os.replace` during `p1`.
       - Asserts structured dict (`reason="storage_exhausted"`, `errno=28`,
         `mutated=True`, `requires_recovery=True`, `recovery_action` present).
       - Submits conflicting payload for `p1`; asserts rejected AND original
         `pending_op_digests_json["p1"]` is preserved identically.
       - Asserts competing `p2` is still blocked (`pending_recovery_required`).
  2. SQLite timeout consistency (#5):
       - Direct `PRAGMA busy_timeout=987`, parenthesized `PRAGMA busy_timeout(654)`,
         `cursor.execute(...)`, and `executescript("PRAGMA busy_timeout=321;")`
         are ALL clamped to `0`, while ordinary SQL strings are preserved verbatim.
  3. Store-lock lifecycle reclamation (#6):
       - 10,000 distinct store-lock lifetimes leave `_active_store_lock_count() == 0`.
  4. 2 / 8 / 32 concurrent writer races:
       - 1 winner per race, 0/39 false mutated/recovery losers.

Writes runs_v3/research_round260_phaseA_v260_fixes/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import gc
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round260_worker as w260
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round260_phaseA_v260_fixes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_enospc_and_conflicting_retry(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "enospc", "st-enospc", origin=0.0, n_facts=8)
    stg_p, pub_p, ck_p = Path(a[1]), Path(a[2]), Path(a[3])
    assert w260.unified_staged_worker_v260(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    # Inject OSError(28, ENOSPC) on os.replace targeting ck_p
    orig_replace = os.replace
    armed = {"fired": False}

    def _fail_replace(src: Any, dst: Any) -> None:
        if not armed["fired"] and ck_p.name in str(dst):
            armed["fired"] = True
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_replace(src, dst)

    os.replace = _fail_replace  # type: ignore[assignment]
    try:
        r_enospc = w260.unified_staged_worker_v260(
            *a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2
        )
    finally:
        os.replace = orig_replace  # type: ignore[assignment]

    pending_after_enospc = w260._read_pending_dict(stg_p) or {}
    p1_digest_before = pending_after_enospc.get("p1")

    # Submit conflicting payload with same prop_id="p1"
    r_conflict = w260.unified_staged_worker_v260(
        *a, "S", "p1", 1, 1, 0, z0, 0.9 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2
    )
    pending_after_conflict = w260._read_pending_dict(stg_p) or {}
    p1_digest_after = pending_after_conflict.get("p1")

    # Competing p2 MUST still fail closed
    r_comp = w260.unified_staged_worker_v260(
        *a, "S", "p2", 2, 1, 0, z0, 0.4 * z0, X, Y, ids, lock_timeout_s=0.10, ckpt_version=3
    )

    ok = (
        armed["fired"] is True
        and r_enospc.get("ok") is False
        and r_enospc.get("reason") == "storage_exhausted"
        and r_enospc.get("errno") == errno.ENOSPC
        and r_enospc.get("mutated") is True
        and r_enospc.get("requires_recovery") is True
        and bool(r_enospc.get("recovery_action"))
        and p1_digest_before is not None
        and r_conflict.get("ok") is False
        and p1_digest_after == p1_digest_before
        and r_comp.get("ok") is False
        and r_comp.get("reason") == "pending_recovery_required"
        and "p1" in r_comp.get("pending_other", [])
    )
    return {
        "ok": ok,
        "enospc_reason": r_enospc.get("reason"),
        "enospc_errno": r_enospc.get("errno"),
        "enospc_mutated": r_enospc.get("mutated"),
        "enospc_requires_recovery": r_enospc.get("requires_recovery"),
        "p1_digest_preserved_after_conflict": (p1_digest_before is not None and p1_digest_after == p1_digest_before),
        "conflict_reason": r_conflict.get("reason"),
        "conflict_restored_pending": r_conflict.get("restored_pending_digests", []),
        "comp_p2_reason": r_comp.get("reason"),
        "comp_p2_pending_other": r_comp.get("pending_other"),
    }


def _test_sqlite_timeout_consistency(root: Path) -> Dict[str, Any]:
    db_p = root / "pragma_v260.db"
    orig_connect = sqlite3.connect
    with w260._scoped_zero_busy_connect():
        c = sqlite3.connect(str(db_p), timeout=5.0)
        c.execute("CREATE TABLE notes (msg TEXT)")
        c.execute("PRAGMA busy_timeout=987")
        bt_direct = int(c.execute("PRAGMA busy_timeout").fetchone()[0])
        c.execute("PRAGMA busy_timeout(654)")
        bt_paren = int(c.execute("PRAGMA busy_timeout").fetchone()[0])
        cur = c.cursor()
        cur.execute("PRAGMA busy_timeout=987")
        bt_cursor = int(cur.execute("PRAGMA busy_timeout").fetchone()[0])
        c.executescript("PRAGMA busy_timeout=321;")
        bt_script = int(c.execute("PRAGMA busy_timeout").fetchone()[0])
        s1 = "PRAGMA busy_timeout=987"
        s2 = "PRAGMA busy_timeout(654)"
        c.execute("INSERT INTO notes(msg) VALUES (?)", (s1,))
        c.execute("INSERT INTO notes(msg) VALUES (?)", (s2,))
        c.commit()
        msgs = [r[0] for r in c.execute("SELECT msg FROM notes").fetchall()]
        c.close()

    after_same = (sqlite3.connect is orig_connect)
    c2 = sqlite3.connect(str(db_p), timeout=3.0)
    unrelated_bt = int(c2.execute("PRAGMA busy_timeout").fetchone()[0])
    c2.close()
    ok = (
        bt_direct == 0 and bt_paren == 0 and bt_cursor == 0 and bt_script == 0
        and msgs == [s1, s2] and after_same and unrelated_bt == 3000
    )
    return {
        "ok": ok,
        "bt_direct": bt_direct,
        "bt_paren": bt_paren,
        "bt_cursor": bt_cursor,
        "bt_script": bt_script,
        "stored_msgs_exact": msgs == [s1, s2],
        "after_connect_identical": after_same,
        "unrelated_bt": unrelated_bt,
    }


def _test_lock_reclamation(root: Path) -> Dict[str, Any]:
    before = w260._active_store_lock_count()
    deadline = time.perf_counter() + 60.0
    for i in range(10000):
        with w260._acquire_store_lock_v260(root / f"lk_{i}.db", deadline) as acq:
            assert acq is True
    gc.collect()
    after = w260._active_store_lock_count()
    return {"ok": (after == 0), "before": before, "after_10k_lifetimes": after}


def _test_concurrent_races(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    race_out: Dict[str, Any] = {}
    all_ok = True
    for n_w in (2, 8, 32):
        a, ids, X, Y, *_ = _setup_store(root, f"r260_{n_w}", f"st-r{n_w}", origin=0.0, n_facts=8)
        assert w260.unified_staged_worker_v260(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
        bar = threading.Barrier(n_w)
        results: List[Dict[str, Any]] = [{}] * n_w

        def _worker(i: int) -> None:
            bar.wait(timeout=10.0)
            results[i] = w260.unified_staged_worker_v260(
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
        race_out[f"n{n_w}"] = {"ok": ok, "winners": winners, "losers": len(losers), "false_mut": false_mut, "false_rec": false_rec}
    return {"ok": all_ok, "races": race_out}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        enospc = _test_enospc_and_conflicting_retry(root)
        pragma = _test_sqlite_timeout_consistency(root)
        reclaim = _test_lock_reclamation(root)
        races = _test_concurrent_races(root)

    all_ok = enospc["ok"] and pragma["ok"] and reclaim["ok"] and races["ok"]
    out = {
        "round": "260_phaseA_v260_fixes",
        "commit": _git_head(),
        "review_commit": "0753a84",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v260_sha256": _sha256_file(REPO_ROOT / "round260_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "enospc_and_conflicting_retry": enospc,
        "sqlite_timeout_consistency": pragma,
        "store_lock_reclamation_10k": reclaim,
        "concurrent_races_2_8_32": races,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
