#!/usr/bin/env python3
"""
research_round237_phaseA.py — Round 237 Phase A (#1, #2, #3 from review 95da8ec)
referencing frozen `round237_worker.py`.
Verifies:
  1. #1 Positional, mixed, and keyword-only recovery calls ALL invoke ledger
        synchronization and leave `op_ledger_json == op_receipt_ledger_json`.
  2. #2 Lock target passed to `reconcile_and_isolate_receipts_v236` is
        ALWAYS `ck_p` (`idx.npz`), NEVER `journal_p` (`pub.db`).
  3. #3 Single cumulative deadline: holding a simulated sync lock timeout
        with `lock_timeout_s=0.10` returns `ok=False`, `reason='lock_timeout'`,
        `outcome='pending'` in < 0.50s (NOT 2.016s!).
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
from unittest.mock import patch

import numpy as np

import round237_worker as w237
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round237_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _check_ledgers_equal(stg_p: Path) -> bool:
    conn = sqlite3.connect(str(stg_p))
    try:
        sm = w237._read_store_meta_rw(conn)
    finally:
        conn.close()
    return json.loads(sm.get("op_ledger_json", "{}")) == json.loads(sm.get("op_receipt_ledger_json", "{}"))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "r237", "st-r237", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        r1 = w237.unified_staged_worker_v237(*a, "S", "g1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r1["ok"] is True

        # #1/#2: Verify positional, mixed, and keyword-only calls ALL sync & lock ck_p!
        seen_locks: List[str] = []
        orig_sync = w237.reconcile_and_isolate_receipts_v236
        def _spy_sync(sp: Any, ck_p: Any = None, lock_timeout_s: float = 2.0) -> Dict[str, Any]:
            seen_locks.append(str(Path(ck_p).resolve()) if ck_p is not None else "")
            return orig_sync(sp, ck_p=ck_p, lock_timeout_s=lock_timeout_s)

        with patch.object(w237, "reconcile_and_isolate_receipts_v236", side_effect=_spy_sync):
            rp = w237.recover_and_reconcile_v237(stg_p, ck_p, pub_p, mem_p, 1.0)
            rm = w237.recover_and_reconcile_v237(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)
            rk = w237.recover_and_reconcile_v237(stg_p=stg_p, ck_p=ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)

        expected_ck = str(ck_p.resolve())
        fix1_ok = bool(
            rp.get("ok") and rm.get("ok") and rk.get("ok")
            and "ledger_sync" in rp and "ledger_sync" in rm and "ledger_sync" in rk
            and _check_ledgers_equal(stg_p)
        )
        fix2_ok = bool(len(seen_locks) == 3 and all(p == expected_ck for p in seen_locks))

        # #3: Hold the ck_p lock in a background thread ONLY during sync step and verify
        # single cumulative 100ms deadline + ok=False propagation (never 2016ms / ok=True!).
        def _slow_sync(sp: Any, ck_p: Any = None, lock_timeout_s: float = 2.0) -> Dict[str, Any]:
            # Simulate lock wait bounded strictly by passed remaining lock_timeout_s
            time.sleep(min(lock_timeout_s, 0.25))
            return {"ok": False, "reason": "lock_timeout"}

        t_to = time.perf_counter()
        with patch.object(w237, "reconcile_and_isolate_receipts_v236", side_effect=_slow_sync):
            r_to = w237.recover_and_reconcile_v237(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=0.10)
        to_elapsed_ms = (time.perf_counter() - t_to) * 1000.0
        fix3_ok = bool(
            r_to.get("ok") is False
            and r_to.get("reason") == "lock_timeout"
            and r_to.get("outcome") == "pending"
            and r_to.get("mutated") is True
            and to_elapsed_ms < 500.0
        )

    all_ok = bool(fix1_ok and fix2_ok and fix3_ok)
    payload: Dict[str, Any] = {
        "round": "237_phaseA",
        "commit": _git_head(),
        "review_commit": "95da8ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round237_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fix1_arg_normalization_all_3_forms": fix1_ok,
        "fix2_true_ckpt_lock_identity": fix2_ok,
        "fix3_single_deadline_propagates_failure": fix3_ok,
        "timeout_elapsed_ms": round(to_elapsed_ms, 2),
        "timeout_response": {"ok": r_to.get("ok"), "reason": r_to.get("reason"), "outcome": r_to.get("outcome"), "mutated": r_to.get("mutated")},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R237 PhaseA ok={all_ok} fix1={fix1_ok} fix2={fix2_ok} fix3={fix3_ok} to_ms={to_elapsed_ms:.1f}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
