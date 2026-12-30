#!/usr/bin/env python3
"""
research_round239_phaseA.py — Round 239 Phase A (#1, #2, #3 from review f41b639)
referencing frozen `round239_worker.py`.
Verifies BOTH critical Windows findings:
  1. #1/#2 Complete SQLite deadline propagation:
        - Holds a genuine exclusive SQLite write transaction for 350ms
          in a background thread.
        - Calls `recover_and_reconcile_v239(..., lock_timeout_s=0.025)`.
        - Requires structured `ok=False, reason='sqlite_lock_timeout',
          mutated=False` in < 100ms (NOT 370.4ms!).
  2. #3 Accurate mutation reporting on legacy receipt import:
        - Commits `p0` via `round234_worker` (writes ONLY
          `op_receipt_ledger_json`, leaving `op_ledger_json` empty).
        - Calls `recover_and_reconcile_v239`:
            * First call imports `p0` into `op_ledger_json` -> MUST report
              `mutated=True, idempotent_noop=False`!
            * Second call finds both ledgers identical -> MUST report
              `mutated=False, idempotent_noop=True`!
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

import round239_worker as w239
from research_round158 import _setup_store
from round234_worker import unified_staged_worker_v234

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round239_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "r239", "st-r239", origin=0.0, n_facts=8)
        stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        # Legacy Round 234 write populates ONLY op_receipt_ledger_json!
        r0 = unified_staged_worker_v234(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"] is True

        # #1/#2: 350ms exclusive SQLite lock vs 25ms recovery deadline
        locked = threading.Event()
        def _hold() -> None:
            c = sqlite3.connect(str(stg_p), isolation_level=None)
            c.execute("BEGIN IMMEDIATE")
            c.execute("UPDATE store_meta SET value=value WHERE key='ckpt_version'")
            locked.set()
            time.sleep(0.35)
            c.execute("ROLLBACK")
            c.close()

        ht = threading.Thread(target=_hold, daemon=True)
        ht.start()
        locked.wait(timeout=2.0)
        t_dl = time.perf_counter()
        r_dl = w239.recover_and_reconcile_v239(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=0.025)
        dl_ms = (time.perf_counter() - t_dl) * 1000.0
        ht.join(timeout=2.0)

        # #3: First recovery imports p0 into op_ledger_json -> mutated=True, idempotent_noop=False!
        r_first = w239.recover_and_reconcile_v239(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)
        # Second recovery -> genuine noop: mutated=False, idempotent_noop=True!
        r_second = w239.recover_and_reconcile_v239(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=1.0)

    fix1_ok = bool(
        r_dl.get("ok") is False
        and r_dl.get("reason") == "sqlite_lock_timeout"
        and r_dl.get("mutated") is False
        and dl_ms < 100.0
    )
    fix3_first_ok = bool(r_first.get("ok") is True and r_first.get("mutated") is True and r_first.get("idempotent_noop") is False)
    fix3_second_ok = bool(r_second.get("ok") is True and r_second.get("mutated") is False and r_second.get("idempotent_noop") is True)
    all_ok = bool(fix1_ok and fix3_first_ok and fix3_second_ok)

    payload: Dict[str, Any] = {
        "round": "239_phaseA",
        "commit": _git_head(),
        "review_commit": "f41b639",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round239_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deadline_25ms_vs_350ms_lock": {"ok": r_dl.get("ok"), "reason": r_dl.get("reason"), "mutated": r_dl.get("mutated"), "elapsed_ms": round(dl_ms, 2), "pass": fix1_ok},
        "first_migration_recovery": {"ok": r_first.get("ok"), "mutated": r_first.get("mutated"), "idempotent_noop": r_first.get("idempotent_noop"), "pass": fix3_first_ok},
        "second_noop_recovery": {"ok": r_second.get("ok"), "mutated": r_second.get("mutated"), "idempotent_noop": r_second.get("idempotent_noop"), "pass": fix3_second_ok},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R239 PhaseA ok={all_ok} dl={dl_ms:.1f}ms({r_dl.get('reason')}) first_mut={r_first.get('mutated')} second_noop={r_second.get('idempotent_noop')}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
