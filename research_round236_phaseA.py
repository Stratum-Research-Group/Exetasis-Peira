#!/usr/bin/env python3
"""
research_round236_phaseA.py — Round 236 Phase A (#1, #2 from review 1d13d69)
referencing frozen `round236_worker.py`.
Reproduces and verifies fixes for BOTH critical Windows findings:
  1. #1 Automatic legacy receipt preservation:
       - Commit gen 1 using `unified_staged_worker_v234` (which writes ONLY
         to `op_receipt_ledger_json`, NOT `op_ledger_json`).
       - WITHOUT calling any explicit migration, commit gen 2 using
         `unified_staged_worker_v236`.
       - Require: BOTH `gen1` AND `gen2` exist identically in BOTH ledgers,
         AND retrying `gen1` returns `idempotent_replay` (NOT
         `non_contiguous_ckpt_version`!).
  2. #2 Concurrent migration serialization:
       - Run `reconcile_and_isolate_receipts_v236` concurrently with
         `unified_staged_worker_v236` commits (gen 3..10).
       - Require: ZERO lost receipts — ALL committed generations remain
         present identically in both ledgers and every retry succeeds!
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round234_worker import unified_staged_worker_v234
from round236_worker import (
    _read_store_meta_rw,
    reconcile_and_isolate_receipts_v236,
    unified_staged_worker_v236,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round236_phaseA"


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
        a, ids, X, Y, *_ = _setup_store(Path(td), "r236", "st-r236", origin=0.0, n_facts=16)
        stg_p = Path(a[1])
        ck_p = Path(a[3])

        # #1 Commit gen 1 using legacy Round 234 writer (writes ONLY op_receipt_ledger_json!)
        r1 = unified_staged_worker_v234(*a, "S", "legacy_g1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r1["ok"] is True

        # Immediately commit gen 2 with Round 236 WITHOUT prior explicit migration!
        r2 = unified_staged_worker_v236(*a, "S", "new_g2", 1, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=2)
        assert r2["ok"] is True

        # Retry legacy_g1 -> MUST return idempotent_replay!
        r1_retry = unified_staged_worker_v236(*a, "S", "legacy_g1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)

        conn = sqlite3.connect(str(stg_p))
        sm = _read_store_meta_rw(conn)
        conn.close()
        la = json.loads(sm.get("op_ledger_json", "{}"))
        lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        fix1_ok = bool(
            la == lb
            and set(la.keys()) == {"legacy_g1", "new_g2"}
            and r1_retry.get("ok") is True
            and r1_retry.get("reason") == "idempotent_replay"
        )

        # #2 Race concurrent migrations against sequential commits g3..g8
        stop = threading.Event()
        mig_count = {"n": 0}
        def _migrator() -> None:
            while not stop.is_set():
                mr = reconcile_and_isolate_receipts_v236(stg_p, ck_p=ck_p, lock_timeout_s=2.0)
                if mr.get("ok"):
                    mig_count["n"] += 1
        mt = threading.Thread(target=_migrator, daemon=True)
        mt.start()
        try:
            for g in range(3, 9):
                rg = unified_staged_worker_v236(*a, "S", f"g{g}", g, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=g, lock_timeout_s=2.0)
                assert rg["ok"] is True, f"g{g} failed: {rg}"
        finally:
            stop.set()
            mt.join(timeout=2.0)

        conn2 = sqlite3.connect(str(stg_p))
        sm2 = _read_store_meta_rw(conn2)
        conn2.close()
        la2 = json.loads(sm2.get("op_ledger_json", "{}"))
        lb2 = json.loads(sm2.get("op_receipt_ledger_json", "{}"))
        expected_ids = {"legacy_g1", "new_g2", "g3", "g4", "g5", "g6", "g7", "g8"}
        all_retries_ok = all(
            unified_staged_worker_v236(*a, "S", f"g{g}", g, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=g).get("reason") == "idempotent_replay"
            for g in range(3, 9)
        )
        fix2_ok = bool(la2 == lb2 and set(la2.keys()) == expected_ids and all_retries_ok and mig_count["n"] > 0)

    all_ok = bool(fix1_ok and fix2_ok)
    payload: Dict[str, Any] = {
        "round": "236_phaseA",
        "commit": _git_head(),
        "review_commit": "1d13d69",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round236_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fix1_auto_legacy_receipt_preserved": fix1_ok,
        "fix2_concurrent_migration_serialized": fix2_ok,
        "concurrent_migrations_completed": mig_count["n"],
        "final_unified_receipt_count": len(la2),
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R236 PhaseA ok={all_ok} fix1={fix1_ok} fix2={fix2_ok} migs={mig_count['n']} receipts={len(la2)} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
