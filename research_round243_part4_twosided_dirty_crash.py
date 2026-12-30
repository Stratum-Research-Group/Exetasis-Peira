#!/usr/bin/env python3
"""
research_round243_part4_twosided_dirty_crash.py — Round 243 Part 4 (#8)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Two-sided genuine OS process-exit (`os._exit`) dirty transaction crash
  recovery on a real legacy Round 234 store (`op_ledger_json == {}`,
  `op_receipt_ledger_json == {'p0': ...}`):
    1. `before_commit` (`os._exit(77)`): kills AFTER uncommitted SQLite
       writes, immediately BEFORE `COMMIT`. Verifies atomic rollback
       (`op_ledger_json == []`), then 2x recovery (`mutated=True`,
       `idempotent_noop=True`), then 2x idempotent retry of `p0` with
       exact `led.db.reservations` count == 1.
    2. `after_commit` (`os._exit(78)`): kills IMMEDIATELY AFTER `COMMIT`
       of the reconciled ledger writes. Verifies durable commit
       (`op_ledger_json == ['p0']`), then 2x recovery (`idempotent_noop=True`
       BOTH times!), then 2x idempotent retry of `p0` with exact
       `led.db.reservations` count == 1.

Writes runs_v3/research_round243_part4_twosided_dirty_crash/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store
from round234_worker import unified_staged_worker_v234

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round243_part4_twosided_dirty_crash"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _child_kill(mode: str, stg_p: str, ck_p: str) -> None:
    if mode == "before_commit":
        def _k() -> None:
            os._exit(77)
        w241.reconcile_and_isolate_receipts_v241(stg_p, ck_p=ck_p, lock_timeout_s=2.0, _before_commit_hook=_k)
        os._exit(79)
    elif mode == "after_commit":
        r = w241.reconcile_and_isolate_receipts_v241(stg_p, ck_p=ck_p, lock_timeout_s=2.0)
        os._exit(78 if (r.get("ok") and r.get("mutated")) else 80)


def _run_side(mode: str) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    exp_rc = 77 if mode == "before_commit" else 78
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "ts243", "st-ts243", origin=0.0, n_facts=8)
        led_p, stg_p, pub_p, ck_p, mem_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])
        r0 = unified_staged_worker_v234(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"] is True

        p = subprocess.run([sys.executable, __file__, "--child", mode, str(stg_p), str(ck_p)], check=False)

        c1 = sqlite3.connect(str(stg_p))
        try:
            sm1 = w241._read_store_meta_rw(c1)
        finally:
            c1.close()
        keys_after_kill = sorted(json.loads(sm1.get("op_ledger_json", "{}")).keys())

        rec1 = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
        rec2 = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
        rt1 = w241.unified_staged_worker_v241(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        rt2 = w241.unified_staged_worker_v241(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)

        c2 = sqlite3.connect(str(stg_p))
        try:
            sm2 = w241._read_store_meta_rw(c2)
        finally:
            c2.close()
        cl = sqlite3.connect(str(led_p))
        try:
            n_res = int(cl.execute("SELECT COUNT(*) FROM reservations").fetchone()[0])
        finally:
            cl.close()

        la = json.loads(sm2.get("op_ledger_json", "{}"))
        lb = json.loads(sm2.get("op_receipt_ledger_json", "{}"))

        if mode == "before_commit":
            side_ok = bool(keys_after_kill == [] and rec1.get("mutated") is True and rec2.get("idempotent_noop") is True)
        else:
            side_ok = bool(keys_after_kill == ["p0"] and rec1.get("idempotent_noop") is True and rec2.get("idempotent_noop") is True)

        ok = bool(
            p.returncode == exp_rc
            and side_ok
            and rec1.get("ok") is True and rec2.get("ok") is True
            and rt1.get("ok") is True and rt2.get("ok") is True
            and la == lb and sorted(la.keys()) == ["p0"]
            and n_res == 1
        )
        return {
            "mode": mode,
            "kill_rc": int(p.returncode),
            "ledger_keys_after_kill": keys_after_kill,
            "rec1_mutated": rec1.get("mutated"),
            "rec1_noop": rec1.get("idempotent_noop"),
            "rec2_mutated": rec2.get("mutated"),
            "rec2_noop": rec2.get("idempotent_noop"),
            "retry1_ok": bool(rt1.get("ok")),
            "retry2_ok": bool(rt2.get("ok")),
            "final_ledger_keys": sorted(la.keys()),
            "ledgers_equal": (la == lb),
            "reservation_count": n_res,
            "ok": ok,
        }


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        _child_kill(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rb = _run_side("before_commit")
    ra = _run_side("after_commit")
    all_ok = bool(rb["ok"] and ra["ok"])

    payload: Dict[str, Any] = {
        "round": "243_part4_twosided_dirty_crash",
        "commit": _git_head(),
        "review_commit": "44c4d5b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "before_commit": rb,
        "after_commit": ra,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R243p4 ok={all_ok} before={rb['ok']}(keys={rb['ledger_keys_after_kill']},rec1_m={rb['rec1_mutated']},res={rb['reservation_count']}) after={ra['ok']}(keys={ra['ledger_keys_after_kill']},rec1_n={ra['rec1_noop']},res={ra['reservation_count']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
