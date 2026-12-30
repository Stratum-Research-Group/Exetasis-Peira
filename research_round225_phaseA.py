#!/usr/bin/env python3
"""
research_round225_phaseA.py — Round 225 Phase A verification of ALL critical
findings from independent native Windows review bf143b7 against frozen
`round225_worker.py`:
  - #2/#3 Cross-store writer isolation & ZERO leaked `os.replace` patch:
          Pause Writer A on Store A for 600 ms while Writer B publishes to
          independent Store B with 150 ms budget -> Writer B MUST succeed
          well inside 150 ms, and `os.replace` MUST be restored identically!
  - #4 Truthful timeout outcome (`committed=False, mutated=False`, gen stays 1).
  - #5 Predecessor `store_id` and `session_id` validation at `before_ckpt_replace`.
  - #6 Unified strict response oracle (`validate_response_oracle_v225`).
  - Full 500 genuine OS writer exits (`5 x 100`, `os._exit(137)`) on
    `unified_staged_worker_v225` + `recover_and_reconcile_v225`.

Writes runs_v3/research_round225_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
import round225_worker as w225
from round225_worker import (
    _validate_journal_before_mutate_v217,
    cross_process_and_local_lock_deadline_v206,
    recover_and_reconcile_v225,
    unified_staged_worker_v225,
    validate_response_oracle_v225,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round225_phaseA"
BOUNDARIES = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_cross_store_isolation_and_restore() -> Dict[str, Any]:
    """Reproduce bf143b7: Writer A paused 600ms on Store A while Writer B runs on Store B."""
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        aA, idsA, XA, YA, *_ = _setup_store(Path(td), "stA", "store-A", origin=0.0, n_facts=16)
        aB, idsB, XB, YB, *_ = _setup_store(Path(td), "stB", "store-B", origin=0.0, n_facts=16)
        assert unified_staged_worker_v225(*aA, "SA", "pa0", 2, 1, 0, z0, 0.35 * z0, XA, YA, idsA, ckpt_version=1)["ok"]
        assert unified_staged_worker_v225(*aB, "SB", "pb0", 2, 1, 0, z0, 0.35 * z0, XB, YB, idsB, ckpt_version=1)["ok"]

        paused = threading.Event()
        resA: Dict[str, Any] = {}

        def _run_A() -> None:
            def _hk(nm: str) -> None:
                if nm == "before_ckpt_replace":
                    paused.set()
                    time.sleep(0.60)
            resA["out"] = unified_staged_worker_v225(
                *aA, "SA", "pa1", 2, 2, 1, z0, 0.10 * z0, XA, YA, idsA,
                ckpt_version=2, hook=_hk, lock_timeout_s=2.0,
            )

        tA = threading.Thread(target=_run_A)
        tA.start()
        assert paused.wait(timeout=2.0)

        tB0 = time.perf_counter()
        resB = unified_staged_worker_v225(
            *aB, "SB", "pb1", 2, 2, 1, z0, 0.10 * z0, XB, YB, idsB,
            ckpt_version=2, lock_timeout_s=0.15,
        )
        b_ms = (time.perf_counter() - tB0) * 1000.0
        tA.join(timeout=5.0)

        restored = (os.replace is w225._ORIG_OS_REPLACE)
        ok = (
            bool(resB.get("ok"))
            and bool(resB.get("committed"))
            and b_ms < 150.0
            and bool(resA.get("out", {}).get("ok"))
            and restored
        )
        return {
            "ok": ok,
            "writer_b_elapsed_ms": round(b_ms, 2),
            "writer_b_ok": resB.get("ok"),
            "writer_b_committed": resB.get("committed"),
            "writer_a_ok": resA.get("out", {}).get("ok"),
            "os_replace_restored": restored,
        }


def _test_truthful_lock_timeout() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "tl", "store-tl", origin=0.0, n_facts=16)
        assert unified_staged_worker_v225(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
        hold = threading.Event(); rel = threading.Event()
        def _holder() -> None:
            with cross_process_and_local_lock_deadline_v206(Path(a[3]), deadline=time.monotonic() + 5.0, budget_ms=5000.0):
                hold.set(); rel.wait(timeout=2.0)
        th = threading.Thread(target=_holder); th.start()
        assert hold.wait(timeout=2.0)
        try:
            r = unified_staged_worker_v225(*a, "S", "p1", 2, 2, 1, z0, 0.10 * z0, X, Y, ids, ckpt_version=2, lock_timeout_s=0.05)
        finally:
            rel.set(); th.join(timeout=2.0)
        jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
        ok = (r.get("ok") is False and r.get("committed") is False and r.get("mutated") is False and r.get("reason") == "lock_timeout" and jval["versions"] == [1])
        return {"ok": ok, "reason": r.get("reason"), "committed": r.get("committed"), "mutated": r.get("mutated"), "journal": jval["versions"]}


def _test_predecessor_identity_validation() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    out = {}
    all_ok = True
    for field, bad_val in (("store_id", "WRONG-STORE"), ("session_id", "WRONG-SESSION")):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), "id", "store-id", origin=0.0, n_facts=16)
            assert unified_staged_worker_v225(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
            sconn = sqlite3.connect(str(a[1]))
            sconn.execute("INSERT INTO pending_ckpt_intents (op_id, next_ver, next_sha) VALUES ('p1', 2, ?)", ("e" * 64,))
            sconn.commit(); sconn.close()
            meta_p = Path(str(a[3]) + ".meta.json")
            m = json.loads(meta_p.read_text(encoding="utf-8"))
            m[field] = bad_val
            meta_p.write_text(json.dumps(m), encoding="utf-8")
            rec = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
            ok = (rec.get("ok") is False) and (rec.get("reason") == "unrelated_checkpoint_corruption") and (rec.get("mutated") is False)
            out[field] = {"ok": ok, "reason": rec.get("reason")}
            all_ok = all_ok and ok
    return {"ok": all_ok, "cases": out}


def _test_oracle_v225() -> Dict[str, Any]:
    sha = "d" * 64
    base = {"actual_store_id": "sA", "inner_store_id": "sA", "gen": 1, "mv": 1, "ckpt_sha256": sha, "act": [1], "dor": [2], "comb": [1, 2], "revs": [1, 0]}
    c_no_sha = validate_response_oracle_v225({k: v for k, v in base.items() if k != "ckpt_sha256"}, "sA", 1, 1)
    c_bool_gen = validate_response_oracle_v225({**base, "gen": True}, "sA", 1, 1)
    c_dup_comb = validate_response_oracle_v225({**base, "comb": [2, 2]}, "sA", 1, 1)
    c_bool_rev = validate_response_oracle_v225({**base, "revs": [True, 0]}, "sA", 1, 1)
    c_nonempty_ref = validate_response_oracle_v225({"ok": False, "reason": "x", "comb": [2]}, "sA", 1, 1)
    ok = all(not c["ok"] for c in (c_no_sha, c_bool_gen, c_dup_comb, c_bool_rev, c_nonempty_ref))
    return {"ok": ok, "no_sha": c_no_sha.get("reason"), "bool_gen": c_bool_gen.get("reason"), "dup_comb": c_dup_comb.get("reason"), "bool_rev": c_bool_rev.get("reason"), "nonempty_ref": c_nonempty_ref.get("reason")}


def _test_500_genuine_exits() -> Dict[str, Any]:
    ctx = multiprocessing.get_context("fork")
    z0 = np.eye(4, dtype=np.float64)[0]
    counts: Dict[str, int] = {}
    total_ok = 0
    for b in BOUNDARIES:
        b_ok = 0
        for trial in range(100):
            with tempfile.TemporaryDirectory() as td:
                a, ids, X, Y, *_ = _setup_store(Path(td), "c", "st-c", origin=0.0, n_facts=16)
                assert unified_staged_worker_v225(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
                def _child(ap, bn, tr, zv, Xm, Ym, il):
                    def _hk(nm: str) -> None:
                        if nm == bn:
                            os._exit(137)
                    unified_staged_worker_v225(*ap, "S", f"p1_{tr}", 2, 2, 1, zv, 0.15 * zv, Xm, Ym, il, ckpt_version=2, hook=_hk)
                    os._exit(0)
                p = ctx.Process(target=_child, args=(a, b, trial, z0, X, Y, ids))
                p.start(); p.join(timeout=15)
                if p.exitcode != 137:
                    continue
                rec1 = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
                if not rec1.get("ok"):
                    continue
                if rec1.get("requires_retry"):
                    rr = unified_staged_worker_v225(*a, "S", f"p1_{trial}", 2, 2, 1, z0, 0.15 * z0, X, Y, ids, ckpt_version=2)
                    if not rr.get("ok"):
                        continue
                rec2 = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
                jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
                if rec2.get("ok") and rec2.get("idempotent_noop") and jval["versions"] == [1, 2]:
                    b_ok += 1
        counts[b] = b_ok; total_ok += b_ok
    return {"ok": total_ok == 500, "total_ok": total_ok, "total_trials": 500, "by_boundary": counts}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r_iso = _test_cross_store_isolation_and_restore()
    r_tl = _test_truthful_lock_timeout()
    r_id = _test_predecessor_identity_validation()
    r_orc = _test_oracle_v225()
    r500 = _test_500_genuine_exits()
    all_ok = all(r["ok"] for r in (r_iso, r_tl, r_id, r_orc, r500))
    payload: Dict[str, Any] = {
        "round": "225_phaseA",
        "commit": _git_head(),
        "review_commit": "bf143b7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round225_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item2_3_cross_store_isolation": r_iso,
        "item4_truthful_lock_timeout": r_tl,
        "item5_predecessor_identity": r_id,
        "item6_oracle_v225": r_orc,
        "item8_500_genuine_exits": r500,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R225 PhaseA ok={all_ok} iso={r_iso['ok']} ({r_iso['writer_b_elapsed_ms']}ms) tl={r_tl['ok']} id={r_id['ok']} orc={r_orc['ok']} exits={r500['total_ok']}/500 worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
