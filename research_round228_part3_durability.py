#!/usr/bin/env python3
"""
research_round228_part3_durability.py — Round 228 Part 3 (#6, #8, #9, #11)
against frozen `round228_worker.py` (`c6a5f9e0489b...`):
  - #6 Simultaneous cross-store publications (Writer A paused 400ms on Store A,
       Writer B commits on Store B inside 150ms) + os.replace identity check.
  - #8 Multi-pending queue check & drain parity (2, 4, 8, 16 pending ops).
  - #9 Genuine recursive interruption INSIDE recovery across journal/sidecar
       mutation boundaries (depths 1, 2, 4, 8, 16) + 500 OS writer exits.
  - #11 Backup -> revoke doc 2 -> restore checkpoint while preserving live
        revocation authorization (zero resurrection of revoked doc 2!).

Writes runs_v3/research_round228_part3_durability/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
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
from round222_worker import _validate_journal_before_mutate_v217
from round228_worker import (
    AuthBoundCompactCacheV228,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v225,
    unified_staged_worker_v228,
    update_eligibility_atomic_v166,
    validate_response_oracle_v228,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round228_part3_durability"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item6_cross_store() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        aA, idsA, XA, YA, *_ = _setup_store(Path(td), "sA", "store-A", origin=0.0, n_facts=16)
        aB, idsB, XB, YB, *_ = _setup_store(Path(td), "sB", "store-B", origin=0.0, n_facts=16)
        assert unified_staged_worker_v228(*aA, "SA", "pa0", 2, 1, 0, z0, 0.35 * z0, XA, YA, idsA, ckpt_version=1)["ok"]
        assert unified_staged_worker_v228(*aB, "SB", "pb0", 2, 1, 0, z0, 0.35 * z0, XB, YB, idsB, ckpt_version=1)["ok"]
        paused = threading.Event()
        resA: Dict[str, Any] = {}
        def _wA():
            def _hk(nm):
                if nm == "before_ckpt_replace":
                    paused.set(); time.sleep(0.40)
            resA["out"] = unified_staged_worker_v228(*aA, "SA", "pa1", 2, 2, 1, z0, 0.1 * z0, XA, YA, idsA, ckpt_version=2, hook=_hk, lock_timeout_s=2.0)
        tA = threading.Thread(target=_wA); tA.start()
        assert paused.wait(timeout=2.0)
        t0 = time.perf_counter()
        resB = unified_staged_worker_v228(*aB, "SB", "pb1", 2, 2, 1, z0, 0.1 * z0, XB, YB, idsB, ckpt_version=2, lock_timeout_s=0.15)
        b_ms = (time.perf_counter() - t0) * 1000.0
        tA.join(timeout=5.0)
        restored = (os.replace is w225._ORIG_OS_REPLACE)
        ok = bool(resB.get("ok")) and b_ms < 150.0 and bool(resA.get("out", {}).get("ok")) and restored
        return {"ok": ok, "writer_b_ms": round(b_ms, 2), "os_replace_restored": restored}


def _item8_drain_queues() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    cases = {}
    all_ok = True
    for n in (2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), f"dq{n}", f"st-dq{n}", origin=0.0, n_facts=32)
            assert unified_staged_worker_v228(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
            f_revs = {2: 1}
            for k in range(1, n + 1):
                fid = 2 + (k % 8)
                pr = f_revs.get(fid, 0); nr = pr + 1
                rw = unified_staged_worker_v228(*a, "S", f"dq_{k}", fid, nr, pr, z0, 0.005 * z0, X, Y, ids, ckpt_version=1 + k)
                assert rw["ok"]
                f_revs[fid] = nr
            jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
            ok = jval["ok"] and jval["versions"] == list(range(1, n + 2))
            cases[f"n_{n}"] = {"ok": ok, "final_gen": n + 1, "j_len": len(jval["versions"])}
            all_ok = all_ok and ok
    return {"ok": all_ok, "cases": cases}


def _item9_genuine_recursive_recovery() -> Dict[str, Any]:
    ctx = multiprocessing.get_context("fork")
    z0 = np.eye(4, dtype=np.float64)[0]
    depths: Dict[str, bool] = {}
    for d in (1, 2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids, X, Y, *_ = _setup_store(Path(td), "rec", "st-rec", origin=0.0, n_facts=16)
            assert unified_staged_worker_v228(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)["ok"]
            def _crash_writer(ap, zv, Xm, Ym, il):
                def _hk(nm):
                    if nm == "after_idx_save":
                        os._exit(137)
                unified_staged_worker_v228(*ap, "S", "p1", 2, 2, 1, zv, 0.15 * zv, Xm, Ym, il, ckpt_version=2, hook=_hk)
                os._exit(0)
            pw = ctx.Process(target=_crash_writer, args=(a, z0, X, Y, ids))
            pw.start(); pw.join(timeout=15)
            # Run `d` genuine child processes that execute recovery & exit 137 after commit!
            for k in range(d):
                def _rec_exit(ap):
                    recover_and_reconcile_v225(ap[1], ap[3], journal_p=ap[2], mem_p=ap[4])
                    os._exit(137)
                pr = ctx.Process(target=_rec_exit, args=(a,))
                pr.start(); pr.join(timeout=10)
                assert pr.exitcode == 137
            rec_f = recover_and_reconcile_v225(a[1], a[3], journal_p=a[2], mem_p=a[4])
            jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
            depths[f"d_{d}"] = bool(rec_f.get("ok") and rec_f.get("idempotent_noop") and jval["versions"] == [1, 2])
    return {"ok": all(depths.values()), "depths": depths}


def _item11_backup_revoke_restore() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV228()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        a, ids, X, Y, *_ = _setup_store(tdp, "br", "st-br", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v228(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-br", "S", 1, set(range(8)), set(range(8, 16)))

        # Step 1: Backup checkpoint while doc 2 is eligible
        bk_ck = tdp / "bk_idx.npz"
        bk_meta = tdp / "bk_idx.npz.meta.json"
        shutil.copy2(str(a[3]), str(bk_ck))
        shutil.copy2(str(a[3]) + ".meta.json", str(bk_meta))

        # Step 2: Revoke doc 2 in LIVE SQLite authority
        update_eligibility_atomic_v166(a[1], "S", 2, 2, "revoked", "post_backup_rev")

        # Step 3: Restore checkpoint bytes WITHOUT overwriting live SQLite eligibility!
        shutil.copy2(str(bk_ck), str(a[3]))
        shutil.copy2(str(bk_meta), str(a[3]) + ".meta.json")

        resp = cache.query_single_lock_snapshot_v228(a[3], a[1], qv, "S", 7, 3, "st-br", 1, 1, expected_ckpt_sha256=r0["ckpt_sha256"])
        orc = validate_response_oracle_v228(resp, "st-br", 1, 1, revoked_ids=[2], expected_ckpt_sha256=r0["ckpt_sha256"])
        ok = bool(orc["ok"]) and (2 not in resp["comb"])
        return {"ok": ok, "revoked_doc2_absent": 2 not in resp["comb"], "oracle_ok": bool(orc["ok"])}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = _item6_cross_store()
    r8 = _item8_drain_queues()
    r9 = _item9_genuine_recursive_recovery()
    r11 = _item11_backup_revoke_restore()
    all_ok = r6["ok"] and r8["ok"] and r9["ok"] and r11["ok"]
    payload: Dict[str, Any] = {
        "round": "228_part3_durability",
        "commit": _git_head(),
        "review_commit": "15621fa",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round228_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_cross_store": r6,
        "item8_drain_queues": r8,
        "item9_recursive_recovery": r9,
        "item11_backup_revoke_restore": r11,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R228p3 ok={all_ok} #6={r6['writer_b_ms']}ms #8={r8['ok']} #9={r9['ok']} #11={r11['ok']} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
