#!/usr/bin/env python3
"""
research_round241_part11_reclaim_mp.py — Round 241 Part 11 (#9 Linux baseline)
referencing frozen `round241_worker.py` (`11382e622462...`):
  - 10,000 lock lifetimes (5,000 successful + 5,000 timed-out) measuring
    `/proc/self/fd` (`fd_delta == 0`) and RSS delta.
  - 2, 8, and 32 independent OS processes racing generation 1 of the same
    store via `unified_staged_worker_v241`. Requires exactly 1 winner,
    `op_ledger == op_receipt_ledger`, and 0 pending digests.

Writes runs_v3/research_round241_part11_reclaim_mp/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import resource
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part11_reclaim_mp"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _count_fds() -> int:
    fd_dir = Path("/proc/self/fd")
    return len(list(fd_dir.iterdir())) if fd_dir.exists() else -1


def _rss_kb() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def _child_race_writer(store_root: str, go_flag: str, wid: str) -> None:
    z0 = np.eye(4, dtype=np.float64)[0]
    ir = Path(store_root) / "ir"
    with tempfile.TemporaryDirectory() as td_tmpl:
        a_tmpl, ids, X, Y, *_ = _setup_store(Path(td_tmpl), "ir", "st-ir", origin=0.0, n_facts=8)
        a_live = (str(ir / "led.db"), str(ir / "stg.db"), str(ir / "pub.db"), str(ir / "idx.npz"), str(ir / "mem.json"), *a_tmpl[5:])
        go_p = Path(go_flag)
        while not go_p.exists():
            time.sleep(0.001)
        wi = int(wid)
        r = w241.unified_staged_worker_v241(
            *a_live, "S", f"pw{wi}", 0, 1, 0, z0, (0.1 + 0.01 * wi) * z0, X, Y, ids,
            ckpt_version=1, lock_timeout_s=2.0,
        )
        print(json.dumps({"wid": wi, "ok": bool(r.get("ok")), "committed": bool(r.get("committed")), "reason": r.get("reason")}))


def _reclaim_10k() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "idx.npz"
        ck_p.write_bytes(b"ckpt")
        fd_before = _count_fds()
        rss_before = _rss_kb()

        ok_cnt = 0
        for _ in range(5000):
            cm = w241.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic() + 0.5, budget_ms=500.0)
            cm.__enter__()
            cm.__exit__(None, None, None)
            ok_cnt += 1

        held = threading.Event()
        release = threading.Event()

        def _holder() -> None:
            cm = w241.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic() + 10.0, budget_ms=10000.0)
            cm.__enter__()
            held.set()
            release.wait(timeout=10.0)
            cm.__exit__(None, None, None)

        ht = threading.Thread(target=_holder, daemon=True)
        ht.start()
        held.wait(timeout=2.0)
        to_cnt = 0
        for _ in range(5000):
            cm = w241.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic(), budget_ms=0.0)
            try:
                cm.__enter__()
                cm.__exit__(None, None, None)
            except TimeoutError:
                to_cnt += 1
        release.set()
        ht.join(timeout=2.0)

        fd_after = _count_fds()
        rss_after = _rss_kb()
        fd_delta = fd_after - fd_before
        return {
            "successful_locks": ok_cnt,
            "timeout_locks": to_cnt,
            "fd_before": fd_before,
            "fd_after": fd_after,
            "fd_delta": fd_delta,
            "rss_kb_before": rss_before,
            "rss_kb_after": rss_after,
            "rss_kb_delta": rss_after - rss_before,
            "ok": bool(ok_cnt == 5000 and to_cnt == 5000 and fd_delta == 0),
        }


def _mp_race(n_procs: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        sr = Path(td) / "live"
        sr.mkdir(parents=True, exist_ok=True)
        _setup_store(sr, "ir", "st-ir", origin=0.0, n_facts=8)
        go_flag = Path(td) / "go"

        procs = [
            subprocess.Popen(
                [sys.executable, __file__, "--child-race", str(sr), str(go_flag), str(i)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            for i in range(n_procs)
        ]
        time.sleep(0.15)
        go_flag.write_text("go\n")

        outs = []
        for p in procs:
            so, _ = p.communicate(timeout=30)
            line = [ln for ln in so.strip().splitlines() if ln.startswith("{")][-1]
            outs.append(json.loads(line))

        winners = sum(1 for r in outs if r["ok"] and r["committed"])
        rejections = sum(1 for r in outs if not r["ok"])
        conn = sqlite3.connect(str(sr / "ir" / "stg.db"))
        try:
            sm = w241._read_store_meta_rw(conn)
        finally:
            conn.close()
        la = json.loads(sm.get("op_ledger_json", "{}"))
        lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        pend = json.loads(sm.get("pending_op_digests_json", "{}"))
        ver = int(sm.get("ckpt_version", -1))
        ok = bool(winners == 1 and (winners + rejections) == n_procs and ver == 1 and la == lb and len(la) == 1 and len(pend) == 0)
        return {
            "n_processes": n_procs,
            "winners": winners,
            "rejections": rejections,
            "db_version": ver,
            "ledgers_equal": (la == lb and len(la) == 1),
            "pending_count": len(pend),
            "ok": ok,
        }


def main() -> int:
    if len(sys.argv) == 5 and sys.argv[1] == "--child-race":
        _child_race_writer(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r10k = _reclaim_10k()
    mp = [_mp_race(n) for n in (2, 8, 32)]
    all_ok = bool(r10k["ok"] and all(r["ok"] for r in mp))

    payload: Dict[str, Any] = {
        "round": "241_part11_reclaim_mp",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "platform": sys.platform,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "reclaim_10k_locks": r10k,
        "multiprocess_races": mp,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p11 ok={all_ok} fd_delta={r10k['fd_delta']} rss_kb_delta={r10k['rss_kb_delta']} mp={[(r['n_processes'], r['winners'], r['ok']) for r in mp]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
