#!/usr/bin/env python3
"""
research_round240_part5_concurrent_reclaim.py — Round 240 Part 5 (#5 & #9)
referencing frozen `round240_worker.py` (`b0de191a0dfb...`):
  - #5 Concurrent recovery and publication:
       After Child 1 crashes (`os._exit(91)`) at `after_journal` during `p1`
       (gen 2), wraps `reconcile_and_isolate_receipts_v240` so a concurrent
       writer commits `p2` (gen 3) in the gap between `_recover_core_v240`
       releasing the lock and receipt sync acquiring it. Requires coherent
       gen 3 ownership, `op_ledger == op_receipt_ledger == {p0, p1, p2}`,
       zero pending digests, and zero lost writes.
  - #9 Resource reclamation & multi-process contention:
       * 10,000 lock lifetimes (5,000 successful + 5,000 timed-out) with
         `/proc/self/fd` leak check (`fd_delta == 0`) and RSS tracking.
       * 2, 8, and 32 independent OS processes racing generation 1 of the
         same store; requires exactly 1 winner, matching ledgers, 0 pending.

Writes runs_v3/research_round240_part5_concurrent_reclaim/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round240_worker as w240
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round240_part5_concurrent_reclaim"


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


def _child_writer_crash(store_root: str) -> None:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(Path(store_root), "ir", "st-ir", origin=0.0, n_facts=8)
    r0 = w240.unified_staged_worker_v240(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
    if not r0.get("ok"):
        os._exit(90)

    def _hook(stage: str) -> None:
        if stage == "after_journal":
            os._exit(91)

    w240.unified_staged_worker_v240(*a, "S", "p1", 1, 1, 0, z0, 0.5 * z0, X, Y, ids, ckpt_version=2, hook=_hook)
    os._exit(92)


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
        r = w240.unified_staged_worker_v240(
            *a_live, "S", f"pw{wi}", 0, 1, 0, z0, (0.1 + 0.01 * wi) * z0, X, Y, ids,
            ckpt_version=1, lock_timeout_s=2.0,
        )
        print(json.dumps({"wid": wi, "ok": bool(r.get("ok")), "committed": bool(r.get("committed")), "reason": r.get("reason")}))


def _test_concurrent_recovery_pub() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        sr = Path(td) / "live"
        tr = Path(td) / "tmpl"
        sr.mkdir(parents=True, exist_ok=True)
        tr.mkdir(parents=True, exist_ok=True)
        p1 = subprocess.run([sys.executable, __file__, "--child-crash", str(sr)], check=False)
        assert p1.returncode == 91

        ir = sr / "ir"
        a_tmpl, ids, X, Y, *_ = _setup_store(tr, "ir", "st-ir", origin=0.0, n_facts=8)
        a_live = (str(ir / "led.db"), str(ir / "stg.db"), str(ir / "pub.db"), str(ir / "idx.npz"), str(ir / "mem.json"), *a_tmpl[5:])

        injected: List[Dict[str, Any]] = []
        orig_sync = w240.reconcile_and_isolate_receipts_v240

        def _intervene_then_sync(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            if not injected:
                r2 = w240.unified_staged_worker_v240(
                    *a_live, "S", "p2", 2, 1, 0, z0, 0.7 * z0, X, Y, ids,
                    ckpt_version=3, lock_timeout_s=2.0,
                )
                injected.append({"ok": bool(r2.get("ok")), "committed": bool(r2.get("committed")), "reason": r2.get("reason")})
            return orig_sync(*args, **kwargs)

        w240.reconcile_and_isolate_receipts_v240 = _intervene_then_sync  # type: ignore[assignment]
        try:
            r_rec = w240.recover_and_reconcile_v240(ir / "stg.db", ir / "idx.npz", journal_p=ir / "pub.db", mem_p=ir / "mem.json", lock_timeout_s=2.0)
        finally:
            w240.reconcile_and_isolate_receipts_v240 = orig_sync  # type: ignore[assignment]

        conn = sqlite3.connect(str(ir / "stg.db"))
        try:
            sm = w240._read_store_meta_rw(conn)
        finally:
            conn.close()
        ver = int(sm.get("ckpt_version", -1))
        la = json.loads(sm.get("op_ledger_json", "{}"))
        lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        pend = json.loads(sm.get("pending_op_digests_json", "{}"))
        ok = bool(
            r_rec.get("ok") is True
            and len(injected) == 1 and injected[0]["ok"] is True
            and ver == 3
            and la == lb
            and sorted(la.keys()) == ["p0", "p1", "p2"]
            and len(pend) == 0
        )
        return {
            "recovery_ok": bool(r_rec.get("ok")),
            "recovery_outcome": r_rec.get("outcome"),
            "intervening_p2": injected[0] if injected else None,
            "final_ckpt_version": ver,
            "ledger_keys": sorted(la.keys()),
            "ledgers_equal": (la == lb),
            "pending_count": len(pend),
            "ok": ok,
        }


def _test_reclaim_10k() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        ck_p = Path(td) / "idx.npz"
        ck_p.write_bytes(b"ckpt")
        fd_before = _count_fds()
        rss_before = _rss_kb()

        ok_cnt = 0
        for _ in range(5000):
            cm = w240.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic() + 0.5, budget_ms=500.0)
            cm.__enter__()
            cm.__exit__(None, None, None)
            ok_cnt += 1

        held = threading.Event()
        release = threading.Event()

        def _holder() -> None:
            cm = w240.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic() + 10.0, budget_ms=10000.0)
            cm.__enter__()
            held.set()
            release.wait(timeout=10.0)
            cm.__exit__(None, None, None)

        ht = threading.Thread(target=_holder, daemon=True)
        ht.start()
        held.wait(timeout=2.0)
        to_cnt = 0
        for _ in range(5000):
            cm = w240.cross_process_and_local_lock_deadline_v206(ck_p, deadline=time.monotonic(), budget_ms=0.0)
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
        ok = bool(ok_cnt == 5000 and to_cnt == 5000 and fd_delta == 0)
        return {
            "successful_locks": ok_cnt,
            "timeout_locks": to_cnt,
            "fd_before": fd_before,
            "fd_after": fd_after,
            "fd_delta": fd_delta,
            "rss_kb_before": rss_before,
            "rss_kb_after": rss_after,
            "rss_kb_delta": rss_after - rss_before,
            "ok": ok,
        }


def _test_mp_race(n_procs: int) -> Dict[str, Any]:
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
            sm = w240._read_store_meta_rw(conn)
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
    if len(sys.argv) == 3 and sys.argv[1] == "--child-crash":
        _child_writer_crash(sys.argv[2])
        return 0
    if len(sys.argv) == 5 and sys.argv[1] == "--child-race":
        _child_race_writer(sys.argv[2], sys.argv[3], sys.argv[4])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r5 = _test_concurrent_recovery_pub()
    r9_10k = _test_reclaim_10k()
    r9_mp = [_test_mp_race(n) for n in (2, 8, 32)]
    all_ok = bool(r5["ok"] and r9_10k["ok"] and all(r["ok"] for r in r9_mp))

    payload: Dict[str, Any] = {
        "round": "240_part5_concurrent_reclaim",
        "commit": _git_head(),
        "review_commit": "9652adc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round240_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item5_concurrent_recovery_pub": r5,
        "item9_reclaim_10k_locks": r9_10k,
        "item9_multiprocess_races": r9_mp,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R240p5 ok={all_ok} #5={r5['ok']}(ver={r5['final_ckpt_version']},keys={r5['ledger_keys']}) #9_10k=fd_delta={r9_10k['fd_delta']} mp={[ (r['n_processes'], r['winners'], r['ok']) for r in r9_mp ]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
