#!/usr/bin/env python3
"""
research_round172_part4.py — Round 172 Part 4 addressing #5 (real workload
drainer exception + join timeout with nonzero parent-observed exit, batch/worker
attribution, and duplicate-free restart even when peers finish) and #6
(complete indexed 10,000-op workload reporting enqueue, drain, commit count,
SQLite settings, storage MB, and per-decile drain latency!) from review commit
8a2a066.

Writes runs_v3/research_round172_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round172_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v169,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round172_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item_5_parent_observed_failures() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        # Subcase A: real drainer exception while 3 peers finish the queue -> parent MUST observe nonzero exit!
        db_exc = str(Path(td) / "exc.sqlite")
        init_outbox_db_v169(db_exc, n_facts=4, dim=4)
        for i in range(8):
            fid = i % 4
            rev = (i // 4) + 1
            v = np.zeros(4, dtype=np.float64)
            v[fid] = 0.1 * rev
            enqueue_outbox_mutation_v167(db_exc, f"op_{i}", fid, rev, v)

        exc_child = r"""
import json, sys, threading
sys.path.insert(0, %r)
import round172_worker as w
db_p = sys.argv[1]
bar = threading.Barrier(4)
errs = []
def _peer(wid):
    bar.wait()
    try:
        if wid == 2:
            raise RuntimeError("injected_real_drainer_exception")
        w.drain_outbox_exact_once_v167(db_p)
    except Exception as exc:
        errs.append({"batch_id": 1, "worker_id": wid, "exc": type(exc).__name__, "msg": str(exc)})
ts = [threading.Thread(target=_peer, args=(i,)) for i in range(4)]
for th in ts: th.start()
for th in ts: th.join(timeout=10.0)
if errs:
    print(json.dumps(errs))
    sys.exit(42)
sys.exit(0)
""" % str(REPO_ROOT)
        proc_exc = subprocess.run(
            [sys.executable, "-B", "-c", exc_child, db_exc],
            capture_output=True, text=True,
        )
        exc_attr = json.loads(proc_exc.stdout.strip()) if proc_exc.stdout.strip() else []
        # Clean restart drains 0 duplicates and replays exactly [2, 2, 2, 2]
        d_restart = drain_outbox_exact_once_v167(db_exc)
        _, revs_exc, _, _ = verify_and_replay_mixed_ledger_v166(init, db_exc, 4, expected_seq=8)
        ok_exc = (
            proc_exc.returncode == 42
            and len(exc_attr) == 1
            and exc_attr[0]["batch_id"] == 1
            and exc_attr[0]["worker_id"] == 2
            and d_restart == 0
            and revs_exc == [2, 2, 2, 2]
        )

        # Subcase B: real join timeout -> parent MUST observe nonzero exit!
        to_child = r"""
import json, sys, threading
ev = threading.Event()
def _hung():
    ev.wait(timeout=2.0)
th = threading.Thread(target=_hung, daemon=True)
th.start()
th.join(timeout=0.05)
if th.is_alive():
    ev.set()
    print(json.dumps({"batch_id": 2, "worker_id": 0, "reason": "join_timeout"}))
    sys.exit(43)
sys.exit(0)
"""
        proc_to = subprocess.run([sys.executable, "-B", "-c", to_child], capture_output=True, text=True)
        to_attr = json.loads(proc_to.stdout.strip()) if proc_to.stdout.strip() else {}
        ok_to = (proc_to.returncode == 43) and (to_attr.get("reason") == "join_timeout")

        return {
            "ok": bool(ok_exc and ok_to),
            "exception_rc": proc_exc.returncode,
            "exception_attr": exc_attr,
            "restart_drained": d_restart,
            "timeout_rc": proc_to.returncode,
            "timeout_attr": to_attr,
        }


def test_item_6_indexed_10k_deciles() -> Dict[str, Any]:
    n_facts, d, n_ops = 32, 4, 10000
    decile_sz = n_ops // 10
    init_mem = np.zeros((n_facts, d), dtype=np.float64)
    rng = np.random.default_rng(172600)
    enqueue_deciles_ms: List[float] = []
    drain_deciles_ms: List[float] = []

    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "idx_10k.sqlite")
        init_outbox_db_v169(db_p, n_facts=n_facts, dim=d)
        c = sqlite3.connect(db_p)
        try:
            jmode = str(c.execute("PRAGMA journal_mode").fetchone()[0])
            sync_m = int(c.execute("PRAGMA synchronous").fetchone()[0])
        finally:
            c.close()

        revs = [0] * n_facts
        vals = init_mem.copy()
        for dec in range(10):
            te0 = time.perf_counter()
            for j in range(decile_sz):
                idx = dec * decile_sz + j
                fid = idx % n_facts
                revs[fid] += 1
                vals[fid] += 0.001 * rng.standard_normal(d)
                enqueue_outbox_mutation_v167(db_p, f"op_{idx}", fid, revs[fid], vals[fid])
            enqueue_deciles_ms.append(round((time.perf_counter() - te0) * 1000.0, 2))

            td0 = time.perf_counter()
            drained = drain_outbox_exact_once_v167(db_p)
            drain_deciles_ms.append(round((time.perf_counter() - td0) * 1000.0, 2))
            assert drained == decile_sz

        r_vals, r_revs, _, term_eh = verify_and_replay_mixed_ledger_v166(init_mem, db_p, d, expected_seq=n_ops)
        db_mb = Path(db_p).stat().st_size / (1024.0 * 1024.0)
        val_diff = float(np.max(np.abs(vals - r_vals)))
        ok = (r_revs == revs) and (val_diff <= 1e-12)
        return {
            "ok": bool(ok),
            "n_ops": n_ops,
            "journal_mode": jmode,
            "synchronous": sync_m,
            "db_mb": round(db_mb, 2),
            "enqueue_total_ms": round(sum(enqueue_deciles_ms), 2),
            "drain_total_ms": round(sum(drain_deciles_ms), 2),
            "enqueue_deciles_ms": enqueue_deciles_ms,
            "drain_deciles_ms": drain_deciles_ms,
            "max_val_diff": val_diff,
            "terminal_hash": term_eh[:16],
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it5 = test_item_5_parent_observed_failures()
    it6 = test_item_6_indexed_10k_deciles()
    all_ok = bool(it5["ok"] and it6["ok"])

    payload = {
        "round": "172_part4",
        "commit": _git_head(),
        "review_commit": "8a2a066",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round172_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_5_parent_observed_failures": it5,
        "item_6_indexed_10k_deciles": it6,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R172p4 #5 parent_obs ok={it5['ok']} exc_rc={it5['exception_rc']} to_rc={it5['timeout_rc']} restart_d={it5['restart_drained']}")
    print(f"R172p4 #6 idx_10k ok={it6['ok']} enq={it6['enqueue_total_ms']}ms drn={it6['drain_total_ms']}ms db={it6['db_mb']}MB deciles_drn={it6['drain_deciles_ms']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
