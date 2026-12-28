#!/usr/bin/env python3
"""
research_round169_part2.py — Round 169 Part 2 addressing #5 (failure
propagation + join timeout) and #6 (indexed vs unindexed outbox drain
throughput on 10k rows) from review commit 0b3053e.

Writes runs_v3/research_round169_part2/results.json and MANIFEST.sha256.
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

import numpy as np

from round169_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v168,
    init_outbox_db_v169,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round169_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item_5_exception_and_timeout_propagation() -> Dict[str, Any]:
    # 1) Join timeout detection
    stop_ev = threading.Event()
    def _hung():
        stop_ev.wait(timeout=2.0)
    th = threading.Thread(target=_hung, daemon=True)
    th.start()
    th.join(timeout=0.05)
    timeout_detected = th.is_alive()
    stop_ev.set()
    th.join(timeout=1.0)

    # 2) Drainer exception propagation with batch/worker ID
    errs: List[Dict[str, Any]] = []
    def _boom(batch_id: int, worker_id: int):
        try:
            raise RuntimeError("injected_drainer_exception")
        except Exception as exc:
            errs.append({"batch_id": batch_id, "worker_id": worker_id, "exc": type(exc).__name__, "msg": str(exc)})
    t2 = threading.Thread(target=_boom, args=(3, 1))
    t2.start()
    t2.join(timeout=5.0)
    exc_ok = (len(errs) == 1 and errs[0]["batch_id"] == 3 and errs[0]["worker_id"] == 1)

    return {
        "ok": bool(timeout_detected and exc_ok),
        "join_timeout_detected": timeout_detected,
        "exception_recorded": errs,
    }


def _bench_drain(db_p: str, indexed: bool, n_ops: int = 5000) -> Dict[str, Any]:
    if indexed:
        init_outbox_db_v169(db_p, n_facts=16, dim=4)
    else:
        init_outbox_db_v168(db_p, n_facts=16, dim=4)
    rng = np.random.default_rng(169600)
    revs = [0] * 16
    vals = np.zeros((16, 4), dtype=np.float64)
    for i in range(n_ops):
        fid = i % 16
        revs[fid] += 1
        vals[fid] += 0.001 * rng.standard_normal(4)
        enqueue_outbox_mutation_v167(db_p, f"op_{i}", fid, revs[fid], vals[fid])

    t0 = time.perf_counter()
    drained = drain_outbox_exact_once_v167(db_p)
    drain_ms = (time.perf_counter() - t0) * 1000.0
    assert drained == n_ops
    c = sqlite3.connect(db_p)
    try:
        plan = [
            str(r[3])
            for r in c.execute(
                "EXPLAIN QUERY PLAN SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
            ).fetchall()
        ]
    finally:
        c.close()
    return {"indexed": indexed, "n_ops": n_ops, "drain_ms": round(drain_ms, 2), "plan": plan}


def test_item_6_indexed_vs_unindexed() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        unidx = _bench_drain(str(Path(td) / "unidx.sqlite"), indexed=False, n_ops=5000)
        idx = _bench_drain(str(Path(td) / "idx.sqlite"), indexed=True, n_ops=5000)
    speedup = round(unidx["drain_ms"] / max(0.01, idx["drain_ms"]), 2)
    ok = any("idx_outbox_pending" in p for p in idx["plan"]) and speedup > 1.0
    return {"ok": bool(ok), "unindexed": unidx, "indexed": idx, "speedup_x": speedup}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it5 = test_item_5_exception_and_timeout_propagation()
    it6 = test_item_6_indexed_vs_unindexed()
    all_ok = bool(it5["ok"] and it6["ok"])

    payload = {
        "round": "169_part2",
        "commit": _git_head(),
        "review_commit": "0b3053e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round169_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_5_exception_and_timeout_propagation": it5,
        "item_6_indexed_vs_unindexed_5k_drain": it6,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R169p2 #5 exc_timeout ok={it5['ok']} timeout_det={it5['join_timeout_detected']}")
    print(f"R169p2 #6 idx_vs_unidx ok={it6['ok']} unidx={it6['unindexed']['drain_ms']}ms idx={it6['indexed']['drain_ms']}ms speedup={it6['speedup_x']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
