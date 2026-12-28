#!/usr/bin/env python3
"""
research_round174_part4.py — Round 174 #5 (real multi-process hard-exit recovery
using production `enqueue_outbox_mutation_v167` and `drain_outbox_exact_once_v167`
across fresh OS processes with `os._exit(73)` crashes, reporting 10k indexed,
100k indexed, and a time-budgeted 10k unindexed control with partial progress).

Writes runs_v3/research_round174_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from round174_worker import (
    enqueue_outbox_mutation_v167,
    init_outbox_db_v169,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round174_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _enqueue_all(db_p: str, n_ops: int, n_facts: int = 128, dim: int = 4) -> tuple[list[int], np.ndarray, float]:
    t0 = time.perf_counter()
    revs = [0] * n_facts
    expected = np.zeros((n_facts, dim), dtype=np.float64)
    for i in range(n_ops):
        fid = i % n_facts
        revs[fid] += 1
        v = np.zeros(dim, dtype=np.float64)
        v[fid % dim] = 0.001 * revs[fid]
        expected[fid] = v
        enqueue_outbox_mutation_v167(db_p, f"op_{i}", fid, revs[fid], v)
    return revs, expected, (time.perf_counter() - t0) * 1000.0


def _pending_and_done(db_p: str) -> tuple[int, int]:
    with contextlib.closing(sqlite3.connect(db_p)) as conn:
        done = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='done'").fetchone()[0])
        pend = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
    return done, pend


def _run_process_recovery(
    db_p: str, n_ops: int, crash_every: int, indexed: bool, time_budget_s: float | None = None
) -> Dict[str, Any]:
    n_facts, dim = 128, 4
    init_outbox_db_v169(db_p, n_facts=n_facts, dim=dim)
    if not indexed:
        with contextlib.closing(sqlite3.connect(db_p)) as conn:
            conn.execute("DROP INDEX IF EXISTS idx_outbox_pending")
            conn.commit()

    revs, expected, enq_ms = _enqueue_all(db_p, n_ops, n_facts=n_facts, dim=dim)

    t_drain0 = time.perf_counter()
    processes_spawned = 0
    hard_exits_73 = 0
    budget_hit = False

    child_code = (
        "import sys; sys.path.insert(0, %r); "
        "from round174_worker import drain_outbox_exact_once_v167; "
        "drain_outbox_exact_once_v167(sys.argv[1], crash_after_n=int(sys.argv[2]))"
        % str(REPO_ROOT)
    )

    while True:
        done, pend = _pending_and_done(db_p)
        if pend == 0:
            break
        remaining_budget = None
        if time_budget_s is not None:
            elapsed = time.perf_counter() - t_drain0
            remaining_budget = time_budget_s - elapsed
            if remaining_budget <= 0.05:
                budget_hit = True
                break
        processes_spawned += 1
        try:
            proc = subprocess.run(
                [sys.executable, "-B", "-c", child_code, db_p, str(crash_every)],
                timeout=remaining_budget,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 73:
                hard_exits_73 += 1
            elif proc.returncode != 0:
                raise RuntimeError(f"Unexpected child exit {proc.returncode}: {proc.stderr}")
        except subprocess.TimeoutExpired:
            budget_hit = True
            break

    drain_ms = (time.perf_counter() - t_drain0) * 1000.0
    done, pend = _pending_and_done(db_p)

    replay_ok = False
    replay_ms = 0.0
    max_abs_diff = None
    if pend == 0:
        t_rep0 = time.perf_counter()
        init_arr = np.zeros((n_facts, dim), dtype=np.float64)
        rep_vals, rep_revs, _, _ = verify_and_replay_mixed_ledger_v166(
            init_arr, db_p, dim, expected_seq=n_ops
        )
        replay_ms = (time.perf_counter() - t_rep0) * 1000.0
        max_abs_diff = float(np.max(np.abs(rep_vals - expected)))
        replay_ok = (rep_revs == revs and max_abs_diff == 0.0)

    db_mb = round(Path(db_p).stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "n_ops": n_ops,
        "indexed": indexed,
        "crash_every": crash_every,
        "time_budget_s": time_budget_s,
        "budget_hit": bool(budget_hit),
        "processes_spawned": processes_spawned,
        "hard_exits_73": hard_exits_73,
        "done_ops": done,
        "remaining_pending": pend,
        "enqueue_ms": round(enq_ms, 2),
        "drain_ms": round(drain_ms, 2),
        "replay_ms": round(replay_ms, 2),
        "max_abs_diff": max_abs_diff,
        "db_size_mb": db_mb,
        "replay_ok": bool(replay_ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r10_idx = _run_process_recovery(str(root / "p10_idx.sqlite"), 10_000, crash_every=1000, indexed=True)
        r100_idx = _run_process_recovery(str(root / "p100_idx.sqlite"), 100_000, crash_every=10000, indexed=True)
        r10_uni = _run_process_recovery(
            str(root / "p10_uni.sqlite"), 10_000, crash_every=1000, indexed=False, time_budget_s=1.5
        )

    runs = [r10_idx, r100_idx, r10_uni]
    all_ok = bool(r10_idx["replay_ok"] and r100_idx["replay_ok"])

    payload = {
        "round": "174_part4",
        "commit": _git_head(),
        "review_commit": "74c6170",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round174_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "runs": runs,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for r in runs:
        print(
            f"R174p4 n={r['n_ops']:6d} idx={str(r['indexed']):5s} procs={r['processes_spawned']:2d} "
            f"exits73={r['hard_exits_73']:2d} done={r['done_ops']:6d} pend={r['remaining_pending']:5d} "
            f"budget_hit={str(r['budget_hit']):5s} drain={r['drain_ms']:7.1f}ms rep_ok={r['replay_ok']} diff={r['max_abs_diff']}"
        )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
