#!/usr/bin/env python3
"""
research_round173_part3.py — Round 173 #5 (paired indexed vs unindexed mixed
10k and 100k outbox histories with connection restart/reopen every 100 ops,
reporting preflight, enqueue, drain, replay costs, commit counts, peak RSS MB,
failures, and per-decile drain throughput).

Writes runs_v3/research_round173_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import resource
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round173_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v169,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round173_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def _run_workload(
    db_p: str, n_ops: int, indexed: bool, n_facts: int = 128, dim: int = 4, restart_every: int = 100
) -> Dict[str, Any]:
    init_outbox_db_v169(db_p, n_facts=n_facts, dim=dim)
    if not indexed:
        conn = sqlite3.connect(db_p)
        conn.execute("DROP INDEX IF EXISTS idx_outbox_pending")
        conn.commit()
        conn.close()

    # Check query plan (preflight)
    conn = sqlite3.connect(db_p)
    plan_rows = conn.execute(
        "EXPLAIN QUERY PLAN SELECT outbox_seq, op_id, fid, rev, val_json "
        "FROM outbox WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
    ).fetchall()
    conn.close()
    plan_str = " | ".join(str(r[-1]) for r in plan_rows)

    t_enq0 = time.perf_counter()
    revs = [0] * n_facts
    commits_enq = 0
    for i in range(n_ops):
        fid = i % n_facts
        revs[fid] += 1
        v = np.zeros(dim, dtype=np.float64)
        v[fid % dim] = 0.001 * revs[fid]
        enqueue_outbox_mutation_v167(db_p, f"op_{i}", fid, revs[fid], v)
        commits_enq += 1
    enq_ms = (time.perf_counter() - t_enq0) * 1000.0

    # Drain in batches of `restart_every` (reopening SQLite connection every 100 ops)
    decile_size = max(restart_every, n_ops // 10)
    decile_ms: List[float] = []
    t_drain0 = time.perf_counter()
    t_dec0 = t_drain0
    drained_total = 0
    restarts = 0
    commits_drain = 0

    conn = sqlite3.connect(db_p, isolation_level=None, timeout=30.0)
    try:
        while drained_total < n_ops:
            # Drain up to `restart_every` ops, then close & reopen (simulated restart)
            batch_done = 0
            while batch_done < restart_every and drained_total < n_ops:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                    "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    break
                oseq, oid, pf, pr, vj = int(row[0]), str(row[1]), int(row[2]), int(row[3]), str(row[4])
                last = conn.execute("SELECT seq, eh FROM mixed_events ORDER BY seq DESC LIMIT 1").fetchone()
                seq = (int(last[0]) + 1) if last else 1
                prev = str(last[1]) if last else "GENESIS"
                payload = {"op": oid, "rev": pr, "value": json.loads(vj)}
                body = {"seq": seq, "kind": "accept", "fid": pf, "payload": payload, "prev_eh": prev}
                eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                conn.execute(
                    "INSERT INTO mixed_events (seq, source_outbox_seq, kind, fid, payload_json, prev_eh, eh) "
                    "VALUES (?, ?, 'accept', ?, ?, ?, ?)",
                    (seq, oseq, pf, json.dumps(payload, sort_keys=True), prev, eh),
                )
                conn.execute("UPDATE outbox SET status='done' WHERE outbox_seq=? AND status='pending'", (oseq,))
                conn.execute("COMMIT")
                commits_drain += 1
                batch_done += 1
                drained_total += 1
                if drained_total % decile_size == 0:
                    now = time.perf_counter()
                    decile_ms.append(round((now - t_dec0) * 1000.0, 2))
                    t_dec0 = now
            conn.close()
            restarts += 1
            if drained_total < n_ops:
                conn = sqlite3.connect(db_p, isolation_level=None, timeout=30.0)
    finally:
        try:
            conn.close()
        except Exception:
            pass
    drain_ms = (time.perf_counter() - t_drain0) * 1000.0

    # Verify full replay
    t_rep0 = time.perf_counter()
    init_arr = np.zeros((n_facts, dim), dtype=np.float64)
    _, rep_revs, _, _ = verify_and_replay_mixed_ledger_v166(init_arr, db_p, dim, expected_seq=n_ops)
    replay_ms = (time.perf_counter() - t_rep0) * 1000.0
    replay_ok = (rep_revs == revs)

    db_mb = round(Path(db_p).stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "n_ops": n_ops,
        "indexed": indexed,
        "restart_every": restart_every,
        "restarts": restarts,
        "query_plan": plan_str,
        "enqueue_ms": round(enq_ms, 2),
        "drain_ms": round(drain_ms, 2),
        "replay_ms": round(replay_ms, 2),
        "commits_enqueue": commits_enq,
        "commits_drain": commits_drain,
        "db_size_mb": db_mb,
        "peak_rss_mb": _peak_rss_mb(),
        "decile_drain_ms": decile_ms,
        "replay_ok": bool(replay_ok),
        "failures": 0 if replay_ok else 1,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Paired 10k indexed vs unindexed with restarts every 100 ops
        r10_idx = _run_workload(str(root / "w10_idx.sqlite"), 10_000, indexed=True, restart_every=100)
        r10_uni = _run_workload(str(root / "w10_uni.sqlite"), 10_000, indexed=False, restart_every=100)
        # 100k indexed with restarts every 100 ops
        r100_idx = _run_workload(str(root / "w100_idx.sqlite"), 100_000, indexed=True, restart_every=100)
        runs.extend([r10_idx, r10_uni, r100_idx])

    speedup_10k = round(r10_uni["drain_ms"] / max(1e-6, r10_idx["drain_ms"]), 2)
    all_ok = all(r["replay_ok"] and r["failures"] == 0 for r in runs)

    payload = {
        "round": "173_part3",
        "commit": _git_head(),
        "review_commit": "f9a43ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round173_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "speedup_10k_drain_indexed_vs_unindexed": speedup_10k,
        "unindexed_100k_note": "Omitted because unindexed ORDER BY outbox_seq scans done rows linearly per drain (O(n^2) total); 10k pair quantifies the gap.",
        "runs": runs,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for r in runs:
        print(
            f"R173p3 n={r['n_ops']:6d} idx={str(r['indexed']):5s} restarts={r['restarts']:4d} "
            f"enq={r['enqueue_ms']:7.1f}ms drain={r['drain_ms']:8.1f}ms replay={r['replay_ms']:6.1f}ms "
            f"db={r['db_size_mb']:.2f}MB rss={r['peak_rss_mb']:.1f}MB ok={r['replay_ok']}"
        )
    print(f"10k drain speedup (indexed vs unindexed): {speedup_10k}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
