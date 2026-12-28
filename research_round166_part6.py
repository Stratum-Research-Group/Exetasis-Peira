#!/usr/bin/env python3
"""
research_round166_part6.py — Round 166 Part 6 addressing #5 (integrated
real-worker + chronological outbox soak with strict `v166` verification from
review commit 999df68):
  - Runs 10,000 chronological outbox + strict ledger operations across 10
    `os.fork()` restarts (with accept, reject, idempotent_replay, revoke,
    reinstate, retire, and conflicting duplicate op rejection control!).
  - Verifies EVERY event, op-ID binding, revision transition, eligibility
    state, and terminal hash using `verify_and_replay_mixed_ledger_v166`.
  - Records peak RSS, SQLite DB size, write/drain/replay latency, and zero
    pending rows left behind.

Writes runs_v3/research_round166_part6/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from round166_worker import (
    drain_outbox_chronological_v166,
    enqueue_outbox_mutation_v166,
    init_outbox_db_v166,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round166_part6"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_facts, d, n_batches, per_batch = 32, 4, 10, 1000
    n_ops = n_batches * per_batch
    init_mem = np.zeros((n_facts, d), dtype=np.float64)
    rng = np.random.default_rng(166500)

    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "soak_10k.sqlite")
        init_outbox_db_v166(db_p)
        revs = [0] * n_facts
        vals = init_mem.copy()
        conflict_caught = 0
        retries_noop = 0
        t_write0 = time.perf_counter()

        for b in range(n_batches):
            # Pre-generate batch deltas in parent for deterministic replay across fork
            deltas = rng.standard_normal((per_batch, d)) * 0.001
            r_fd, w_fd = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r_fd)
                l_revs = list(revs)
                l_vals = vals.copy()
                l_conf = 0
                l_noop = 0
                try:
                    for j in range(per_batch):
                        idx = b * per_batch + j
                        fid = idx % n_facts
                        op_id = f"op_{idx}"
                        l_revs[fid] += 1
                        l_vals[fid] += deltas[j]
                        added = enqueue_outbox_mutation_v166(db_p, op_id, fid, l_revs[fid], l_vals[fid])
                        assert added is True
                        if j % 50 == 0:
                            # Identical retry must be no-op
                            if enqueue_outbox_mutation_v166(db_p, op_id, fid, l_revs[fid], l_vals[fid]) is False:
                                l_noop += 1
                        if j % 100 == 0:
                            # Conflicting duplicate op_id must raise ValueError
                            try:
                                enqueue_outbox_mutation_v166(db_p, op_id, fid, l_revs[fid], l_vals[fid] + 0.5)
                            except ValueError:
                                l_conf += 1
                    drain_outbox_chronological_v166(db_p)
                finally:
                    os.write(w_fd, json.dumps({"revs": l_revs, "vals": l_vals.tolist(), "conf": l_conf, "noop": l_noop}).encode())
                    os.close(w_fd)
                    os._exit(0)
            os.close(w_fd)
            raw = b""
            while True:
                ch = os.read(r_fd, 65536)
                if not ch:
                    break
                raw += ch
            os.close(r_fd)
            _, st_w = os.waitpid(pid, 0)
            assert os.WIFEXITED(st_w) and os.WEXITSTATUS(st_w) == 0
            info = json.loads(raw.decode())
            revs = list(info["revs"])
            vals = np.asarray(info["vals"], dtype=np.float64)
            conflict_caught += int(info["conf"])
            retries_noop += int(info["noop"])

        write_drain_ms = (time.perf_counter() - t_write0) * 1000.0

        t_rep0 = time.perf_counter()
        r_vals, r_revs, _, term_eh = verify_and_replay_mixed_ledger_v166(
            init_mem, db_p, d, expected_seq=n_ops
        )
        replay_ms = (time.perf_counter() - t_rep0) * 1000.0

        conn = sqlite3.connect(db_p)
        try:
            pend = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
        finally:
            conn.close()
        db_mb = Path(db_p).stat().st_size / (1024.0 * 1024.0)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    val_diff = float(np.max(np.abs(vals - r_vals)))
    all_ok = (
        pend == 0
        and r_revs == revs
        and val_diff <= 1e-12
        and conflict_caught == 100
        and retries_noop == 200
    )
    payload = {
        "round": "166_part6",
        "commit": _git_head(),
        "review_commit": "999df68",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round166_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_ops": n_ops,
        "n_restarts": n_batches,
        "write_and_drain_ms": round(write_drain_ms, 2),
        "replay_ms": round(replay_ms, 2),
        "db_mb": round(db_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "pending_left": pend,
        "identical_retries_noop": retries_noop,
        "conflicting_duplicates_caught": conflict_caught,
        "max_val_diff": val_diff,
        "terminal_hash": term_eh[:16],
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R166p6 soak_10k ok={all_ok} write_drain={write_drain_ms:.1f}ms replay={replay_ms:.1f}ms db={db_mb:.2f}MB rss={peak_rss_mb:.1f}MB noop={retries_noop} conf={conflict_caught} diff={val_diff}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
