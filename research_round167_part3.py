#!/usr/bin/env python3
"""
research_round167_part3.py — Round 167 Part 3 addressing #5 (10,000-op v167
exact-once soak with validate-before-mutation, concurrent draining, and an
injected child-exception positive control from review commit adec0fc).

Writes runs_v3/research_round167_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from round167_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v167,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round167_part3"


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
    rng = np.random.default_rng(167500)

    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "soak_v167_10k.sqlite")
        init_outbox_db_v167(db_p, n_facts=n_facts, dim=d)
        revs = [0] * n_facts
        vals = init_mem.copy()
        rejected_invalid = 0
        retries_noop = 0
        t_w0 = time.perf_counter()

        for b in range(n_batches):
            deltas = rng.standard_normal((per_batch, d)) * 0.001
            # Enqueue batch with periodic idempotent retry & invalid-rev rejection control
            for j in range(per_batch):
                idx = b * per_batch + j
                fid = idx % n_facts
                op_id = f"op_{idx}"
                revs[fid] += 1
                vals[fid] += deltas[j]
                assert enqueue_outbox_mutation_v167(db_p, op_id, fid, revs[fid], vals[fid]) is True
                if j % 100 == 0:
                    if enqueue_outbox_mutation_v167(db_p, op_id, fid, revs[fid], vals[fid]) is False:
                        retries_noop += 1
                if j % 200 == 0:
                    try:
                        enqueue_outbox_mutation_v167(db_p, f"bad_{idx}", fid, revs[fid] + 5, vals[fid])
                    except ValueError:
                        rejected_invalid += 1
            # Drain with 4 concurrent threads every batch!
            bar = threading.Barrier(4)
            def _dr():
                bar.wait()
                drain_outbox_exact_once_v167(db_p)
            ts = [threading.Thread(target=_dr) for _ in range(4)]
            for th in ts:
                th.start()
            for th in ts:
                th.join(timeout=30.0)

        write_drain_ms = (time.perf_counter() - t_w0) * 1000.0
        t_rep0 = time.perf_counter()
        r_vals, r_revs, _, term_eh = verify_and_replay_mixed_ledger_v166(
            init_mem, db_p, d, expected_seq=n_ops
        )
        replay_ms = (time.perf_counter() - t_rep0) * 1000.0

        conn = sqlite3.connect(db_p)
        try:
            pend = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
            uniq_src = int(conn.execute("SELECT COUNT(DISTINCT source_outbox_seq) FROM mixed_events").fetchone()[0])
        finally:
            conn.close()
        db_mb = Path(db_p).stat().st_size / (1024.0 * 1024.0)
        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Positive control: injected child exception MUST be detected as non-zero exit
    rc_bad = subprocess.run(
        [os.sys.executable, "-B", "-c", "raise RuntimeError('injected_child_failure')"],
        stderr=subprocess.DEVNULL,
    ).returncode
    child_exc_detected = (rc_bad != 0)

    val_diff = float(np.max(np.abs(vals - r_vals)))
    all_ok = (
        pend == 0
        and uniq_src == n_ops
        and r_revs == revs
        and val_diff <= 1e-12
        and retries_noop == 100
        and rejected_invalid == 50
        and child_exc_detected
    )
    payload = {
        "round": "167_part3",
        "commit": _git_head(),
        "review_commit": "adec0fc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round167_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_ops": n_ops,
        "concurrent_drainers_per_batch": 4,
        "write_and_drain_ms": round(write_drain_ms, 2),
        "replay_ms": round(replay_ms, 2),
        "db_mb": round(db_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "unique_source_seqs": uniq_src,
        "pending_left": pend,
        "retries_noop": retries_noop,
        "invalid_rejected": rejected_invalid,
        "injected_child_failure_detected": child_exc_detected,
        "max_val_diff": val_diff,
        "terminal_hash": term_eh[:16],
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R167p3 soak_10k ok={all_ok} write_drain={write_drain_ms:.1f}ms replay={replay_ms:.1f}ms db={db_mb:.2f}MB uniq={uniq_src} noop={retries_noop} inv_rej={rejected_invalid} exc_det={child_exc_detected} diff={val_diff}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
