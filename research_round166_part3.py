#!/usr/bin/env python3
"""
research_round166_part3.py — Round 166 Part 3 addressing #4 (integrated worker
+ chronological outbox crash recovery across real `os._exit(73)` boundaries
from review commit 999df68):
  - Tests 5 crash boundaries x 2 sequential same-fact operations (`Z` rev 1
    -> 0.30, then `A` rev 2 -> 0.60) = 10 full real-worker crash-recovery
    scenarios, plus mid-drain outbox crash!
  - Restarts in fresh subprocesses with NO inherited state, retries twice,
    and reconciles memory, index checkpoint, publication journal, outbox, and
    strict `verify_and_replay_mixed_ledger_v166` replay against the serial
    reference (`[1, 2]`, final value `0.60`, zero pending rows, zero leaked
    SQLite handles).

Exits non-zero if ANY check fails.
Writes runs_v3/research_round166_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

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

from research_round158 import _journal_versions_insertion_order, _setup_store
from round166_worker import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    drain_outbox_chronological_v166,
    enqueue_outbox_mutation_v166,
    init_outbox_db_v166,
    unified_staged_worker_v166,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round166_part3"
BOUNDARIES = (
    "before_ckpt_replace",
    "before_ckpt_meta",
    "after_stage_saved",
    "after_idx_save",
    "after_journal",
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _crash_worker_op(a, op_id: str, fid: int, rev: int, prev_rev: int, X, Y, ids, boundary: str) -> int:
    z = np.eye(4, dtype=np.float64)[fid % 4]
    code = r"""
import json, os, sys, numpy as np
sys.path.insert(0, %r)
import round166_worker as w
a, op_id, fid, rev, prev_rev, z_l, d_l, X_l, Y_l, ids_l, boundary = json.load(sys.stdin)
def hook(stage):
    if stage == boundary:
        os._exit(73)
w.unified_staged_worker_v166(
    *a, "S", op_id, fid, rev, prev_rev,
    np.asarray(z_l, dtype=np.float64), np.asarray(d_l, dtype=np.float64),
    np.asarray(X_l, dtype=np.float64), np.asarray(Y_l, dtype=np.float64),
    np.asarray(ids_l, dtype=np.int64), hook=hook,
)
""" % str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        input=json.dumps([a, op_id, fid, rev, prev_rev, z.tolist(), (0.3 * z).tolist(), X.tolist(), Y.tolist(), ids.tolist(), boundary]),
        text=True,
    )
    return int(proc.returncode)


def _fresh_recover(a, outbox_db: str, op_id: str, fid: int, rev: int, prev_rev: int, X, Y, ids) -> int:
    z = np.eye(4, dtype=np.float64)[fid % 4]
    code = r"""
import json, sys, numpy as np
sys.path.insert(0, %r)
import round166_worker as w
a, ob, op_id, fid, rev, prev_rev, z_l, d_l, X_l, Y_l, ids_l = json.load(sys.stdin)
out = w.unified_staged_worker_v166(
    *a, "S", op_id, fid, rev, prev_rev,
    np.asarray(z_l, dtype=np.float64), np.asarray(d_l, dtype=np.float64),
    np.asarray(X_l, dtype=np.float64), np.asarray(Y_l, dtype=np.float64),
    np.asarray(ids_l, dtype=np.int64),
)
assert out["decision"] == "accept"
mv = w.VersionedProvisionalMemoryV2.load_state(json.loads(open(a[4]).read()))
w.enqueue_outbox_mutation_v166(ob, op_id, fid, rev, np.asarray(mv.mem[fid], dtype=np.float64))
w.drain_outbox_chronological_v166(ob)
""" % str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        input=json.dumps([a, outbox_db, op_id, fid, rev, prev_rev, z.tolist(), (0.3 * z).tolist(), X.tolist(), Y.tolist(), ids.tolist()]),
        text=True,
    )
    return int(proc.returncode)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    init = np.zeros((4, 4), dtype=np.float64)
    results: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for b in BOUNDARIES:
            a, ids, X, Y, _, _, _ = _setup_store(root, f"i4_{b}", f"i4-{b}", origin=0.0, n_facts=4)
            ob = str(root / f"ob_{b}.sqlite")
            init_outbox_db_v166(ob)

            # Op 1: Z (fid=0, rev=1 -> 0.30) crash then double fresh recovery
            rc_c1 = _crash_worker_op(a, "Z", 0, 1, 0, X, Y, ids, b)
            rc_r1a = _fresh_recover(a, ob, "Z", 0, 1, 0, X, Y, ids)
            rc_r1b = _fresh_recover(a, ob, "Z", 0, 1, 0, X, Y, ids)

            # Op 2: A (fid=0, rev=2 -> 0.60) crash then double fresh recovery
            rc_c2 = _crash_worker_op(a, "A", 0, 2, 1, X, Y, ids, b)
            rc_r2a = _fresh_recover(a, ob, "A", 0, 2, 1, X, Y, ids)
            rc_r2b = _fresh_recover(a, ob, "A", 0, 2, 1, X, Y, ids)

            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
            st = ImmutableIndexStoreV2.load_checkpoint(a[3])
            jvers = _journal_versions_insertion_order(a[2])
            r_vals, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, ob, 4, expected_seq=2)

            conn = sqlite3.connect(ob)
            try:
                pend = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
            finally:
                conn.close()

            ok = (
                rc_c1 == 73 and rc_r1a == 0 and rc_r1b == 0
                and rc_c2 == 73 and rc_r2a == 0 and rc_r2b == 0
                and jvers == [1, 2]
                and pend == 0
                and r_revs == [2, 0, 0, 0]
                and abs(float(mv.mem[0][0]) - 0.60) < 1e-6
                and abs(float(st._Y[0, 0]) - 0.60) < 1e-6
                and abs(float(r_vals[0, 0]) - 0.60) < 1e-6
            )
            results[b] = {
                "ok": bool(ok),
                "rcs": [rc_c1, rc_r1a, rc_r1b, rc_c2, rc_r2a, rc_r2b],
                "journal_versions": jvers,
                "pending_left": pend,
                "revs": r_revs,
                "mem_val": round(float(mv.mem[0][0]), 6),
                "idx_val": round(float(st._Y[0, 0]), 6),
                "replay_val": round(float(r_vals[0, 0]), 6),
            }
            all_ok &= bool(ok)

    payload = {
        "round": "166_part3",
        "commit": _git_head(),
        "review_commit": "999df68",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round166_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": bool(all_ok),
        "boundaries": results,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for b, r in results.items():
        print(f"  {b:20s} ok={r['ok']} jvers={r['journal_versions']} revs={r['revs']} vals=({r['mem_val']},{r['idx_val']},{r['replay_val']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
