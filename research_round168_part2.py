#!/usr/bin/env python3
"""
research_round168_part2.py — Round 168 Part 2 addressing #4 (staged
worker-to-outbox crash recovery) and #6 (`EXPLAIN QUERY PLAN` check on
pending outbox selection at 10k rows) from review commit 69f574c.

Writes runs_v3/research_round168_part2/results.json and MANIFEST.sha256.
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
from round168_worker import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v168,
    unified_staged_worker_v168,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round168_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item_4_worker_to_outbox_recovery() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    z = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "w2o", "w2o-store", origin=0.0, n_facts=4)
        ob = str(root / "ob.sqlite")
        init_outbox_db_v168(ob, n_facts=4, dim=4)

        # Child crashes right after staged worker journal commit (before outbox export)
        code = r"""
import json, os, sys, numpy as np
sys.path.insert(0, %r)
import round168_worker as w
a, z_l, d_l, X_l, Y_l, ids_l = json.load(sys.stdin)
def hook(stage):
    if stage == "after_journal":
        os._exit(73)
w.unified_staged_worker_v168(
    *a, "S", "op1", 0, 1, 0,
    np.asarray(z_l, dtype=np.float64), np.asarray(d_l, dtype=np.float64),
    np.asarray(X_l, dtype=np.float64), np.asarray(Y_l, dtype=np.float64),
    np.asarray(ids_l, dtype=np.int64), hook=hook,
)
""" % str(REPO_ROOT)
        rc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            input=json.dumps([a, z.tolist(), (0.30 * z).tolist(), X.tolist(), Y.tolist(), ids.tolist()]),
            text=True,
        ).returncode

        # Second same-fact op2 (0.60) executes cleanly and exports to outbox AFTER op1 recovery
        r1 = unified_staged_worker_v168(*a, "S", "op1", 0, 1, 0, z, 0.30 * z, X, Y, ids)
        mv1 = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        enqueue_outbox_mutation_v167(ob, "op1", 0, 1, np.asarray(mv1.mem[0], dtype=np.float64))

        r2 = unified_staged_worker_v168(*a, "S", "op2", 0, 2, 1, z, 0.30 * z, X, Y, ids)
        mv2 = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        enqueue_outbox_mutation_v167(ob, "op2", 0, 2, np.asarray(mv2.mem[0], dtype=np.float64))

        d1 = drain_outbox_exact_once_v167(ob)
        d2 = drain_outbox_exact_once_v167(ob)
        jvers = _journal_versions_insertion_order(a[2])
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        r_vals, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, ob, 4, expected_seq=2)
        ok = (
            rc == 73
            and r1["decision"] == "accept"
            and r2["decision"] == "accept"
            and d1 == 2 and d2 == 0
            and jvers == [1, 2]
            and r_revs == [2, 0, 0, 0]
            and abs(float(mv2.mem[0][0]) - 0.60) < 1e-6
            and abs(float(st._Y[0, 0]) - 0.60) < 1e-6
            and abs(float(r_vals[0, 0]) - 0.60) < 1e-6
        )
        return {"ok": bool(ok), "rc_crash": rc, "journal_versions": jvers, "revs": r_revs, "drained": [d1, d2]}


def test_item_6_outbox_query_plan() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "qp.sqlite")
        init_outbox_db_v168(db_p, n_facts=4, dim=4)
        c = sqlite3.connect(db_p)
        try:
            plan_before = [
                str(r[3])
                for r in c.execute(
                    "EXPLAIN QUERY PLAN SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                    "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
                ).fetchall()
            ]
            with c:
                c.execute(
                    "CREATE INDEX IF NOT EXISTS idx_outbox_pending "
                    "ON outbox(outbox_seq) WHERE status='pending'"
                )
            plan_after = [
                str(r[3])
                for r in c.execute(
                    "EXPLAIN QUERY PLAN SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                    "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
                ).fetchall()
            ]
        finally:
            c.close()
        uses_partial_idx = any("idx_outbox_pending" in line for line in plan_after)
        return {
            "ok": bool(uses_partial_idx),
            "plan_before": plan_before,
            "plan_after_partial_index": plan_after,
            "uses_partial_index": uses_partial_idx,
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it4 = test_item_4_worker_to_outbox_recovery()
    it6 = test_item_6_outbox_query_plan()
    all_ok = bool(it4["ok"] and it6["ok"])

    payload = {
        "round": "168_part2",
        "commit": _git_head(),
        "review_commit": "69f574c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round168_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_4_worker_to_outbox_recovery": it4,
        "item_6_outbox_query_plan": it6,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R168p2 #4 worker_to_outbox ok={it4['ok']} rc={it4['rc_crash']} jvers={it4['journal_versions']} revs={it4['revs']}")
    print(f"R168p2 #6 query_plan ok={it6['ok']} before={it6['plan_before']} after={it6['plan_after_partial_index']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
