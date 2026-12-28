#!/usr/bin/env python3
"""
research_round172.py — Round 172 addressing Critical items #1, #2, #3 and the
17-row boundary-tie fixture (#7) from review commit 8a2a066.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round172/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round172_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    export_journal_to_outbox_v172,
    init_outbox_db_v169,
    inspect_journal_prefix_v172,
    opt_fp32_topk_exact_ties_v172,
    unified_staged_worker_v172,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round172"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _expect_reject(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "UNEXPECTED_ACCEPT"
    except ValueError as exc:
        return True, str(exc)


def _dest_snap(ob_p: str) -> tuple[int, int, int]:
    c = sqlite3.connect(ob_p)
    try:
        kv = int(c.execute("SELECT COUNT(*) FROM kv_state").fetchone()[0])
        ob = int(c.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])
        ev = int(c.execute("SELECT COUNT(*) FROM mixed_events").fetchone()[0])
        return kv, ob, ev
    finally:
        c.close()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.eye(4, dtype=np.float64)[0]
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "r172", "r172-store", origin=0.0, n_facts=4)
        unified_staged_worker_v172(*a, "S", "op1", 0, 1, 0, z, 0.30 * z, X, Y, ids)
        unified_staged_worker_v172(*a, "S", "op2", 0, 2, 1, z, 0.30 * z, X, Y, ids)

        info = inspect_journal_prefix_v172(a[2], expected_dim=4)
        term_eh = str(info["last_event_hash"])
        cases["readonly_inspector"] = {"ok": bool(info["read_only"] and info["n_rows"] == 2)}
        all_ok &= cases["readonly_inspector"]["ok"]

        # #1: Fractional SQL vid=2.5 rejected with (0, 0, 0) destination writes!
        src_frac = str(root / "src_frac.sqlite")
        shutil.copy2(a[2], src_frac)
        c = sqlite3.connect(src_frac)
        try:
            with c:
                c.execute("UPDATE publications SET vid=2.5 WHERE version=2")
        finally:
            c.close()
        ob_frac = str(root / "ob_frac.sqlite")
        init_outbox_db_v169(ob_frac, n_facts=4, dim=4)
        ok_f, mf = _expect_reject(lambda: export_journal_to_outbox_v172(src_frac, ob_frac, 4, 2, term_eh, "S"))
        zf = (_dest_snap(ob_frac) == (0, 0, 0))
        cases["fractional_sql_vid_2_5_rejected"] = {"ok": bool(ok_f and zf), "dest_snap": list(_dest_snap(ob_frac)), "reason": mf[:100]}
        all_ok &= bool(ok_f and zf)

        # #2: Existing op2 conflict for fact 1 -> destination stays EXACTLY (1, 1, 1)!
        ob_conf = str(root / "ob_conf.sqlite")
        init_outbox_db_v169(ob_conf, n_facts=4, dim=4)
        enqueue_outbox_mutation_v167(ob_conf, "op2", 1, 1, np.array([0.0, 0.5, 0.0, 0.0]))
        drain_outbox_exact_once_v167(ob_conf)
        snap_before = _dest_snap(ob_conf)
        ok_c, mc = _expect_reject(lambda: export_journal_to_outbox_v172(a[2], ob_conf, 4, 2, term_eh, "S"))
        snap_after = _dest_snap(ob_conf)
        cases["existing_dest_op2_conflict_atomic"] = {
            "ok": bool(ok_c and snap_before == (1, 1, 1) and snap_after == (1, 1, 1)),
            "before": list(snap_before),
            "after": list(snap_after),
            "reason": mc[:100],
        }
        all_ok &= cases["existing_dest_op2_conflict_atomic"]["ok"]

        # #3: Intact bound export succeeds cleanly
        ob_ok = str(root / "ob_ok.sqlite")
        init_outbox_db_v169(ob_ok, n_facts=4, dim=4)
        res_ok = export_journal_to_outbox_v172(a[2], ob_ok, 4, 2, term_eh, "S")
        cases["intact_bound_export"] = {"ok": res_ok == {"enqueued": 2, "skipped_existing": 0, "drained": 2}}
        all_ok &= cases["intact_bound_export"]["ok"]

    # #7: Exact 17-row boundary-tie fixture (winner at ID 16, sixteen equal lower scores 0..15)
    X_tie = np.zeros((17, 2), dtype=np.float32)
    X_tie[:16, 0] = 1.0
    X_tie[16, 0] = 2.0
    q_tie = np.array([1.0, 0.0], dtype=np.float32)
    got_tie = opt_fp32_topk_exact_ties_v172(X_tie, np.arange(17, dtype=np.int64), q_tie, k=10).tolist()
    exp_tie = [16, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    tie_ok = (got_tie == exp_tie)
    cases["exact_17row_boundary_tie"] = {"ok": tie_ok, "got": got_tie, "expected": exp_tie}
    all_ok &= tie_ok

    payload = {
        "round": 172,
        "commit": _git_head(),
        "review_commit": "8a2a066",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round172_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "cases": cases,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for k, v in cases.items():
        print(f"  {k:38s} ok={v['ok']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
