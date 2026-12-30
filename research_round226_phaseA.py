#!/usr/bin/env python3
"""
research_round226_phaseA.py — Round 226 Phase A verification of `#1`
single-lock atomic snapshot reader (`AuthBoundCompactCacheV226.query_single_lock_snapshot_v226`)
against frozen `round226_worker.py`.

Writes runs_v3/research_round226_phaseA/results.json and MANIFEST.sha256.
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
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round226_worker import (
    AuthBoundCompactCacheV226,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v225,
    update_eligibility_atomic_v166,
    validate_response_oracle_v225,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round226_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV226()

    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "sl", "st-sl", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v225(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-sl", "S", 1, set(range(8)), set(range(8, 16)))

        # 1. Single-lock clean read + oracle validation
        cache.lock_acquire_count = 0
        resp = cache.query_single_lock_snapshot_v226(
            a[3], a[1], qv, "S", 7, 3, "st-sl", 1, 1, expected_ckpt_sha256=r0["ckpt_sha256"]
        )
        single_lock_ok = (cache.lock_acquire_count == 1)
        orc_ok = bool(validate_response_oracle_v225(resp, "st-sl", 1, 1)["ok"])

        # 2. Live revocation exclusion
        update_eligibility_atomic_v166(a[1], "S", 2, 2, "revoked", "rev2")
        r_rev = cache.query_single_lock_snapshot_v226(
            a[3], a[1], qv, "S", 7, 3, "st-sl", 1, 1, expected_ckpt_sha256=r0["ckpt_sha256"]
        )
        rev_ok = bool(validate_response_oracle_v225(r_rev, "st-sl", 1, 1, revoked_ids=[2])["ok"]) and (2 not in r_rev["comb"])
        update_eligibility_atomic_v166(a[1], "S", 2, 3, "eligible", "reinst2")

        # 3. Pending proposal blocking
        sconn = sqlite3.connect(str(a[1]))
        sconn.execute("UPDATE proposals SET status='pending_apply' WHERE prop_id='p0'")
        sconn.commit(); sconn.close()
        r_pend = cache.query_single_lock_snapshot_v226(
            a[3], a[1], qv, "S", 7, 3, "st-sl", 1, 1, expected_ckpt_sha256=r0["ckpt_sha256"]
        )
        pend_ok = (r_pend.get("reason") == "incomplete_publication_pending_proposal") and (r_pend.get("comb") == [])
        sconn = sqlite3.connect(str(a[1]))
        sconn.execute("UPDATE proposals SET status='committed' WHERE prop_id='p0'")
        sconn.commit(); sconn.close()

        # 4. Graceful lock timeout
        hold = threading.Event(); rel = threading.Event()
        def _holder() -> None:
            with cross_process_and_local_lock_deadline_v206(Path(a[3]), deadline=time.monotonic() + 5.0, budget_ms=5000.0):
                hold.set(); rel.wait(timeout=2.0)
        th = threading.Thread(target=_holder); th.start()
        assert hold.wait(timeout=2.0)
        try:
            r_to = cache.query_single_lock_snapshot_v226(
                a[3], a[1], qv, "S", 7, 3, "st-sl", 1, 1, lock_timeout_s=0.05
            )
        finally:
            rel.set(); th.join(timeout=2.0)
        to_ok = (r_to.get("reason") == "lock_timeout") and (r_to.get("comb") == [])

        # 5. Concurrent reader/writer safety (zero mixed-gen responses, zero exceptions)
        errs = []
        done = threading.Event()
        def _writer() -> None:
            for g in range(2, 11):
                rw = unified_staged_worker_v225(*a, "S", f"pw_{g}", 2, g, g - 1, z0, 0.01 * z0, X, Y, ids, ckpt_version=g)
                if not rw.get("ok"):
                    errs.append(f"write_{g}:{rw.get('reason')}")
            done.set()
        tw = threading.Thread(target=_writer); tw.start()
        reads_seen = 0
        while not done.is_set() or reads_seen < 20:
            rr = cache.query_single_lock_snapshot_v226(a[3], a[1], qv, "S", 7, 3, "st-sl", 10 if done.is_set() else 1, 1)
            reads_seen += 1
            if rr.get("reason") is None:
                if rr["gen"] not in (1, 10):
                    errs.append(f"unexpected_gen:{rr['gen']}")
            elif rr.get("reason") not in ("generation_mismatch", "lock_timeout", "incomplete_publication_pending_intent", "incomplete_publication_pending_proposal"):
                errs.append(f"unexpected_reason:{rr.get('reason')}")
        tw.join(timeout=10.0)
        conc_ok = (len(errs) == 0)

    all_ok = single_lock_ok and orc_ok and rev_ok and pend_ok and to_ok and conc_ok
    payload: Dict[str, Any] = {
        "round": "226_phaseA",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round226_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "single_lock_ok": single_lock_ok,
        "oracle_ok": orc_ok,
        "revocation_ok": rev_ok,
        "pending_blocked_ok": pend_ok,
        "lock_timeout_ok": to_ok,
        "concurrent_ok": conc_ok,
        "concurrent_reads": reads_seen,
        "concurrent_errors": errs,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R226 PhaseA ok={all_ok} single_lock={single_lock_ok} orc={orc_ok} rev={rev_ok} pend={pend_ok} to={to_ok} conc={conc_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
