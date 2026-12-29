#!/usr/bin/env python3
"""
research_round219_phaseA.py — Round 219 Phase A (review commit 0034986):
  Verifies all 5 critical fixes in FROZEN `round219_worker.py`:
    1. #1/#2 Missing predecessor reconstruction: delete journal row v1 while
       pending `p_v2` sits in proposals at `after_mem_replace` -> MUST refuse
       closed with `missing_predecessor_journal`, `mutated=False` (NEVER
       assigning `p_v2` into generation 1!).
    2. #5 Actual on-disk checkpoint vector verification:
       - Positive: real committed `idx.npz` with `Y[2] = 0.35`, `Y[3] = 0.55` PASSES.
       - Negative: `idx.npz` left at `0.00` (while proposal/journal say `0.55`!)
         or `0.35` (while proposal/journal say `0.80`!) FAILS with
         `actual_checkpoint_value_mismatch`!
    3. #4 Transient checkpoint replacement contention (`replace_checkpoint_atomic_v219`):
       simulates 2 transient `PermissionError` (`WinError 5`) errors followed by
       success -> `ok=True, attempts=3`; persistent `PermissionError` -> timeout
       leaving destination bytes untouched!
    4. #3 Atomic pending-publication read validation under single lock.

Writes runs_v3/research_round219_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import numpy as np

from research_round158 import _setup_store
from round219_worker import (
    AuthBoundCompactCacheV219,
    _file_sha256,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v219,
    replace_checkpoint_atomic_v219,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    verify_actual_checkpoint_value_v219,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round219_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV219()

    # 1. #1/#2 Missing predecessor journal row v1 + pending p_v2 -> MUST refuse closed!
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r219_mp", "store-219", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        pconn = sqlite3.connect(a[2])
        pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=1")
        pconn.commit(); pconn.close()
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_v2', 'S', 'h2', 3, 0, 1, '[1,0,0,0]', '[0,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.commit(); conn.close()
        r_mp = recover_and_reconcile_v219(a[1], a[3], journal_p=a[2])
        pconn = sqlite3.connect(a[2])
        j_after = pconn.execute("SELECT version, idempotency_key FROM publications WHERE session_id='S'").fetchall()
        pconn.close()
        conn = sqlite3.connect(a[1])
        st_p2 = conn.execute("SELECT status FROM proposals WHERE prop_id='p_v2'").fetchone()[0]
        conn.close()
        item12_ok = (
            r_mp["ok"] is False
            and r_mp["reason"] == "missing_predecessor_journal"
            and r_mp["mutated"] is False
            and j_after == []
            and st_p2 == "pending_apply"
        )

    # 2. #5 Actual on-disk checkpoint vector verification (catching 0.00 vs 0.55 & 0.35 vs 0.80!)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r219_val", "store-219", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p1_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
        v_good = verify_actual_checkpoint_value_v219(a[1], a[2], a[3], "S", "p1_f3", 3, expected_val=(0.55 * z0).tolist())

        # Overwrite on-disk Y[3] with stale 0.00 while proposal/journal remain 0.55!
        stale_ck = Path(td) / "stale_idx.npz"
        with np.load(a[3]) as npz:
            d_stale = {k: npz[k].copy() for k in npz.files}
        d_stale["Y"][3] = 0.0
        np.savez(str(stale_ck), **d_stale)
        v_stale_0 = verify_actual_checkpoint_value_v219(a[1], a[2], stale_ck, "S", "p1_f3", 3, expected_val=(0.55 * z0).tolist())

        # Same-fact check: overwrite Y[2] with 0.35 when proposal/journal say 0.80
        assert unified_staged_worker_v214(*a, "S", "p2_f2", 2, 2, 1, z0, 0.45 * z0, Xa, Ya, ids_a, ckpt_version=3)["ok"]
        with np.load(a[3]) as npz:
            d_stale2 = {k: npz[k].copy() for k in npz.files}
        d_stale2["Y"][2] = 0.35 * z0.astype(np.float32)
        np.savez(str(stale_ck), **d_stale2)
        v_stale_35 = verify_actual_checkpoint_value_v219(a[1], a[2], stale_ck, "S", "p2_f2", 2, expected_val=(0.80 * z0).tolist())
        item5_ok = (
            v_good["ok"] is True
            and v_stale_0["ok"] is False and v_stale_0["reason"] == "actual_checkpoint_value_mismatch"
            and v_stale_35["ok"] is False and v_stale_35["reason"] == "actual_checkpoint_value_mismatch"
        )

    # 3. #4 Bounded retry for transient PermissionError (WinError 5)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "tmp.npz"
        dst = Path(td) / "idx.npz"
        src.write_bytes(b"NEW_DATA")
        dst.write_bytes(b"OLD_DATA")
        real_replace = os.replace
        calls = {"n": 0}

        def _flaky_replace(s: str, d_p: str) -> None:
            calls["n"] += 1
            if calls["n"] < 3:
                raise PermissionError(5, "Access is denied (simulated WinError 5)")
            real_replace(s, d_p)

        with patch("round219_worker.os.replace", side_effect=_flaky_replace):
            r_flaky = replace_checkpoint_atomic_v219(src, dst, timeout_s=0.5)
        flaky_ok = (r_flaky["ok"] is True and r_flaky["attempts"] == 3 and dst.read_bytes() == b"NEW_DATA")

        src2 = Path(td) / "tmp2.npz"
        dst2 = Path(td) / "idx2.npz"
        src2.write_bytes(b"NEW2")
        dst2.write_bytes(b"OLD2")
        with patch("round219_worker.os.replace", side_effect=PermissionError(5, "Access is denied")):
            r_to = replace_checkpoint_atomic_v219(src2, dst2, timeout_s=0.02)
        to_ok = (r_to["ok"] is False and r_to["reason"] == "checkpoint_replace_permission_timeout" and dst2.read_bytes() == b"OLD2")
        item4_ok = flaky_ok and to_ok

    # 4. #3 Atomic pending-publication read validation under single lock
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r219_ar", "store-219", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-219", "S", 1, set(range(32)), set(range(32, n_facts)))
        r_ok = cache.query_atomic_coherent_snapshot_v219(a[3], a[1], qv, "S", 7, 3, "store-219", 1, 1)
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (_file_sha256(Path(a[3])),))
        conn.commit(); conn.close()
        r_blk = cache.query_atomic_coherent_snapshot_v219(a[3], a[1], qv, "S", 7, 3, "store-219", 1, 1)
        item3_ok = (r_ok.get("reason") is None and r_blk.get("reason") == "incomplete_publication_pending_intent")

    all_ok = item12_ok and item5_ok and item4_ok and item3_ok
    payload: Dict[str, Any] = {
        "round": "219_phaseA",
        "commit": _git_head(),
        "review_commit": "0034986",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round219_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_2_missing_predecessor": {"ok": item12_ok, "reason": r_mp.get("reason"), "journal_after": j_after, "prop_status": st_p2},
        "item3_atomic_read": {"ok": item3_ok, "blocked_reason": r_blk.get("reason")},
        "item4_replace_contention": {"ok": item4_ok, "flaky_attempts": r_flaky.get("attempts"), "timeout_reason": r_to.get("reason")},
        "item5_actual_ckpt_value": {"ok": item5_ok, "stale_0_reason": v_stale_0.get("reason"), "stale_35_reason": v_stale_35.get("reason")},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R219A ok={all_ok} #1/2={item12_ok} #3={item3_ok} #4={item4_ok} #5={item5_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
