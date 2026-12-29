#!/usr/bin/env python3
"""
research_round220_phaseA.py — Round 220 Phase A (review commit a0c1202):
  Verifies all critical fixes in FROZEN `round220_worker.py`:
    1. #1/#2 Missing journal row at generations 1, 2, 5, and 20 with an
       uncommitted pending proposal `p_stolen`: ALL 4/4 MUST refuse closed
       (`mutated=False`, zero ownership theft!).
    2. #5 Complete 5-way durable parity (`verify_all_durable_parity_v220`):
       - Positive: real committed `p1_f3=0.55`, `p2_f2=0.80` PASS.
       - Negative: stale `mem.json` (`0.00` vs `0.55`, `0.35` vs `0.80`) caught
         with `persisted_memory_value_mismatch`!
       - Negative: stale `idx.npz` (`0.00` vs `0.55`) caught with
         `actual_checkpoint_value_mismatch`!
    3. #3 Single-lock atomic read validation (`query_atomic_coherent_snapshot_v220`).
    4. #4 Bounded `PermissionError` (`WinError 5`) replacement retry.

Writes runs_v3/research_round220_phaseA/results.json and MANIFEST.sha256.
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
from round220_worker import (
    AuthBoundCompactCacheV220,
    _file_sha256,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v220,
    replace_checkpoint_atomic_v219,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round220_phaseA"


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
    cache = AuthBoundCompactCacheV220()

    # 1. #1/#2 Missing journal row at generations 1, 2, 5, 20 -> ALL 4/4 MUST refuse closed!
    gen_results: Dict[str, Any] = {}
    for target_g in (1, 2, 5, 20):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r220_g{target_g}", "store-220", origin=0.0, n_facts=n_facts)
            for g in range(1, target_g + 1):
                assert unified_staged_worker_v214(
                    *a, "S", f"mid{g}", 2, g, g - 1, z0, 0.02 * z0, Xa, Ya, ids_a, ckpt_version=g
                )["ok"]
            pconn = sqlite3.connect(a[2])
            pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=?", (target_g,))
            pconn.commit(); pconn.close()
            conn = sqlite3.connect(a[1])
            conn.execute(
                "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
                "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
                "VALUES ('p_stolen', 'S', 'hs', 3, 0, 1, '[1,0,0,0]', '[0,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
            )
            conn.commit(); conn.close()

            r = recover_and_reconcile_v220(a[1], a[3], journal_p=a[2])
            pconn = sqlite3.connect(a[2])
            owners = [str(row[0]) for row in pconn.execute("SELECT idempotency_key FROM publications WHERE version=?", (target_g,)).fetchall()]
            pconn.close()
            expected_reason = "missing_predecessor_journal" if target_g == 1 else "missing_journal_generation_owner"
            ok_g = (r["ok"] is False and r["reason"] == expected_reason and r["mutated"] is False and "p_stolen" not in owners)
            gen_results[f"gen_{target_g}"] = {"ok": ok_g, "reason": r.get("reason"), "stolen": "p_stolen" in owners}
    item12_ok = all(v["ok"] for v in gen_results.values())

    # 2. #5 Complete 5-way durable parity (proposal, journal, idx.npz, mem.json, expected_val)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r220_p5", "store-220", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p1_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p2_f2", 2, 2, 1, z0, 0.45 * z0, Xa, Ya, ids_a, ckpt_version=3)["ok"]

        ok_f3 = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", "p1_f3", 3, expected_val=(0.55 * z0).tolist())
        ok_f2 = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", "p2_f2", 2, expected_val=(0.80 * z0).tolist())

        # Stale mem.json (fact 3 -> 0.00, fact 2 -> 0.35) while idx.npz is correct!
        stale_mem = Path(td) / "stale_mem.json"
        mdata = json.loads(Path(a[4]).read_text())
        mdata["mem"][3] = [0.0, 0.0, 0.0, 0.0]
        mdata["mem"][2] = [0.35, 0.0, 0.0, 0.0]
        stale_mem.write_text(json.dumps(mdata))
        bad_mem_f3 = verify_all_durable_parity_v220(a[1], a[2], a[3], stale_mem, "S", "p1_f3", 3, expected_val=(0.55 * z0).tolist())
        bad_mem_f2 = verify_all_durable_parity_v220(a[1], a[2], a[3], stale_mem, "S", "p2_f2", 2, expected_val=(0.80 * z0).tolist())

        # Stale idx.npz (fact 3 -> 0.00)
        stale_ck = Path(td) / "stale_ck.npz"
        with np.load(a[3]) as npz:
            d_ck = {k: npz[k].copy() for k in npz.files}
        d_ck["Y"][3] = 0.0
        np.savez(str(stale_ck), **d_ck)
        bad_ck = verify_all_durable_parity_v220(a[1], a[2], stale_ck, a[4], "S", "p1_f3", 3, expected_val=(0.55 * z0).tolist())

        item5_ok = (
            ok_f3["ok"] is True and ok_f2["ok"] is True
            and bad_mem_f3["ok"] is False and bad_mem_f3["reason"] == "persisted_memory_value_mismatch"
            and bad_mem_f2["ok"] is False and bad_mem_f2["reason"] == "persisted_memory_value_mismatch"
            and bad_ck["ok"] is False and bad_ck["reason"] == "actual_checkpoint_value_mismatch"
        )

    # 3. #3 Atomic read & #4 WinError 5 bounded retry
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r220_ar", "store-220", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-220", "S", 1, set(range(32)), set(range(32, n_facts)))
        r_ok = cache.query_atomic_coherent_snapshot_v220(a[3], a[1], qv, "S", 7, 3, "store-220", 1, 1)
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (_file_sha256(Path(a[3])),))
        conn.commit(); conn.close()
        r_blk = cache.query_atomic_coherent_snapshot_v220(a[3], a[1], qv, "S", 7, 3, "store-220", 1, 1)
        item3_ok = (r_ok.get("reason") is None and r_blk.get("reason") == "incomplete_publication_pending_intent")

        src, dst = Path(td) / "s.npz", Path(td) / "d.npz"
        src.write_bytes(b"N"); dst.write_bytes(b"O")
        real_rep = os.replace
        c = {"n": 0}
        def _flaky(s: str, dp: str) -> None:
            c["n"] += 1
            if c["n"] < 3:
                raise PermissionError(5, "WinError 5")
            real_rep(s, dp)
        with patch("round219_worker.os.replace", side_effect=_flaky):
            rr = replace_checkpoint_atomic_v219(src, dst, timeout_s=0.5)
        item4_ok = (rr["ok"] is True and rr["attempts"] == 3 and dst.read_bytes() == b"N")

    all_ok = item12_ok and item5_ok and item3_ok and item4_ok
    payload: Dict[str, Any] = {
        "round": "220_phaseA",
        "commit": _git_head(),
        "review_commit": "a0c1202",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round220_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_2_missing_journal_gens": {"ok": item12_ok, "gens": gen_results},
        "item3_atomic_read": {"ok": item3_ok},
        "item4_winerror5_retry": {"ok": item4_ok, "attempts": rr.get("attempts")},
        "item5_5way_durable_parity": {
            "ok": item5_ok,
            "stale_mem_f3": bad_mem_f3.get("reason"),
            "stale_mem_f2": bad_mem_f2.get("reason"),
            "stale_ck": bad_ck.get("reason"),
        },
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R220A ok={all_ok} #1/2={item12_ok}(4/4) #3={item3_ok} #4={item4_ok} #5={item5_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
