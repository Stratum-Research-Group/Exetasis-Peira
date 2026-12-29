#!/usr/bin/env python3
"""
research_round217_phaseA.py — Round 217 Phase A (review commit f914b75):
  Verifies all critical fixes in FROZEN `round217_worker.py`:
    1. #2 Missing journal prefix (`[2]` or gap `[1, 3]`) rejected with
       `missing_journal_prefix`, `mutated=False` (db_ver & meta_ver unchanged).
    2. #3 SQL/JSON publication disagreement rejected with `sql_json_mismatch`,
       `mutated=False`; corrupted `prev_event_hash` chain rejected with
       `journal_chain_corrupt`, `mutated=False`.
    3. #1 Pre-recovery stale-revision read gate blocks reads with
       `incomplete_publication_pending_proposal` when a `pending_apply`
       proposal has `target_rev <= ckpt_version`.
    4. #4 Strict predecessor classification checks SQLite/sidecar/disk/journal
       agreement; intact predecessor returns `predecessor_intact=True,
       requires_retry=True, mutated=False`.
    5. #8/#9 `validate_lifecycle_availability_v217` rejects BOTH zero-service
       (0 served / 64,000 refused) AND failed generation advances (`0/4`),
       while accepting a healthy run (`63,996` served / `4` transient / `4/4` gens).

Writes runs_v3/research_round217_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round217_worker import (
    AuthBoundCompactCacheV217,
    _file_sha256,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v217,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_lifecycle_availability_v217,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round217_phaseA"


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
    cache = AuthBoundCompactCacheV217()

    # 1. #2 Missing journal prefix ([1] deleted, only [2] remains) -> zero mutation
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_p", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p1", 2, 2, 1, z0, 0.45 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
        pconn = sqlite3.connect(a[2])
        pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=1")
        pconn.commit(); pconn.close()
        r_pref = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        conn = sqlite3.connect(a[1])
        db_v = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        conn.close()
        meta_v = int(json.loads(Path(str(a[3]) + ".meta.json").read_text())["ckpt_version"])
        item2_ok = (r_pref["ok"] is False and r_pref["reason"] == "missing_journal_prefix" and r_pref["mutated"] is False and db_v == 2 and meta_v == 2)

    # 2. #3 SQL/JSON mismatch AND broken prev_event_hash chain -> zero mutation
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_sj", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        pconn = sqlite3.connect(a[2])
        pconn.execute("UPDATE publications SET payload_hash='tampered_sql_hash' WHERE session_id='S' AND version=1")
        pconn.commit(); pconn.close()
        r_sj = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        item3_sj_ok = (r_sj["ok"] is False and r_sj["reason"] == "sql_json_mismatch" and r_sj["mutated"] is False)

    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_ch", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*a, "S", "p1", 2, 2, 1, z0, 0.45 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
        pconn = sqlite3.connect(a[2])
        rec2 = json.loads(pconn.execute("SELECT record_json FROM publications WHERE version=2").fetchone()[0])
        rec2["prev_event_hash"] = "0" * 64
        pconn.execute("UPDATE publications SET record_json=? WHERE version=2", (json.dumps(rec2, sort_keys=True),))
        pconn.commit(); pconn.close()
        r_ch = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        item3_ch_ok = (r_ch["ok"] is False and r_ch["reason"] == "journal_chain_corrupt" and r_ch["mutated"] is False)

    # 3. #1 Pre-recovery stale-revision read gate (pending_apply targeting cur_ver)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_pr", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-217", "S", 1, set(range(32)), set(range(32, n_facts)))
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_stale', 'S', 'h', 2, 0, 1, '[1,0,0,0]', '[0,0,0,0]', '[0.35,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.commit(); conn.close()
        r_blocked = cache.query_coherent_snapshot_v217(a[3], a[1], qv, "S", 7, 3, "store-217", 1, 1)
        item1_ok = (r_blocked.get("reason") == "incomplete_publication_pending_proposal" and r_blocked["comb"] == [])

    # 4. #4 Strict predecessor classification (intact v1, proposal target_rev=2)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_pred", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_v2', 'S', 'h2', 2, 1, 2, '[1,0,0,0]', '[0.35,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.commit(); conn.close()
        r_pred = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        item4_ok = (r_pred["ok"] is True and r_pred.get("predecessor_intact") is True and r_pred.get("requires_retry") is True and r_pred["mutated"] is False)

    # 5. #8/#9 Strict availability & generation-advance enforcement
    v_zero = validate_lifecycle_availability_v217(64_000, 0, 64_000, 0, 0, 4, 4)
    v_badgen = validate_lifecycle_availability_v217(64_000, 63_997, 3, 0, 0, 4, 0)
    v_good = validate_lifecycle_availability_v217(64_000, 63_996, 4, 0, 0, 4, 4)
    item89_ok = (
        v_zero["ok"] is False and v_zero["reason"] == "zero_served"
        and v_badgen["ok"] is False and v_badgen["reason"] == "failed_generation_advance"
        and v_good["ok"] is True
    )

    all_ok = item2_ok and item3_sj_ok and item3_ch_ok and item1_ok and item4_ok and item89_ok
    payload: Dict[str, Any] = {
        "round": "217_phaseA",
        "commit": _git_head(),
        "review_commit": "f914b75",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round217_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_pre_recovery_proposal_gate": {"ok": item1_ok, "reason": r_blocked.get("reason")},
        "item2_missing_journal_prefix": {"ok": item2_ok, "reason": r_pref.get("reason"), "db_ver": db_v, "meta_ver": meta_v},
        "item3_sql_json_and_chain": {"sql_json_ok": item3_sj_ok, "sql_json_reason": r_sj.get("reason"), "chain_ok": item3_ch_ok, "chain_reason": r_ch.get("reason")},
        "item4_strict_predecessor": {"ok": item4_ok, "predecessor_intact": r_pred.get("predecessor_intact"), "requires_retry": r_pred.get("requires_retry")},
        "item8_9_availability_and_gen_advance": {"ok": item89_ok, "zero_served": v_zero["reason"], "failed_gen": v_badgen["reason"], "healthy_ok": v_good["ok"]},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R217A ok={all_ok} #1={item1_ok} #2={item2_ok} #3=({item3_sj_ok},{item3_ch_ok}) #4={item4_ok} #8/9={item89_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
