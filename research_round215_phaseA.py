#!/usr/bin/env python3
"""
research_round215_phaseA.py — Round 215 Phase A (review commit 156722e):
  Verifies all 3 critical findings fixed in FROZEN `round215_worker.py`:
    1. Canonical `value_sha256` parity (#4):
       Reconstructed `publications.record_json` uses `np.float64.tobytes()`
       matching the EXACT digest produced by `unified_staged_worker_v186`!
    2. No duplicate-version deduplication (#3):
       Raw ordered version list returned; duplicate version rows explicitly
       rejected with `duplicate_journal_version`!
    3. No premature generation promotion (`after_mem_replace`, #2/#7):
       When checkpoint is still at `v1` and proposal targets `v2`, recovery
       returns `predecessor_intact=True, requires_retry=True, mutated=False`
       leaving `publications` at `[1]` (NOT `[1, 1]`!).

Writes runs_v3/research_round215_phaseA/results.json and MANIFEST.sha256.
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
from round215_worker import (
    _file_sha256,
    _float64_value_sha256,
    _op_digest,
    recover_and_reconcile_v215,
    unified_staged_worker_v214,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round215_phaseA"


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

    # 1. Verify exact float64 array-bytes value_sha256 parity with v186 writer!
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r215_p", "store-P", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        pconn = sqlite3.connect(a[2])
        rec0 = json.loads(pconn.execute("SELECT record_json FROM publications WHERE idempotency_key='p0'").fetchone()[0])
        pconn.close()
        writer_sha = rec0["value_sha256"]
        helper_sha = _float64_value_sha256(rec0["committed_value"])
        parity_ok = (writer_sha == helper_sha)

    # 2. Prevent premature generation promotion (after_mem_replace: ckpt=v1, proposal target_rev=2)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r215_am", "store-AM", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_v2', 'S', 'h2', 2, 1, 2, '[1,0,0,0]', '[0.35,0,0,0]', '[0.4,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.commit(); conn.close()
        rec_am = recover_and_reconcile_v215(a[1], a[3], journal_p=a[2])
        pconn = sqlite3.connect(a[2])
        j_am = [int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id='S' ORDER BY version ASC").fetchall()]
        pconn.close()
        am_ok = (
            rec_am["ok"] is True
            and rec_am.get("predecessor_intact") is True
            and rec_am.get("requires_retry") is True
            and rec_am["mutated"] is False
            and j_am == [1]
        )

    # 3. Reconstructed record after_idx_save has exact float64 value_sha256 AND detects dup versions!
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r215_ai", "store-AI", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        ck_sha = _file_sha256(Path(a[3]))
        op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
        orig_sha = _op_digest(op_args, {})
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_v2', 'S', 'h2', 2, 1, 2, '[1,0,0,0]', '[0.35,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (ck_sha,))
        conn.commit(); conn.close()
        rec_ai = recover_and_reconcile_v215(a[1], a[3], journal_p=a[2])
        pconn = sqlite3.connect(a[2])
        r2 = json.loads(pconn.execute("SELECT record_json FROM publications WHERE idempotency_key='p_v2'").fetchone()[0])
        # Now inject a duplicate version=1 row and verify recovery REFUSES closed!
        pconn.execute(
            "INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
            "VALUES ('S', 'dup_v1', 'f2', 2, 1, 1, 'h', '{}')"
        )
        pconn.commit(); pconn.close()
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (2, 'p_v3', 3, ?)", (ck_sha,))
        conn.commit(); conn.close()
        rec_dup = recover_and_reconcile_v215(a[1], a[3], journal_p=a[2])
        ai_ok = (
            rec_ai["ok"] is True
            and rec_ai["journal"] == [1, 2]
            and r2["value_sha256"] == _float64_value_sha256([0.55, 0.0, 0.0, 0.0])
            and rec_dup["ok"] is False
            and rec_dup["reason"] == "duplicate_journal_version"
        )

    all_ok = parity_ok and am_ok and ai_ok
    payload: Dict[str, Any] = {
        "round": "215_phaseA",
        "commit": _git_head(),
        "review_commit": "156722e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round215_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "value_sha256_parity": {"writer_sha": writer_sha, "helper_sha": helper_sha, "ok": bool(parity_ok)},
        "after_mem_replace_guard": {"predecessor_intact": rec_am.get("predecessor_intact"), "requires_retry": rec_am.get("requires_retry"), "journal": j_am, "ok": bool(am_ok)},
        "reconstructed_digest_and_dup_detect": {"journal": rec_ai["journal"], "dup_reason": rec_dup["reason"], "ok": bool(ai_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R215A ok={all_ok} parity={parity_ok} am={am_ok}(j={j_am}) ai={ai_ok}(dup={rec_dup['reason']}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
