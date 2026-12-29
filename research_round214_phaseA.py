#!/usr/bin/env python3
"""
research_round214_phaseA.py — Round 214 Phase A (review commit 538eff3):
  Verifies all 3 root causes fixed in FROZEN `round214_worker.py`:
    1. Real SQLite `pub.db` journal reconstruction (`UnicodeDecodeError` fixed!)
       across `before_ckpt_meta`, `after_idx_save`, and `after_journal`.
    2. Canonical original `op_sha` preserved across recovery so retrying the
       original operation returns `idempotent_replay=True` (NOT `idempotency_conflict`!).
    3. Direct reconciliation of `pending_apply` proposals without `last_op_id`,
       plus mandatory SQLite `ckpt_sha256` validation and coherent reads!

Writes runs_v3/research_round214_phaseA/results.json and MANIFEST.sha256.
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
from round214_worker import (
    AuthBoundCompactCacheV213,
    _file_sha256,
    _op_digest,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v214,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round214_phaseA"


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
    cache = AuthBoundCompactCacheV213()
    boundary_res: Dict[str, Any] = {}

    for bname in ("before_ckpt_meta", "after_idx_save", "after_journal"):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r214_{bname}", "store-214", origin=0.0, n_facts=n_facts)
            assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], "store-214", "S", 1, set(range(32)), set(range(32, n_facts)))

            # Compute exact original op_sha of p_v2 and stage pending state matching real crashes
            op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
            orig_sha = _op_digest(op_args, {})
            ck_p = Path(a[3])
            sha_v2 = _file_sha256(ck_p)
            pub_p = Path(a[2])  # REAL SQLite pub.db journal!

            conn = sqlite3.connect(a[1])
            conn.execute(
                "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
                "VALUES ('p_v2', 'S', 'h2', 2, 1, 2, '[1,0,0,0]', '[0.35,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
            )
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
            if bname in ("before_ckpt_meta", "after_idx_save"):
                conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (sha_v2,))
            else:
                # after_journal: intent cleared, NO last_op_id, sidecar at v2, proposal still pending_apply
                Path(str(ck_p) + ".meta.json").write_text(json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_v2, "store_id": "store-214", "session_id": "S"}), encoding="utf-8")
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_v2,))
            conn.commit(); conn.close()

            # Recover TWICE against the REAL SQLite pub.db (no UnicodeDecodeError!)
            rec1 = recover_and_reconcile_v214(a[1], a[3], journal_p=pub_p)
            rec2 = recover_and_reconcile_v214(a[1], a[3], journal_p=pub_p)

            # Retry the ORIGINAL operation -> MUST return idempotent_replay=True!
            rep = unified_staged_worker_v214(*op_args, ckpt_version=2)

            pconn = sqlite3.connect(str(pub_p))
            j_vers = sorted(set(int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id='S'").fetchall()))
            pconn.close()
            r_after = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-214", 2, 1)

            ok_b = (
                rec1["ok"] and rec2["ok"] and rec2.get("idempotent_noop") is True
                and rep.get("idempotent_replay") is True and rep["mutated"] is False
                and j_vers == [1, 2]
                and r_after["reason"] is None and validate_response_schema_v212(r_after)["ok"]
            )
            boundary_res[bname] = {
                "sqlite_journal": j_vers,
                "retry_idempotent_replay": bool(rep.get("idempotent_replay")),
                "served": r_after["reason"] is None,
                "ok": bool(ok_b),
            }

    all_ok = all(v["ok"] for v in boundary_res.values())
    payload = {
        "round": "214_phaseA",
        "commit": _git_head(),
        "review_commit": "538eff3",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round214_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "boundaries_real_sqlite_journal": boundary_res,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R214A ok={all_ok} boundaries={boundary_res} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
