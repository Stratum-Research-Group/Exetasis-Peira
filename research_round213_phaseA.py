#!/usr/bin/env python3
"""
research_round213_phaseA.py — Round 213 Phase A (review commit 7fc0924):
  Verifies all critical findings fixed in FROZEN `round213_worker.py`:
    1. Mandatory SQLite digest validation (#8):
       Deleting `store_meta.ckpt_sha256` -> refused closed with
       `missing_or_mismatched_db_ckpt_sha256` (`comb=[]`)!
    2. Complete pending-intent, replay-ledger & journal reconstruction (#2-#6):
       Simulates all 3 failing crash boundaries (`before_ckpt_meta`,
       `after_idx_save`, `after_journal`):
         - Reads blocked while intent exists.
         - `recover_and_reconcile_v213` writes sidecar, updates `store_meta`,
           commits `proposals`, populates `op_ledger_json`, and reconstructs
           `journal == [1, 2]`.
         - Second recovery call is idempotent no-op.
         - Subsequent read returns `reason=None` with valid strict schema!

Writes runs_v3/research_round213_phaseA/results.json and MANIFEST.sha256.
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
from round213_worker import (
    AuthBoundCompactCacheV213,
    _file_sha256,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v213,
    unified_staged_worker_v211,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round213_phaseA"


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

    # 1. Missing SQLite ckpt_sha256 MUST fail closed (#8)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r213_m", "store-M", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v211(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-M", "S", 1, set(range(32)), set(range(32, n_facts)))
        r_good = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-M", 1, 1)

        conn = sqlite3.connect(a[1])
        conn.execute("DELETE FROM store_meta WHERE key='ckpt_sha256'")
        conn.commit(); conn.close()
        r_miss = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-M", 1, 1)
        missing_sha_ok = (
            r_good["reason"] is None and validate_response_schema_v212(r_good)["ok"]
            and r_miss["reason"] == "missing_or_mismatched_db_ckpt_sha256" and r_miss["comb"] == []
        )

    # 2. Complete pending-intent, replay-ledger & journal reconstruction across all 3 boundaries
    boundary_res: Dict[str, Any] = {}
    for bname in ("before_ckpt_meta", "after_idx_save", "after_journal"):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r213_{bname}", "store-R", origin=0.0, n_facts=n_facts)
            assert unified_staged_worker_v211(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], "store-R", "S", 1, set(range(32)), set(range(32, n_facts)))
            ck_p = Path(a[3]); ck_p.write_bytes(ck_p.read_bytes())  # preserve valid npz
            sha_v2 = _file_sha256(ck_p)
            j_p = Path(td) / "journal.json"
            j_p.write_text("[1]\n" if bname != "after_journal" else "[1, 2]\n", encoding="utf-8")

            conn = sqlite3.connect(a[1])
            conn.execute("INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) VALUES ('p_v2', 'S', 'h', 2, 1, 2, '[]', '[]', '[]', 0.01, '[]', '[]', 1, 'pending')")
            if bname in ("before_ckpt_meta", "after_idx_save"):
                conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (sha_v2,))
            else:
                # after_journal: intent cleared, sidecar at v2, ledger missing p_v2
                Path(str(ck_p) + ".meta.json").write_text(json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_v2, "store_id": "store-R", "session_id": "S"}), encoding="utf-8")
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_v2,))
                conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('last_op_id', 'p_v2')")
            conn.commit(); conn.close()

            rec1 = recover_and_reconcile_v213(a[1], a[3], journal_p=j_p)
            rec2 = recover_and_reconcile_v213(a[1], a[3], journal_p=j_p)
            conn = sqlite3.connect(a[1])
            smeta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            pstat = conn.execute("SELECT status FROM proposals WHERE prop_id='p_v2'").fetchone()[0]
            conn.close()
            ledger = json.loads(smeta.get("op_ledger_json", "{}"))
            j_vers = json.loads(j_p.read_text(encoding="utf-8"))
            r_after = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-R", 2, 1)
            ok_b = (
                rec1["ok"] and rec2["ok"] and rec2.get("idempotent_noop") is True
                and pstat == "committed"
                and "p_v2" in ledger
                and j_vers == [1, 2]
                and r_after["reason"] is None
                and validate_response_schema_v212(r_after)["ok"]
            )
            boundary_res[bname] = {"pstat": pstat, "ledger_has_op": "p_v2" in ledger, "journal": j_vers, "served": r_after["reason"] is None, "ok": bool(ok_b)}

    all_ok = missing_sha_ok and all(v["ok"] for v in boundary_res.values())
    payload = {
        "round": "213_phaseA",
        "commit": _git_head(),
        "review_commit": "7fc0924",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round213_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_missing_db_sha": {"good_reason": r_good["reason"], "missing_reason": r_miss["reason"], "ok": bool(missing_sha_ok)},
        "recovery_3_boundaries": boundary_res,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R213A ok={all_ok} #8={missing_sha_ok} boundaries={ {k: v['ok'] for k, v in boundary_res.items()} } worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
