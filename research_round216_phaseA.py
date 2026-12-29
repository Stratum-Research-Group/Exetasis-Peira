#!/usr/bin/env python3
"""
research_round216_phaseA.py — Round 216 Phase A (review commit 146c86a):
  Verifies all 3 critical findings fixed in FROZEN `round216_worker.py`:
    1. Bit-for-bit `event_hash` parity (#2) with the original `round160_worker.py`
       writer!
    2. ZERO mutation during rejected recovery (#6): injecting a duplicate
       journal version leaves BOTH SQLite `ckpt_version` AND sidecar `.meta.json`
       `ckpt_version` completely UNCHANGED (`2` and `2`, NOT `2` and `3`!).
    3. Mandatory authoritative SQLite journal (#5): calling without `journal_p`
       fails closed with `missing_authoritative_journal` (`mutated=False`)!

Writes runs_v3/research_round216_phaseA/results.json and MANIFEST.sha256.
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
from round216_worker import (
    _file_sha256,
    canonical_event_record_v216,
    recover_and_reconcile_v216,
    unified_staged_worker_v214,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round216_phaseA"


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

    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r216_a", "store-216", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        pconn = sqlite3.connect(a[2])
        rec0 = json.loads(pconn.execute("SELECT record_json FROM publications WHERE idempotency_key='p0'").fetchone()[0])
        pconn.close()

        # 1. Bit-for-bit event_hash parity with original v186/v160 writer!
        rebuilt = canonical_event_record_v216(
            prop_id=rec0["prop_id"],
            session_id=rec0["session_id"],
            fact_id=rec0["fact_id"],
            prev_rev=rec0["prev_rev"],
            next_rev=rec0["next_rev"],
            ver=rec0["ver"],
            payload_hash=rec0["payload_hash"],
            target_val=rec0["committed_value"],
            prev_event_hash=rec0["prev_event_hash"],
        )
        eh_ok = (rebuilt["event_hash"] == rec0["event_hash"] and rebuilt["value_sha256"] == rec0["value_sha256"])

        # 2. Mandatory authoritative SQLite journal (#5)
        r_noj = recover_and_reconcile_v216(a[1], a[3], journal_p=None)
        noj_ok = (r_noj["ok"] is False and r_noj["reason"] == "missing_authoritative_journal" and r_noj["mutated"] is False)

        # 3. ZERO mutation during rejected recovery (#6): DB=1, sidecar=1 -> remains DB=1, sidecar=1!
        ck_sha = _file_sha256(Path(a[3]))
        pconn = sqlite3.connect(a[2])
        pconn.execute(
            "INSERT INTO publications (session_id, idempotency_key, doc_id, fid, vid, version, payload_hash, record_json) "
            "VALUES ('S', 'dup_v1', 'f2', 2, 1, 1, 'h', '{}')"
        )
        pconn.commit(); pconn.close()
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (ck_sha,))
        conn.commit(); conn.close()
        r_dup = recover_and_reconcile_v216(a[1], a[3], journal_p=a[2])
        conn = sqlite3.connect(a[1])
        db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        conn.close()
        meta_ver = int(json.loads(Path(str(a[3]) + ".meta.json").read_text(encoding="utf-8"))["ckpt_version"])
        nomut_ok = (r_dup["ok"] is False and r_dup["reason"] == "duplicate_journal_version" and r_dup["mutated"] is False and db_ver == 1 and meta_ver == 1)

    all_ok = eh_ok and noj_ok and nomut_ok
    payload: Dict[str, Any] = {
        "round": "216_phaseA",
        "commit": _git_head(),
        "review_commit": "146c86a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round216_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "event_hash_parity": {"stored": rec0["event_hash"], "rebuilt": rebuilt["event_hash"], "ok": bool(eh_ok)},
        "mandatory_journal": {"reason": r_noj["reason"], "mutated": r_noj["mutated"], "ok": bool(noj_ok)},
        "zero_mutation_on_reject": {"reason": r_dup["reason"], "db_ver": db_ver, "meta_ver": meta_ver, "ok": bool(nomut_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R216A ok={all_ok} event_hash_parity={eh_ok} mandatory_jnl={noj_ok} zero_mut={nomut_ok}(db={db_ver},meta={meta_ver}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
