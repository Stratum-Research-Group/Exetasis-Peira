#!/usr/bin/env python3
"""
research_round209_phaseA.py — Round 209 Phase A (review commit 3b1b4c6):
  Verifies all critical findings fixed in FROZEN `round209_worker.py`:
    1. Rejected-write immutability (#1, #2, #3):
       Starting from committed version 1:
         - ckpt_version=0 -> rejected (`stale_version_rollback_blocked`), ZERO mutation!
         - ckpt_version=1 -> rejected (`equal_version_conflict`), ZERO mutation!
         - ckpt_version=5 (gap) -> rejected (`non_monotonic_version_gap`), ZERO mutation!
         - ckpt_version=True (bool) -> rejected (`invalid_ckpt_version`), ZERO mutation!
         - ckpt_version=None (auto) -> accepted, SQLite==2 AND sidecar==2 AND SHA match!
         - ckpt_version=2 (conflict) -> rejected (`equal_version_conflict`), ZERO mutation!
    2. Authoritative live revocation & nonexistent gen/mv rejection (#5, #6):
       After revoking winning doc `2` in SQLite:
         - Legitimate query excludes doc `2` (`2 not in comb`) & passes strict schema!
         - Nonexistent `expected_gen=99` -> rejected (`generation_mismatch`)!
         - Nonexistent `expected_mv=99` -> rejected (`membership_version_mismatch`)!
         - Cross-store checkpoint binding (`store-B` NPZ against `store-A` SQLite) ->
           rejected (`ckpt_digest_mismatch`)!

Writes runs_v3/research_round209_phaseA/results.json and MANIFEST.sha256.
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
from round209_worker import (
    AuthBoundCompactCacheV209,
    _file_sha256,
    publish_membership_snapshot_v179,
    unified_staged_worker_v209,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round209_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _durable_snapshot(stg_p: str, ck_p: Path) -> Dict[str, Any]:
    meta_p = Path(str(ck_p) + ".meta.json")
    conn = sqlite3.connect(stg_p)
    try:
        db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        n_prop = int(conn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0])
        n_stg = int(conn.execute("SELECT COUNT(*) FROM stages").fetchone()[0])
        n_int = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
    finally:
        conn.close()
    m = json.loads(meta_p.read_text(encoding="utf-8"))
    return {"db_ver": db_ver, "meta_ver": int(m["ckpt_version"]), "n_prop": n_prop, "n_stg": n_stg, "n_int": n_int, "ck_sha": _file_sha256(ck_p), "meta_sha": m["ckpt_sha256"]}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(32))
    dorm = set(range(32, n_facts))
    cache = AuthBoundCompactCacheV209()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "r209_a", "store-A", origin=0.0, n_facts=n_facts)
        b, ids_b, Xb, Yb, *_ = _setup_store(root, "r209_b", "store-B", origin=0.0, n_facts=n_facts)
        r_init = unified_staged_worker_v209(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r_init["ok"] and r_init["ckpt_version"] == 1
        assert unified_staged_worker_v209(*b, "S", "pb0", 2, 1, 0, z0, 0.75 * z0, Xb, Yb, ids_b, ckpt_version=1)["ok"]
        snap1 = _durable_snapshot(a[1], Path(a[3]))

        # Rejected writes MUST produce ZERO mutation of SQLite, sidecar, proposals, stages, intents!
        r_v0 = unified_staged_worker_v209(*a, "S", "p_v0", 2, 2, 1, z0, 0.40 * z0, Xa, Ya, ids_a, ckpt_version=0)
        s_v0 = _durable_snapshot(a[1], Path(a[3]))
        r_v1 = unified_staged_worker_v209(*a, "S", "p_v1", 2, 2, 1, z0, 0.41 * z0, Xa, Ya, ids_a, ckpt_version=1)
        s_v1 = _durable_snapshot(a[1], Path(a[3]))
        r_gap = unified_staged_worker_v209(*a, "S", "p_gap", 2, 2, 1, z0, 0.42 * z0, Xa, Ya, ids_a, ckpt_version=5)
        s_gap = _durable_snapshot(a[1], Path(a[3]))
        r_bool = unified_staged_worker_v209(*a, "S", "p_bool", 2, 2, 1, z0, 0.43 * z0, Xa, Ya, ids_a, ckpt_version=True)  # type: ignore[arg-type]
        s_bool = _durable_snapshot(a[1], Path(a[3]))

        # Auto version advances cleanly to 2, then conflicting version 2 rejects with ZERO mutation!
        r_auto = unified_staged_worker_v209(*a, "S", "p_auto", 2, 2, 1, z0, 0.50 * z0, Xa, Ya, ids_a, ckpt_version=None)
        snap2 = _durable_snapshot(a[1], Path(a[3]))
        r_v2c = unified_staged_worker_v209(*a, "S", "p_v2c", 2, 3, 2, z0, 0.51 * z0, Xa, Ya, ids_a, ckpt_version=2)
        s_v2c = _durable_snapshot(a[1], Path(a[3]))

        immut_ok = (
            (not r_v0["ok"] and s_v0 == snap1)
            and (not r_v1["ok"] and s_v1 == snap1)
            and (not r_gap["ok"] and s_gap == snap1)
            and (not r_bool["ok"] and s_bool == snap1)
            and (r_auto["ok"] and snap2["db_ver"] == 2 and snap2["meta_ver"] == 2 and snap2["ck_sha"] == snap2["meta_sha"])
            and (not r_v2c["ok"] and s_v2c == snap2)
        )

        # 2. Live revocation & nonexistent gen/mv & cross-store checkpoint binding
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-A", "S", 1, act, dorm)
        r_before = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-A", 2, 1)
        assert r_before["reason"] is None and 2 in r_before["comb"] and validate_response_schema_v208(r_before)["ok"]

        # Revoke winning doc 2 in SQLite!
        update_eligibility_atomic_v166(a[1], "S", 2, 2, "revoked", "rev")
        r_after = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-A", 2, 1)
        r_bad_gen = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-A", 99, 1)
        r_bad_mv = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-A", 2, 99)
        r_bad_store = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-B", 2, 1)
        r_bad_ckpt = cache.query_authoritative_snapshot_v209(b[3], a[1], qv, "S", 7, 3, "store-A", 2, 1, expected_ckpt_sha256=snap2["ck_sha"])

        auth_ok = (
            r_after["reason"] is None
            and 2 not in r_after["comb"]
            and validate_response_schema_v208(r_after)["ok"]
            and r_bad_gen["reason"] == "generation_mismatch"
            and r_bad_mv["reason"] == "membership_version_mismatch"
            and r_bad_store["reason"] == "ranking_store_provenance_mismatch"
            and r_bad_ckpt["reason"] == "ckpt_digest_mismatch"
        )

    all_ok = immut_ok and auth_ok
    payload = {
        "round": "209_phaseA",
        "commit": _git_head(),
        "review_commit": "3b1b4c6",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round209_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rejected_write_immutability": {
            "v0_reason": r_v0["reason"], "v0_unchanged": s_v0 == snap1,
            "v1_reason": r_v1["reason"], "v1_unchanged": s_v1 == snap1,
            "gap_reason": r_gap["reason"], "gap_unchanged": s_gap == snap1,
            "bool_reason": r_bool["reason"], "bool_unchanged": s_bool == snap1,
            "auto_ver": snap2["db_ver"], "auto_meta_ver": snap2["meta_ver"],
            "v2_conflict_reason": r_v2c["reason"], "v2_unchanged": s_v2c == snap2,
            "ok": bool(immut_ok),
        },
        "authoritative_live_revocation": {
            "doc2_present_before": 2 in r_before["comb"],
            "doc2_present_after": 2 in r_after["comb"],
            "schema_ok_after": validate_response_schema_v208(r_after)["ok"],
            "bad_gen_reason": r_bad_gen["reason"],
            "bad_mv_reason": r_bad_mv["reason"],
            "bad_store_reason": r_bad_store["reason"],
            "bad_ckpt_reason": r_bad_ckpt["reason"],
            "ok": bool(auth_ok),
        },
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R209A ok={all_ok} immut={immut_ok} auth={auth_ok} (doc2: {2 in r_before['comb']}->{2 in r_after['comb']}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
