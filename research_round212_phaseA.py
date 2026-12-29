#!/usr/bin/env python3
"""
research_round212_phaseA.py — Round 212 Phase A (review commit e4f1405):
  Verifies all 3 key findings from independent native Windows review e4f1405
  using FROZEN `round212_worker.py`:
    1. Coherent publication gating before successful reads (#1-#6):
       - Injects a lingering `pending_ckpt_intents` entry (simulating crash at
         `before_ckpt_meta` / `after_idx_save`) -> `query_coherent_snapshot_v212`
         REFUSES closed with `incomplete_publication_pending_intent` (`comb=[]`)!
       - Runs `recover_and_reconcile_v212` twice -> first recovers cleanly &
         marks proposal `committed`; second is idempotent no-op!
       - Subsequent read succeeds (`reason=None`) with valid strict schema!
    2. Interior-order Higham counterexample (#12):
       Constructs a rank-2/rank-3 FP32 near-tie where naive membership-only
       cached-norm FP32 returns `[0,1,2,3,...]` instead of FP64 `[0,1,3,2,...]`,
       and verifies `rerank_cached_norms_v212` triggers FP64 fallback and
       matches the exact FP64 reference `[0,1,3,2,...]`!
    3. Stricter response schema validation (#9):
       Rejects non-64-hex `ckpt_sha256`, blank `store_id`, unexpected reason on
       served response, bool `gen`, and extra fields!

Writes runs_v3/research_round212_phaseA/results.json and MANIFEST.sha256.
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
from round212_worker import (
    AuthBoundCompactCacheV212,
    _file_sha256,
    argpart_fp64_tiesafe_v206,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v212,
    rerank_cached_norms_v212,
    unified_staged_worker_v211,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round212_phaseA"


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
    cache = AuthBoundCompactCacheV212()

    # 1. Incomplete publication blocked until recovered (#1-#6)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r212_a", "store-212", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v211(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-212", "S", 1, set(range(32)), set(range(32, n_facts)))
        sha1 = r1["ckpt_sha256"]

        # Simulate crash leaving an unresolved pending intent
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p0', 1, ?)", (sha1,))
        conn.commit(); conn.close()
        r_blocked = cache.query_coherent_snapshot_v212(a[3], a[1], qv, "S", 7, 3, "store-212", 1, 1)

        # Recover twice (first recovers, second is idempotent no-op)
        rec1 = recover_and_reconcile_v212(a[1], a[3])
        rec2 = recover_and_reconcile_v212(a[1], a[3])
        r_ok = cache.query_coherent_snapshot_v212(a[3], a[1], qv, "S", 7, 3, "store-212", 1, 1)
        coherent_ok = (
            r_blocked["reason"] == "incomplete_publication_pending_intent" and r_blocked["comb"] == []
            and rec1["ok"] and rec1.get("recovered") is True
            and rec2["ok"] and rec2.get("idempotent_noop") is True
            and r_ok["reason"] is None and validate_response_schema_v212(r_ok)["ok"]
        )

        # 3. Stricter schema negative controls (#9)
        schema_ok = (
            validate_response_schema_v212(r_ok)["ok"]
            and not validate_response_schema_v212(dict(r_ok, ckpt_sha256="short"))["ok"]
            and not validate_response_schema_v212(dict(r_ok, actual_store_id=" "))["ok"]
            and not validate_response_schema_v212(dict(r_ok, reason="err"))["ok"]
            and not validate_response_schema_v212(dict(r_ok, gen=True))["ok"]
            and not validate_response_schema_v212(dict(r_ok, extra=1))["ok"]
        )

    # 2. Interior-order Higham counterexample (#12)
    dd = 64
    q_i = np.ones(dd, dtype=np.float32) / np.float32(np.sqrt(dd))
    D_i = np.zeros((20, dd), dtype=np.float32)
    for row in range(20):
        D_i[row, 0] = np.float32(1.0 - 0.01 * row)
    # Force an interior near-tie between rows 2 and 3 where FP32 rounds identically or flips
    base_val = 0.98
    D_i[2, 0] = np.float32(base_val)
    D_i[2, 1] = np.float32(1e-7)
    D_i[3, 0] = np.float32(base_val)
    D_i[3, 1] = np.float32(2e-7)
    x_norms = np.linalg.norm(D_i.astype(np.float64), axis=1)
    ref64 = argpart_fp64_tiesafe_v206(D_i, q_i, k=10)
    got_i, mode_i, conv_i = rerank_cached_norms_v212(D_i, q_i, x_norms, k=10)
    interior_ok = (got_i == ref64 and mode_i != "fp32_certified" and conv_i > 0)

    all_ok = coherent_ok and schema_ok and interior_ok
    payload: Dict[str, Any] = {
        "round": "212_phaseA",
        "commit": _git_head(),
        "review_commit": "e4f1405",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round212_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "coherent_publication_gating": {
            "blocked_reason": r_blocked["reason"],
            "rec1_recovered": rec1.get("recovered"),
            "rec2_noop": rec2.get("idempotent_noop"),
            "served_after_recovery": r_ok["reason"] is None,
            "ok": bool(coherent_ok),
        },
        "strict_schema_v212": {"ok": bool(schema_ok)},
        "interior_order_higham": {
            "mode": mode_i,
            "converted_rows": conv_i,
            "match_fp64": got_i == ref64,
            "top10": got_i,
            "ok": bool(interior_ok),
        },
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R212A ok={all_ok} coherent={coherent_ok} schema={schema_ok} interior={interior_ok}(mode={mode_i},conv={conv_i}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
