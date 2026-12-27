#!/usr/bin/env python3
"""
research_round149_part2.py — Round 149 Part 2 addressing Critical item #3 from
review commit ab7b72f:
  - Two independent, genuinely detected corruption incidents on the SAME fact
    (`fact 0`, zero manual SQL writes to `row_eligibility`):
      1. Incident 1: legacy empty-key R134 fault + R135 successor ->
         `round149_worker` autonomously detects & quarantines `fact 0` as
         `unresolved_corrupt` (`eligible=0`) -> reconstructed with `proof_1`
         to `0.125` (`eligible=1`).
      2. Healthy guard verifies `proof_2` is rejected while `fact 0` is healthy.
      3. Incident 2 on SAME `fact 0`: deleted proposal row for surviving
         journal entry + new empty-key R134 fault -> `round149_worker`
         autonomously re-quarantines `fact 0` as `unresolved_corrupt`
         (`eligible=0`), blocks writes to `fact 0`, and keeps unrelated
         `fact 1` & `fact 2` completely healthy.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round149_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round149_worker import (
    bind_store_identity,
    get_row_eligibility,
    reconstruct_origin_verified_v149,
    retrieve_eligible_top_k,
    unified_staged_worker_v149,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round149_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_3_same_fact_two_genuine_incidents() -> Dict[str, Any]:
    proof_1 = hashlib.sha256(b"same_fact_inc1_0.125").hexdigest()
    proof_2 = hashlib.sha256(b"same_fact_inc2_0.250").hexdigest()
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    x2 = np.eye(4, dtype=np.float64)[2]
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "same_fact"
        root.mkdir()
        a = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        Z = np.zeros((4, 4), dtype=np.float64)
        Z[0, 0] = 0.125
        Y = Z.astype(np.float32)
        ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(a[3])
        Path(a[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
        bind_store_identity(a[3], a[1], "S", "store-same-fact-2")

        # Incident 1: empty-key R134 fault + R135 successor on fact 0
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "s1", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v149(*a, "S", "u1", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        e1 = get_row_eligibility(a[1], "S", 0)
        reconstruct_origin_verified_v149(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_1)

        # Healthy guard rejects competing proof_2
        healthy_blocked = False
        try:
            reconstruct_origin_verified_v149(a[1], a[2], a[3], a[4], "S", 0, 0.250 * x0, proof_2)
        except ValueError:
            healthy_blocked = True

        # Incident 2 on SAME fact 0: delete s1 proposal row (leaving surviving journal entry)
        # + trigger a new legacy empty-key fault -> autonomous re-quarantine!
        conn = sqlite3.connect(a[1])
        with conn:
            conn.execute("DELETE FROM proposals WHERE prop_id='s1'")
        conn.close()
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        # Unrelated fact 2 succeeds and autonomously re-quarantines fact 0
        r_u2 = unified_staged_worker_v149(*a, "S", "u2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
        e2 = get_row_eligibility(a[1], "S", 0)

        # Retrieval must exclude re-quarantined fact 0 and return valid fact 1
        top1_inc2 = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)
        # Write to re-quarantined fact 0 must be blocked
        f0_blocked = False
        try:
            unified_staged_worker_v149(*a, "S", "w_bad", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError as e:
            f0_blocked = "unresolved_corrupt" in str(e)

        ok = (
            e1["status"] == "unresolved_corrupt"
            and healthy_blocked
            and r_u2["decision"] == "accept"
            and e2["eligible"] is False
            and e2["status"] == "unresolved_corrupt"
            and top1_inc2[0]["fact_id"] == 1
            and f0_blocked
        )
        print(
            f"  #3 same-fact 2 genuine incidents | ok={ok} e1={e1['status']} "
            f"healthy_blk={healthy_blocked} e2={e2['status']} top1={top1_inc2[0]['fact_id']} f0_blk={f0_blocked}",
            flush=True,
        )
        return {
            "inc1_status": e1["status"],
            "healthy_blocked": healthy_blocked,
            "inc2_status": e2["status"],
            "inc2_eligible": e2["eligible"],
            "top1_after_inc2": top1_inc2[0],
            "fact0_write_blocked": f0_blocked,
            "ok": ok,
        }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r3 = run_3_same_fact_two_genuine_incidents()
    all_ok = bool(r3["ok"])
    payload = {
        "protocol": "research_round149_part2_review_ab7b72f",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round149_worker.py"),
        "item_3_same_fact_two_genuine_incidents": r3,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
