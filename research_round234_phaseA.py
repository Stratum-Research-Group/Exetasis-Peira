#!/usr/bin/env python3
"""
research_round234_phaseA.py — Round 234 Phase A (#1, #2, #4 from review df6b5aa/e0b0ea9)
referencing frozen `round234_worker.py`.
Verifies:
  1. #1 False acknowledgement elimination:
       - Publish gen 1 successfully (fact 0, rev 0 -> 1).
       - Submit stale operation (fact 0, expected_base_rev=0 instead of 1)
         requesting ckpt_version=2.
       - Require: ok=False, reason='stale_rejected', committed=False,
         mutated=False, store_meta.ckpt_version STILL 1, NO receipt for stale
         op_id, sidecar STILL 1, AND retrying stale op_id STILL refuses
         (never returns `idempotent_replay`!).
  2. #2 Pre-mutation generation validation:
       - Submit non-contiguous ckpt_version=5 (when cur_ver=1), stale
         ckpt_version=1, and invalid ckpt_version=True / -1 / 1.5.
       - Require: ALL rejected BEFORE mutation, store_meta.ckpt_version
         STILL 1, pending_op_digests_json EMPTY.
  3. #4 Truthful timeout mutation reporting:
       - Inject persistent PermissionError during replace; verify
         ok=False, reason='ckpt_replace_permission_timeout',
         committed=False, mutated=True, outcome='pending', predecessor
         checkpoint SHA-256 unchanged.
  4. Zero global os.replace mutation preserved + 60 unit tests checked separately.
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

import numpy as np

from research_round158 import _setup_store
from round234_worker import _read_store_meta_rw, unified_staged_worker_v234

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round234_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _db_state(stg_p: Path) -> Dict[str, Any]:
    conn = sqlite3.connect(str(stg_p))
    try:
        sm = _read_store_meta_rw(conn)
    finally:
        conn.close()
    return {
        "ckpt_version": int(sm["ckpt_version"]) if "ckpt_version" in sm else 0,
        "ledger": json.loads(sm.get("op_receipt_ledger_json", "{}")),
        "pending_ops": json.loads(sm.get("pending_op_digests_json", "{}")),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    orig = os.replace
    z0 = np.eye(4, dtype=np.float64)[0]

    with tempfile.TemporaryDirectory() as td:
        # #1 & #2 test store
        a, ids, X, Y, *_ = _setup_store(Path(td), "r234", "st-r234", origin=0.0, n_facts=8)
        stg_p = Path(a[1])
        meta_p = Path(str(a[3]) + ".meta.json")
        r1 = unified_staged_worker_v234(*a, "S", "gen1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r1["ok"] is True and r1["ckpt_version"] == 1

        # #1: Inner stale_rejected MUST NOT advance gen 1 -> 2 or write receipt!
        r_stale = unified_staged_worker_v234(*a, "S", "stale_op", 0, 1, 0, z0, 0.3 * z0, X, Y, ids, ckpt_version=2)
        st_after_stale = _db_state(stg_p)
        sidecar_ver = json.loads(meta_p.read_text())["ckpt_version"]
        r_stale_retry = unified_staged_worker_v234(*a, "S", "stale_op", 0, 1, 0, z0, 0.3 * z0, X, Y, ids, ckpt_version=2)

        fix1_ok = bool(
            r_stale.get("ok") is False
            and r_stale.get("reason") == "stale_rejected"
            and r_stale.get("committed") is False
            and r_stale.get("mutated") is False
            and st_after_stale["ckpt_version"] == 1
            and "stale_op" not in st_after_stale["ledger"]
            and "stale_op" not in st_after_stale["pending_ops"]
            and sidecar_ver == 1
            and r_stale_retry.get("ok") is False
            and r_stale_retry.get("reason") != "idempotent_replay"
        )

        # #2: Non-contiguous, stale, and invalid ckpt_version rejected pre-mutation
        bad_vers = {
            "non_contig_5": unified_staged_worker_v234(*a, "S", "nc5", 1, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=5),
            "stale_ver_1": unified_staged_worker_v234(*a, "S", "sv1", 1, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=1),
            "bool_true": unified_staged_worker_v234(*a, "S", "bt", 1, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=True),  # type: ignore
            "neg_1": unified_staged_worker_v234(*a, "S", "n1", 1, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=-1),
            "float_1_5": unified_staged_worker_v234(*a, "S", "f15", 1, 1, 0, z0, 0.1 * z0, X, Y, ids, ckpt_version=1.5),  # type: ignore
        }
        st_after_bad = _db_state(stg_p)
        fix2_ok = bool(
            all(r.get("ok") is False and r.get("committed") is False and r.get("mutated") is False for r in bad_vers.values())
            and st_after_bad["ckpt_version"] == 1
            and len(st_after_bad["pending_ops"]) == 0
            and set(st_after_bad["ledger"].keys()) == {"gen1"}
        )

        # #4: Truthful timeout mutation reporting on persistent PermissionError
        a2, ids2, X2, Y2, *_ = _setup_store(Path(td), "to234", "st-to234", origin=0.0, n_facts=8)
        before_sha = _sha256_file(Path(a2[3]))
        def _fail(_s: Any, _d: Any) -> None:
            raise PermissionError("persistent lock")
        r_to = unified_staged_worker_v234(
            *a2, "S", "pt_to", 0, 1, 0, z0, 0.2 * z0, X2, Y2, ids2,
            ckpt_version=1, replace_fn=_fail, lock_timeout_s=0.05,
        )
        after_sha = _sha256_file(Path(a2[3]))
        fix4_ok = bool(
            r_to.get("ok") is False
            and r_to.get("reason") == "ckpt_replace_permission_timeout"
            and r_to.get("committed") is False
            and r_to.get("mutated") is True
            and r_to.get("outcome") == "pending"
            and before_sha == after_sha
        )

    global_untouched = (os.replace is orig)
    all_ok = bool(fix1_ok and fix2_ok and fix4_ok and global_untouched)
    payload: Dict[str, Any] = {
        "round": "234_phaseA",
        "commit": _git_head(),
        "review_commit": "e0b0ea9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round234_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fix1_no_false_ack_on_stale_rejected": fix1_ok,
        "fix2_pre_mutation_generation_validation": fix2_ok,
        "fix4_truthful_timeout_pending_outcome": fix4_ok,
        "global_os_replace_untouched": global_untouched,
        "bad_version_responses": {k: {"ok": v.get("ok"), "reason": v.get("reason"), "mutated": v.get("mutated")} for k, v in bad_vers.items()},
        "timeout_response": {"ok": r_to.get("ok"), "reason": r_to.get("reason"), "mutated": r_to.get("mutated"), "outcome": r_to.get("outcome")},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R234 PhaseA ok={all_ok} fix1={fix1_ok} fix2={fix2_ok} fix4={fix4_ok} os_rep_ok={global_untouched} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
