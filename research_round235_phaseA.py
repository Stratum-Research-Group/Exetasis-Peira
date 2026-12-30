#!/usr/bin/env python3
"""
research_round235_phaseA.py — Round 235 Phase A (#1, #2, #4 from review 6fb7264)
referencing frozen `round235_worker.py`.
Verifies:
  - #2 Unified receipt ledger: committing gen 1 writes IDENTICAL entries
       to both `op_ledger_json` AND `op_receipt_ledger_json`.
  - #1 Historical false receipt rejection: injecting an unbacked receipt
       (no committed proposal row) is rejected with
       `unverified_historical_receipt`, AND injecting a receipt with
       `ckpt_version > cur_ver` is rejected with
       `historical_receipt_ahead_of_store`.
  - #2 Divergence rejection: making `op_ledger_json` and
       `op_receipt_ledger_json` disagree returns `receipt_ledger_divergence`.
  - #4 Migration/isolation: `reconcile_and_isolate_receipts_v235` preserves
       the legitimate `gen1` receipt while quarantining the false and
       divergent entries into `quarantined_receipts_json`.
  - Legitimate `gen1` identical retry still returns `idempotent_replay`.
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
from round210_worker import _op_digest
from round235_worker import (
    _read_store_meta_rw,
    reconcile_and_isolate_receipts_v235,
    unified_staged_worker_v235,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round235_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]

    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "r235", "st-r235", origin=0.0, n_facts=8)
        stg_p = Path(a[1])

        r1 = unified_staged_worker_v235(*a, "S", "gen1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)
        assert r1["ok"] is True

        # #2 Check both ledgers match identically
        conn = sqlite3.connect(str(stg_p))
        sm = _read_store_meta_rw(conn)
        led_a = json.loads(sm.get("op_ledger_json", "{}"))
        led_b = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        unified_eq = (led_a == led_b) and ("gen1" in led_a)

        # Inject #1 unbacked false receipt, #1 ahead-of-store receipt, and #2 divergent receipt
        args_fake = (*a, "S", "fake_unbacked", 1, 1, 0, z0, 0.2 * z0, X, Y, ids)
        sha_fake = _op_digest(args_fake, {"ckpt_version": 1})
        led_a["fake_unbacked"] = {"op_sha": sha_fake, "ckpt_version": 1, "ckpt_sha256": "a" * 64}
        led_b["fake_unbacked"] = {"op_sha": sha_fake, "ckpt_version": 1, "ckpt_sha256": "a" * 64}

        args_ahead = (*a, "S", "fake_ahead", 2, 1, 0, z0, 0.2 * z0, X, Y, ids)
        sha_ahead = _op_digest(args_ahead, {"ckpt_version": 99})
        led_a["fake_ahead"] = {"op_sha": sha_ahead, "ckpt_version": 99, "ckpt_sha256": "b" * 64}
        led_b["fake_ahead"] = {"op_sha": sha_ahead, "ckpt_version": 99, "ckpt_sha256": "b" * 64}

        args_div = (*a, "S", "fake_div", 3, 1, 0, z0, 0.2 * z0, X, Y, ids)
        sha_div = _op_digest(args_div, {"ckpt_version": 1})
        led_a["fake_div"] = {"op_sha": sha_div, "ckpt_version": 1, "ckpt_sha256": "c" * 64}
        led_b["fake_div"] = {"op_sha": sha_div, "ckpt_version": 1, "ckpt_sha256": "d" * 64}

        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(led_a, sort_keys=True),))
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_receipt_ledger_json', ?)", (json.dumps(led_b, sort_keys=True),))
        conn.commit()
        conn.close()

        r_fake = unified_staged_worker_v235(*args_fake, ckpt_version=1)
        r_ahead = unified_staged_worker_v235(*args_ahead, ckpt_version=99)
        r_div = unified_staged_worker_v235(*args_div, ckpt_version=1)

        # #4 Reconcile and isolate
        mig = reconcile_and_isolate_receipts_v235(stg_p)
        # Legitimate gen1 replay MUST still succeed!
        r_gen1_replay = unified_staged_worker_v235(*a, "S", "gen1", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1)

        conn2 = sqlite3.connect(str(stg_p))
        sm2 = _read_store_meta_rw(conn2)
        conn2.close()
        q_map = json.loads(sm2.get("quarantined_receipts_json", "{}"))

    checks = {
        "unified_ledgers_identical": unified_eq,
        "unbacked_receipt_rejected": (r_fake.get("ok") is False and r_fake.get("reason") == "unverified_historical_receipt"),
        "ahead_receipt_rejected": (r_ahead.get("ok") is False and r_ahead.get("reason") == "historical_receipt_ahead_of_store"),
        "divergent_receipt_rejected": (r_div.get("ok") is False and r_div.get("reason") == "receipt_ledger_divergence"),
        "migration_preserved_1_quarantined_3": (mig.get("preserved") == 1 and mig.get("quarantined") == 3 and set(q_map.keys()) == {"fake_unbacked", "fake_ahead", "fake_div"}),
        "legit_replay_succeeded": (r_gen1_replay.get("ok") is True and r_gen1_replay.get("reason") == "idempotent_replay"),
    }
    all_ok = all(checks.values())
    payload: Dict[str, Any] = {
        "round": "235_phaseA",
        "commit": _git_head(),
        "review_commit": "6fb7264",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round235_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checks": checks,
        "migration_result": mig,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R235 PhaseA ok={all_ok} checks={checks} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
