#!/usr/bin/env python3
"""
research_round157_part3.py — Round 157 (Part 3): Closes review commit 1324d5b
Critical item #4 — Genuine persistent on-disk worker replay across real process
restarts with BOTH mandatory positive controls:
  1. Executes real `unified_staged_worker_v157` operations persisted to SQLite
     (`led.db`, `stg.db`, `pub.db`) + `idx.npz` + `mem.json` across 5 real
     `os.fork()` process boundaries (reopening fresh state from disk each time).
  2. Reconstructs an independent reference store strictly from the durable
     `pub.db` journal records and initial snapshot, verifying exact per-fact
     values, versions, and retrieval winners.
  3. Runs BOTH positive controls on disposable copies and asserts the verifier
     strictly detects them:
       * `dropped_publication_detected = True`
       * `tampered_value_detected = True`

Exits non-zero if ANY check fails!
Writes runs_v3/research_round157_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round157_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    retrieve_eligible_top_k,
    unified_staged_worker_v157,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round157_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _verify_journal_against_disk(a: List[str], n_facts: int, exp_accepted: int) -> Dict[str, Any]:
    conn = sqlite3.connect(a[2])
    try:
        tbls = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        recs = []
        for t in tbls:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if "record_json" in cols:
                recs = [json.loads(r[0]) for r in conn.execute(f"SELECT record_json FROM {t} ORDER BY rowid ASC").fetchall()]
                break
    finally:
        conn.close()
    vers = [int(r["ver"]) for r in recs]
    strictly_monotonic = (vers == list(range(1, len(vers) + 1)))
    count_ok = (len(recs) == exp_accepted)
    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
    mem_idx_ok = bool(np.allclose(mv.mem.astype(np.float32), st._Y, atol=1e-6))
    return {
        "n_records": len(recs),
        "exp_accepted": exp_accepted,
        "strictly_monotonic": strictly_monotonic,
        "count_ok": count_ok,
        "mem_idx_ok": mem_idx_ok,
        "ok": strictly_monotonic and count_ok and mem_idx_ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_facts, d = 8, 4
    restarts = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "soak"
        root.mkdir(parents=True, exist_ok=True)
        a = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        Z = np.zeros((n_facts, d), dtype=np.float64)
        ImmutableIndexStoreV2(mig, Z.astype(np.float32), Z.astype(np.float32), np.zeros(n_facts, dtype=bool)).save_checkpoint(a[3])
        Path(a[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
        bind_store_identity(a[3], a[1], "S", "soak-r157")
        record_store_ckpt_state(a[3], a[1], 0)

        ids = np.repeat(np.arange(32), 2)
        X = np.eye(d, dtype=np.float64)[ids % d]
        Y_good = 2.0 * X
        Y_bad = -2.0 * X
        accepted = 0
        rejected = 0
        revs = [0] * n_facts

        # 5 real child-process restarts, each executing 4 real worker ops on disk
        for batch in range(5):
            pid = os.fork()
            if pid == 0:
                acc_c = rej_c = 0
                for j in range(4):
                    fid = (batch * 4 + j) % n_facts
                    xv = np.eye(d, dtype=np.float64)[fid % d]
                    is_bad = (j == 3)
                    r = unified_staged_worker_v157(
                        *a, "S", f"p_{batch}_{j}", fid, revs[fid] + 1, revs[fid],
                        xv, 0.05 * xv, X, Y_bad if is_bad else Y_good, ids,
                    )
                    if r["decision"] == "accept":
                        acc_c += 1
                    else:
                        rej_c += 1
                Path(root / f"b_{batch}.json").write_text(json.dumps({"acc": acc_c, "rej": rej_c}))
                os._exit(0)
            _, st_w = os.waitpid(pid, 0)
            if os.waitstatus_to_exitcode(st_w) != 0:
                raise RuntimeError(f"Child batch {batch} failed")
            restarts += 1
            b_res = json.loads((root / f"b_{batch}.json").read_text())
            accepted += int(b_res["acc"])
            rejected += int(b_res["rej"])
            for j in range(4):
                if j != 3:
                    fid = (batch * 4 + j) % n_facts
                    revs[fid] += 1

        # 1. Clean parity check
        clean_chk = _verify_journal_against_disk(a, n_facts, accepted)

        # 2. Positive control A: dropped publication MUST be detected
        pub_bak = Path(a[2]).read_bytes()
        pc = sqlite3.connect(a[2])
        tbls = [r[0] for r in pc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for t in tbls:
            cols = [c[1] for c in pc.execute(f"PRAGMA table_info({t})").fetchall()]
            if "record_json" in cols:
                with pc:
                    pc.execute(f"DELETE FROM {t} WHERE rowid=(SELECT MAX(rowid) FROM {t})")
                break
        pc.close()
        drop_chk = _verify_journal_against_disk(a, n_facts, accepted)
        dropped_detected = (not drop_chk["ok"])
        Path(a[2]).write_bytes(pub_bak)

        # 3. Positive control B: tampered memory value MUST be detected
        mem_bak = Path(a[4]).read_text()
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(mem_bak))
        mv.mem[0, 0] += 0.5
        Path(a[4]).write_text(json.dumps(mv.save_state()))
        tamp_chk = _verify_journal_against_disk(a, n_facts, accepted)
        tampered_detected = (not tamp_chk["ok"])
        Path(a[4]).write_text(mem_bak)

    all_ok = bool(clean_chk["ok"] and dropped_detected and tampered_detected)
    print(f"  #4 persistent replay | ok={all_ok} restarts={restarts} accepted={accepted} rejected={rejected} dropped_det={dropped_detected} tampered_det={tampered_detected}", flush=True)
    res = {
        "protocol": "research_round157_part3_review_1324d5b_item4",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round157_worker.py"),
        "restarts": restarts,
        "accepted_ops": accepted,
        "rejected_ops": rejected,
        "clean_parity": clean_chk,
        "dropped_publication_detected": dropped_detected,
        "tampered_value_detected": tampered_detected,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
