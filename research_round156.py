#!/usr/bin/env python3
"""
research_round156.py — Round 156 (Part 1) addressing Critical items #1-#2
from review commit 10c511e:
  - #1 Critical: Bind pending repairs to canonical payload hash (`rkey`,
        `store_meta['recon_rph:<rkey>']`, and `st._committed_keys[rkey][1]`).
        Refuses tampered `origin_json` (0.125 -> 0.875) after BOTH
        `after_recon_mem` and `after_recon_idx` AND tampered `proof_hash`,
        before any ledger charge, mutation, or eligibility change!
        Unchanged controls recover cleanly to [1, 2, 3, 4] and 0.125.
  - #2 Critical: Recover real legacy Round 154 completed-plus-pending-intent
        fixtures only when rkey, proof, payload hash, ckpt key/version, and
        digest all agree; refuse mismatched legacy fixtures.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round156/results.json and MANIFEST.sha256.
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

from manifold_v2 import ImmutableIndexStoreV2, RiskBudgetLedger, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round154_worker import reconstruct_origin_verified_v154
from round156_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    reconstruct_origin_verified_v156,
    retrieve_eligible_top_k,
    unified_staged_worker_v156,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round156"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


def _setup_store(td: Path, name: str, store_id: str, origin: float = 0.125):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = origin
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    bind_store_identity(paths[3], paths[1], "S", store_id)
    record_store_ckpt_state(paths[3], paths[1], 0)
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    x2 = np.eye(4, dtype=np.float64)[2]
    return paths, ids, X, Y_good, x0, x1, x2


def _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1):
    try:
        unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    except ValueError:
        pass
    unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    record_store_ckpt_state(a[3], a[1], int(st._version))
    unified_staged_worker_v156(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)


def _crash_recon(a, x0, proof, cut: str) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut:
                os._exit(73)
        try:
            reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, st_w = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(st_w)


def _journal_versions_insertion_order(pub_p: str) -> List[int]:
    conn = sqlite3.connect(pub_p)
    try:
        tbls = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for t in tbls:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if "index_version" in cols:
                return [int(r[0]) for r in conn.execute(f"SELECT index_version FROM {t} ORDER BY rowid ASC").fetchall()]
            if "record_json" in cols:
                return [int(json.loads(r[0])["ver"]) for r in conn.execute(f"SELECT record_json FROM {t} ORDER BY rowid ASC").fetchall()]
        return []
    finally:
        conn.close()


def run_1_payload_binding() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r156_bind").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    checks: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in ("after_recon_mem", "after_recon_idx"):
            # (a) Tamper origin_json 0.125 -> 0.875
            a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"tp_{cut}", f"tp-{cut}")
            _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
            ec = _crash_recon(a, x0, proof, cut)
            sp0 = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
            conn = sqlite3.connect(a[1])
            with conn:
                conn.execute(
                    "UPDATE origin_reconstructions SET origin_json=? WHERE status='pending'",
                    (json.dumps((0.875 * x0).tolist()),),
                )
            conn.close()
            ref_w = _raises(lambda: unified_staged_worker_v156(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids))
            sp1 = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
            checks[f"tampered_origin_{cut}"] = (ec == 73 and ref_w and abs(sp1 - sp0) < 1e-12)

            # (b) Unchanged control
            ac, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"ok_{cut}", f"ok-{cut}")
            _seed_legacy_corrupt(ac, ids, X, Y_good, x0, x1)
            ec2 = _crash_recon(ac, x0, proof, cut)
            rw = unified_staged_worker_v156(*ac, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
            vers = _journal_versions_insertion_order(ac[2])
            t1 = retrieve_eligible_top_k(ac[3], ac[1], "S", q0, k=1)
            checks[f"control_{cut}"] = (ec2 == 73 and rw["decision"] == "accept" and vers == [1, 2, 3, 4] and abs(t1[0]["score"] - 0.125) < 1e-6)

        # (c) Tampered proof_hash
        ap, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, "tp_proof", "tp-proof")
        _seed_legacy_corrupt(ap, ids, X, Y_good, x0, x1)
        ec3 = _crash_recon(ap, x0, proof, "after_recon_mem")
        conn = sqlite3.connect(ap[1])
        with conn:
            conn.execute("UPDATE origin_reconstructions SET proof_hash='badproof' WHERE status='pending'")
        conn.close()
        checks["tampered_proof_hash"] = (ec3 == 73 and _raises(lambda: unified_staged_worker_v156(*ap, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)))

    ok = all(checks.values())
    print(f"  #1 pending repair payload binding | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def run_2_legacy_r154_recovery() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r156_leg").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    checks: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for bad in (False, True):
            lbl = "mismatch" if bad else "valid"
            a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"leg_{lbl}", f"leg-{lbl}")
            _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
            # Run real v154 reconstruction, then simulate leftover pending_ckpt_intents from pre-cleanup exit!
            reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            ck_sha = _sha256_file(Path(a[3]))
            st_cur = ImmutableIndexStoreV2.load_checkpoint(a[3])
            conn = sqlite3.connect(a[1])
            rkey = conn.execute("SELECT repair_key FROM origin_reconstructions").fetchone()[0]
            conn.execute("CREATE TABLE IF NOT EXISTS pending_ckpt_intents (id INT PRIMARY KEY, op_id TEXT, next_ver INT, next_sha TEXT)")
            with conn:
                conn.execute("INSERT OR REPLACE INTO pending_ckpt_intents VALUES (1, ?, ?, ?)", (rkey, int(st_cur._version), ck_sha))
                if bad:
                    conn.execute("UPDATE origin_reconstructions SET origin_json=? WHERE repair_key=?", (json.dumps((0.875 * x0).tolist()), rkey))
            conn.close()
            if bad:
                checks["legacy_mismatch_refused"] = _raises(lambda: unified_staged_worker_v156(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids))
            else:
                rr1 = reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                rr2 = reconstruct_origin_verified_v156(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                rw = unified_staged_worker_v156(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
                vers = _journal_versions_insertion_order(a[2])
                t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                conn = sqlite3.connect(a[1])
                pend = conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0]
                conn.close()
                checks["legacy_valid_recovered"] = (rr1["replayed"] and rr2["replayed"] and rw["decision"] == "accept" and vers == [1, 2, 3, 4] and pend == 0 and abs(t1[0]["score"] - 0.125) < 1e-6)

    ok = all(checks.values())
    print(f"  #2 legacy Round 154 recovery | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_payload_binding()
    r2 = run_2_legacy_r154_recovery()
    all_ok = bool(r1["ok"] and r2["ok"])
    res = {
        "protocol": "research_round156_part1_review_10c511e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round156_worker.py"),
        "item_1_payload_binding": r1,
        "item_2_legacy_r154_recovery": r2,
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
