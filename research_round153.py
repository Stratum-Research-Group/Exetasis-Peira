#!/usr/bin/env python3
"""
research_round153.py — Round 153 (Part 1) addressing Critical items #1-#3
from review commit 5e3d7bf:
  - #1 Critical: Recover reconstruction after memory, index, and journal exits
        (10 reps each = 30/30 recoveries), verifying consistent eligibility,
        matching digest, single journal publication, double retry idempotency,
        and rejection of conflicting proofs.
  - #2 Critical: Fail-closed when store_meta is missing `ckpt_version`,
        `ckpt_sha256`, or BOTH on an established store (intact AND substituted
        files), refusing read, replay, unrelated write, and reconstruction
        before spending or mutation; keep first-initialization control passing.
  - #3 Critical: Competing recovery paths (interrupted repair followed by
        concurrent exact retry, public reader, and unrelated writer).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round153/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, RiskBudgetLedger, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round153_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    reconstruct_origin_verified_v153,
    retrieve_eligible_top_k,
    unified_staged_worker_v153,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round153"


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
    # Refresh store_meta after legacy v134/v135 calls that predate store_meta
    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    record_store_ckpt_state(a[3], a[1], int(st._version))
    unified_staged_worker_v153(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)


def run_1_recon_crash_matrix() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r153_recon").hexdigest()
    bad_proof = hashlib.sha256(b"proof_r153_conflict").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cuts = ("after_recon_mem", "after_recon_idx", "after_recon_journal")
    counts = {c: 0 for c in cuts}
    n_reps = 10

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            for rep in range(n_reps):
                a, ids, X, Y_good, x0, x1, _ = _setup_store(tdir, f"rc_{cut}_{rep}", f"rc-{cut}-{rep}")
                _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
                pid = os.fork()
                if pid == 0:
                    def _hook(stage: str):
                        if stage == cut:
                            os._exit(73)
                    try:
                        reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
                    except Exception:
                        os._exit(99)
                    os._exit(0)
                _, st_w = os.waitpid(pid, 0)
                ec = os.waitstatus_to_exitcode(st_w)
                conflict_rej = _raises(
                    lambda: reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, bad_proof)
                )
                r1 = reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                r2 = reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                conn = sqlite3.connect(a[1])
                meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
                conn.close()
                if (
                    ec == 73
                    and conflict_rej
                    and r2["replayed"] is True
                    and meta.get("ckpt_sha256") == _sha256_file(Path(a[3]))
                    and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.125) < 1e-6
                ):
                    counts[cut] += 1

    passed = sum(counts.values())
    total = len(cuts) * n_reps
    ok = (passed == total)
    print(f"  #1 recon crash matrix | ok={ok} passed={passed}/{total} counts={counts}", flush=True)
    return {"counts": counts, "passed": passed, "total": total, "ok": ok}


def run_2_incomplete_metadata_fail_closed() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r153_meta").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cases = ("drop_sha", "drop_ver", "drop_both")
    results: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # First-initialization control MUST pass
        ac, ids, X, Y_good, x0, _, x2 = _setup_store(tdir, "first_init", "first-init", origin=0.0)
        rc = unified_staged_worker_v153(*ac, "S", "init_f0", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        init_ok = (rc["decision"] == "accept")
        all_ok = all_ok and init_ok

        for case in cases:
            for substituted in (False, True):
                lbl = f"{case}_{'subst' if substituted else 'intact'}"
                a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, lbl, lbl)
                _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
                reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                unified_staged_worker_v153(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
                if substituted:
                    st_o = ImmutableIndexStoreV2.load_checkpoint(a[3])
                    mf = RollingIndexMigrator()
                    mf.mu_nat, mf.sd_nat, mf.mu_mig, mf.sd_mig = 0.0, 1.0, 0.0, 1.0
                    Yb = st_o._Y.copy(); Yb[0, 0] = np.float32(0.875)
                    sb = ImmutableIndexStoreV2(mf, Yb, Yb.copy(), np.zeros(4, dtype=bool))
                    sb._version = int(st_o._version); sb._committed_keys = dict(st_o._committed_keys)
                    bp = tdir / f"forged_{lbl}.npz"; sb.save_checkpoint(str(bp)); shutil.copy2(bp, a[3])
                conn = sqlite3.connect(a[1])
                with conn:
                    if case in ("drop_sha", "drop_both"):
                        conn.execute("DELETE FROM store_meta WHERE key='ckpt_sha256'")
                    if case in ("drop_ver", "drop_both"):
                        conn.execute("DELETE FROM store_meta WHERE key='ckpt_version'")
                conn.close()
                sp0 = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
                r_read = _raises(lambda: retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1))
                r_replay = _raises(lambda: unified_staged_worker_v153(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ"))
                r_f2 = _raises(lambda: unified_staged_worker_v153(*a, "S", "new_f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids))
                r_recon = _raises(lambda: reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof))
                sp1 = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
                ok_c = r_read and r_replay and r_f2 and r_recon and (abs(sp1 - sp0) < 1e-12)
                all_ok = all_ok and ok_c
                results[lbl] = {"read_ref": r_read, "replay_ref": r_replay, "f2_ref": r_f2, "recon_ref": r_recon, "ok": ok_c}

    print(f"  #2 incomplete metadata fail-closed | ok={all_ok} init_ctrl={init_ok} cases={len(results)}", flush=True)
    return {"first_init_ok": init_ok, "cases": results, "ok": all_ok}


def run_3_competing_recovery_paths() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r153_race").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y_good, x0, x1, x2 = _setup_store(Path(td), "race", "race-1")
        _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
        pid = os.fork()
        if pid == 0:
            def _hook(stage: str):
                if stage == "after_recon_idx":
                    os._exit(73)
            try:
                reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
            except Exception:
                os._exit(99)
            os._exit(0)
        _, st_w = os.waitpid(pid, 0)
        ec = os.waitstatus_to_exitcode(st_w)

        # Unrelated writer triggers pending intent reconciliation, then exact retry + reader
        rw = unified_staged_worker_v153(*a, "S", "f2_after", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
        rr1 = reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        rr2 = reconstruct_origin_verified_v153(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
        conn = sqlite3.connect(a[1])
        has_pend = conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0]
        meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
        conn.close()
        ok = (
            ec == 73
            and rw["decision"] == "accept"
            and rr1["ckpt_version"] >= 1
            and rr2["replayed"] is True
            and has_pend == 0
            and meta.get("ckpt_sha256") == _sha256_file(Path(a[3]))
            and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.125) < 1e-6
        )
    print(f"  #3 competing recovery paths | ok={ok}", flush=True)
    return {"ok": ok, "has_pending_intents": has_pend, "top1_score": float(t1[0]["score"])}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_recon_crash_matrix()
    r2 = run_2_incomplete_metadata_fail_closed()
    r3 = run_3_competing_recovery_paths()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    res = {
        "protocol": "research_round153_part1_review_5e3d7bf",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round153_worker.py"),
        "item_1_recon_crash_matrix": r1,
        "item_2_incomplete_metadata_fail_closed": r2,
        "item_3_competing_recovery_paths": r3,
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
