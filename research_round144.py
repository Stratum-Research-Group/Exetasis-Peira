#!/usr/bin/env python3
"""
research_round144.py — Round 144 addressing Critical items #1-#3 and High item
#5 from review commit 912515a:
  - #1 Critical: Conflicting pending reconstruction payload rejected. Interrupt
        after `after_recon_idx` (0.125) via `os.fork()` + `os._exit(73)`, retry
        with conflicting `0.875` under the same `proof_hash` -> MUST raise
        `ValueError`, leaving `mem=0.125`, `idx=0.125`, `eligible=0`. Valid
        retry with `0.125` then completes cleanly with `ckpt_version == journal_count`.
  - #2 Critical: Concurrent reader racing `reconstruct_origin_verified_v144`
        (20 runs) NEVER observes damaged `0.725`.
  - #3 Critical: `retrieve_eligible_top_k` raises `FileNotFoundError` when
        state DB is missing and `ValueError` when `session_id` mismatches.
  - #5 High: Small/heavily quarantined index (`N=10`, `8` ineligible, `k=5`)
        returns the `2` eligible rows cleanly without exceptions.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round144/results.json and MANIFEST.sha256.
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
from typing import Any, Dict

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round144_worker import (
    get_row_eligibility,
    reconstruct_origin_verified_v144,
    retrieve_eligible_top_k,
    unified_staged_worker_v144,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round144"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_damaged_0125(td: Path, name: str):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = 0.125
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))

    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    try:
        unified_staged_worker_v134(*paths, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    except ValueError:
        pass
    unified_staged_worker_v135(*paths, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
    unified_staged_worker_v144(*paths, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
    return paths, x0


def run_1_conflicting_pending_reconstruction() -> Dict[str, Any]:
    proof = hashlib.sha256(b"audit_proof_0.125").hexdigest()
    with tempfile.TemporaryDirectory() as td:
        a, x0 = _setup_damaged_0125(Path(td), "conflict")
        pid = os.fork()
        if pid == 0:
            def _hook(stage: str):
                if stage == "after_recon_idx":
                    os._exit(73)
            try:
                reconstruct_origin_verified_v144(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
            except Exception:
                os._exit(99)
            os._exit(0)
        _, st_w = os.waitpid(pid, 0)
        ec = os.waitstatus_to_exitcode(st_w)

        rejected = False
        try:
            reconstruct_origin_verified_v144(a[1], a[2], a[3], a[4], "S", 0, 0.875 * x0, proof)
        except ValueError as e:
            rejected = "conflict" in str(e).lower()

        mv_mid = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st_mid = ImmutableIndexStoreV2.load_checkpoint(a[3])
        elig_mid = get_row_eligibility(a[1], "S", 0)

        # Now valid retry with original 0.125 succeeds!
        r_ok = reconstruct_origin_verified_v144(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        mv_fin = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st_fin = ImmutableIndexStoreV2.load_checkpoint(a[3])
        elig_fin = get_row_eligibility(a[1], "S", 0)
        conn = sqlite3.connect(a[2])
        j_cnt = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn.close()

        ok = (
            ec == 73
            and rejected
            and abs(float(mv_mid.mem[0, 0]) - 0.125) < 1e-12
            and abs(float(st_mid._Y[0, 0]) - 0.125) < 1e-7
            and elig_mid["eligible"] is False
            and abs(float(mv_fin.mem[0, 0]) - 0.125) < 1e-12
            and elig_fin["eligible"] is True
            and j_cnt == int(st_fin._version)
        )
        print(f"  #1 conflicting pending recon | ok={ok} ec={ec} rejected={rejected} mid_mem={mv_mid.mem[0,0]:.3f} fin_ver={st_fin._version}=={j_cnt}", flush=True)
        return {
            "exit_code": ec, "conflict_rejected": rejected,
            "mid_mem0": float(mv_mid.mem[0, 0]), "mid_idx0": float(st_mid._Y[0, 0]),
            "mid_eligible": elig_mid["eligible"], "final_mem0": float(mv_fin.mem[0, 0]),
            "final_eligible": elig_fin["eligible"], "ckpt_version": int(st_fin._version),
            "journal_count": j_cnt, "ok": ok,
        }


def run_2_concurrent_reader_during_repair() -> Dict[str, Any]:
    proof = hashlib.sha256(b"audit_proof_0.125").hexdigest()
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    reps = 20
    stale_seen = 0
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for r in range(reps):
            a, x0 = _setup_damaged_0125(tdir, f"cr_{r}")
            pid = os.fork()
            if pid == 0:
                try:
                    top1 = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)
                    if top1 and top1[0]["fact_id"] == 0 and abs(top1[0]["score"] - 0.725) < 1e-3:
                        os._exit(42)
                    os._exit(0)
                except Exception:
                    os._exit(99)
            reconstruct_origin_verified_v144(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            _, st_w = os.waitpid(pid, 0)
            if os.waitstatus_to_exitcode(st_w) != 0:
                stale_seen += 1
    ok = (stale_seen == 0)
    print(f"  #2 concurrent reader during repair | ok={ok} stale_seen={stale_seen}/{reps}", flush=True)
    return {"reps": reps, "stale_seen": stale_seen, "ok": ok}


def run_3_missing_db_and_wrong_session() -> Dict[str, Any]:
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        a, _ = _setup_damaged_0125(Path(td), "meta")
        missing_raised = False
        try:
            retrieve_eligible_top_k(a[3], str(Path(td) / "no_such.db"), "S", q_both, k=1)
        except FileNotFoundError:
            missing_raised = True
        wrong_sess_raised = False
        try:
            retrieve_eligible_top_k(a[3], a[1], "WRONG_SESSION", q_both, k=1)
        except ValueError:
            wrong_sess_raised = True
    ok = (missing_raised and wrong_sess_raised)
    print(f"  #3 missing DB & wrong session | ok={ok} missing={missing_raised} wrong_sess={wrong_sess_raised}", flush=True)
    return {"missing_db_raised": missing_raised, "wrong_session_raised": wrong_sess_raised, "ok": ok}


def run_5_heavily_quarantined_small_index() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "small"
        root.mkdir()
        ck_p = str(root / "idx.npz")
        stg_p = str(root / "stg.db")
        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        Y = np.eye(10, 4, dtype=np.float32)
        Y[:, 0] = np.arange(1, 11, dtype=np.float32)
        ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(10, dtype=bool)).save_checkpoint(ck_p)
        conn = sqlite3.connect(stg_p)
        conn.execute(
            "CREATE TABLE row_eligibility (session_id TEXT, fact_id INT, eligible INT, status TEXT, reason TEXT, PRIMARY KEY (session_id, fact_id))"
        )
        with conn:
            for fid in range(2, 10):
                conn.execute("INSERT INTO row_eligibility VALUES ('S', ?, 0, 'unresolved_corrupt', 'test')", (fid,))
            for fid in (0, 1):
                conn.execute("INSERT INTO row_eligibility VALUES ('S', ?, 1, 'eligible', '')", (fid,))
        conn.close()
        res = retrieve_eligible_top_k(ck_p, stg_p, "S", np.array([1.0, 0.0, 0.0, 0.0]), k=5)
        ok = (len(res) == 2 and [r["fact_id"] for r in res] == [1, 0])
        print(f"  #5 heavily quarantined small index | ok={ok} returned={[r['fact_id'] for r in res]}", flush=True)
        return {"returned": res, "ok": ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_conflicting_pending_reconstruction()
    r2 = run_2_concurrent_reader_during_repair()
    r3 = run_3_missing_db_and_wrong_session()
    r5 = run_5_heavily_quarantined_small_index()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r5["ok"])
    payload = {
        "protocol": "research_round144_review_912515a",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round144_worker.py"),
        "item_1_conflicting_pending_reconstruction": r1,
        "item_2_concurrent_reader_during_repair": r2,
        "item_3_missing_db_and_wrong_session": r3,
        "item_5_heavily_quarantined_small_index": r5,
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
