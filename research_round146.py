#!/usr/bin/env python3
"""
research_round146.py — Round 146 addressing Critical items #1 and #2 from
review commit c437c03:
  - #1 Critical: Exclusive reconstruction intent per quarantine incident:
        * Crash at `after_recon_idx` (`proof_A`, 0.125) via `os.fork()` +
          `os._exit(73)`. Competing `proof_B` (0.875) while `proof_A` is
          `pending` MUST raise `ValueError`, leaving mem=0.125, idx=0.125,
          eligible=0. Valid `proof_A` retry then completes cleanly.
        * Attempting reconstruction on healthy unquarantined `fact 1` MUST
          raise `ValueError`, leaving `mem[1] = 0.300` untouched.
  - #2 Critical: Stale checkpoint generation detection: swap an older `idx.npz`
        checkpoint back in after `store_meta.ckpt_version` advances ->
        `retrieve_eligible_top_k` MUST raise `ValueError`.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round146/results.json and MANIFEST.sha256.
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

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round146_worker import (
    bind_store_identity,
    get_row_eligibility,
    reconstruct_origin_verified_v146,
    record_store_ckpt_version,
    retrieve_eligible_top_k,
    unified_staged_worker_v146,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round146"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_damaged(td: Path, name: str, store_id: str):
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
    bind_store_identity(paths[3], paths[1], "S", store_id)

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
    unified_staged_worker_v146(*paths, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
    return paths, x0, x1


def run_1_exclusive_intent_and_healthy_guard() -> Dict[str, Any]:
    proof_a = hashlib.sha256(b"audit_proof_A_0.125").hexdigest()
    proof_b = hashlib.sha256(b"audit_proof_B_COMPETING_0.875").hexdigest()
    with tempfile.TemporaryDirectory() as td:
        a, x0, x1 = _setup_damaged(Path(td), "excl", "store-excl")
        # 1a: Interrupt proof_A after idx save
        pid = os.fork()
        if pid == 0:
            def _hook(stage: str):
                if stage == "after_recon_idx":
                    os._exit(73)
            try:
                reconstruct_origin_verified_v146(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_a, hook=_hook)
            except Exception:
                os._exit(99)
            os._exit(0)
        _, st_w = os.waitpid(pid, 0)
        ec = os.waitstatus_to_exitcode(st_w)

        # Competing proof_B while proof_A is pending MUST be rejected!
        competing_rejected = False
        try:
            reconstruct_origin_verified_v146(a[1], a[2], a[3], a[4], "S", 0, 0.875 * x0, proof_b)
        except ValueError as e:
            competing_rejected = "exclusive" in str(e).lower()

        mv_mid = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st_mid = ImmutableIndexStoreV2.load_checkpoint(a[3])
        elig_mid = get_row_eligibility(a[1], "S", 0)

        # Valid retry of proof_A completes cleanly
        reconstruct_origin_verified_v146(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_a)
        elig_fin = get_row_eligibility(a[1], "S", 0)

        # 1b: Reconstruction on healthy unquarantined fact 1 MUST be rejected!
        healthy_rejected = False
        try:
            reconstruct_origin_verified_v146(a[1], a[2], a[3], a[4], "S", 1, 0.999 * x1, proof_b)
        except ValueError as e:
            healthy_rejected = "healthy" in str(e).lower() or "unquarantined" in str(e).lower()
        mv_fin = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        conn = sqlite3.connect(a[2])
        j_cnt = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn.close()
        st_fin = ImmutableIndexStoreV2.load_checkpoint(a[3])

        ok = (
            ec == 73
            and competing_rejected
            and abs(float(mv_mid.mem[0, 0]) - 0.125) < 1e-12
            and abs(float(st_mid._Y[0, 0]) - 0.125) < 1e-7
            and elig_mid["eligible"] is False
            and elig_fin["eligible"] is True
            and healthy_rejected
            and abs(float(mv_fin.mem[1, 1]) - 0.3) < 1e-12
            and j_cnt == int(st_fin._version)
        )
        print(
            f"  #1 exclusive intent & healthy guard | ok={ok} ec={ec} competing_rej={competing_rejected} "
            f"healthy_rej={healthy_rejected} ver={st_fin._version}=={j_cnt}",
            flush=True,
        )
        return {
            "exit_code": ec, "competing_proof_rejected": competing_rejected,
            "mid_mem0": float(mv_mid.mem[0, 0]), "mid_eligible": elig_mid["eligible"],
            "final_eligible": elig_fin["eligible"], "healthy_fact_rejected": healthy_rejected,
            "fact1_mem": float(mv_fin.mem[1, 1]), "ckpt_version": int(st_fin._version),
            "journal_count": j_cnt, "ok": ok,
        }


def run_2_stale_checkpoint_rejected() -> Dict[str, Any]:
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        a, x0, _ = _setup_damaged(tdir, "stale", "store-stale")
        stale_ck = tdir / "stale_idx.npz"
        shutil.copy2(a[3], stale_ck)
        proof_a = hashlib.sha256(b"audit_proof_stale_0.125").hexdigest()
        res = reconstruct_origin_verified_v146(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_a)
        record_store_ckpt_version(a[1], int(res["ckpt_version"]))

        # Replace live checkpoint with older snapshot
        shutil.copy2(stale_ck, a[3])
        stale_rejected = False
        try:
            retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
        except ValueError as e:
            stale_rejected = "stale checkpoint" in str(e).lower()
        print(f"  #2 stale checkpoint rejected | ok={stale_rejected} expected_min={res['ckpt_version']}", flush=True)
        return {"stale_checkpoint_rejected": stale_rejected, "expected_min_version": int(res["ckpt_version"]), "ok": stale_rejected}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_exclusive_intent_and_healthy_guard()
    r2 = run_2_stale_checkpoint_rejected()
    all_ok = bool(r1["ok"] and r2["ok"])
    payload = {
        "protocol": "research_round146_review_c437c03",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round146_worker.py"),
        "item_1_exclusive_intent_and_healthy_guard": r1,
        "item_2_stale_checkpoint_rejected": r2,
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
