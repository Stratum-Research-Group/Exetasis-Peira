#!/usr/bin/env python3
"""
research_round143.py — Round 143 addressing Critical items #1-#3 from review
commit 7692680:
  - #1 Critical: Atomic eligibility & checkpoint publication during
        reinstatement. Genuine `os.fork()` + `os._exit(73)` exits across
        `after_recon_mem`, `after_recon_idx`, and `after_recon_journal`
        (10 reps each = 30 runs). Immediately after crash (before retry),
        `fact 0` MUST stay `eligible=0` so `retrieve_eligible_top_k` returns
        valid `fact 1` (0.300) and NEVER exposes damaged 0.725.
  - #2 Critical: Fail-safe handling when `row_eligibility` row is deleted or
        the entire `row_eligibility` table is dropped: `retrieve_eligible_top_k`
        MUST fail closed and exclude `unresolved_corrupt` `fact 0`.
  - #3 Critical: Idempotent verified reconstruction: after reconstructing to
        0.125 and advancing via a valid +0.30 write to 0.425, replaying the
        old reconstruction MUST return `replayed=True` and preserve
        `mem[0] = idx[0] = 0.425` (ZERO rollback to 0.125!).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round143/results.json and MANIFEST.sha256.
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
from round143_worker import (
    get_row_eligibility,
    reconstruct_origin_verified_v143,
    retrieve_eligible_top_k,
    unified_staged_worker_v143,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round143"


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
    unified_staged_worker_v143(*paths, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
    return paths, ids, X, Y_good, x0, x1


def run_1_atomic_reinstatement_exits() -> Dict[str, Any]:
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    proof = hashlib.sha256(b"audit_proof_0.125").hexdigest()
    cuts = ("after_recon_mem", "after_recon_idx", "after_recon_journal")
    reps = 10
    total = passed = exits_73 = 0
    per_cut = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            c_pass = 0
            for r in range(reps):
                total += 1
                a, _, _, _, x0, _ = _setup_damaged_0125(tdir, f"rc_{cut}_{r}")
                pid = os.fork()
                if pid == 0:
                    def _hook(stage: str):
                        if stage == cut:
                            os._exit(73)
                    try:
                        reconstruct_origin_verified_v143(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
                    except Exception:
                        os._exit(99)
                    os._exit(0)
                _, st_w = os.waitpid(pid, 0)
                ec = os.waitstatus_to_exitcode(st_w)
                if ec == 73:
                    exits_73 += 1

                # Immediately after crash: MUST NOT expose damaged 0.725!
                elig_pre = get_row_eligibility(a[1], "S", 0)
                top1_pre = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)

                # Retry completes cleanly
                reconstruct_origin_verified_v143(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                elig_post = get_row_eligibility(a[1], "S", 0)
                top1_post = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(a[3])
                conn = sqlite3.connect(a[2])
                j_cnt = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
                conn.close()

                ok = (
                    ec == 73
                    and elig_pre["eligible"] is False
                    and top1_pre[0]["fact_id"] == 1
                    and elig_post["eligible"] is True
                    and abs(float(mv.mem[0, 0]) - 0.125) < 1e-12
                    and top1_post[0]["fact_id"] == 0
                    and j_cnt == int(st._version)
                )
                if ok:
                    passed += 1
                    c_pass += 1
            per_cut[cut] = {"passed": c_pass, "total": reps}

    all_ok = (passed == total and exits_73 == total)
    print(f"  #1 atomic reinstatement exits | ok={all_ok} passed={passed}/{total} exit73={exits_73}/{total}", flush=True)
    return {"total": total, "passed": passed, "exits_code_73": exits_73, "per_cut": per_cut, "ok": all_ok}


def run_2_missing_eligibility_fail_closed() -> Dict[str, Any]:
    q_both = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    cases = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for mode in ("delete_row", "drop_table"):
            a, *_ = _setup_damaged_0125(tdir, mode)
            conn = sqlite3.connect(a[1])
            with conn:
                if mode == "delete_row":
                    conn.execute("DELETE FROM row_eligibility WHERE fact_id=0")
                else:
                    conn.execute("DROP TABLE row_eligibility")
            conn.close()
            res = retrieve_eligible_top_k(a[3], a[1], "S", q_both, k=1)
            # In delete_row, fact 1 (0.300) must be returned. In drop_table, ALL proposal rows fail closed (empty).
            if mode == "delete_row":
                ok = (len(res) == 1 and res[0]["fact_id"] == 1)
            else:
                ok = (len(res) == 0 or res[0]["fact_id"] != 0)
            all_ok = all_ok and ok
            cases[mode] = {"returned": res, "ok": ok}
            print(f"  #2 missing eligibility ({mode}) | ok={ok} returned={res}", flush=True)
    return {"cases": cases, "ok": all_ok}


def run_3_idempotent_reconstruction_no_rollback() -> Dict[str, Any]:
    proof = hashlib.sha256(b"audit_proof_0.125").hexdigest()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y_good, x0, _ = _setup_damaged_0125(Path(td), "no_rollback")
        r1 = reconstruct_origin_verified_v143(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        # Advance fact 0 from 0.125 -> 0.425 via valid write
        rw = unified_staged_worker_v143(*a, "S", "adv", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
        assert rw["decision"] == "accept"
        # Replay the exact same reconstruction -> MUST be a strict no-op!
        r_replay = reconstruct_origin_verified_v143(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn = sqlite3.connect(a[2])
        j_cnt = int(conn.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn.close()
        ok = (
            r1["replayed"] is False
            and r_replay["replayed"] is True
            and abs(float(mv.mem[0, 0]) - 0.425) < 1e-12
            and abs(float(st._Y[0, 0]) - float(np.float32(0.425))) < 1e-7
            and j_cnt == int(st._version)
        )
        print(f"  #3 idempotent replay (no rollback) | ok={ok} replayed={r_replay['replayed']} mem0={mv.mem[0,0]:.3f} ver={st._version}=={j_cnt}", flush=True)
        return {
            "first_replayed": r1["replayed"],
            "second_replayed": r_replay["replayed"],
            "mem0": float(mv.mem[0, 0]),
            "idx0": float(st._Y[0, 0]),
            "ckpt_version": int(st._version),
            "journal_count": j_cnt,
            "ok": ok,
        }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_atomic_reinstatement_exits()
    r2 = run_2_missing_eligibility_fail_closed()
    r3 = run_3_idempotent_reconstruction_no_rollback()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    payload = {
        "protocol": "research_round143_review_7692680",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round143_worker.py"),
        "item_1_atomic_reinstatement_exits": r1,
        "item_2_missing_eligibility_fail_closed": r2,
        "item_3_idempotent_reconstruction_no_rollback": r3,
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
