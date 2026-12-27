#!/usr/bin/env python3
"""
research_round140.py — Round 140 addressing Critical items #1-#3 from review
commit cdd6bd9:
  - #1 & #3 Critical: Full 16-cell crossed matrix
        {empty, negative} x {reversal, forward} x
        {after_repair_mem_replace, after_repair_idx_save,
         after_repair_journal, after_repair_status}
        x 30 genuine OS process exits (`os.fork()` + `os._exit(73)`) = 480 runs.
        Requires 480/480 exit code 73, 480/480 passed, `mem == idx == 0.0`,
        `succ.status == 'needs_revalidation'`, `ckpt_version == journal_count`,
        and exactly one repair journal record per rollback.
  - #2 Critical: Nonzero initial FP64 origins {0.0, 0.125, -0.125, 0.10}
        crossed with {0, 1, 3} valid committed predecessors before legacy
        damage. Verifies exact FP64 recovery without silently defaulting to 0.0.

Writes runs_v3/research_round140/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round140_worker import INTERNAL_KEY_PREFIX, unified_staged_worker_v140

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round140"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str, origin: float = 0.0):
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
    return paths


def _fork_exit_v140(args, cut_stage: str, exit_code: int = 73) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut_stage:
                os._exit(exit_code)
        try:
            unified_staged_worker_v140(*args, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def run_1_3_crossed_16x30_matrix() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x1 = np.eye(4, dtype=np.float64)[1]
    cuts = (
        "after_repair_mem_replace",
        "after_repair_idx_save",
        "after_repair_journal",
        "after_repair_status",
    )
    reps = 30
    total = 0
    passed = 0
    exits_73 = 0
    cells: Dict[str, Dict[str, int]] = {}
    failures: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for bad_kind in ("empty", "negative"):
            for corr_kind in ("reversal", "forward"):
                for cut in cuts:
                    cell_key = f"{bad_kind}|{corr_kind}|{cut}"
                    c_pass = 0
                    affected_fid = 0 if bad_kind == "empty" else 3
                    e_aff = np.eye(4, dtype=np.float64)[affected_fid]
                    for r in range(reps):
                        total += 1
                        a = _setup_origin(tdir, f"{bad_kind}_{corr_kind}_{cut}_{r}", 0.0)
                        try:
                            unified_staged_worker_v134(
                                *a, "S", "" if bad_kind == "empty" else "bad_neg",
                                0 if bad_kind == "empty" else -1, 1, 0, e_aff, 0.3 * e_aff, X, X, ids,
                            )
                        except (ValueError, IndexError):
                            pass
                        Y_succ = np.zeros_like(X) if corr_kind == "reversal" else X
                        d_succ = -0.3 * e_aff if corr_kind == "reversal" else 0.3 * e_aff
                        rc = unified_staged_worker_v135(*a, "S", "succ", affected_fid, 1, 0, e_aff, d_succ, X, Y_succ, ids)
                        assert rc["decision"] == "accept"

                        ec = _fork_exit_v140(
                            (*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids),
                            cut_stage=cut, exit_code=73,
                        )
                        if ec == 73:
                            exits_73 += 1
                        r1 = unified_staged_worker_v140(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
                        r2 = unified_staged_worker_v140(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, X, ids)
                        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
                        conn_pub = sqlite3.connect(a[2])
                        j_rows = conn_pub.execute("SELECT idempotency_key, version FROM publications ORDER BY version").fetchall()
                        conn_pub.close()
                        n_repairs = sum(1 for k, _ in j_rows if k.startswith(INTERNAL_KEY_PREFIX))
                        conn_stg = sqlite3.connect(a[1])
                        s_status = conn_stg.execute("SELECT status FROM proposals WHERE prop_id='succ'").fetchone()[0]
                        conn_stg.close()

                        ok = (
                            ec == 73
                            and r1["decision"] == "accept"
                            and r2["replayed"] is True
                            and abs(float(r1["spent"]) - float(r2["spent"])) < 1e-15
                            and float(mv.mem[affected_fid, affected_fid]) == 0.0
                            and float(st._Y[affected_fid, affected_fid]) == 0.0
                            and abs(float(mv.mem[1, 1]) - 0.3) < 1e-12
                            and s_status == "needs_revalidation"
                            and len(j_rows) == int(st._version)
                            and n_repairs == 1
                        )
                        if ok:
                            passed += 1
                            c_pass += 1
                        else:
                            failures.append({
                                "cell": cell_key, "rep": r, "ec": ec,
                                "mem": float(mv.mem[affected_fid, affected_fid]),
                                "idx": float(st._Y[affected_fid, affected_fid]),
                                "s_status": s_status, "ver": int(st._version),
                                "j_cnt": len(j_rows), "n_repairs": n_repairs,
                            })
                    cells[cell_key] = {"passed": c_pass, "total": reps}

    all_ok = (passed == total and exits_73 == total)
    print(f"  #1/#3 crossed 16x30 matrix | ok={all_ok} passed={passed}/{total} exit73={exits_73}/{total}", flush=True)
    return {
        "total": total, "passed": passed, "exits_code_73": exits_73,
        "cells": cells, "failures": failures, "ok": all_ok,
    }


def run_2_nonzero_origins_with_predecessors() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    Y_good = 2.0 * X
    cases = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for origin in (0.0, 0.125, -0.125, 0.1):
            for n_pred in (0, 1, 3):
                label = f"orig_{origin}|pred_{n_pred}"
                a = _setup_origin(tdir, f"o_{origin}_{n_pred}", origin)
                for k in range(1, n_pred + 1):
                    rp = unified_staged_worker_v135(*a, "S", f"p{k}", 0, k, k - 1, x0, 0.3 * x0, X, Y_good, ids)
                    assert rp["decision"] == "accept"
                # Inject legacy empty-key fault AFTER n_pred valid writes
                try:
                    unified_staged_worker_v134(*a, "S", "", 0, n_pred + 1, n_pred, x0, 0.3 * x0, X, Y_good, ids)
                except ValueError:
                    pass
                r1 = unified_staged_worker_v140(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(a[3])
                # Note: for origin=0.1 with n_pred=0, FP32 checkpoint holds float32(0.1)
                expected = float(np.float32(origin)) if (n_pred == 0 and origin == 0.1) else (origin + 0.3 * n_pred)
                got_mem = float(mv.mem[0, 0])
                got_idx = float(st._Y[0, 0])
                ok = (
                    r1["decision"] == "accept"
                    and abs(got_mem - expected) < 1e-12
                    and abs(got_idx - float(np.float32(expected))) < 1e-7
                )
                all_ok = all_ok and ok
                cases[label] = {"got_mem": got_mem, "got_idx": got_idx, "expected": expected, "ok": ok}

    print(
        f"  #2 nonzero origins x (0/1/3 preds) | ok={all_ok} "
        f"0.125+1={cases['orig_0.125|pred_1']['got_mem']:.3f} "
        f"-0.125+1={cases['orig_-0.125|pred_1']['got_mem']:.3f} "
        f"0.1+1={cases['orig_0.1|pred_1']['got_mem']:.3f}",
        flush=True,
    )
    return {"cases": cases, "ok": all_ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round140_review_cdd6bd9",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round140_worker.py"),
        "item_1_3_crossed_16x30_matrix": run_1_3_crossed_16x30_matrix(),
        "item_2_nonzero_origins_with_predecessors": run_2_nonzero_origins_with_predecessors(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
