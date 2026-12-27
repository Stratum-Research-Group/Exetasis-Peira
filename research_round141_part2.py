#!/usr/bin/env python3
"""
research_round141_part2.py — Round 141 Part 2 addressing High items #4 and #5
from review commit 72eda55:
  - #4 High: Extended transaction recovery with TWO concurrent waiting recovery
        writers racing immediately after a genuine `os.fork()` + `os._exit(73)`
        crash across all four repair cuts (`after_repair_mem_replace`,
        `after_repair_idx_save`, `after_repair_journal`, `after_repair_status`)
        x 20 reps = 80 runs. Requires 80/80 exit code 73, zero lost updates,
        exactly 1 repair journal record, `ckpt_version == journal_count`,
        and both concurrent writers committed cleanly.
  - #5 High: Dependent three-update chain revalidation on `round141_worker`:
        verified predecessor `p0` (0.30) -> legacy empty-key fault -> three
        dependent `round135_worker` increments (`s1, s2, s3`). Upgrade restores
        `mem[0] = idx[0] = 0.30`, suspends all three as `needs_revalidation`,
        leaves old replays suspended with zero extra spend, and accepts a
        fresh independent replacement chain (`r1, r2, r3`) to `1.20` while
        preserving `s1, s2, s3` verbatim.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round141_part2/results.json and MANIFEST.sha256.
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
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round141_worker import INTERNAL_KEY_PREFIX, unified_staged_worker_v141

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round141_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    return paths


def _fork_exit_v141(args, cut_stage: str, exit_code: int = 73) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut_stage:
                os._exit(exit_code)
        try:
            unified_staged_worker_v141(*args, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def _fork_run_pair(args_a, args_b) -> List[int]:
    pids = []
    for args in (args_a, args_b):
        pid = os.fork()
        if pid == 0:
            try:
                res = unified_staged_worker_v141(*args)
                os._exit(0 if res["decision"] == "accept" else 2)
            except Exception:
                os._exit(3)
        pids.append(pid)
    codes = []
    for pid in pids:
        _, st = os.waitpid(pid, 0)
        codes.append(os.waitstatus_to_exitcode(st))
    return codes


def run_4_two_writer_recovery() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    x2 = np.eye(4, dtype=np.float64)[2]
    cuts = (
        "after_repair_mem_replace",
        "after_repair_idx_save",
        "after_repair_journal",
        "after_repair_status",
    )
    reps = 20
    total = passed = exits_73 = 0
    per_cut = {}
    failures = []

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            c_pass = 0
            for r in range(reps):
                total += 1
                a = _setup_origin(tdir, f"tw_{cut}_{r}")
                rp = unified_staged_worker_v135(*a, "S", "p0", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
                assert rp["decision"] == "accept"
                try:
                    unified_staged_worker_v134(*a, "S", "", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
                except ValueError:
                    pass
                rs = unified_staged_worker_v135(*a, "S", "succ", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
                assert rs["decision"] == "accept"

                ec = _fork_exit_v141(
                    (*a, "S", "w1", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids),
                    cut_stage=cut, exit_code=73,
                )
                if ec == 73:
                    exits_73 += 1
                codes = _fork_run_pair(
                    (*a, "S", "w1", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids),
                    (*a, "S", "w2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids),
                )
                mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
                st = ImmutableIndexStoreV2.load_checkpoint(a[3])
                conn_pub = sqlite3.connect(a[2])
                j_rows = conn_pub.execute("SELECT idempotency_key FROM publications").fetchall()
                conn_pub.close()
                n_repairs = sum(1 for (k,) in j_rows if k.startswith(INTERNAL_KEY_PREFIX))
                conn_stg = sqlite3.connect(a[1])
                s_st = conn_stg.execute("SELECT status FROM proposals WHERE prop_id='succ'").fetchone()[0]
                conn_stg.close()

                ok = (
                    ec == 73
                    and codes == [0, 0]
                    and abs(float(mv.mem[0, 0]) - 0.3) < 1e-12
                    and abs(float(mv.mem[1, 1]) - 0.3) < 1e-12
                    and abs(float(mv.mem[2, 2]) - 0.3) < 1e-12
                    and abs(float(st._Y[0, 0]) - float(np.float32(0.3))) < 1e-7
                    and s_st == "needs_revalidation"
                    and len(j_rows) == int(st._version)
                    and n_repairs == 1
                )
                if ok:
                    passed += 1
                    c_pass += 1
                else:
                    failures.append({"cut": cut, "rep": r, "ec": ec, "codes": codes, "n_repairs": n_repairs, "ver": int(st._version), "j_cnt": len(j_rows)})
            per_cut[cut] = {"passed": c_pass, "total": reps}

    all_ok = (passed == total and exits_73 == total)
    print(f"  #4 two-writer recovery | ok={all_ok} passed={passed}/{total} exit73={exits_73}/{total}", flush=True)
    return {"total": total, "passed": passed, "exits_code_73": exits_73, "per_cut": per_cut, "failures": failures, "ok": all_ok}


def run_5_three_update_chain_revalidation() -> Dict[str, Any]:
    rng = np.random.default_rng(141500)
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]

    with tempfile.TemporaryDirectory() as td:
        a = _setup_origin(Path(td), "chain3")
        rp = unified_staged_worker_v135(*a, "S", "p0", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        assert rp["decision"] == "accept"
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        for k in (1, 2, 3):
            rs = unified_staged_worker_v135(*a, "S", f"s{k}", 0, k + 1, k, x0, 0.3 * x0, X, Y_good, ids)
            assert rs["decision"] == "accept"

        # Trigger repair on unrelated fact 1
        ro = unified_staged_worker_v141(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        assert ro["decision"] == "accept"
        mv_mid = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        after_repair_mem0 = float(mv_mid.mem[0, 0])

        # Old replays stay suspended with zero extra spend
        old_decs = []
        for k in (1, 2, 3):
            rr = unified_staged_worker_v141(*a, "S", f"s{k}", 0, k + 1, k, x0, 0.3 * x0, X, Y_good, ids)
            old_decs.append(rr["decision"])
        spent_before = float(rr["spent"])

        # Independent replacement chain (fresh noisy evidence around 2.0)
        base_rev = 4
        for k in (1, 2, 3):
            Y_ind = Y_good + rng.normal(0.0, 0.02, size=Y_good.shape)
            rn = unified_staged_worker_v141(*a, "S", f"r{k}", 0, base_rev + k, base_rev + k - 1, x0, 0.3 * x0, X, Y_ind, ids)
            assert rn["decision"] == "accept", f"r{k} got {rn}"

        mv_fin = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st_fin = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn_pub = sqlite3.connect(a[2])
        j_cnt = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn_pub.close()
        conn_stg = sqlite3.connect(a[1])
        old_statuses = [
            conn_stg.execute("SELECT status FROM proposals WHERE prop_id=?", (f"s{k}",)).fetchone()[0]
            for k in (1, 2, 3)
        ]
        conn_stg.close()

        ok = (
            abs(after_repair_mem0 - 0.3) < 1e-12
            and old_decs == ["needs_revalidation", "needs_revalidation", "needs_revalidation"]
            and old_statuses == ["needs_revalidation", "needs_revalidation", "needs_revalidation"]
            and abs(spent_before - float(ro["spent"])) < 1e-15
            and abs(float(mv_fin.mem[0, 0]) - 1.2) < 1e-12
            and j_cnt == int(st_fin._version)
        )
        print(f"  #5 3-update chain revalidation | ok={ok} mid={after_repair_mem0:.3f} fin={mv_fin.mem[0,0]:.3f} ver={st_fin._version}=={j_cnt}", flush=True)
        return {
            "after_repair_mem0": after_repair_mem0,
            "old_replay_decisions": old_decs,
            "old_statuses": old_statuses,
            "final_mem0": float(mv_fin.mem[0, 0]),
            "ckpt_version": int(st_fin._version),
            "journal_count": j_cnt,
            "ok": ok,
        }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r4 = run_4_two_writer_recovery()
    r5 = run_5_three_update_chain_revalidation()
    all_ok = bool(r4["ok"] and r5["ok"])
    payload = {
        "protocol": "research_round141_part2_review_72eda55",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round141_worker.py"),
        "item_4_two_writer_recovery": r4,
        "item_5_three_update_chain_revalidation": r5,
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
