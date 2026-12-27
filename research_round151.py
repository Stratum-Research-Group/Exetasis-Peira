#!/usr/bin/env python3
"""
research_round151.py — Round 151 (Part 1) addressing Critical items #1-#2
from review commit 6fe34ff:
  - #1 Critical: Validate base checkpoint integrity BEFORE every mutation.
        Substitute fact 0 at version 4 with forged 0.875 (vs 0.425). Attempt:
          * direct replay of committed request -> MUST reject
          * unrelated fresh write to fact 2 -> MUST reject BEFORE charging
            risk ledger, touching journal/eligibility, or saving a new ckpt!
          * reconstruction attempt -> MUST reject
          * public reader -> MUST still refuse 0.875
          * valid unchanged control -> MUST accept cleanly
  - #2 Critical: Recover cleanly between file replacement and metadata
        publication (`before_ckpt_replace`, `before_ckpt_meta`) via SQLite
        `pending_ckpt_intents`, verifying double retry, single link, single
        charge, matching memory & public reads, AND rejection of a foreign
        file even at the expected next version!

Exits non-zero if ANY check fails!
Writes runs_v3/research_round151/results.json and MANIFEST.sha256.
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
from round151_worker import (
    bind_store_identity,
    reconstruct_origin_verified_v151,
    retrieve_eligible_top_k,
    unified_staged_worker_v151,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round151"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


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
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    x2 = np.eye(4, dtype=np.float64)[2]
    return paths, ids, X, Y_good, x0, x1, x2


def _raises(fn) -> bool:
    try:
        fn()
        return False
    except ValueError:
        return True


def run_1_base_validation_before_mutation() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r151_base").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    checks: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, "base_mut", "base-mut")
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v151(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        reconstruct_origin_verified_v151(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        unified_staged_worker_v151(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")

        # Valid unchanged control write on fact 2
        r_ctrl = unified_staged_worker_v151(*a, "S", "ctrl_f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
        checks["valid_control_accepted"] = (r_ctrl["decision"] == "accept")

        spent_before = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
        st_orig = ImmutableIndexStoreV2.load_checkpoint(a[3])
        mig_f = RollingIndexMigrator()
        mig_f.mu_nat, mig_f.sd_nat, mig_f.mu_mig, mig_f.sd_mig = 0.0, 1.0, 0.0, 1.0
        Y_bad = st_orig._Y.copy()
        Y_bad[0, 0] = np.float32(0.875)
        st_bad = ImmutableIndexStoreV2(mig_f, Y_bad, Y_bad.copy(), np.zeros(4, dtype=bool))
        st_bad._version = int(st_orig._version)
        st_bad._committed_keys = dict(st_orig._committed_keys)
        bad_tmp = tdir / "foreign_v.npz"
        st_bad.save_checkpoint(str(bad_tmp))
        shutil.copy2(bad_tmp, a[3])

        checks["replay_rejected"] = _raises(
            lambda: unified_staged_worker_v151(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
        )
        checks["unrelated_fact2_write_rejected"] = _raises(
            lambda: unified_staged_worker_v151(*a, "S", "bad_f2", 2, 2, 1, x2, 0.3 * x2, X, Y_good, ids)
        )
        checks["recon_rejected"] = _raises(
            lambda: reconstruct_origin_verified_v151(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        )
        checks["reader_still_rejected"] = _raises(lambda: retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1))

        spent_after = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
        conn = sqlite3.connect(a[1])
        has_bad = conn.execute("SELECT COUNT(*) FROM proposals WHERE prop_id='bad_f2'").fetchone()[0]
        conn.close()
        checks["no_charge_no_proposal"] = (abs(spent_after - spent_before) < 1e-12 and has_bad == 0)

    ok = all(checks.values())
    print(f"  #1 base validation before mutation | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def run_2_file_metadata_boundary_recovery() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r151_meta").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cuts = ("before_ckpt_replace", "before_ckpt_meta")
    passed = 0
    forged_rejected = False

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            a, ids, X, Y_good, x0, x1, _ = _setup_store(tdir, f"cut_{cut}", f"cut-{cut}")
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            except ValueError:
                pass
            unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            unified_staged_worker_v151(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
            reconstruct_origin_verified_v151(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

            pid = os.fork()
            if pid == 0:
                def _hook(stage: str):
                    if stage == cut:
                        os._exit(73)
                try:
                    unified_staged_worker_v151(
                        *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                        hook=_hook, replaces_prop_id="succ",
                    )
                except Exception:
                    os._exit(99)
                os._exit(0)
            _, st_w = os.waitpid(pid, 0)
            ec = os.waitstatus_to_exitcode(st_w)

            # For `before_ckpt_meta`, test that substituting a forged file at the
            # *expected next version* is strictly rejected!
            if cut == "before_ckpt_meta":
                orig_new_bytes = Path(a[3]).read_bytes()
                st_cur = ImmutableIndexStoreV2.load_checkpoint(a[3])
                mig_f = RollingIndexMigrator()
                mig_f.mu_nat, mig_f.sd_nat, mig_f.mu_mig, mig_f.sd_mig = 0.0, 1.0, 0.0, 1.0
                Y_bad = st_cur._Y.copy()
                Y_bad[0, 0] = np.float32(0.875)
                st_bad = ImmutableIndexStoreV2(mig_f, Y_bad, Y_bad.copy(), np.zeros(4, dtype=bool))
                st_bad._version = int(st_cur._version)
                st_bad._committed_keys = dict(st_cur._committed_keys)
                bad_p = tdir / "forged_next.npz"
                st_bad.save_checkpoint(str(bad_p))
                shutil.copy2(bad_p, a[3])
                forged_rejected = _raises(
                    lambda: unified_staged_worker_v151(
                        *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                        replaces_prop_id="succ",
                    )
                )
                Path(a[3]).write_bytes(orig_new_bytes)

            r1 = unified_staged_worker_v151(
                *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ",
            )
            t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            r2 = unified_staged_worker_v151(
                *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ",
            )
            t2 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            conn = sqlite3.connect(a[1])
            n_links = conn.execute("SELECT COUNT(*) FROM replacement_links WHERE new_prop_id='r_help'").fetchone()[0]
            meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            conn.close()
            if (
                ec == 73
                and r1["decision"] == "accept"
                and r2["decision"] == "accept"
                and r2["replayed"] is True
                and abs(r1["spent"] - r2["spent"]) < 1e-12
                and n_links == 1
                and meta.get("ckpt_sha256") == _sha256_file(Path(a[3]))
                and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.425) < 1e-6
                and t2[0]["fact_id"] == 0 and abs(t2[0]["score"] - 0.425) < 1e-6
            ):
                passed += 1

    ok = (passed == len(cuts)) and forged_rejected
    print(f"  #2 file/metadata boundary recovery | ok={ok} passed={passed}/{len(cuts)} forged_rejected={forged_rejected}", flush=True)
    return {"passed": passed, "total": len(cuts), "forged_next_ver_rejected": forged_rejected, "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_base_validation_before_mutation()
    r2 = run_2_file_metadata_boundary_recovery()
    all_ok = bool(r1["ok"] and r2["ok"])
    res = {
        "protocol": "research_round151_part1_review_6fe34ff",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round151_worker.py"),
        "item_1_base_validation": r1,
        "item_2_file_metadata_recovery": r2,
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
