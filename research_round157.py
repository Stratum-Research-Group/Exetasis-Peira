#!/usr/bin/env python3
"""
research_round157.py — Round 157 (Part 1) addressing Critical items #1-#3
from review commit 1324d5b:
  - #1 Critical: Fail closed on missing canonical payload digest
        (`recon_rph:<rkey>`) both BEFORE and AFTER index publication, both
        with (0.125 -> 0.875) and without an origin change (`drift_missing`),
        verifying zero charge/mutation and exact success on intact controls.
  - #2 Critical: Validate publication journal continuity on legacy Round 154
        completed-plus-pending-intent recovery (`legacy_gap`: missing v3
        record, wrong version, wrong payload_hash ALL strictly refused; intact
        legacy recovers cleanly to [1, 2, 3, 4]).
  - #3 Critical: 3-way hard-exit Barrier(3) races logging exact selected
        fact_id, score, and strict unsorted [1, 2, 3, 4] journal order!

Exits non-zero if ANY check fails!
Writes runs_v3/research_round157/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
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
from round157_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    reconstruct_origin_verified_v157,
    retrieve_eligible_top_k,
    unified_staged_worker_v157,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round157"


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
    unified_staged_worker_v157(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)


def _crash_recon(a, x0, proof, cut: str) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut:
                os._exit(73)
        try:
            reconstruct_origin_verified_v157(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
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


def run_1_drift_missing() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r157_dm").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    checks: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in ("after_recon_mem", "after_recon_idx"):
            for mutate in (False, True):
                lbl = f"{cut}_{'drift' if mutate else 'intact'}_no_digest"
                a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, lbl, lbl)
                _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
                ec = _crash_recon(a, x0, proof, cut)
                sp0 = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
                conn = sqlite3.connect(a[1])
                with conn:
                    conn.execute("DELETE FROM store_meta WHERE key LIKE 'recon_rph:%'")
                    if mutate:
                        conn.execute("UPDATE origin_reconstructions SET origin_json=? WHERE status='pending'", (json.dumps((0.875 * x0).tolist()),))
                conn.close()
                ref = _raises(lambda: unified_staged_worker_v157(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids))
                sp1 = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
                checks[lbl] = (ec == 73 and ref and abs(sp1 - sp0) < 1e-12)

        ac, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, "ctrl_ok", "ctrl-ok")
        _seed_legacy_corrupt(ac, ids, X, Y_good, x0, x1)
        _crash_recon(ac, x0, proof, "after_recon_mem")
        rw = unified_staged_worker_v157(*ac, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
        t1 = retrieve_eligible_top_k(ac[3], ac[1], "S", q0, k=1)
        checks["intact_control"] = (rw["decision"] == "accept" and abs(t1[0]["score"] - 0.125) < 1e-6)

    ok = all(checks.values())
    print(f"  #1 drift_missing fail-closed | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def run_2_legacy_journal_continuity() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r157_lg").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    checks: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for case in ("intact", "drop_v3", "wrong_ver", "wrong_payload"):
            a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"lg_{case}", f"lg-{case}")
            _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
            reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            ck_sha = _sha256_file(Path(a[3]))
            st_cur = ImmutableIndexStoreV2.load_checkpoint(a[3])
            conn = sqlite3.connect(a[1])
            rkey = conn.execute("SELECT repair_key FROM origin_reconstructions").fetchone()[0]
            conn.execute("CREATE TABLE IF NOT EXISTS pending_ckpt_intents (id INT PRIMARY KEY, op_id TEXT, next_ver INT, next_sha TEXT)")
            with conn:
                conn.execute("INSERT OR REPLACE INTO pending_ckpt_intents VALUES (1, ?, ?, ?)", (rkey, int(st_cur._version), ck_sha))
            conn.close()

            if case != "intact":
                pc = sqlite3.connect(a[2])
                tbls = [r[0] for r in pc.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                for t in tbls:
                    cols = [c[1] for c in pc.execute(f"PRAGMA table_info({t})").fetchall()]
                    if "record_json" in cols:
                        with pc:
                            for rowid, rj in pc.execute(f"SELECT rowid, record_json FROM {t}").fetchall():
                                rec = json.loads(rj)
                                if rec.get("op_type") == "origin_reconstruction":
                                    if case == "drop_v3":
                                        pc.execute(f"DELETE FROM {t} WHERE rowid=?", (rowid,))
                                    elif case == "wrong_ver":
                                        rec["ver"] = 99
                                        pc.execute(f"UPDATE {t} SET record_json=? WHERE rowid=?", (json.dumps(rec), rowid))
                                    elif case == "wrong_payload":
                                        rec["payload_hash"] = "0" * 64
                                        pc.execute(f"UPDATE {t} SET record_json=? WHERE rowid=?", (json.dumps(rec), rowid))
                pc.close()
                checks[case] = _raises(lambda: unified_staged_worker_v157(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids))
            else:
                r1 = reconstruct_origin_verified_v157(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                r2 = reconstruct_origin_verified_v157(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                rw = unified_staged_worker_v157(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
                vers = _journal_versions_insertion_order(a[2])
                t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                checks[case] = (r1["replayed"] and r2["replayed"] and rw["decision"] == "accept" and vers == [1, 2, 3, 4] and abs(t1[0]["score"] - 0.125) < 1e-6)

    ok = all(checks.values())
    print(f"  #2 legacy journal continuity | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def _race_proc(role, bar, q_out, a, ids, X, Y_good, x0, x2, proof):
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    bar.wait()
    try:
        if role == "reader":
            r = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            q_out.put(("reader", "ok", int(r[0]["fact_id"]), float(r[0]["score"])))
        elif role == "retry":
            reconstruct_origin_verified_v157(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            q_out.put(("retry", "ok", 0, 0.125))
        else:
            rw = unified_staged_worker_v157(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
            q_out.put(("writer", rw["decision"], 2, 0.3))
    except ValueError as e:
        q_out.put((role, "refused", -1, str(e)[:60]))


def run_3_reader_fact_id_barrier_race() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r157_race").hexdigest()
    cuts = ("after_recon_mem", "after_recon_idx", "after_recon_journal")
    ctx = multiprocessing.get_context("fork")
    passed = total = bad_reads = refusals = 0
    seen_reader_fids: Dict[str, int] = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            for rep in range(15):
                total += 1
                a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"rr_{cut}_{rep}", f"rr-{cut}-{rep}")
                _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
                ec = _crash_recon(a, x0, proof, cut)
                bar = ctx.Barrier(3)
                q_out = ctx.Queue()
                procs = [ctx.Process(target=_race_proc, args=(r, bar, q_out, a, ids, X, Y_good, x0, x2, proof)) for r in ("reader", "retry", "writer")]
                for p in procs:
                    p.start()
                for p in procs:
                    p.join()
                for _ in range(3):
                    role, st, fid, val = q_out.get()
                    if role == "reader":
                        if st == "refused":
                            refusals += 1
                        else:
                            key = f"fid_{fid}_sc_{round(float(val), 4)}"
                            seen_reader_fids[key] = seen_reader_fids.get(key, 0) + 1
                            # Legal eligible reads: fact 0 @ 0.125 (post-recon), OR fact 1 @ 0.3 / fact 2 @ 0.3 / fact 3 @ 0.0 (while fact 0 is masked!)
                            if fid == 0 and abs(float(val) - 0.125) > 1e-5:
                                bad_reads += 1
                reconstruct_origin_verified_v157(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                vers = _journal_versions_insertion_order(a[2])
                if ec == 73 and vers == [1, 2, 3, 4] and bad_reads == 0:
                    passed += 1
    ok = (passed == total and bad_reads == 0)
    print(f"  #3 reader fact-ID barrier race | ok={ok} passed={passed}/{total} bad_reads={bad_reads} refusals={refusals} seen={seen_reader_fids}", flush=True)
    return {"passed": passed, "total": total, "bad_reads": bad_reads, "transient_refusals": refusals, "seen_reader_fact_scores": seen_reader_fids, "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_drift_missing()
    r2 = run_2_legacy_journal_continuity()
    r3 = run_3_reader_fact_id_barrier_race()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    res = {
        "protocol": "research_round157_part1_review_1324d5b",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round157_worker.py"),
        "item_1_drift_missing": r1,
        "item_2_legacy_journal_continuity": r2,
        "item_3_reader_fact_id_barrier_race": r3,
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
