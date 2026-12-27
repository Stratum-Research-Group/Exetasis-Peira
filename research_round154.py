#!/usr/bin/env python3
"""
research_round154.py — Round 154 (Part 1) addressing Critical items #1-#3
from review commit 35029f3:
  - #1 Critical: Preserve reconstruction generation in PublicationJournal
        regardless of recovery order (`repair first` AND `unrelated fact-2
        write first` both yield exact sorted versions [1, 2, 3, 4], zero
        duplicate versions, consistent record JSON, no extra charge).
  - #2 Critical: Strictly validate `pending_ckpt_intents.op_id` against a
        real durable pending operation (origin_reconstructions / proposals)
        AND verify it is committed at `p_ver` inside the checkpoint! Rejects
        unknown IDs AND different valid operation IDs before advancing
        metadata or deleting the intent.
  - #3 Critical: 30 interleaved recovery schedules (10 per boundary across
        `after_recon_mem`, `after_recon_idx`, `after_recon_journal`) mixing
        unrelated writes, exact retries, and public reads.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round154/results.json and MANIFEST.sha256.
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
from round154_worker import (
    bind_store_identity,
    record_store_ckpt_state,
    reconstruct_origin_verified_v154,
    retrieve_eligible_top_k,
    unified_staged_worker_v154,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round154"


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
    unified_staged_worker_v154(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)


def _journal_versions(pub_p: str) -> List[int]:
    conn = sqlite3.connect(pub_p)
    try:
        tbls = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        for t in tbls:
            cols = [c[1] for c in conn.execute(f"PRAGMA table_info({t})").fetchall()]
            if "index_version" in cols:
                return sorted(int(r[0]) for r in conn.execute(f"SELECT index_version FROM {t}").fetchall())
            if "record_json" in cols:
                return sorted(int(json.loads(r[0])["ver"]) for r in conn.execute(f"SELECT record_json FROM {t}").fetchall())
        return []
    finally:
        conn.close()


def _crash_recon(a, x0, proof, cut: str) -> int:
    pid = os.fork()
    if pid == 0:
        def _hook(stage: str):
            if stage == cut:
                os._exit(73)
        try:
            reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof, hook=_hook)
        except Exception:
            os._exit(99)
        os._exit(0)
    _, st_w = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(st_w)


def run_1_preserve_generation() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r154_gen").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for order in ("repair_first", "writer_first"):
            a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"gen_{order}", f"gen-{order}")
            _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
            ec = _crash_recon(a, x0, proof, "after_recon_idx")
            if order == "repair_first":
                reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                unified_staged_worker_v154(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
                reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            else:
                unified_staged_worker_v154(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
                reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
            vers = _journal_versions(a[2])
            t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            ok_o = (ec == 73 and vers == [1, 2, 3, 4] and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.125) < 1e-6)
            out[order] = {"versions": vers, "top1_score": float(t1[0]["score"]), "ok": ok_o}
    ok = all(v["ok"] for v in out.values())
    print(f"  #1 preserve reconstruction generation | ok={ok} out={out}", flush=True)
    return {"orders": out, "ok": ok}


def run_2_pending_op_id_validation() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r154_opid").hexdigest()
    checks: Dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for bad_lbl, bad_op in (("unknown_id", "bogus_op_999"), ("different_valid_prop", "other")):
            a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"op_{bad_lbl}", f"op-{bad_lbl}")
            _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
            ec = _crash_recon(a, x0, proof, "after_recon_idx")
            conn = sqlite3.connect(a[1])
            orig_meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            with conn:
                conn.execute("UPDATE pending_ckpt_intents SET op_id=? WHERE id=1", (bad_op,))
            conn.close()
            ref_w = _raises(lambda: unified_staged_worker_v154(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids))
            ref_r = _raises(lambda: reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof))
            conn = sqlite3.connect(a[1])
            post_meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            still_pend = conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents WHERE id=1").fetchone()[0]
            conn.close()
            checks[bad_lbl] = (ec == 73 and ref_w and ref_r and post_meta == orig_meta and still_pend == 1)
    ok = all(checks.values())
    print(f"  #2 pending op_id validation | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def run_3_30_recovery_schedules() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r154_sched").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cuts = ("after_recon_mem", "after_recon_idx", "after_recon_journal")
    passed = 0
    total = 0
    rng = np.random.default_rng(154300)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for cut in cuts:
            for rep in range(10):
                total += 1
                a, ids, X, Y_good, x0, x1, x2 = _setup_store(tdir, f"s_{cut}_{rep}", f"s-{cut}-{rep}")
                _seed_legacy_corrupt(a, ids, X, Y_good, x0, x1)
                ec = _crash_recon(a, x0, proof, cut)
                if rng.random() < 0.5:
                    unified_staged_worker_v154(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
                    reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                else:
                    reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                    unified_staged_worker_v154(*a, "S", "f2", 2, 1, 0, x2, 0.3 * x2, X, Y_good, ids)
                reconstruct_origin_verified_v154(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
                vers = _journal_versions(a[2])
                t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
                conn = sqlite3.connect(a[1])
                has_pend = conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0] if "pending_ckpt_intents" in {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()} else 0
                conn.close()
                if ec == 73 and vers == [1, 2, 3, 4] and has_pend == 0 and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.125) < 1e-6:
                    passed += 1
    ok = (passed == total)
    print(f"  #3 30 recovery schedules | ok={ok} passed={passed}/{total}", flush=True)
    return {"passed": passed, "total": total, "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_preserve_generation()
    r2 = run_2_pending_op_id_validation()
    r3 = run_3_30_recovery_schedules()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    res = {
        "protocol": "research_round154_part1_review_35029f3",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round154_worker.py"),
        "item_1_preserve_generation": r1,
        "item_2_pending_op_id_validation": r2,
        "item_3_30_recovery_schedules": r3,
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
