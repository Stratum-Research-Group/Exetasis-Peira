#!/usr/bin/env python3
"""
research_round145.py — Round 145 addressing Critical items #1-#3 from review
commit 8cd126e:
  - #1 Critical: Rollback prevention when a DIFFERENT `proof_hash` is supplied
        for an already-reconstructed and advanced fact (0.125 -> 0.425).
        Original proof replay returns `replayed=True` preserving 0.425;
        different proof raises `ValueError` preserving mem=0.425, idx=0.425.
  - #2 Critical: Checkpoint & eligibility metadata identity via shared
        `store_id` in `stg.db:store_meta` and `<ck_p>.meta.json`. Rejects:
        empty DB, swapped DB from another store, and missing sidecar.
  - #3 Critical: Immutable transactional replacement provenance: conflicting
        overwrite of an existing `replacement_links` row raises `ValueError`
        while identical retry is idempotent.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round145/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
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
from round145_worker import (
    bind_store_identity,
    reconstruct_origin_verified_v145,
    record_replacement_link_immutable,
    retrieve_eligible_top_k,
    unified_staged_worker_v145,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round145"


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
    unified_staged_worker_v145(*paths, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
    return paths, ids, X, Y_good, x0


def run_1_new_proof_rollback_blocked() -> Dict[str, Any]:
    proof_a = hashlib.sha256(b"audit_proof_A_0.125").hexdigest()
    proof_b = hashlib.sha256(b"audit_proof_B_DIFFERENT_0.125").hexdigest()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y_good, x0 = _setup_damaged(Path(td), "rb", "store-rb-1")
        reconstruct_origin_verified_v145(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_a)
        adv = unified_staged_worker_v145(*a, "S", "adv", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
        assert adv["decision"] == "accept"
        r_same = reconstruct_origin_verified_v145(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_a)
        blocked_diff = False
        try:
            reconstruct_origin_verified_v145(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof_b)
        except ValueError as e:
            blocked_diff = "already reconstructed" in str(e).lower()
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        ok = (
            r_same["replayed"] is True
            and blocked_diff
            and abs(float(mv.mem[0, 0]) - 0.425) < 1e-12
            and abs(float(st._Y[0, 0]) - float(np.float32(0.425))) < 1e-7
        )
        print(f"  #1 new-proof rollback blocked | ok={ok} same_replayed={r_same['replayed']} diff_blocked={blocked_diff} mem0={mv.mem[0,0]:.3f}", flush=True)
        return {
            "same_proof_replayed": r_same["replayed"],
            "different_proof_blocked": blocked_diff,
            "mem0": float(mv.mem[0, 0]),
            "idx0": float(st._Y[0, 0]),
            "ok": ok,
        }


def run_2_swapped_and_empty_db_rejected() -> Dict[str, Any]:
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        a, *_ = _setup_damaged(tdir, "storeA", "store-A")
        b, *_ = _setup_damaged(tdir, "storeB", "store-B")
        empty_db = tdir / "empty.db"
        sqlite3.connect(str(empty_db)).close()

        empty_rej = swapped_rej = missing_sidecar_rej = False
        try:
            retrieve_eligible_top_k(a[3], str(empty_db), "S", q0, k=1)
        except ValueError:
            empty_rej = True
        try:
            retrieve_eligible_top_k(a[3], b[1], "S", q0, k=1)
        except ValueError:
            swapped_rej = True
        Path(a[3] + ".meta.json").unlink()
        try:
            retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
        except ValueError:
            missing_sidecar_rej = True

        ok = (empty_rej and swapped_rej and missing_sidecar_rej)
        print(f"  #2 swapped/empty DB rejected | ok={ok} empty={empty_rej} swapped={swapped_rej} no_sidecar={missing_sidecar_rej}", flush=True)
        return {
            "empty_db_rejected": empty_rej,
            "swapped_db_rejected": swapped_rej,
            "missing_sidecar_rejected": missing_sidecar_rej,
            "ok": ok,
        }


def run_3_immutable_provenance() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        stg_p = str(Path(td) / "prov.db")
        base = np.array([0.125, 0.0, 0.0, 0.0], dtype=np.float64)
        ev1 = hashlib.sha256(b"evidence_1").hexdigest()
        ev2 = hashlib.sha256(b"evidence_2").hexdigest()
        record_replacement_link_immutable(stg_p, "r_help", "succ", base, ev1, "accept", "committed")
        # Identical retry is idempotent
        record_replacement_link_immutable(stg_p, "r_help", "succ", base, ev1, "accept", "committed")
        # Conflicting overwrite MUST raise ValueError
        conflict_rej = False
        try:
            record_replacement_link_immutable(stg_p, "r_help", "succ", base, ev2, "reject", "reject")
        except ValueError:
            conflict_rej = True
        conn = sqlite3.connect(stg_p)
        row = conn.execute("SELECT replaces_prop_id, evidence_hash, decision FROM replacement_links WHERE new_prop_id='r_help'").fetchone()
        conn.close()
        ok = (conflict_rej and row == ("succ", ev1, "accept"))
        print(f"  #3 immutable provenance | ok={ok} conflict_rejected={conflict_rej} kept_decision={row[2]}", flush=True)
        return {"conflict_rejected": conflict_rej, "kept_row": list(row), "ok": ok}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_new_proof_rollback_blocked()
    r2 = run_2_swapped_and_empty_db_rejected()
    r3 = run_3_immutable_provenance()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    payload = {
        "protocol": "research_round145_review_8cd126e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round145_worker.py"),
        "item_1_new_proof_rollback_blocked": r1,
        "item_2_swapped_and_empty_db_rejected": r2,
        "item_3_immutable_provenance": r3,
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
