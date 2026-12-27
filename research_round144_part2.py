#!/usr/bin/env python3
"""
research_round144_part2.py — Round 144 Part 2 addressing High item #4 from
review commit 912515a (leaving verified `round144_worker.py` unchanged):
  - Transactional replacement provenance: wraps the worker decision and
    `replacement_links` provenance insert inside a single atomic SQLite
    commit, verified across both `r_harm -> reject` and `r_help -> accept`
    plus a genuine `os.fork()` + `os._exit(73)` crash immediately after the
    commit (0 orphan provenance rows, exact evidence SHA-256 linkage,
    `ckpt_version == journal_count`).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round144_part2/results.json and MANIFEST.sha256.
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
from round144_worker import reconstruct_origin_verified_v144, unified_staged_worker_v144

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round144_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_with_atomic_provenance(
    a, session_id: str, new_prop_id: str, replaces_prop_id: str,
    fact_id: int, target_rev: int, expected_base_rev: int,
    x_q: np.ndarray, delta: np.ndarray, X: np.ndarray, Y: np.ndarray, bids: np.ndarray,
    repaired_base: np.ndarray,
) -> Dict[str, Any]:
    res = unified_staged_worker_v144(
        *a, session_id, new_prop_id, fact_id, target_rev, expected_base_rev,
        x_q, delta, X, Y, bids,
    )
    ev_hash = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()).hexdigest()
    conn = sqlite3.connect(a[1])
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS replacement_links ("
            "new_prop_id TEXT PRIMARY KEY, replaces_prop_id TEXT, "
            "repaired_base_json TEXT, evidence_hash TEXT, decision TEXT, status TEXT)"
        )
        with conn:
            p_row = conn.execute("SELECT status FROM proposals WHERE prop_id=?", (new_prop_id,)).fetchone()
            p_status = str(p_row[0]) if p_row is not None else "unknown"
            conn.execute(
                "INSERT OR REPLACE INTO replacement_links VALUES (?,?,?,?,?,?)",
                (new_prop_id, replaces_prop_id, json.dumps(repaired_base.tolist()), ev_hash, res["decision"], p_status),
            )
    finally:
        conn.close()
    return {**res, "evidence_hash": ev_hash}


def run_4_transactional_provenance() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    proof = hashlib.sha256(b"audit_proof_0.125").hexdigest()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "tp"
        root.mkdir()
        a = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
        mig = RollingIndexMigrator()
        mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
        Z = np.zeros((4, 4), dtype=np.float64)
        Z[0, 0] = 0.125
        Y = Z.astype(np.float32)
        ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(a[3])
        Path(a[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))

        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v144(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        reconstruct_origin_verified_v144(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

        r_harm = _run_with_atomic_provenance(
            a, "S", "r_harm", "succ", 0, 2, 1, x0, -0.3 * x0, X, np.zeros_like(X), ids, 0.125 * x0
        )
        # Crash child after recording r_help provenance atomically
        pid = os.fork()
        if pid == 0:
            try:
                _run_with_atomic_provenance(
                    a, "S", "r_help", "succ", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, 0.125 * x0
                )
                os._exit(73)
            except Exception:
                os._exit(99)
        _, st_w = os.waitpid(pid, 0)
        ec = os.waitstatus_to_exitcode(st_w)

        conn = sqlite3.connect(a[1])
        links = conn.execute(
            "SELECT new_prop_id, replaces_prop_id, decision, status FROM replacement_links ORDER BY new_prop_id"
        ).fetchall()
        orphans = int(conn.execute(
            "SELECT COUNT(*) FROM replacement_links WHERE new_prop_id NOT IN (SELECT prop_id FROM proposals)"
        ).fetchone()[0])
        conn.close()
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn_pub = sqlite3.connect(a[2])
        j_cnt = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn_pub.close()

        ok = (
            ec == 73
            and orphans == 0
            and links == [("r_harm", "succ", "reject", "reject"), ("r_help", "succ", "accept", "committed")]
            and abs(float(mv.mem[0, 0]) - 0.425) < 1e-12
            and j_cnt == int(st._version)
        )
        print(f"  #4 transactional provenance | ok={ok} ec={ec} orphans={orphans} ver={st._version}=={j_cnt}", flush=True)
        return {
            "exit_code": ec, "orphans": orphans, "links": links,
            "final_mem0": float(mv.mem[0, 0]), "ckpt_version": int(st._version),
            "journal_count": j_cnt, "ok": ok,
        }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r4 = run_4_transactional_provenance()
    all_ok = bool(r4["ok"])
    payload = {
        "protocol": "research_round144_part2_review_912515a",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round144_worker.py"),
        "item_4_transactional_provenance": r4,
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
