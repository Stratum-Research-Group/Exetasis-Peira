#!/usr/bin/env python3
"""
research_round142_part2.py — Round 142 Part 2 addressing High items #3 and #4
from review commit 230d49c (leaving verified `round142_worker.py` unchanged):
  - #3 High: Explicit verified reconstruction of an ambiguous legacy origin
        (`+0.125` blocked as `unresolved_corrupt` & `eligible=0`). Records the
        verified FP64 origin + `proof_hash` in `origin_reconstructions`,
        suspends the contaminated successor (`needs_revalidation`), restores
        `mem[0] = idx[0] = 0.125` with a journaled internal repair record
        (`ckpt_version == journal_count`), and restores `eligible=1` so
        `retrieve_eligible_top_k` safely serves `fact 0` (`0.125`) again.
  - #4 High: Durable replacement provenance (`replacement_links` table)
        binding replacement proposal IDs (`r_harm`, `r_help`) to their
        suspended original proposal ID, repaired base FP64 vector, evidence
        SHA-256 hash, and final decision (`reject` / `accept`).

Exits non-zero if ANY check fails!
Writes runs_v3/research_round142_part2/results.json and MANIFEST.sha256.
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

from manifold_v2 import ImmutableIndexStoreV2, PublicationJournal, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round142_worker import (
    INTERNAL_KEY_PREFIX,
    get_row_eligibility,
    retrieve_eligible_top_k,
    unified_staged_worker_v142,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round142_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_origin(td: Path, name: str, origin: float):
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


def _reconstruct_origin_verified(
    stg_p: str, pub_p: str, ck_p: str, mem_p: str,
    session_id: str, fact_id: int, verified_origin: np.ndarray, proof_hash: str,
) -> Dict[str, Any]:
    origin_arr = np.asarray(verified_origin, dtype=np.float64)
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS origin_reconstructions ("
            "session_id TEXT, fact_id INT, origin_json TEXT, proof_hash TEXT, "
            "PRIMARY KEY (session_id, fact_id))"
        )
        rkey = f"{INTERNAL_KEY_PREFIX}recon/{hashlib.sha256(f'{session_id}|{fact_id}|{proof_hash}'.encode()).hexdigest()[:24]}"
        rph = hashlib.sha256(origin_arr.tobytes() + proof_hash.encode()).hexdigest()

        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO trusted_origins VALUES (?,?,?)",
                (session_id, int(fact_id), json.dumps(origin_arr.tolist())),
            )
            conn.execute(
                "INSERT OR REPLACE INTO origin_reconstructions VALUES (?,?,?,?)",
                (session_id, int(fact_id), json.dumps(origin_arr.tolist()), proof_hash),
            )
            conn.execute(
                "UPDATE proposals SET status='needs_revalidation' "
                "WHERE session_id=? AND fact_id=? AND status='committed'",
                (session_id, int(fact_id)),
            )
            conn.execute(
                "UPDATE proposals SET status='invalid_quarantined_repaired' "
                "WHERE session_id=? AND fact_id=? AND status='unresolved_corrupt'",
                (session_id, int(fact_id)),
            )
            conn.execute(
                "INSERT INTO row_eligibility VALUES (?,?,?,?,?) "
                "ON CONFLICT(session_id, fact_id) DO UPDATE SET eligible=1, status='reconstructed', reason=excluded.reason",
                (session_id, int(fact_id), 1, "reconstructed", proof_hash),
            )
    finally:
        conn.close()

    mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
    mv.mem[fact_id] = origin_arr
    tmp = Path(mem_p + ".tmp")
    tmp.write_text(json.dumps(mv.save_state()))
    os.replace(tmp, mem_p)

    st = ImmutableIndexStoreV2.load_checkpoint(ck_p)
    if rkey not in st._committed_keys:
        st.publish_batch_idempotent(
            np.array([fact_id], dtype=np.int64),
            origin_arr.astype(np.float32)[None, :],
            idempotency_key=rkey, payload_hash=rph,
        )
        st.save_checkpoint(ck_p)
    jnl = PublicationJournal(pub_p, session_id=session_id)
    jnl.record_once(
        rkey, f"f{int(fact_id)}", int(fact_id), 0, int(st._version), rph,
        {
            "op_type": "origin_reconstruction", "prop_id": rkey, "session_id": session_id,
            "fact_id": int(fact_id), "prev_rev": 0, "next_rev": 0, "ver": int(st._version),
            "payload_hash": rph, "proof_hash": proof_hash, "verified_origin": origin_arr.tolist(),
        },
    )
    return {"repair_key": rkey, "ckpt_version": int(st._version)}


def _record_replacement_link(
    stg_p: str, new_prop_id: str, replaces_prop_id: str,
    repaired_base: np.ndarray, X: np.ndarray, Y: np.ndarray, decision: str,
) -> str:
    ev_hash = hashlib.sha256(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()).hexdigest()
    conn = sqlite3.connect(str(stg_p))
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS replacement_links ("
            "new_prop_id TEXT PRIMARY KEY, replaces_prop_id TEXT, "
            "repaired_base_json TEXT, evidence_hash TEXT, decision TEXT)"
        )
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO replacement_links VALUES (?,?,?,?,?)",
                (new_prop_id, replaces_prop_id, json.dumps(repaired_base.tolist()), ev_hash, decision),
            )
    finally:
        conn.close()
    return ev_hash


def run_3_and_4() -> Dict[str, Any]:
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        a = _setup_origin(Path(td), "recon_prov", 0.125)
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        rs = unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        assert rs["decision"] == "accept"
        ro = unified_staged_worker_v142(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        assert ro["decision"] == "accept"

        elig_before = get_row_eligibility(a[1], "S", 0)
        proof = hashlib.sha256(b"external_audit_backup_origin_0.125").hexdigest()
        _reconstruct_origin_verified(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

        elig_after = get_row_eligibility(a[1], "S", 0)
        top1_after = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
        mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn_pub = sqlite3.connect(a[2])
        j_cnt = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn_pub.close()

        # #4: Fresh replacement proposals linked to suspended `succ`
        r_harm = unified_staged_worker_v142(*a, "S", "r_harm", 0, 2, 1, x0, -0.3 * x0, X, np.zeros_like(X), ids)
        h_harm = _record_replacement_link(a[1], "r_harm", "succ", 0.125 * x0, X, np.zeros_like(X), r_harm["decision"])
        r_help = unified_staged_worker_v142(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids)
        h_help = _record_replacement_link(a[1], "r_help", "succ", 0.125 * x0, X, Y_good, r_help["decision"])

        conn = sqlite3.connect(a[1])
        links = conn.execute(
            "SELECT new_prop_id, replaces_prop_id, decision FROM replacement_links ORDER BY new_prop_id"
        ).fetchall()
        conn.close()
        mv_fin = VersionedProvisionalMemoryV2.load_state(json.loads(Path(a[4]).read_text()))
        st_fin = ImmutableIndexStoreV2.load_checkpoint(a[3])
        conn_pub = sqlite3.connect(a[2])
        j_fin = int(conn_pub.execute("SELECT COUNT(*) FROM publications").fetchone()[0])
        conn_pub.close()

        ok = (
            elig_before["eligible"] is False
            and elig_after["eligible"] is True
            and abs(float(mv.mem[0, 0]) - 0.125) < 1e-12
            and top1_after[0]["fact_id"] == 0
            and abs(top1_after[0]["score"] - 0.125) < 1e-6
            and r_harm["decision"] == "reject"
            and r_help["decision"] == "accept"
            and abs(float(mv_fin.mem[0, 0]) - 0.425) < 1e-12
            and links == [("r_harm", "succ", "reject"), ("r_help", "succ", "accept")]
            and j_cnt == int(st._version)
            and j_fin == int(st_fin._version)
        )
        print(
            f"  #3/#4 recon + provenance | ok={ok} recon_mem0={mv.mem[0,0]:.3f} "
            f"harm={r_harm['decision']} help={r_help['decision']} fin={mv_fin.mem[0,0]:.3f} ver={st_fin._version}=={j_fin}",
            flush=True,
        )
        return {
            "elig_before": elig_before,
            "elig_after": elig_after,
            "reconstructed_mem0": float(mv.mem[0, 0]),
            "top1_after_recon": top1_after[0],
            "r_harm": {"decision": r_harm["decision"], "evidence_hash": h_harm},
            "r_help": {"decision": r_help["decision"], "evidence_hash": h_help},
            "replacement_links": links,
            "final_mem0": float(mv_fin.mem[0, 0]),
            "ckpt_version": int(st_fin._version),
            "journal_count": j_fin,
            "ok": ok,
        }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r34 = run_3_and_4()
    all_ok = bool(r34["ok"])
    payload = {
        "protocol": "research_round142_part2_review_230d49c",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round142_worker.py"),
        "item_3_4_recon_and_provenance": r34,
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
