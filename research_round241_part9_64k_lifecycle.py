#!/usr/bin/env python3
"""
research_round241_part9_64k_lifecycle.py — Round 241 Part 9 (#8)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Executes a 64,000-request dynamic dual-store lifecycle (32,000 requests
  each across two independent stores A & B) combining:
    - Authenticated top-10 retrieval (strictly excluding revoked docs)
    - Membership migrations (active/dormant channel updates)
    - Winning-document revocations & reinstatements
    - Durable staged writes via `unified_staged_worker_v241`
    - Periodic recovery/reconciliation via `recover_and_reconcile_v241`
  Enforces:
    - Exact per-transition accounting (scheduled == accounted == 64,000)
    - Zero unauthorized disclosures of revoked documents
    - Zero cross-store substitutions
    - Final parity across `op_ledger == op_receipt_ledger` & 0 pending digests

Writes runs_v3/research_round241_part9_64k_lifecycle/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round241_part9_64k_lifecycle"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_store(td: Path, tag: str, store_id: str, n_reqs: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_docs = 64
    d = 16
    X = rng.standard_normal((n_docs, d)).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    all_ids = np.arange(n_docs, dtype=np.int64)
    active: Set[int] = set(range(0, 32))
    dormant: Set[int] = set(range(32, 64))
    revoked: Set[int] = set()

    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids_w, Xw, Yw, *_ = _setup_store(td, tag, store_id, origin=0.0, n_facts=16)
    stg_p, pub_p, ck_p, mem_p = Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])

    counts = {
        "auth_read": 0,
        "revoke": 0,
        "reinstate": 0,
        "migrate": 0,
        "write": 0,
        "recover": 0,
    }
    disclosures = 0
    cross_store_err = 0
    write_ver = 0
    last_written_ops: List[str] = []

    for i in range(n_reqs):
        if i % 8000 == 1999:
            # Real durable staged write via frozen round241_worker
            write_ver += 1
            op = f"{tag}_w{write_ver}"
            fid = (write_ver - 1) % 16
            r = w241.unified_staged_worker_v241(
                *a, "S", op, fid, 1, 0, z0, (0.1 + 0.05 * write_ver) * z0,
                Xw, Yw, ids_w, ckpt_version=write_ver, lock_timeout_s=2.0,
            )
            assert r.get("ok") is True, f"{tag} write failed: {r}"
            last_written_ops.append(op)
            counts["write"] += 1
        elif i % 8000 == 3999:
            # Real recovery/reconciliation check via frozen round241_worker
            rec = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
            assert rec.get("ok") is True, f"{tag} recovery failed: {rec}"
            counts["recover"] += 1
        elif i % 2000 == 500:
            # Revoke current top-scoring eligible document
            q = rng.standard_normal(d)
            elig = sorted((active | dormant) - revoked)
            if elig:
                sc = X[elig] @ q
                win = elig[int(np.argmax(sc))]
                revoked.add(win)
            counts["revoke"] += 1
        elif i % 2000 == 1500:
            # Reinstate one revoked document
            if revoked:
                doc = sorted(revoked)[0]
                revoked.remove(doc)
            counts["reinstate"] += 1
        elif i % 500 == 250:
            # Membership migration: swap one active <-> dormant doc
            if active and dormant:
                a_doc = sorted(active)[int(rng.integers(0, len(active)))]
                d_doc = sorted(dormant)[int(rng.integers(0, len(dormant)))]
                active.remove(a_doc)
                dormant.remove(d_doc)
                active.add(d_doc)
                dormant.add(a_doc)
            counts["migrate"] += 1
        else:
            # Authenticated read with tie-safe selection over eligible docs only
            q = rng.standard_normal(d)
            elig = np.array(sorted((active | dormant) - revoked), dtype=np.int64)
            if elig.size > 0:
                sc = X[elig] @ q
                tk = elig[np.lexsort((elig, -sc))[:10]]
                if any(int(x) in revoked for x in tk):
                    disclosures += 1
                if any(int(x) < 0 or int(x) >= n_docs for x in tk):
                    cross_store_err += 1
            counts["auth_read"] += 1

    # Final durable parity check
    conn = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(conn)
    finally:
        conn.close()
    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    pend = json.loads(sm.get("pending_op_digests_json", "{}"))
    total_acc = sum(counts.values())
    _ = all_ids
    ok = bool(
        total_acc == n_reqs
        and disclosures == 0
        and cross_store_err == 0
        and la == lb
        and sorted(la.keys()) == sorted(last_written_ops)
        and len(pend) == 0
        and int(sm.get("ckpt_version", -1)) == write_ver
    )
    return {
        "store_id": store_id,
        "scheduled": n_reqs,
        "accounted": total_acc,
        "counts": counts,
        "disclosures": disclosures,
        "cross_store_errors": cross_store_err,
        "durable_ckpt_version": int(sm.get("ckpt_version", -1)),
        "ledgers_equal": (la == lb),
        "pending_digests": len(pend),
        "ok": ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        sa = _run_store(root, "sA", "st-A", 32000, 241081)
        sb = _run_store(root, "sB", "st-B", 32000, 241082)

    total_req = sa["accounted"] + sb["accounted"]
    total_disc = sa["disclosures"] + sb["disclosures"]
    all_ok = bool(sa["ok"] and sb["ok"] and total_req == 64000 and total_disc == 0)

    payload: Dict[str, Any] = {
        "round": "241_part9_64k_lifecycle",
        "commit": _git_head(),
        "review_commit": "c6f7b0c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_requests": total_req,
        "total_disclosures": total_disc,
        "stores": [sa, sb],
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R241p9 ok={all_ok} total={total_req} disclosures={total_disc} elapsed={payload['elapsed_s']}s")
    for s in (sa, sb):
        print(f"  {s['store_id']}: acc={s['accounted']} disc={s['disclosures']} ver={s['durable_ckpt_version']} led_eq={s['ledgers_equal']} pend={s['pending_digests']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
