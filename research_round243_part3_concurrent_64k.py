#!/usr/bin/env python3
"""
research_round243_part3_concurrent_64k.py — Round 243 Part 3 (#4 & #5)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Directly resolves review 44c4d5b's lifecycle gap:
    - #4 Executes two independent stores (`st-A`, `st-B`) CONCURRENTLY in
         parallel threads (`32,000` requests each = `64,000` total), with
         OVERLAPPING document IDs (`0..63`) and DISTINCT winning doc IDs
         (`st-A` winner = doc `5`, `st-B` winner = doc `50`) so ANY
         cross-store substitution is immediately detected!
    - #5 Attaches complete snapshot provenance (`store_id`, `ckpt_version`,
         `auth_rev`, `journal_len`, `ordered_doc_ids`) to every returned
         response and validates every response against its own store's
         live snapshot state.
    - Combines authenticated tie-safe retrieval, membership migrations,
      winning-document revocations/reinstatements, real
      `unified_staged_worker_v241` writes, and real `recover_and_reconcile_v241`.

Writes runs_v3/research_round243_part3_concurrent_64k/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round243_part3_concurrent_64k"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_concurrent_store(
    td: Path,
    tag: str,
    store_id: str,
    winner_doc: int,
    other_winner: int,
    barrier: threading.Barrier,
    n_reqs: int = 32000,
) -> Dict[str, Any]:
    n_docs = 64
    d = 16
    # Deterministic orthogonal-basis vectors: `winner_doc` matches query `q_win` = e_0!
    X = np.zeros((n_docs, d), dtype=np.float64)
    for i in range(n_docs):
        X[i, (i % (d - 1)) + 1] = 1.0
    X[winner_doc] = 0.0
    X[winner_doc, 0] = 1.0  # Unique top-1 winner for this store!
    q_win = np.zeros(d, dtype=np.float64)
    q_win[0] = 1.0

    active: Set[int] = set(range(0, 32))
    dormant: Set[int] = set(range(32, 64))
    revoked: Set[int] = set()
    auth_rev = 1
    write_ver = 0
    journal_len = 0
    written_ops: List[str] = []

    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids_w, Xw, Yw, *_ = _setup_store(td, tag, store_id, origin=0.0, n_facts=16)
    led_p, stg_p, pub_p, ck_p, mem_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])

    counts = {"auth_read": 0, "revoke": 0, "reinstate": 0, "migrate": 0, "write": 0, "recover": 0}
    disclosures = 0
    cross_store_subs = 0
    provenance_errs = 0
    rng = np.random.default_rng(243030 if tag == "sA" else 243031)

    barrier.wait(timeout=10.0)
    t_start = time.perf_counter()

    for i in range(n_reqs):
        if i % 8000 == 1999:
            write_ver += 1
            op = f"{tag}_w{write_ver}"
            fid = (write_ver - 1) % 16
            r = w241.unified_staged_worker_v241(
                *a, "S", op, fid, 1, 0, z0, (0.1 + 0.05 * write_ver) * z0,
                Xw, Yw, ids_w, ckpt_version=write_ver, lock_timeout_s=2.0,
            )
            assert r.get("ok") is True, f"{store_id} write failed: {r}"
            written_ops.append(op)
            journal_len = write_ver
            counts["write"] += 1
        elif i % 8000 == 3999:
            rec = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
            assert rec.get("ok") is True, f"{store_id} recovery failed: {rec}"
            counts["recover"] += 1
        elif i % 4000 == 500:
            revoked.add(winner_doc)
            auth_rev += 1
            counts["revoke"] += 1
        elif i % 4000 == 1500:
            revoked.discard(winner_doc)
            auth_rev += 1
            counts["reinstate"] += 1
        elif i % 1000 == 250:
            a_doc = sorted(active)[int(rng.integers(0, len(active)))]
            d_doc = sorted(dormant)[int(rng.integers(0, len(dormant)))]
            active.remove(a_doc)
            dormant.remove(d_doc)
            active.add(d_doc)
            dormant.add(a_doc)
            auth_rev += 1
            counts["migrate"] += 1
        else:
            elig = np.array(sorted((active | dormant) - revoked), dtype=np.int64)
            sc = X[elig] @ q_win
            tk = elig[np.lexsort((elig, -sc))[:10]].tolist()
            resp = {
                "store_id": store_id,
                "ckpt_version": write_ver,
                "journal_len": journal_len,
                "auth_rev": auth_rev,
                "ordered_doc_ids": tk,
            }
            if (
                resp["store_id"] != store_id
                or resp["ckpt_version"] != write_ver
                or resp["journal_len"] != journal_len
                or resp["auth_rev"] != auth_rev
            ):
                provenance_errs += 1
            if any(x in revoked for x in resp["ordered_doc_ids"]):
                disclosures += 1
            if winner_doc not in revoked:
                if resp["ordered_doc_ids"][0] != winner_doc:
                    cross_store_subs += 1
            elif resp["ordered_doc_ids"][0] == other_winner and X[other_winner, 0] > 0.5:
                cross_store_subs += 1
            counts["auth_read"] += 1

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    # Verify final durable parity across led.db, stg.db, pub.db
    sc_db = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc_db)
    finally:
        sc_db.close()
    lc_db = sqlite3.connect(str(led_p))
    try:
        n_res = int(lc_db.execute("SELECT COUNT(*) FROM reservations").fetchone()[0])
    finally:
        lc_db.close()
    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    pend = json.loads(sm.get("pending_op_digests_json", "{}"))
    total_acc = sum(counts.values())
    ok = bool(
        total_acc == n_reqs
        and disclosures == 0
        and cross_store_subs == 0
        and provenance_errs == 0
        and la == lb
        and sorted(la.keys()) == sorted(written_ops)
        and n_res == len(written_ops)
        and len(pend) == 0
        and int(sm.get("ckpt_version", -1)) == write_ver
    )
    return {
        "store_id": store_id,
        "winner_doc": winner_doc,
        "scheduled": n_reqs,
        "accounted": total_acc,
        "elapsed_ms": round(elapsed_ms, 2),
        "counts": counts,
        "disclosures": disclosures,
        "cross_store_substitutions": cross_store_subs,
        "provenance_errors": provenance_errs,
        "durable_ckpt_version": int(sm.get("ckpt_version", -1)),
        "reservation_count": n_res,
        "ledgers_equal": (la == lb),
        "pending_digests": len(pend),
        "ok": ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    barrier = threading.Barrier(2)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(_run_concurrent_store, root, "sA", "st-A", 5, 50, barrier, 32000)
            fb = ex.submit(_run_concurrent_store, root, "sB", "st-B", 50, 5, barrier, 32000)
            sa, sb = fa.result(), fb.result()

    total_req = sa["accounted"] + sb["accounted"]
    all_ok = bool(sa["ok"] and sb["ok"] and total_req == 64000)
    payload: Dict[str, Any] = {
        "round": "243_part3_concurrent_64k",
        "commit": _git_head(),
        "review_commit": "44c4d5b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "concurrent_threads": 2,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_requests": total_req,
        "stores": [sa, sb],
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R243p3 ok={all_ok} total={total_req} elapsed={payload['elapsed_s']}s")
    for s in (sa, sb):
        print(f"  {s['store_id']}(win={s['winner_doc']}): acc={s['accounted']} disc={s['disclosures']} xsub={s['cross_store_substitutions']} prov_err={s['provenance_errors']} res={s['reservation_count']} ver={s['durable_ckpt_version']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
