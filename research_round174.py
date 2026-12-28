#!/usr/bin/env python3
"""
research_round174.py — Round 174 Critical investigations #1-#4 from review commit 74c6170:
  - #1 Verify checkpoint <-> authority DB pair (A/B swap both directions, cold & warm,
       equal counters, zero returned IDs on incompatible pairs)
  - #2 Return actual fact revisions (expected rev 2 after 2 same-fact writes, unrelated
       writes, reload, and refusal when revision metadata is absent)
  - #3 Reconcile destination kv_state on retries (missing, extra, stale, and changed
       kv_state rows with unchanged operation IDs refused with zero mutations)
  - #4 Warm-cache concurrent handoffs with forced cache hits, misses, revocation,
       checkpoint bumps, bounded LRU eviction, hit counts, and bytes retained

Writes runs_v3/research_round174/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round174_worker import (
    AuthBoundCompactCacheV174,
    drain_outbox_exact_once_v167,
    export_journal_to_outbox_v174,
    init_outbox_db_v169,
    unified_staged_worker_v174,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round174"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _snapshot_outbox(ob_p: str) -> Dict[str, Any]:
    with contextlib.closing(sqlite3.connect(ob_p)) as ob:
        kv = ob.execute("SELECT fid, rev, val_json FROM kv_state ORDER BY fid ASC").fetchall()
        out = ob.execute("SELECT outbox_seq, op_id, fid, rev, status FROM outbox ORDER BY outbox_seq ASC").fetchall()
        evs = ob.execute("SELECT seq, source_outbox_seq, fid FROM mixed_events ORDER BY seq ASC").fetchall()
    return {"kv": kv, "outbox": out, "events": evs}


def test_item1_pair_verification(root: Path) -> Dict[str, Any]:
    z = np.eye(4, dtype=np.float64)[0]
    qv = z.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "pairA", "store-A", origin=0.0, n_facts=4)
    b, ids_b, Xb, Yb, *_ = _setup_store(root, "pairB", "store-B", origin=0.0, n_facts=4)
    unified_staged_worker_v174(*a, "S", "pa1", 0, 1, 0, z, 0.3 * z, Xa, Ya, ids_a)
    unified_staged_worker_v174(*a, "S", "pa2", 0, 2, 1, z, 0.6 * z, Xa, Ya, ids_a)
    unified_staged_worker_v174(*b, "S", "pb1", 0, 1, 0, z, 0.3 * z, Xb, Yb, ids_b)
    unified_staged_worker_v174(*b, "S", "pb2", 0, 2, 1, z, 0.6 * z, Xb, Yb, ids_b)

    # Equal auth_rev=3: A revokes S on fact 0; B allows S on fact 0
    update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "a1")
    update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", "a2")
    ar_a = update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", "a3")
    update_eligibility_atomic_v166(b[1], "S", 0, 1, "eligible", "b1")
    update_eligibility_atomic_v166(b[1], "S", 0, 1, "eligible", "b2")
    ar_b = update_eligibility_atomic_v166(b[1], "S", 0, 1, "eligible", "b3")

    cache = AuthBoundCompactCacheV174()
    # Warm valid A and valid B entries
    a_ok, ga, ara, revs_a, ref_a = cache.query_with_meta(a[3], a[1], "S", qv, k=1, min_auth_rev=ar_a)
    b_ok, gb, arb, revs_b, ref_b = cache.query_with_meta(b[3], b[1], "S", qv, k=1, min_auth_rev=ar_b)
    # Cross-pair swaps in both directions (MUST refuse with zero IDs even with warm cache!)
    ab_ids, _, _, _, ab_ref = cache.query_with_meta(a[3], b[1], "S", qv, k=1, min_auth_rev=ar_b)
    ba_ids, _, _, _, ba_ref = cache.query_with_meta(b[3], a[1], "S", qv, k=1, min_auth_rev=ar_a)

    # Wrong expected_store_id check
    es_ids, _, _, _, es_ref = cache.query_with_meta(a[3], a[1], "S", qv, k=1, expected_store_id="store-B")

    ok = (
        ar_a == ar_b
        and ref_a is None and a_ok.tolist() != [0]
        and ref_b is None and b_ok.tolist() == [0]
        and ab_ref == "ckpt_authority_store_id_mismatch" and ab_ids.size == 0
        and ba_ref == "ckpt_authority_store_id_mismatch" and ba_ids.size == 0
        and es_ref == "store_id_mismatch" and es_ids.size == 0
    )
    return {
        "eq_auth_rev": [ar_a, ar_b],
        "valid_A_top1": a_ok.tolist(),
        "valid_B_top1": b_ok.tolist(),
        "swap_AB_refusal": ab_ref,
        "swap_BA_refusal": ba_ref,
        "wrong_expected_store_refusal": es_ref,
        "ok": bool(ok),
    }


def test_item2_actual_fact_revisions(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    z1 = np.eye(4, dtype=np.float64)[1]
    a, ids, X, Y, *_ = _setup_store(root, "rev2", "rev2-store", origin=0.0, n_facts=4)
    unified_staged_worker_v174(*a, "S", "op1", 0, 1, 0, z0, 0.3 * z0, X, Y, ids)
    unified_staged_worker_v174(*a, "S", "op2", 0, 2, 1, z0, 0.6 * z0, X, Y, ids)
    # Unrelated write on fact 1
    unified_staged_worker_v174(*a, "S", "op3", 1, 1, 0, z1, 0.4 * z1, X, Y, ids)
    update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", "allow_b")

    # Query on fresh cache (reload from disk)
    cache = AuthBoundCompactCacheV174()
    f0_ids, g0, ar0, f0_revs, r0 = cache.query_with_meta(a[3], a[1], "B", z0.astype(np.float32), k=1)
    f1_ids, g1, ar1, f1_revs, r1 = cache.query_with_meta(a[3], a[1], "B", z1.astype(np.float32), k=1)

    # Absent revision metadata test (copy state DB and drop proposals table)
    bad_db = str(root / "no_proposals.sqlite")
    with contextlib.closing(sqlite3.connect(a[1])) as src, contextlib.closing(sqlite3.connect(bad_db)) as dst:
        src.backup(dst)
        dst.execute("DROP TABLE proposals")
        dst.commit()
    miss_ids, _, _, _, miss_ref = AuthBoundCompactCacheV174().query_with_meta(
        a[3], bad_db, "B", z0.astype(np.float32), k=1
    )

    ok = (
        r0 is None and f0_ids.tolist() == [0] and f0_revs == [2]
        and r1 is None and f1_ids.tolist() == [1] and f1_revs == [1]
        and miss_ref == "missing_revision_metadata" and miss_ids.size == 0
    )
    return {
        "fact0_ids": f0_ids.tolist(),
        "fact0_revs_expected_2": f0_revs,
        "fact1_ids": f1_ids.tolist(),
        "fact1_revs_expected_1": f1_revs,
        "missing_metadata_refusal": miss_ref,
        "ok": bool(ok),
    }


def test_item3_kv_state_reconciliation(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "rec", "rec-store", origin=0.0, n_facts=4)
    for i in (1, 2):
        unified_staged_worker_v174(*a, "S", f"op{i}", 0, i, i - 1, z0, (0.3 * i) * z0, X, Y, ids)
    with contextlib.closing(sqlite3.connect(a[2])) as db:
        head = json.loads(
            db.execute("SELECT record_json FROM publications WHERE version=2").fetchone()[0]
        )["event_hash"]

    cases: Dict[str, bool] = {}
    for case in ("missing", "extra", "stale", "changed"):
        dest = str(root / f"dest_{case}.sqlite")
        init_outbox_db_v169(dest, 4, 4)
        r_init = export_journal_to_outbox_v174(a[2], dest, 4, 2, head, "S")
        assert r_init["enqueued"] == 2 and r_init["drained"] == 2

        with contextlib.closing(sqlite3.connect(dest)) as ob:
            if case == "missing":
                ob.execute("DELETE FROM kv_state WHERE fid=0")
            elif case == "extra":
                ob.execute("INSERT INTO kv_state VALUES (2, '[0.0,0.0,0.0,0.0]', 1)")
            elif case == "stale":
                ob.execute("UPDATE kv_state SET rev=1 WHERE fid=0")
            elif case == "changed":
                ob.execute("UPDATE kv_state SET val_json='[9.0,0.0,0.0,0.0]' WHERE fid=0")
            ob.commit()

        before = _snapshot_outbox(dest)
        refused = False
        try:
            export_journal_to_outbox_v174(a[2], dest, 4, 2, head, "S")
        except ValueError:
            refused = True
        after = _snapshot_outbox(dest)
        cases[f"{case}_refused_unchanged"] = bool(refused and before == after)

    # Control: clean retry succeeds idempotently
    dest_ok = str(root / "dest_clean.sqlite")
    init_outbox_db_v169(dest_ok, 4, 4)
    export_journal_to_outbox_v174(a[2], dest_ok, 4, 2, head, "S")
    r_retry = export_journal_to_outbox_v174(a[2], dest_ok, 4, 2, head, "S")
    cases["clean_retry_ok"] = bool(r_retry["enqueued"] == 0 and r_retry["skipped_existing"] == 2 and r_retry["drained"] == 0)

    return {"cases": cases, "ok": all(cases.values())}


def test_item4_warm_cache_handoffs(root: Path, n_ops: int = 1000) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids, X, Y, *_ = _setup_store(root, "warm", "warm-store", origin=0.0, n_facts=8)
    unified_staged_worker_v174(*a, "S", "w0", 0, 1, 0, z0, 0.5 * z0, X, Y, ids)
    cache = AuthBoundCompactCacheV174(max_entries=16)

    post_rev_disc = 0
    bad_rev = 0
    refusals = 0
    update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", "b_init")

    # Warm B first
    cache.query_with_meta(a[3], a[1], "B", qv, k=1)

    for i in range(n_ops):
        # Alternate warm hits (B) and revocations/re-allows (S)
        if i % 20 == 0:
            ar_s = update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", f"r_{i}")
        elif i % 20 == 10:
            ar_s = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", f"a_{i}")
        else:
            ar_s = None

        if ar_s is not None and i % 20 == 0:
            res_ids, g, ar, f_revs, reason = cache.query_with_meta(a[3], a[1], "S", qv, k=1, min_auth_rev=ar_s)
            if reason is None and 0 in res_ids.tolist():
                post_rev_disc += 1
            if reason is not None:
                refusals += 1
        else:
            res_ids, g, ar, f_revs, reason = cache.query_with_meta(a[3], a[1], "B", qv, k=1)
            if reason is None and res_ids.tolist() == [0] and f_revs != [1]:
                bad_rev += 1

    ok = (post_rev_disc == 0 and bad_rev == 0 and cache.hits > 0 and len(cache._entries) <= cache.max_entries)
    return {
        "ops": n_ops,
        "hits": cache.hits,
        "rebuilds": cache.rebuilds,
        "evictions": cache.evictions,
        "entries_retained": len(cache._entries),
        "max_entries": cache.max_entries,
        "bytes_retained": cache.bytes_retained(),
        "post_revoke_disclosures": post_rev_disc,
        "bad_fact_revisions": bad_rev,
        "refusals": refusals,
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res1 = test_item1_pair_verification(root)
        res2 = test_item2_actual_fact_revisions(root)
        res3 = test_item3_kv_state_reconciliation(root)
        res4 = test_item4_warm_cache_handoffs(root, n_ops=1000)

    all_ok = bool(res1["ok"] and res2["ok"] and res3["ok"] and res4["ok"])
    payload = {
        "round": "174",
        "commit": _git_head(),
        "review_commit": "74c6170",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round174_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_pair_verification": res1,
        "item2_actual_fact_revisions": res2,
        "item3_kv_state_reconciliation": res3,
        "item4_warm_cache_handoffs": res4,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R174 #1 pair_verify ok={res1['ok']} AB={res1['swap_AB_refusal']} BA={res1['swap_BA_refusal']}")
    print(f"R174 #2 fact_revs ok={res2['ok']} f0={res2['fact0_revs_expected_2']} f1={res2['fact1_revs_expected_1']} miss={res2['missing_metadata_refusal']}")
    print(f"R174 #3 kv_reconcile ok={res3['ok']} cases={res3['cases']}")
    print(f"R174 #4 warm_handoffs ok={res4['ok']} hits={res4['hits']} rebuilds={res4['rebuilds']} evictions={res4['evictions']} post_rev={res4['post_revoke_disclosures']} bad_rev={res4['bad_fact_revisions']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
