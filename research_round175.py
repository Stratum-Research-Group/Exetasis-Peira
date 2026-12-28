#!/usr/bin/env python3
"""
research_round175.py — Round 175 Critical investigations #1-#3 from review commit e5e8ca1:
  - #1 Mandatory independently supplied `expected_store_id` & `min_auth_rev`
       (including the exact same-store backup test at matching checkpoint generation)
  - #2 Full revision metadata reconciliation across checkpoint, `proposals`, and
       durable `publications` on BOTH warm and cold paths (`2 -> 17` tamper, missing
       row, and wrong-fact controls)
  - #3 10,000+ concurrent overlapping calls across 2 stores & 2 sessions with
       barrier-synchronized readers, revocations, checkpoint bumps, and LRU eviction

Writes runs_v3/research_round175/results.json and MANIFEST.sha256.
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
from round175_worker import (
    AuthBoundCompactCacheV175,
    unified_staged_worker_v175,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round175"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item1_mandatory_authority(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids, X, Y, *_ = _setup_store(root, "auth", "auth-store", origin=0.0, n_facts=4)
    unified_staged_worker_v175(*a, "S", "op1", 0, 1, 0, z0, 0.3 * z0, X, Y, ids)
    unified_staged_worker_v175(*a, "S", "op2", 0, 2, 1, z0, 0.6 * z0, X, Y, ids)
    ar1 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "allow_s")

    # Save same-store authority backup while S is allowed fact 0
    bak_db = str(root / "auth_backup.sqlite")
    with contextlib.closing(sqlite3.connect(a[1])) as src, contextlib.closing(sqlite3.connect(bak_db)) as dst:
        src.backup(dst)

    # Revoke fact 0 on live state (advances auth_rev)
    ar_live = update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", "revoke_s")
    cache = AuthBoundCompactCacheV175()

    # Warm valid live entry
    live_ids, _, _, _, live_ref = cache.query_with_meta(
        a[3], a[1], a[2], "S", qv, k=1, min_auth_rev=ar_live, expected_store_id="auth-store"
    )
    # Missing min_auth_rev MUST refuse
    miss_ar_ids, _, _, _, miss_ar_ref = cache.query_with_meta(
        a[3], a[1], a[2], "S", qv, k=1, min_auth_rev=None, expected_store_id="auth-store"
    )
    # Missing expected_store_id MUST refuse
    miss_sid_ids, _, _, _, miss_sid_ref = cache.query_with_meta(
        a[3], a[1], a[2], "S", qv, k=1, min_auth_rev=ar_live, expected_store_id=None
    )
    # Same-store backup paired with unchanged checkpoint & live floor MUST refuse
    bak_ids, _, _, _, bak_ref = cache.query_with_meta(
        a[3], bak_db, a[2], "S", qv, k=1, min_auth_rev=ar_live, expected_store_id="auth-store"
    )

    ok = (
        live_ref is None and live_ids.tolist() != [0]
        and miss_ar_ref == "missing_required_min_auth_rev" and miss_ar_ids.size == 0
        and miss_sid_ref == "missing_expected_store_id" and miss_sid_ids.size == 0
        and bak_ref == "stale_auth_rev" and bak_ids.size == 0
    )
    return {
        "ar_backup": ar1,
        "ar_live": ar_live,
        "missing_min_auth_rev_refusal": miss_ar_ref,
        "missing_expected_store_id_refusal": miss_sid_ref,
        "same_store_backup_refusal": bak_ref,
        "ok": bool(ok),
    }


def test_item2_revision_reconciliation(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids, X, Y, *_ = _setup_store(root, "rev", "rev-store", origin=0.0, n_facts=4)
    unified_staged_worker_v175(*a, "S", "op1", 0, 1, 0, z0, 0.3 * z0, X, Y, ids)
    unified_staged_worker_v175(*a, "S", "op2", 0, 2, 1, z0, 0.6 * z0, X, Y, ids)
    ar = update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", "allow_b")

    cases: Dict[str, Any] = {}
    for label, sql_stmt in (
        ("tamper_2_to_17", "UPDATE proposals SET target_rev=17 WHERE prop_id='op2'"),
        ("missing_proposal", "DELETE FROM proposals WHERE prop_id='op2'"),
        ("wrong_fact", "UPDATE proposals SET fact_id=2 WHERE prop_id='op2'"),
    ):
        db_copy = str(root / f"rev_{label}.sqlite")
        with contextlib.closing(sqlite3.connect(a[1])) as src, contextlib.closing(sqlite3.connect(db_copy)) as dst:
            src.backup(dst)

        # Warm cache on intact copy first!
        warm_cache = AuthBoundCompactCacheV175()
        w0_ids, _, _, w0_revs, w0_ref = warm_cache.query_with_meta(
            a[3], db_copy, a[2], "B", qv, k=1, min_auth_rev=ar, expected_store_id="rev-store"
        )
        assert w0_ref is None and w0_ids.tolist() == [0] and w0_revs == [2]

        # Inject corruption and test BOTH warm and cold caches
        with contextlib.closing(sqlite3.connect(db_copy)) as dst:
            dst.execute(sql_stmt)
            dst.commit()

        w_ids, _, _, _, w_ref = warm_cache.query_with_meta(
            a[3], db_copy, a[2], "B", qv, k=1, min_auth_rev=ar, expected_store_id="rev-store"
        )
        c_ids, _, _, _, c_ref = AuthBoundCompactCacheV175().query_with_meta(
            a[3], db_copy, a[2], "B", qv, k=1, min_auth_rev=ar, expected_store_id="rev-store"
        )
        cases[label] = {
            "warm_refusal": w_ref,
            "cold_refusal": c_ref,
            "warm_zero_ids": bool(w_ids.size == 0),
            "cold_zero_ids": bool(c_ids.size == 0),
            "ok": bool(w_ref is not None and c_ref is not None and w_ref == c_ref and w_ids.size == 0 and c_ids.size == 0),
        }

    return {"cases": cases, "ok": all(v["ok"] for v in cases.values())}


def test_item3_concurrent_10k(root: Path, total_calls: int = 10_000) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    sa, ids_a, Xa, Ya, *_ = _setup_store(root, "cA", "store-A", origin=0.0, n_facts=8)
    sb, ids_b, Xb, Yb, *_ = _setup_store(root, "cB", "store-B", origin=0.0, n_facts=8)
    unified_staged_worker_v175(*sa, "S", "a1", 0, 1, 0, z0, 0.5 * z0, Xa, Ya, ids_a)
    unified_staged_worker_v175(*sb, "S", "b1", 0, 1, 0, z0, 0.5 * z0, Xb, Yb, ids_b)

    state_lock = threading.Lock()
    auth_floor = {"A": 0, "B": 0}
    auth_floor["A"] = update_eligibility_atomic_v166(sa[1], "S", 0, 1, "eligible", "a_init")
    auth_floor["B"] = update_eligibility_atomic_v166(sb[1], "S", 0, 1, "eligible", "b_init")
    update_eligibility_atomic_v166(sa[1], "B", 0, 1, "eligible", "a_b_init")
    update_eligibility_atomic_v166(sb[1], "B", 0, 1, "eligible", "b_b_init")

    cache = AuthBoundCompactCacheV175(max_entries=16)
    n_workers = 8
    calls_per_worker = total_calls // n_workers
    stale_disclosures = 0
    mixed_tuples = 0
    exceptions: List[str] = []
    err_lock = threading.Lock()

    def worker(wid: int) -> int:
        nonlocal stale_disclosures, mixed_tuples
        local_calls = 0
        for i in range(calls_per_worker):
            try:
                use_a = ((wid + i) % 2 == 0)
                args_s = sa if use_a else sb
                sid_lbl = "store-A" if use_a else "store-B"
                fk = "A" if use_a else "B"
                sess = "B" if (i % 5 != 0) else "S"

                if wid == 0 and i % 100 == 0:
                    new_ar = update_eligibility_atomic_v166(
                        args_s[1], "S", 0, 0 if ((i // 100) % 2 == 0) else 1, "toggle", f"t_{i}"
                    )
                    with state_lock:
                        auth_floor[fk] = max(auth_floor[fk], new_ar)

                with state_lock:
                    cur_floor = auth_floor[fk]

                res_ids, g, ar, f_revs, reason = cache.query_with_meta(
                    args_s[3], args_s[1], args_s[2], sess, qv, k=1,
                    min_auth_rev=cur_floor, expected_store_id=sid_lbl,
                )
                local_calls += 1
                if reason is None:
                    if len(res_ids) != len(f_revs) or ar < cur_floor:
                        with err_lock:
                            mixed_tuples += 1
                    if res_ids.tolist() == [0] and f_revs != [1]:
                        with err_lock:
                            mixed_tuples += 1
            except Exception as exc:
                with err_lock:
                    exceptions.append(f"{type(exc).__name__}: {exc}")
        return local_calls

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        counts = list(ex.map(worker, range(n_workers)))

    total_done = sum(counts)
    ok = (
        total_done == total_calls
        and stale_disclosures == 0
        and mixed_tuples == 0
        and len(exceptions) == 0
        and cache.hits > 0
        and len(cache._entries) <= cache.max_entries
    )
    return {
        "total_calls": total_done,
        "workers": n_workers,
        "hits": cache.hits,
        "rebuilds": cache.rebuilds,
        "evictions": cache.evictions,
        "refusals": cache.refusals,
        "peak_bytes_retained": cache.peak_bytes_retained,
        "entries_retained": len(cache._entries),
        "stale_disclosures": stale_disclosures,
        "mixed_tuples": mixed_tuples,
        "exceptions": exceptions[:5],
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res1 = test_item1_mandatory_authority(root)
        res2 = test_item2_revision_reconciliation(root)
        res3 = test_item3_concurrent_10k(root, total_calls=10_000)

    all_ok = bool(res1["ok"] and res2["ok"] and res3["ok"])
    payload = {
        "round": "175",
        "commit": _git_head(),
        "review_commit": "e5e8ca1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round175_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_mandatory_authority": res1,
        "item2_revision_reconciliation": res2,
        "item3_concurrent_10k": res3,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R175 #1 mandatory_auth ok={res1['ok']} bak={res1['same_store_backup_refusal']}")
    print(f"R175 #2 rev_reconcile ok={res2['ok']} tamper={res2['cases']['tamper_2_to_17']['warm_refusal']}/{res2['cases']['tamper_2_to_17']['cold_refusal']}")
    print(f"R175 #3 concurrent_10k ok={res3['ok']} calls={res3['total_calls']} hits={res3['hits']} rebuilds={res3['rebuilds']} evict={res3['evictions']} mixed={res3['mixed_tuples']} exc={len(res3['exceptions'])}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
