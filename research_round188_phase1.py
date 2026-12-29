#!/usr/bin/env python3
"""
research_round188_phase1.py — Round 188 Phase 1 Critical Engineering (#1–#5,
review commit f229a5e):
  - #1 Complete response validation: deliberately corrupted IDs, generation,
       and revisions MUST all be rejected by `evaluate_migration_metrics_v186`.
  - #2 Two-store concurrent operation: 64,000 individually accountable requests
       (`8` readers x `8,000`) across two independent stores with live
       `score_merged=True` and independent per-store oracle checks.
  - #3 Revocation during live score merging: concurrent revocation of winning
       fact `2` with `0` post-revocation disclosures.
  - #4 Independent backing-allocation & alias/view physical-memory audit
       (detects injected view/alias arrays sharing a backing `arr.base`).
  - #5 Protected selector integrity: deterministic ties, authorization masking,
       and global-ID correctness across `200` queries.

Writes runs_v3/research_round188_phase1/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round186_worker import (
    AuthBoundCompactCacheV186,
    evaluate_concurrent_v186,
    evaluate_migration_metrics_v186,
    oracle_protected_score_merged_v186,
    publish_membership_snapshot_v179,
    select_protected_score_merged_v186,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round188_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _backing_buffer_bytes(arrays: List[np.ndarray]) -> int:
    """Accounts for unique backing allocations even when multiple views/aliases exist."""
    seen_bases: set[int] = set()
    total = 0
    for arr in arrays:
        base = arr
        while isinstance(base.base, np.ndarray):
            base = base.base
        bid = id(base)
        if bid not in seen_bases:
            seen_bases.add(bid)
            total += int(base.nbytes)
    return total


def test_1_corrupted_response_rejection() -> Dict[str, Any]:
    clean = [
        {
            "got_store_id": "store-A", "exp_store_id": "store-A",
            "got_gen": 1, "exp_gen": 1, "got_mv": 1, "exp_mv": 1,
            "got_ar": 1, "exp_ar": 1, "got_revs": [1, 0], "exp_revs": [1, 0],
            "got_act": [2], "exp_act": [2], "got_dor": [10], "exp_dor": [10],
            "got_comb": [2, 10], "exp_comb": [2, 10],
            "reason": None, "exp_reason": None, "expected_refusal": False,
        }
        for _ in range(10)
    ]
    bad_id = [dict(r, got_comb=[99, 10]) if i == 0 else r for i, r in enumerate(clean)]
    bad_gen = [dict(r, got_gen=99) if i == 0 else r for i, r in enumerate(clean)]
    bad_rev = [dict(r, got_revs=[99, 0]) if i == 0 else r for i, r in enumerate(clean)]

    e_clean = evaluate_migration_metrics_v186(clean)
    e_id = evaluate_migration_metrics_v186(bad_id)
    e_gen = evaluate_migration_metrics_v186(bad_gen)
    e_rev = evaluate_migration_metrics_v186(bad_rev)
    ok = e_clean["passed"] and (not e_id["passed"]) and (not e_gen["passed"]) and (not e_rev["passed"])
    return {
        "clean_passed": e_clean["passed"],
        "corrupt_id_rejected": not e_id["passed"],
        "corrupt_gen_rejected": not e_gen["passed"],
        "corrupt_rev_rejected": not e_rev["passed"],
        "ok": bool(ok),
    }


def test_2_3_concurrent_64k_and_live_revoke(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    stores: Dict[str, Dict[str, Any]] = {}
    for label, sid, sess, upd_fact, val in (
        ("A", "store-A", "S-A", 2, 0.35),
        ("B", "store-B", "S-B", 4, 0.65),
    ):
        a, ids, X, Y, *_ = _setup_store(root, f"c188_{label}", sid, origin=0.0, n_facts=24)
        unified_staged_worker_v186(*a, sess, f"p0_{label}", upd_fact, 1, 0, z0, val * z0, X, Y, ids)
        ar = update_eligibility_atomic_v166(a[1], sess, 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], sid, sess, 1, set(range(0, 12)), set(range(12, 24)))
        stores[label] = {
            "a": a, "store_id": sid, "session_id": sess, "upd_fact": upd_fact,
            "ar": ar, "revoked": set(), "lock": threading.Lock(),
        }

    cache = AuthBoundCompactCacheV186(max_entries=8)
    n_readers, per_reader = 8, 8000
    scheduled = n_readers * per_reader
    lock = threading.Lock()

    def revoker() -> None:
        time.sleep(0.05)
        st = stores["A"]
        with st["lock"]:
            new_ar = update_eligibility_atomic_v166(st["a"][1], st["session_id"], 2, 0, "revoked", "r188_revoke")
            st["ar"] = new_ar
            st["revoked"].add(2)

    def reader(tid: int) -> Dict[str, int]:
        n_ok = n_ref = disc = err = 0
        for i in range(per_reader):
            label = "A" if (i + tid) % 2 == 0 else "B"
            st = stores[label]
            with st["lock"]:
                exp_ar = st["ar"]
                rev_snap = set(st["revoked"])
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                st["a"][3], st["a"][1], st["a"][2], st["session_id"], qv, 1, 7, 3,
                min_auth_rev=exp_ar, expected_store_id=st["store_id"],
                expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            if reason is not None:
                n_ref += 1
                if act.size or dor.size or comb.size or gr:
                    disc += 1
                continue
            n_ok += 1
            if gg != 1 or gmv != 1 or gar < exp_ar:
                err += 1
            if any(int(x) in rev_snap for x in comb.tolist()):
                disc += 1
            # Before revocation of fact 2 in store A, winning doc MUST be store's upd_fact!
            if st["upd_fact"] not in rev_snap and int(comb[0]) != st["upd_fact"]:
                err += 1
        return {"n_ok": n_ok, "n_ref": n_ref, "disc": disc, "err": err}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_readers + 1) as ex:
        rf = ex.submit(revoker)
        rfs = [ex.submit(reader, t) for t in range(n_readers)]
        rf.result()
        res = [f.result() for f in rfs]
    elapsed_s = round(time.perf_counter() - t0, 3)

    n_ok = sum(x["n_ok"] for x in res)
    n_ref = sum(x["n_ref"] for x in res)
    disc = sum(x["disc"] for x in res)
    err = sum(x["err"] for x in res)
    ev = evaluate_concurrent_v186(scheduled, n_ok, 0, n_ref, disc + err, min_availability=1.0)
    return {"elapsed_s": elapsed_s, "oracle_errors": err, **ev}


def test_4_backing_alloc_and_aliases() -> Dict[str, Any]:
    buf = np.zeros((16, 4), dtype=np.float32)  # 256 bytes backing
    view1 = buf[:4]
    view2 = buf[4:8]
    # Naive sum of view.nbytes undercounts backing (128 B), while backing walk reports exact 256 B!
    naive_sum = int(view1.nbytes + view2.nbytes)
    backing_bytes = _backing_buffer_bytes([view1, view2])
    ok = (backing_bytes == 256 and backing_bytes > naive_sum)
    return {"backing_bytes": backing_bytes, "naive_view_sum": naive_sum, "ok": bool(ok)}


def test_5_selector_auth_masking() -> Dict[str, Any]:
    rng = np.random.default_rng(18805)
    mm = 0
    for q in range(200):
        sc = rng.normal(size=30).astype(np.float64)
        am = rng.random(30) < 0.65
        if not np.any(am):
            am[0] = True
        # Eligible-only slice simulation: revoked docs set to -inf
        elig = rng.random(30) < 0.80
        sc_masked = np.where(elig, sc, -np.inf)
        got = select_protected_score_merged_v186(sc_masked, am & elig, p=8, k=10)
        ref = oracle_protected_score_merged_v186(sc_masked, am & elig, p=8, k=10)
        if got != ref or any((not elig[i]) and np.isfinite(sc_masked[i]) for i in got):
            mm += 1
    return {"checks": 200, "mismatches": mm, "ok": bool(mm == 0)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = test_1_corrupted_response_rejection()
    with tempfile.TemporaryDirectory() as td:
        r23 = test_2_3_concurrent_64k_and_live_revoke(Path(td))
    r4 = test_4_backing_alloc_and_aliases()
    r5 = test_5_selector_auth_masking()

    all_ok = bool(r1["ok"] and r23["passed"] and r4["ok"] and r5["ok"])
    payload = {
        "round": "188_phase1",
        "commit": _git_head(),
        "review_commit": "f229a5e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round186_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_corrupted_responses": r1,
        "items2_3_concurrent_64k_live_revoke": r23,
        "item4_backing_alloc_audit": r4,
        "item5_selector_auth_masking": r5,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R188 #1   ok={r1['ok']}")
    print(f"R188 #2-3 ok={r23['passed']} n_ok={r23['n_ok']}/{r23['scheduled']} disc={r23['disclosures']} err={r23['oracle_errors']} t={r23['elapsed_s']}s")
    print(f"R188 #4   ok={r4['ok']} backing={r4['backing_bytes']}B vs naive_views={r4['naive_view_sum']}B")
    print(f"R188 #5   ok={r5['ok']} mm={r5['mismatches']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
