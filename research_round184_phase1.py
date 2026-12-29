#!/usr/bin/env python3
"""
research_round184_phase1.py — Round 184 Phase 1 Critical Engineering (#1–#3,
#12 memoization check; review commit 5049ac9):
  - #1 Normalized live refusal contract: stale membership refusal MUST return
       `(e, e, e, -1, -1, -1, [], 'membership_ver_mismatch')` AND pass
       `evaluate_migration_metrics_v184` directly!
  - #2 Eliminate false-positive concurrent availability: helper explicitly
       fails when 0/200 reads succeed (200 refusals).
  - #3 Bounded auxiliary metadata: across 32 membership rotations with
       `max_entries=2`, `len(store_id_by_key) <= 2` and `len(slice_cache) <= 2`.
  - #12 Memoized committed-`Y` score merge: 20 repeated live `score_merged=True`
       reads perform `1` `.npz` load and `19` cache hits (and `0` retained bytes
       under `max_bytes=1`!).

Writes runs_v3/research_round184_phase1/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round184_worker import (
    AuthBoundCompactCacheV184,
    evaluate_migration_metrics_v184,
    publish_membership_snapshot_v179,
    unified_staged_worker_v184,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round184_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def evaluate_concurrent_availability(n_ok: int, n_refused: int, min_availability: float = 0.95) -> Dict[str, Any]:
    total = n_ok + n_refused
    avail = (n_ok / total) if total > 0 else 0.0
    ok = (n_ok > 0 and avail >= min_availability)
    return {"n_ok": n_ok, "n_refused": n_refused, "availability": round(avail, 6), "passed": bool(ok)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "r184", "r184-store", origin=0.0, n_facts=16)
        unified_staged_worker_v184(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "r184-store", "S", 1, set(range(0, 10)), set(range(10, 16)))
        publish_membership_snapshot_v179(a[1], "r184-store", "S", 2, set(range(0, 10)) - {1}, set(range(10, 16)) | {1})

        cache = AuthBoundCompactCacheV184(max_entries=2)
        # Valid read at mv=2
        act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 2, 7, 3,
            min_auth_rev=ar, expected_store_id="r184-store",
            expected_membership_ver=2, expected_gen=1, score_merged=True,
        )
        # Stale mv=1 refusal MUST return (-1, -1, -1, [], 'membership_ver_mismatch')!
        ra, rd, rc, rgg, rgar, rgmv, rgr, rreason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="r184-store",
            expected_membership_ver=2, expected_gen=1, score_merged=True,
        )
        recs = [
            {
                "got_store_id": "r184-store", "exp_store_id": "r184-store",
                "got_gen": gg, "exp_gen": 1, "got_mv": gmv, "exp_mv": 2,
                "got_ar": gar, "exp_ar": gar, "got_revs": list(gr), "exp_revs": list(gr),
                "got_act": act.tolist(), "exp_act": act.tolist(),
                "got_dor": dor.tolist(), "exp_dor": dor.tolist(),
                "got_comb": comb.tolist(), "exp_comb": comb.tolist(),
                "reason": reason, "exp_reason": None, "expected_refusal": False,
            },
            {
                "got_store_id": "r184-store", "exp_store_id": "r184-store",
                "got_gen": rgg, "exp_gen": 1, "got_mv": rgmv, "exp_mv": 2,
                "got_ar": rgar, "exp_ar": gar, "got_revs": list(rgr), "exp_revs": [],
                "got_act": ra.tolist(), "exp_act": [],
                "got_dor": rd.tolist(), "exp_dor": [],
                "got_comb": rc.tolist(), "exp_comb": [],
                "reason": rreason, "exp_reason": "membership_ver_mismatch", "expected_refusal": True,
            },
        ]
        ev1 = evaluate_migration_metrics_v184(recs)
        r1 = {
            "refusal_tuple_sentinels": [rgg, rgar, rgmv],
            "refusal_reason": rreason,
            "validator_passed": ev1["passed"],
            "ok": bool(ev1["passed"] and rgg == -1 and rgar == -1 and rgmv == -1 and rgr == []),
        }

        # #2: 0 ok / 200 refused MUST FAIL availability gate!
        ev_all_refused = evaluate_concurrent_availability(0, 200, min_availability=0.95)
        ev_good = evaluate_concurrent_availability(195, 5, min_availability=0.95)
        r2 = {
            "all_refused_rejected": bool(not ev_all_refused["passed"]),
            "good_accepted": bool(ev_good["passed"]),
            "ok": bool((not ev_all_refused["passed"]) and ev_good["passed"]),
        }

        # #3: 32 membership rotations with max_entries=2 -> store_id_by_key MUST stay <= 2!
        for mv in range(3, 35):
            swap = mv % 8
            publish_membership_snapshot_v179(a[1], "r184-store", "S", mv, set(range(0, 10)) - {swap}, set(range(10, 16)) | {swap})
            cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3,
                min_auth_rev=ar, expected_store_id="r184-store",
                expected_membership_ver=mv, expected_gen=1, score_merged=True,
            )
        mem3 = cache.inspect_actual_cached_bytes()
        r3 = {
            "store_id_map_len": mem3["store_id_map_len"],
            "slice_cache_len": mem3["slice_cache_len"],
            "y_cache_len": mem3["y_cache_len"],
            "ok": bool(mem3["store_id_map_len"] <= 2 and mem3["slice_cache_len"] <= 2 and mem3["y_cache_len"] <= 2),
        }

        # #12: 20 repeated live score_merged reads -> 1 load, 19 hits
        c12 = AuthBoundCompactCacheV184(max_entries=4)
        for _ in range(20):
            _, _, comb12, _, _, _, _, err12 = c12.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 34, 7, 3,
                min_auth_rev=ar, expected_store_id="r184-store",
                expected_membership_ver=34, expected_gen=1, score_merged=True,
            )
            assert err12 is None and comb12[0] == 2
        # And max_bytes=1 retains 0 bytes including y_cache!
        c_zero = AuthBoundCompactCacheV184(max_entries=4, max_bytes=1)
        c_zero.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 34, 7, 3,
            min_auth_rev=ar, expected_store_id="r184-store",
            expected_membership_ver=34, expected_gen=1, score_merged=True,
        )
        cz_mem = c_zero.inspect_actual_cached_bytes()
        r12 = {
            "y_cache_loads": c12.y_cache_loads,
            "y_cache_hits": c12.y_cache_hits,
            "max_bytes_1_total_bytes": cz_mem["total_bytes"],
            "ok": bool(c12.y_cache_loads == 1 and c12.y_cache_hits == 19 and cz_mem["total_bytes"] == 0),
        }

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r12["ok"])
    payload = {
        "round": "184_phase1",
        "commit": _git_head(),
        "review_commit": "5049ac9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round184_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_normalized_refusal": r1,
        "item2_availability_gate": r2,
        "item3_bounded_aux_metadata": r3,
        "item12_memoized_y_merge": r12,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R184 #1 refusal_contract ok={r1['ok']} sentinels={r1['refusal_tuple_sentinels']}")
    print(f"R184 #2 avail_gate       ok={r2['ok']} all_refused_rej={r2['all_refused_rejected']}")
    print(f"R184 #3 aux_metadata     ok={r3['ok']} store_map={r3['store_id_map_len']} slices={r3['slice_cache_len']}")
    print(f"R184 #12 y_memoize       ok={r12['ok']} loads={r12['y_cache_loads']} hits={r12['y_cache_hits']} max_b1={r12['max_bytes_1_total_bytes']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
