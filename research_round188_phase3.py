#!/usr/bin/env python3
"""
research_round188_phase3.py — Round 188 Phase 3 Authenticated End-to-End Live
Serving (#15, review commit f229a5e):
  Benchmarks 500 live authenticated `AuthBoundCompactCacheV186(..., score_merged=True)`
  queries comparing:
    - Memoized committed-`Y` cache (`AuthBoundCompactCacheV186`)
    - Unmemoized cold `.npz` reopen per query (`AuthBoundCompactCacheV183`)
  Reports exact `p50/p95/p99` latency, speedup, `y_cache_loads/hits`, and `0` disclosures.

Writes runs_v3/research_round188_phase3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round183_worker import AuthBoundCompactCacheV183
from round186_worker import (
    AuthBoundCompactCacheV186,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round188_phase3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _pcts(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "total_ms": round(float(np.sum(a)), 2),
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "p99_ms": round(float(np.percentile(a, 99)), 3),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_q = 4, 500
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "live188", "store-live", origin=0.0, n_facts=64)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-live", "S", 1, set(range(0, 32)), set(range(32, 64)))

        c_memo = AuthBoundCompactCacheV186(max_entries=8)
        c_cold = AuthBoundCompactCacheV183(max_entries=8)

        lats_memo: List[float] = []
        lats_cold: List[float] = []
        mismatches = 0
        for _ in range(n_q):
            t1 = time.perf_counter()
            _, _, cm, _, _, _, _, em = c_memo.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id="store-live",
                expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            lats_memo.append((time.perf_counter() - t1) * 1000.0)

            t1 = time.perf_counter()
            _, _, cc, _, _, _, _, ec = c_cold.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id="store-live",
                expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            lats_cold.append((time.perf_counter() - t1) * 1000.0)

            if em is not None or ec is not None or not np.array_equal(cm, cc) or int(cm[0]) != 2:
                mismatches += 1

        pm = _pcts(lats_memo)
        pc = _pcts(lats_cold)
        speedup = round(pc["total_ms"] / max(1e-9, pm["total_ms"]), 3)
        snap = c_memo.inspect_actual_cached_bytes()

    all_ok = bool(mismatches == 0 and snap["y_cache_loads"] == 1 and snap["y_cache_hits"] == n_q - 1)
    payload = {
        "round": "188_phase3_live_y_serving",
        "commit": _git_head(),
        "review_commit": "f229a5e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round186_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_queries": n_q,
        "mismatches": mismatches,
        "memoized_v186": pm,
        "unmemoized_v183": pc,
        "speedup_total": speedup,
        "y_cache_loads": snap["y_cache_loads"],
        "y_cache_hits": snap["y_cache_hits"],
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R188p3 live Y-cached ({n_q}q): memo={pm['total_ms']}ms (p50={pm['p50_ms']}) cold={pc['total_ms']}ms (p50={pc['p50_ms']}) speedup={speedup}x mm={mismatches}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
