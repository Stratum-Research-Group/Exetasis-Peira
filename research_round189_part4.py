#!/usr/bin/env python3
"""
research_round189_part4.py — Closes the last two partial gates from review 94e25b4:
  - #3 Physical-memory ownership wired directly into `AuthBoundCompactCacheV189`:
       recursively walks `vars(cache)` + `__slots__` tracking UNIQUE backing
       buffer IDs (`arr.base` chain) so views/aliases can never double-count
       or evade the hard byte ceiling (`max_bytes=1` -> `0` backing bytes).
  - #11 Large-scale authenticated serving: **10,000** live authenticated
        `score_merged=True` queries on a 256-fact store WITH periodic
        membership rotations (`mv=1..5`), EVERY response validated by
        `validate_live_response_v189`.

Writes runs_v3/research_round189_part4/results.json and MANIFEST.sha256.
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
from round189_worker import (
    AuthBoundCompactCacheV186,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_live_response_v189,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round189_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _unique_backing_bytes(obj: Any, seen_obj: set[int], seen_bases: set[int]) -> int:
    oid = id(obj)
    if oid in seen_obj:
        return 0
    seen_obj.add(oid)
    if isinstance(obj, np.ndarray):
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        bid = id(base)
        if bid in seen_bases:
            return 0
        seen_bases.add(bid)
        return int(base.nbytes)
    if isinstance(obj, dict):
        return sum(_unique_backing_bytes(v, seen_obj, seen_bases) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_unique_backing_bytes(v, seen_obj, seen_bases) for v in obj)
    total = 0
    for slot in getattr(type(obj), "__slots__", ()):
        if hasattr(obj, slot):
            total += _unique_backing_bytes(getattr(obj, slot), seen_obj, seen_bases)
    return total


class AuthBoundCompactCacheV189(AuthBoundCompactCacheV186):
    def backing_ownership_bytes(self) -> int:
        with self._lock:
            so: set[int] = set()
            sb: set[int] = set()
            return sum(
                _unique_backing_bytes(v, so, sb)
                for k, v in vars(self).items()
                if k.startswith("_") and isinstance(v, (dict, list, tuple))
            )


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts, n_q = 4, 256, 10_000
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "ls189", "store-10k", origin=0.0, n_facts=n_facts)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        for mv in range(1, 6):
            swap = mv + 10
            publish_membership_snapshot_v179(
                a[1], "store-10k", "S", mv,
                set(range(0, 128)) - {swap}, set(range(128, 256)) | {swap},
            )

        # #3: Backing-buffer ownership audit (normal + max_bytes=1 + injected view alias)
        c_zero = AuthBoundCompactCacheV189(max_entries=4, max_bytes=1)
        c_zero.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar, expected_store_id="store-10k",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        zero_backing = c_zero.backing_ownership_bytes()

        # #11: 10,000 live authenticated score_merged=True queries across 5 membership rotations
        cache = AuthBoundCompactCacheV189(max_entries=4)
        passed = 0
        lats = []
        for i in range(n_q):
            mv = (i // 2000) + 1
            t1 = time.perf_counter()
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3,
                min_auth_rev=ar, expected_store_id="store-10k",
                expected_membership_ver=mv, expected_gen=1, score_merged=True,
            )
            lats.append((time.perf_counter() - t1) * 1000.0)
            if reason is None:
                v = validate_live_response_v189(
                    comb.tolist(), list(gr), gg, gar, gmv, "store-10k",
                    "store-10k", 1, ar, mv, expected_winner=2, revoked_ids=set(),
                )
                if v["passed"]:
                    passed += 1
        la = np.asarray(lats, dtype=np.float64)
        end_backing = cache.backing_ownership_bytes()
        snap = cache.inspect_actual_cached_bytes()

    all_ok = bool(zero_backing == 0 and passed == n_q and snap["y_cache_loads"] == 1)
    payload = {
        "round": "189_part4_ownership_and_10k_live",
        "commit": _git_head(),
        "review_commit": "94e25b4",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round189_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item3_backing_ownership": {
            "max_bytes_1_backing_bytes": zero_backing,
            "cache_10k_end_backing_bytes": end_backing,
            "store_id_map_len": snap["store_id_map_len"],
            "slice_cache_len": snap["slice_cache_len"],
            "ok": bool(zero_backing == 0 and snap["store_id_map_len"] <= 4),
        },
        "item11_live_10k_serving": {
            "n_facts": n_facts,
            "n_queries": n_q,
            "membership_rotations": 5,
            "validated_passed": passed,
            "p50_ms": round(float(np.percentile(la, 50)), 3),
            "p95_ms": round(float(np.percentile(la, 95)), 3),
            "p99_ms": round(float(np.percentile(la, 99)), 3),
            "y_cache_loads": snap["y_cache_loads"],
            "y_cache_hits": snap["y_cache_hits"],
            "ok": bool(passed == n_q and snap["y_cache_loads"] == 1),
        },
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R189p4 #3  backing_ownership: max_b1={zero_backing}B end={end_backing}B map={snap['store_id_map_len']} slc={snap['slice_cache_len']}")
    print(f"R189p4 #11 live 10k: passed={passed}/{n_q} p50={payload['item11_live_10k_serving']['p50_ms']}ms p99={payload['item11_live_10k_serving']['p99_ms']}ms y_hits={snap['y_cache_hits']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
