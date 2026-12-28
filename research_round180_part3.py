#!/usr/bin/env python3
"""
research_round180_part3.py — Round 180 #3 (live `AuthBoundCompactCacheV180`
retrieval under changing authorization, blocked top-1 winners, short result
lists, all-blocked dormant channel, and live membership migration verified via
strict `evaluate_migration_metrics_v180`).

Writes runs_v3/research_round180_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from research_round158 import _setup_store
from round180_worker import (
    AuthBoundCompactCacheV180,
    ImmutableIndexStoreV2,
    evaluate_migration_metrics_v180,
    publish_membership_snapshot_v179,
    unified_staged_worker_v180,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round180_part3"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ref_topk(Y: np.ndarray, blocked: Set[int], pool: Set[int], qv: np.ndarray, k: int) -> List[int]:
    ids = np.array(sorted(i for i in pool if i not in blocked), dtype=np.int64)
    if ids.size == 0:
        return []
    sc = (Y[ids] @ qv).astype(np.float64)
    return [int(x) for x in ids[np.lexsort((ids, -sc))[: min(k, int(ids.size))]].tolist()]


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "dyn", "dyn-store", origin=0.0, n_facts=16)
        unified_staged_worker_v180(*a, "S", "d0", 0, 1, 0, z0, 0.5 * z0, Xa, Ya, ids_a)
        st = ImmutableIndexStoreV2.load_checkpoint(a[3])
        Y_raw = np.asarray(st._Y, dtype=np.float32)
        cache = AuthBoundCompactCacheV180(max_entries=8)

        act1 = set(range(0, 10))
        dor1 = set(range(10, 16))
        publish_membership_snapshot_v179(a[1], "dyn-store", "S", 1, act1, dor1)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        blocked: Set[int] = set()
        records: List[Dict[str, Any]] = []

        def _check(mv: int, act_p: Set[int], dor_p: Set[int], exp_mv: int, exp_ref: bool = False) -> None:
            ga, gd, _, g, _, got_mv, _, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3,
                min_auth_rev=ar, expected_store_id="dyn-store",
                expected_membership_ver=exp_mv, expected_gen=1,
            )
            records.append({
                "got_gen": g, "exp_gen": 1,
                "got_mv": got_mv, "exp_mv": exp_mv,
                "got_act": ga.tolist(), "exp_act": [] if exp_ref else _ref_topk(Y_raw, blocked, act_p, qv, 7),
                "got_dor": gd.tolist(), "exp_dor": [] if exp_ref else _ref_topk(Y_raw, blocked, dor_p, qv, 3),
                "reason": reason, "expected_refusal": exp_ref,
            })

        # 1) Normal clean read
        _check(1, act1, dor1, 1)
        # 2) Revoke active winner (0) and dormant winner (10)
        for fid in (0, 10):
            ar = update_eligibility_atomic_v166(a[1], "S", fid, 0, "revoked", f"rev_{fid}")
            blocked.add(fid)
        _check(1, act1, dor1, 1)
        # 3) Short dormant list (block 11, 12, 13 -> only 14, 15 remain)
        for fid in (11, 12, 13):
            ar = update_eligibility_atomic_v166(a[1], "S", fid, 0, "revoked", f"rev_{fid}")
            blocked.add(fid)
        _check(1, act1, dor1, 1)
        # 4) All-blocked dormant channel (block 14, 15 -> 0 dormant returned!)
        for fid in (14, 15):
            ar = update_eligibility_atomic_v166(a[1], "S", fid, 0, "revoked", f"rev_{fid}")
            blocked.add(fid)
        _check(1, act1, dor1, 1)
        # 5) Live membership migration (move 2 from active -> dormant, unblocking 2)
        act2 = act1 - {2}
        dor2 = dor1 | {2}
        publish_membership_snapshot_v179(a[1], "dyn-store", "S", 2, act2, dor2)
        _check(1, act1, dor1, 2, exp_ref=True)  # stale mv=1 refused with empty IDs!
        _check(2, act2, dor2, 2)                 # current mv=2 serves fact 2 in dormant!

    metrics = evaluate_migration_metrics_v180(records, min_availability=1.0)
    payload = {
        "round": "180_part3",
        "commit": _git_head(),
        "review_commit": "811ca04",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round180_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "scenarios": len(records),
        "iar_metrics": metrics,
        "all_ok": bool(metrics["passed"]),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R180p3 dynamic live scenarios={len(records)}: I={metrics['integrity_I']} A={metrics['availability_A']} R={metrics['correct_refusal_R']} passed={metrics['passed']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={payload['all_ok']}")
    return 0 if payload["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
