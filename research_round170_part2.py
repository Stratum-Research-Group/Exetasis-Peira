#!/usr/bin/env python3
"""
research_round170_part2.py — Round 170 Part 2 addressing #4 (live authority
handoff across stale/current replicas and revocations) and #6 (randomized
10-pair matched indexed vs unindexed outbox drain benchmark) from review
commit 15f1260.

Writes runs_v3/research_round170_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round170_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v168,
    init_outbox_db_v169,
    retrieve_consistent_read_v169,
    unified_staged_worker_v170,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round170_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item_4_live_authority_handoff_150() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    n_schedules = 150
    stale_refused = omit_refused = current_ok = leaked = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(n_schedules):
            a, ids, X, Y, _, _, _ = _setup_store(root, f"lh_{i}", f"lh-{i}", origin=0.0, n_facts=16)
            unified_staged_worker_v170(*a, "S", "p1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
            update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")
            stale_db = str(root / f"stale_{i}.sqlite")
            shutil.copy2(a[1], stale_db)
            rev_new = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "handoff_rev")

            mode = i % 3
            if mode == 0:  # stale replica MUST be refused
                try:
                    retrieve_consistent_read_v169(a[3], stale_db, "S", q, k=1, expected_min_auth_rev=rev_new)
                    leaked += 1
                except ValueError:
                    stale_refused += 1
            elif mode == 1:  # omitted floor MUST be refused
                try:
                    retrieve_consistent_read_v169(a[3], a[1], "S", q, k=1)
                    leaked += 1
                except ValueError:
                    omit_refused += 1
            else:  # current replica MUST block revoked fact 2
                res = retrieve_consistent_read_v169(a[3], a[1], "S", q, k=1, expected_min_auth_rev=rev_new)
                if int(res["auth_rev"]) == rev_new and int(res["results"][0]["fact_id"]) != 2:
                    current_ok += 1
                else:
                    leaked += 1

    ok = (leaked == 0) and (stale_refused == 50) and (omit_refused == 50) and (current_ok == 50)
    return {
        "ok": ok,
        "schedules": n_schedules,
        "stale_refused": stale_refused,
        "omit_refused": omit_refused,
        "current_ok": current_ok,
        "post_revocation_leaks": leaked,
    }


def _one_drain(db_p: str, indexed: bool, n_ops: int = 2000, seed: int = 0) -> float:
    if indexed:
        init_outbox_db_v169(db_p, n_facts=16, dim=4)
    else:
        init_outbox_db_v168(db_p, n_facts=16, dim=4)
    rng = np.random.default_rng(170600 + seed)
    revs = [0] * 16
    vals = np.zeros((16, 4), dtype=np.float64)
    for i in range(n_ops):
        fid = i % 16
        revs[fid] += 1
        vals[fid] += 0.001 * rng.standard_normal(4)
        enqueue_outbox_mutation_v167(db_p, f"op_{i}", fid, revs[fid], vals[fid])
    t0 = time.perf_counter()
    assert drain_outbox_exact_once_v167(db_p) == n_ops
    return (time.perf_counter() - t0) * 1000.0


def test_item_6_randomized_10_pairs() -> Dict[str, Any]:
    rng = np.random.default_rng(170699)
    unidx_ms: List[float] = []
    idx_ms: List[float] = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for p in range(10):
            if int(rng.integers(0, 2)) == 0:
                u = _one_drain(str(root / f"u_{p}.sqlite"), False, 2000, p)
                x = _one_drain(str(root / f"x_{p}.sqlite"), True, 2000, p)
            else:
                x = _one_drain(str(root / f"x_{p}.sqlite"), True, 2000, p)
                u = _one_drain(str(root / f"u_{p}.sqlite"), False, 2000, p)
            unidx_ms.append(u)
            idx_ms.append(x)
    diffs = np.asarray(unidx_ms) - np.asarray(idx_ms)
    mean_u = float(np.mean(unidx_ms))
    mean_x = float(np.mean(idx_ms))
    speedup = mean_u / max(0.01, mean_x)
    return {
        "ok": bool(np.all(diffs > 0)),
        "n_pairs": 10,
        "n_ops_each": 2000,
        "unindexed_mean_ms": round(mean_u, 2),
        "indexed_mean_ms": round(mean_x, 2),
        "speedup_x": round(speedup, 2),
        "min_diff_ms": round(float(np.min(diffs)), 2),
        "max_diff_ms": round(float(np.max(diffs)), 2),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it4 = test_item_4_live_authority_handoff_150()
    it6 = test_item_6_randomized_10_pairs()
    all_ok = bool(it4["ok"] and it6["ok"])

    payload = {
        "round": "170_part2",
        "commit": _git_head(),
        "review_commit": "15f1260",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round170_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_4_live_authority_handoff_150": it4,
        "item_6_randomized_10_pairs": it6,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R170p2 #4 handoff_150 ok={it4['ok']} stale={it4['stale_refused']} omit={it4['omit_refused']} curr={it4['current_ok']} leaks={it4['post_revocation_leaks']}")
    print(f"R170p2 #6 10_pairs ok={it6['ok']} unidx={it6['unindexed_mean_ms']}ms idx={it6['indexed_mean_ms']}ms speedup={it6['speedup_x']}x diff=[{it6['min_diff_ms']},{it6['max_diff_ms']}]ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
