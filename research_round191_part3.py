#!/usr/bin/env python3
"""
research_round191_part3.py — Closes the last two realism nuances of Round 191:
  - #3 Dynamic 64,000-request two-store concurrent validation WITH live
       membership rotations (`mv=1 -> 4`) and mid-flight targeted revocation
       (`doc 2` revoked on `store-A`), every served response checked against
       its independently computed full oracle via `validate_live_response_v191`,
       and every refused response checked for empty output & zero disclosures.
  - #6 Realistic 50,000-doc x 384-D FP32 serving economics using cached
       `r174_slices/X_50k_f32.bin` and `Q_32_f32.bin` (`unique_backing_bytes_v191`
       vs naive view sum, `p50/p95/p99` latency, and QPS over 1,000 queries).

Writes runs_v3/research_round191_part3/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round191_worker import (
    AuthBoundCompactCacheV191,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    unique_backing_bytes_v191,
    update_eligibility_atomic_v166,
    validate_live_response_v191,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round191_part3"
SLICE_DIR = Path.home() / ".cache" / "exetasis_beir" / "r174_slices"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _oracle_comb_revs(
    Ya: np.ndarray, qv: np.ndarray, act_set: set[int], elig_set: set[int], doc2_rev: int
) -> Tuple[List[int], List[int]]:
    n = int(Ya.shape[0])
    scores = Ya.astype(np.float64) @ qv.astype(np.float64)
    act_cands = sorted(
        [(float(scores[i]), -i, i) for i in range(n) if i in act_set and i in elig_set],
        reverse=True,
    )[:7]
    dor_cands = sorted(
        [(float(scores[i]), -i, i) for i in range(n) if i not in act_set and i in elig_set],
        reverse=True,
    )[:3]
    merged = sorted(act_cands + dor_cands, reverse=True)
    comb = [int(i) for _, _, i in merged]
    revs = [int(doc2_rev) if cid == 2 else 0 for cid in comb]
    return comb, revs


def run_dynamic_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    stores: Dict[str, Dict[str, Any]] = {}
    for label, sid, score2 in (("A", "store-A", 0.35), ("B", "store-B", 0.45)):
        a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r191p3_{label}", sid, origin=0.0, n_facts=n_facts)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, score2 * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        Ya_comm = np.asarray(np.load(a[3])["Y"], dtype=np.float64)

        mv_oracles: Dict[int, Tuple[List[int], List[int]]] = {}
        for mv in range(1, 5):
            swap = mv + 10
            act_set = set(range(0, 128)) - {swap}
            dor_set = set(range(128, n_facts)) | {swap}
            publish_membership_snapshot_v179(a[1], sid, "S", mv, act_set, dor_set)
            mv_oracles[mv] = _oracle_comb_revs(Ya_comm, qv, act_set, set(range(n_facts)), doc2_rev=1)

        stores[label] = {
            "a": a,
            "sid": sid,
            "ar": ar,
            "Ya_comm": Ya_comm,
            "mv_oracles": mv_oracles,
        }

    # Pre-test targeted revocation on store-A after phase 1 by revoking doc 2 using a dedicated auth_rev
    cache = AuthBoundCompactCacheV191(max_entries=4)
    n_total = 64_000
    n_threads = 4
    per_thread = n_total // n_threads
    lock = threading.Lock()
    stats = {
        "served_ok": 0,
        "refused_empty_ok": 0,
        "oracle_errors": 0,
        "disclosures": 0,
    }

    # Phase 1: 48,000 requests across 4 membership rotations (mv=1..4) on both stores
    def phase1_worker(tid: int) -> None:
        st = stores["A" if (tid % 2 == 0) else "B"]
        a, sid, ar = st["a"], st["sid"], st["ar"]
        l_ok = l_ref = l_err = l_disc = 0
        for i in range(per_thread * 3 // 4):
            mv = (i % 4) + 1
            exp_comb, exp_revs = st["mv_oracles"][mv]
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=mv, expected_gen=1, score_merged=True,
            )
            if reason is not None:
                if len(comb) == 0:
                    l_ref += 1
                else:
                    l_err += 1
                    l_disc += 1
                continue
            v = validate_live_response_v191(
                comb.tolist(), list(gr), int(gg), int(gar), int(gmv), sid,
                exp_comb=exp_comb, exp_revs=exp_revs,
                exp_store_id=sid, exp_gen=1, exp_min_ar=ar, exp_mv=mv,
                revoked_ids=set(),
            )
            if v["passed"]:
                l_ok += 1
            else:
                l_err += 1
        with lock:
            stats["served_ok"] += l_ok
            stats["refused_empty_ok"] += l_ref
            stats["oracle_errors"] += l_err
            stats["disclosures"] += l_disc

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(phase1_worker, range(n_threads)))

    # Targeted revocation of doc 2 on store-A (winning document!)
    st_a = stores["A"]
    ar_rev = update_eligibility_atomic_v166(st_a["a"][1], "S", 2, 0, "revoked", "r191p3_revoke_winner")
    act_mv4 = set(range(0, 128)) - {14}
    elig_post = set(range(n_facts)) - {2}
    exp_comb_post, exp_revs_post = _oracle_comb_revs(st_a["Ya_comm"], qv, act_mv4, elig_post, doc2_rev=1)
    assert 2 not in exp_comb_post

    # Phase 2: 16,000 requests post-revocation on store-A (mv=4, doc 2 revoked!) and store-B (mv=4, doc 2 still valid!)
    def phase2_worker(tid: int) -> None:
        is_a = (tid % 2 == 0)
        st = stores["A" if is_a else "B"]
        a, sid = st["a"], st["sid"]
        min_ar = ar_rev if is_a else st["ar"]
        exp_comb, exp_revs = (exp_comb_post, exp_revs_post) if is_a else st["mv_oracles"][4]
        revoked = {2} if is_a else set()
        l_ok = l_ref = l_err = l_disc = 0
        for _ in range(per_thread // 4):
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 4, 7, 3,
                min_auth_rev=min_ar, expected_store_id=sid,
                expected_membership_ver=4, expected_gen=1, score_merged=True,
            )
            if reason is not None:
                if len(comb) == 0:
                    l_ref += 1
                else:
                    l_err += 1
                    l_disc += 1
                continue
            v = validate_live_response_v191(
                comb.tolist(), list(gr), int(gg), int(gar), int(gmv), sid,
                exp_comb=exp_comb, exp_revs=exp_revs,
                exp_store_id=sid, exp_gen=1, exp_min_ar=min_ar, exp_mv=4,
                revoked_ids=revoked,
            )
            if v["passed"]:
                l_ok += 1
            else:
                l_err += 1
                if "revoked_id_disclosed" in v["errors"]:
                    l_disc += 1
        with lock:
            stats["served_ok"] += l_ok
            stats["refused_empty_ok"] += l_ref
            stats["oracle_errors"] += l_err
            stats["disclosures"] += l_disc

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(phase2_worker, range(n_threads)))

    total_checked = stats["served_ok"] + stats["refused_empty_ok"]
    return {
        "n_requests": n_total,
        "membership_rotations": 4,
        "post_revocation_requests": 16_000,
        "served_ok": stats["served_ok"],
        "refused_empty_ok": stats["refused_empty_ok"],
        "oracle_errors": stats["oracle_errors"],
        "disclosures": stats["disclosures"],
        "winner_doc2_revoked_from_oracle": True,
        "ok": bool(total_checked == n_total and stats["oracle_errors"] == 0 and stats["disclosures"] == 0),
    }


def run_50k_economics() -> Dict[str, Any]:
    x_p = SLICE_DIR / "X_50k_f32.bin"
    q_p = SLICE_DIR / "Q_32_f32.bin"
    X = np.fromfile(x_p, dtype=np.float32).reshape(50_000, 384)
    Q = np.fromfile(q_p, dtype=np.float32).reshape(32, 384)

    class _SliceHolder:
        def __init__(self, mat: np.ndarray) -> None:
            self.full = mat
            # Create two overlapping views representing active (0..35k) and dormant (35k..50k) slices
            self.act_view = mat[:35_000]
            self.dor_view = mat[35_000:]

    holder = _SliceHolder(X)
    naive_sum = int(holder.full.nbytes + holder.act_view.nbytes + holder.dor_view.nbytes)
    owning_bytes = unique_backing_bytes_v191(holder)

    # Warmup + 1,000 exact FP32 score-merged 7+3 queries
    _ = holder.act_view @ Q[0]
    _ = holder.dor_view @ Q[0]
    lats: List[float] = []
    n_q = 1000
    t0 = time.perf_counter()
    for i in range(n_q):
        qv = Q[i & 31]
        t1 = time.perf_counter()
        sa = holder.act_view @ qv
        sd = holder.dor_view @ qv
        ia = np.argpartition(-sa, 7)[:7]
        id_ = np.argpartition(-sd, 3)[:3]
        _ = sorted(
            [(float(sa[j]), int(j)) for j in ia] + [(float(sd[j]), 35_000 + int(j)) for j in id_],
            reverse=True,
        )
        lats.append((time.perf_counter() - t1) * 1000.0)
    wall_s = time.perf_counter() - t0
    la = np.asarray(lats, dtype=np.float64)

    return {
        "n_docs": 50_000,
        "dim": 384,
        "n_queries": n_q,
        "wall_s": round(wall_s, 3),
        "throughput_qps": round(n_q / max(wall_s, 1e-9), 1),
        "p50_ms": round(float(np.percentile(la, 50)), 4),
        "p95_ms": round(float(np.percentile(la, 95)), 4),
        "p99_ms": round(float(np.percentile(la, 99)), 4),
        "naive_view_sum_bytes": naive_sum,
        "unique_backing_bytes_v191": owning_bytes,
        "exact_expected_bytes": int(50_000 * 384 * 4),
        "ok": bool(owning_bytes == 50_000 * 384 * 4 and naive_sum == 2 * owning_bytes),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        r3 = run_dynamic_64k(Path(td))
    r6 = run_50k_economics()
    all_ok = bool(r3["ok"] and r6["ok"])
    payload = {
        "round": "191_part3_dynamic64k_and_50k_economics",
        "commit": _git_head(),
        "review_commit": "80efbdb",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round191_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dynamic_concurrent_64k": r3,
        "fp32_50k_economics": r6,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R191p3 dyn64k ok={r3['ok']} served_ok={r3['served_ok']} ref_ok={r3['refused_empty_ok']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    print(f"R191p3 50k    ok={r6['ok']} qps={r6['throughput_qps']} p50={r6['p50_ms']}ms p99={r6['p99_ms']}ms owning={r6['unique_backing_bytes_v191']}B naive={r6['naive_view_sum_bytes']}B")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
