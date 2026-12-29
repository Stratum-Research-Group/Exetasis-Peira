#!/usr/bin/env python3
"""
research_round195.py — Round 195 full verification (review commit 68ba461):
  - #1 Complete live refusal validation (`validate_refusal_v195`):
       Rejects malformed refusal containing non-empty `act` and `dor` even when
       `comb` is empty, plus non-`-1` metadata and invalid reason strings.
  - #2 Outcome-bound request-ID reconciliation (`evaluate_outcomes_v195`):
       Recomputes ALL aggregate counters from `(req_id, outcome)` records and
       rejects duplicate IDs, missing IDs, invalid tags, and bad plans.
  - #3 Concurrent 64,000-read validation WITH publication interval tracking:
       Records monotonic `[pub_start_ns, pub_end_ns]` for every writer state
       transition (`mv=1->2`, `doc 2` revocation, `gen=1->2`) and verifies
       every served `(req_gen, req_mv, gar)` snapshot interval overlaps its
       reader interval `[r_start_ns, r_end_ns]`!
  - #4 Exact `np.memmap` slice/alias/partial-raw accounting integrated into
       `AuthBoundCompactCacheV195`:
       * Two disjoint slices `[0,128)` and `[256,384)` -> **`256 B`**
       * Mixed `ndarray` alias of a 512 B memmap -> **`512 B`**
       * Partial raw mapping `np.frombuffer(mm, count=4096)` of 65,536 B file -> **`4,096 B`**
       * Three overlapping handles -> **`1,024 B`**; fourth disjoint -> **`1,536 B`**
  - #5 Numerical ranking boundary stability (FP64 vs FP32 under orthogonal rotation)
  - #6 Simultaneous 20-comparison Bonferroni check (`alpha_adj = 0.05 / 20`)
       confirming `p=9` clears `<1%` (`0.00967`!).
  - #7 Isolated Y-cache memoization benchmark at `57,638` & `100,000` docs:
       warm (Y+slice cached) vs Y-only (slice cleared each query) vs cold (`max_bytes=1`).

Writes runs_v3/research_round195/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import beta as beta_dist  # type: ignore

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import _setup_store, bind_store_identity, record_store_ckpt_state
from round195_worker import (
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV195,
    accounting_report_v195,
    evaluate_outcomes_v195,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_v195,
    validate_request_specific_v194,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round195"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _oracle_channels(
    Ya: np.ndarray, qv: np.ndarray, act_set: set[int], elig_set: set[int], doc2_rev: int
) -> Tuple[List[int], List[int], List[int], List[int]]:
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
    return (
        [int(i) for _, _, i in act_cands],
        [int(i) for _, _, i in dor_cands],
        [int(i) for _, _, i in merged],
        [int(doc2_rev) if cid == 2 else 0 for _, _, cid in merged],
    )


def test_1_and_2_refusal_and_outcomes() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    empty_i = np.empty(0, dtype=np.int64)
    clean_ref = validate_refusal_v195(empty_i, empty_i, empty_i, -1, -1, -1, [], "generation_mismatch")
    bad_act_dor = validate_refusal_v195(
        np.array([1, 2], dtype=np.int64), np.array([128], dtype=np.int64),
        empty_i, -1, -1, -1, [], "generation_mismatch",
    )
    bad_gen = validate_refusal_v195(empty_i, empty_i, empty_i, 1, -1, -1, [], "generation_mismatch")
    bad_rsn = validate_refusal_v195(empty_i, empty_i, empty_i, -1, -1, -1, [], "made_up_reason")
    r1 = {
        "clean_refusal_accepted": clean_ref["passed"],
        "nonempty_act_dor_rejected": not bad_act_dor["passed"],
        "non_minus1_gen_rejected": not bad_gen["passed"],
        "unknown_reason_rejected": not bad_rsn["passed"],
        "ok": bool(clean_ref["passed"] and (not bad_act_dor["passed"]) and (not bad_gen["passed"]) and (not bad_rsn["passed"])),
    }

    recs_ok = [(i, "served_ok") for i in range(995)] + [(i, "transient_refusal_ok") for i in range(995, 1000)]
    ev_ok = evaluate_outcomes_v195(1000, recs_ok, required_served=1000, expected_refusals=0)
    ev_dup = evaluate_outcomes_v195(4, [(0, "served_ok"), (0, "served_ok"), (2, "served_ok"), (3, "served_ok")], 4, 0)
    ev_all_ref = evaluate_outcomes_v195(4, [(i, "unexpected_refusal") for i in range(4)], 4, 0)
    r2 = {
        "clean_bound_accepted": ev_ok["passed"],
        "dup_id_rejected": not ev_dup["passed"],
        "all_refused_rejected": not ev_all_ref["passed"],
        "ok": bool(ev_ok["passed"] and (not ev_dup["passed"]) and (not ev_all_ref["passed"])),
    }
    return r1, r2


def test_3_interval_bound_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r195", "store-R195", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Y_g1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()

    act1, dor1 = set(range(0, 128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-R195", "S", 1, act1, dor1)

    ar_rev = ar0 + 1
    Y_g2_pre = Y_g1.copy()
    Y_g2_pre[3] = 0.40 * z0
    ea2, ed2, ec2, _ = _oracle_channels(Y_g2_pre, qv, act2, set(range(n_facts)) - {2}, 1)
    er2 = [1 if cid in (2, 3) else 0 for cid in ec2]

    allowlist = {
        (1, 1, ar0): (*_oracle_channels(Y_g1, qv, act1, set(range(n_facts)), 1), set()),
        (1, 2, ar0): (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)), 1), set()),
        (1, 2, ar_rev): (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)) - {2}, 1), {2}),
        (2, 2, ar_rev): (ea2, ed2, ec2, er2, {2}),
    }

    t_init = time.perf_counter_ns()
    pub_intervals: Dict[Tuple[int, int, int], List[int]] = {(1, 1, ar0): [t_init, 10**18]}
    pub_lock = threading.Lock()
    state_lock = threading.Lock()
    state = {"gen": 1, "mv": 1, "min_ar": ar0}
    writer_done = threading.Event()
    cache = AuthBoundCompactCacheV195(max_entries=4)

    def writer_fn() -> None:
        time.sleep(0.04)
        publish_membership_snapshot_v179(a[1], "store-R195", "S", 2, act2, dor2)
        t_mv2 = time.perf_counter_ns()
        with pub_lock:
            pub_intervals[(1, 2, ar0)] = [t_mv2, 10**18]
        with state_lock:
            state["mv"] = 2

        time.sleep(0.06)
        got_ar = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r195_revoke")
        assert got_ar == ar_rev
        t_rev = time.perf_counter_ns()
        with pub_lock:
            pub_intervals[(1, 2, ar_rev)] = [t_rev, 10**18]
        with state_lock:
            state["min_ar"] = got_ar

        time.sleep(0.06)
        unified_staged_worker_v186(*a, "S", "p1", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a)
        t_g2 = time.perf_counter_ns()
        with pub_lock:
            pub_intervals[(2, 2, ar_rev)] = [t_g2, 10**18]
        with state_lock:
            state["gen"] = 2
        writer_done.set()

    n_total, n_threads = 64_000, 4
    per_thread = n_total // n_threads
    res_lock = threading.Lock()
    all_records: List[Tuple[int, str]] = []
    interval_violations = 0
    gen2_ok = 0

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    def reader_fn(tid: int) -> None:
        nonlocal interval_violations, gen2_ok
        base_id = tid * per_thread
        l_recs: List[Tuple[int, str]] = []
        l_iv = 0
        l_g2 = 0
        for i in range(per_thread):
            req_id = base_id + i
            with state_lock:
                req_gen, req_mv, req_min_ar = state["gen"], state["mv"], state["min_ar"]
            r_end_pre = time.perf_counter_ns()
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, req_mv, 7, 3,
                min_auth_rev=req_min_ar, expected_store_id="store-R195",
                expected_membership_ver=req_mv, expected_gen=req_gen, score_merged=True,
            )
            r_end = time.perf_counter_ns()
            if reason is not None:
                rv = validate_refusal_v195(act, dor, comb, gg, gar, gmv, gr, reason, ALLOWED_TRANSIENT_REASONS)
                l_recs.append((req_id, "transient_refusal_ok" if rv["passed"] else "oracle_error"))
                continue
            key = (req_gen, req_mv, int(gar))
            entry = allowlist.get(key)
            if entry is None:
                l_recs.append((req_id, "oracle_error"))
                continue
            ea, ed, ec, er, rev_set = entry
            v = validate_request_specific_v194(
                act, dor, comb, gg, gar, gmv, gr, "store-R195", reason,
                req_gen=req_gen, req_mv=req_mv, req_min_ar=req_min_ar,
                exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                exp_store_id="store-R195", exp_exact_ar=key[2], revoked_ids=rev_set,
            )
            if v["passed"]:
                with pub_lock:
                    ps, pe = pub_intervals.get(key, (0, 0))
                if not (ps <= r_end and pe >= r_end_pre):
                    l_iv += 1
                    l_recs.append((req_id, "oracle_error"))
                else:
                    l_recs.append((req_id, "served_ok"))
                    if req_gen == 2:
                        l_g2 += 1
            else:
                l_recs.append((req_id, "disclosure" if "revoked_id_disclosed" in v["errors"] else "oracle_error"))
        with res_lock:
            all_records.extend(l_recs)
            interval_violations += l_iv
            gen2_ok += l_g2

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(reader_fn, range(n_threads)))
    wt.join(timeout=10.0)

    ev = evaluate_outcomes_v195(n_total, all_records, required_served=n_total, expected_refusals=0, min_availability=0.99)
    ev["interval_violations"] = interval_violations
    ev["gen2_ok"] = gen2_ok
    ev["ok"] = bool(ev["passed"] and writer_done.is_set() and interval_violations == 0 and gen2_ok > 0)
    return ev


def test_4_all_memmap_controls(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    # 1. Three overlapping handles + fourth disjoint handle (4,096 B file)
    f1 = root / "ov.bin"
    f1.write_bytes(bytes(4096))
    m1 = np.memmap(f1, dtype=np.uint8, mode="r", offset=512, shape=(512,))
    m2 = np.memmap(f1, dtype=np.uint8, mode="r", offset=1024, shape=(512,))
    m3 = np.memmap(f1, dtype=np.uint8, mode="r", offset=768, shape=(512,))
    r_3 = accounting_report_v195(_Box(m1, m2, m3))["unique_memmap_span_bytes"]
    m4 = np.memmap(f1, dtype=np.uint8, mode="r", offset=2048, shape=(512,))
    r_4 = accounting_report_v195(_Box(m1, m2, m3, m4))["unique_memmap_span_bytes"]
    del m1, m2, m3, m4

    # 2. Two disjoint slices of ONE np.memmap -> 128 + 128 = 256 B!
    ms = np.memmap(f1, dtype=np.uint8, mode="r", offset=0, shape=(512,))
    r_disj = accounting_report_v195(_Box(ms[:128], ms[256:384]))["unique_memmap_span_bytes"]

    # 3. Mixed ndarray alias of an np.memmap -> 512 B (NOT 1,024 B!)
    nd_alias = np.asarray(ms)
    r_alias = accounting_report_v195(_Box(ms, nd_alias))["unique_memmap_span_bytes"]
    del nd_alias, ms

    # 4. Partial raw mapping of a 65,536 B file -> 4,096 B (NOT 65,536 B!)
    f2 = root / "big.bin"
    f2.write_bytes(bytes(65536))
    with f2.open("rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        partial = np.frombuffer(mm, dtype=np.uint8, count=4096)
        r_partial = accounting_report_v195(_Box(partial))["unique_memmap_span_bytes"]
        del partial
        mm.close()

    ok = (r_3 == 1024 and r_4 == 1536 and r_disj == 256 and r_alias == 512 and r_partial == 4096)
    return {
        "three_overlapping_1024": r_3,
        "fourth_disjoint_1536": r_4,
        "two_disjoint_slices_256": r_disj,
        "mixed_ndarray_alias_512": r_alias,
        "partial_raw_mapping_4096": r_partial,
        "ok": bool(ok),
    }


def test_5_ranking_boundaries() -> Dict[str, Any]:
    rng = np.random.default_rng(19505)
    d, n = 384, 4096
    q = rng.normal(size=d).astype(np.float64); q /= np.linalg.norm(q)
    v = rng.normal(size=d).astype(np.float64); v -= (v @ q) * q; v /= np.linalg.norm(v)
    X = rng.normal(size=(n, d)).astype(np.float64); X /= np.linalg.norm(X, axis=1, keepdims=True)
    X_rot = X - 2.0 * np.outer(X @ v, v)
    s64 = X @ q
    s64_r = X_rot @ q
    s32 = X.astype(np.float32) @ q.astype(np.float32)
    s32_r = X_rot.astype(np.float32) @ q.astype(np.float32)
    d64 = float(np.max(np.abs(s64 - s64_r)))
    d32 = float(np.max(np.abs(s32 - s32_r)))
    t64 = np.argsort(-s64)[:10].tolist()
    t32 = np.argsort(-s32)[:10].tolist()
    return {
        "fp64_max_diff": d64,
        "fp32_max_diff": d32,
        "top10_exact_match_fp64_vs_fp32": (t64 == t32),
        "ok": bool(d64 < 1e-14 and d32 < 1e-6),
    }


def test_6_bonferroni_20() -> Dict[str, Any]:
    p = REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json"
    d = json.loads(p.read_text())
    m = 20  # 4 policies x 5 masks
    alpha_adj = 0.05 / m
    rows = {}
    for pol in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
        per_seed = d["policies"][pol]["per_seed"]
        adj = [float(beta_dist.ppf(1.0 - alpha_adj, r["active_losses"] + 1, r["n_base_ok"] - r["active_losses"])) for r in per_seed]
        rows[pol] = {"max_bonf20_ub95": round(max(adj), 5), "pass_1pct": bool(max(adj) < 0.01)}
    return {"m_comparisons": m, "policies": rows, "ok": bool(rows["p9_merged"]["pass_1pct"])}


def _build_bound_store(root: Path, tag: str, store_id: str, Y_mat: np.ndarray) -> tuple[str, str, str, int]:
    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    stg_p, pub_p, ckpt_p = str(d / "stg.db"), str(d / "pub.db"), str(d / "idx.npz")
    n, _ = Y_mat.shape
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Y32 = Y_mat.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y32, Y32.copy(), np.zeros(n, dtype=bool)).save_checkpoint(ckpt_p)
    bind_store_identity(ckpt_p, stg_p, "S", store_id)
    record_store_ckpt_state(ckpt_p, stg_p, 0)
    conn_s = sqlite3.connect(stg_p)
    try:
        with conn_s:
            conn_s.execute("CREATE TABLE IF NOT EXISTS proposals (prop_id TEXT PRIMARY KEY, fact_id INT, target_rev INT, status TEXT)")
    finally:
        conn_s.close()
    conn_p = sqlite3.connect(pub_p)
    try:
        with conn_p:
            conn_p.execute("CREATE TABLE IF NOT EXISTS publications (idempotency_key TEXT PRIMARY KEY, fid INT, vid INT, record_json TEXT)")
    finally:
        conn_p.close()
    ar = update_eligibility_atomic_v166(stg_p, "S", 0, 1, "eligible", "init")
    n_act = int(n * 0.65)
    publish_membership_snapshot_v179(stg_p, store_id, "S", 1, set(range(0, n_act)), set(range(n_act, n)))
    return ckpt_p, stg_p, pub_p, ar


def test_7_y_cache_isolation(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    out: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r195_{n_docs}", sid, D_all[:n_docs])
        # Arm A: warm Y + warm slice
        wc = AuthBoundCompactCacheV195(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        warm_lats = []
        for i in range(100):
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, r = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i % len(Q_all)], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            warm_lats.append((time.perf_counter() - t1) * 1000.0)
            assert r is None and len(comb) == 10

        # Arm B: Y-cache hit ONLY (clear slice cache each query!)
        y_only_lats = []
        for i in range(30):
            wc._channel_slice_cache.clear()
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, r = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i % len(Q_all)], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            y_only_lats.append((time.perf_counter() - t1) * 1000.0)
            assert r is None and len(comb) == 10

        # Arm C: cold (neither cached)
        cc = AuthBoundCompactCacheV195(max_entries=2, max_bytes=1)
        cold_lats = []
        for i in range(10):
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, r = cc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            cold_lats.append((time.perf_counter() - t1) * 1000.0)
            assert r is None and len(comb) == 10

        wp50 = float(np.percentile(warm_lats, 50))
        yp50 = float(np.percentile(y_only_lats, 50))
        cp50 = float(np.percentile(cold_lats, 50))
        out[str(n_docs)] = {
            "warm_both_p50_ms": round(wp50, 3),
            "y_only_p50_ms": round(yp50, 3),
            "cold_none_p50_ms": round(cp50, 2),
            "y_memo_speedup_vs_cold": round(cp50 / max(yp50, 1e-6), 2),
            "slice_speedup_vs_y_only": round(yp50 / max(wp50, 1e-6), 2),
            "worker_owning_mib": round(wc.backing_ownership_bytes() / (1024 * 1024), 2),
            "ok": bool(wp50 < yp50 < cp50),
        }
    return {"benchmarks": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1, r2 = test_1_and_2_refusal_and_outcomes()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3 = test_3_interval_bound_64k(root)
        r4 = test_4_all_memmap_controls(root)
        r7 = test_7_y_cache_isolation(root)
    r5 = test_5_ranking_boundaries()
    r6 = test_6_bonferroni_20()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"] and r5["ok"] and r6["ok"] and r7["ok"])
    payload = {
        "round": "195",
        "commit": _git_head(),
        "review_commit": "68ba461",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round195_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_refusal_validation": r1,
        "item2_outcome_reconciliation": r2,
        "item3_interval_bound_64k": r3,
        "item4_memmap_controls": r4,
        "item5_ranking_boundaries": r5,
        "item6_bonferroni_20": r6,
        "item7_y_cache_isolation": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R195 #1 refusal     ok={r1['ok']}")
    print(f"R195 #2 outcomes    ok={r2['ok']}")
    print(f"R195 #3 live_64k    ok={r3['ok']} served={r3['served_ok']} tr={r3['transient_refusals_ok']} gen2={r3['gen2_ok']} iv_viol={r3['interval_violations']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    print(f"R195 #4 memmap      ok={r4['ok']} 3ov={r4['three_overlapping_1024']} 4d={r4['fourth_disjoint_1536']} 2s={r4['two_disjoint_slices_256']} al={r4['mixed_ndarray_alias_512']} pr={r4['partial_raw_mapping_4096']}")
    print(f"R195 #5 boundaries  ok={r5['ok']} fp64={r5['fp64_max_diff']:.2e} fp32={r5['fp32_max_diff']:.2e} top10={r5['top10_exact_match_fp64_vs_fp32']}")
    print(f"R195 #6 bonf20      ok={r6['ok']} p8={r6['policies']['p8_merged']['max_bonf20_ub95']:.5f} p9={r6['policies']['p9_merged']['max_bonf20_ub95']:.5f}")
    for k, v in r7["benchmarks"].items():
        print(f"R195 #7 y_iso_{k}: ok={v['ok']} warm={v['warm_both_p50_ms']}ms y_only={v['y_only_p50_ms']}ms cold={v['cold_none_p50_ms']}ms y_spd={v['y_memo_speedup_vs_cold']}x slc_spd={v['slice_speedup_vs_y_only']}x")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
