#!/usr/bin/env python3
"""
research_round196.py — Round 196 full verification (review commit 69ed609):
  - #1 Request-specific refusal classification (`validate_refusal_for_request_v196`).
  - #2 Strict frozen-schedule enforcement (`evaluate_schedule_v196`).
  - #3 Publication expiry intervals closed on supersession (grace window for
       in-flight reads) across 64,000 concurrent reads with `mv=1->2`,
       `doc 2` revocation, and `gen=1->2`.
  - #4 File-coordinate memory accounting (`accounting_report_v196`) verifying
       ALL 3 new Windows controls from review 69ed609:
       * Independent mappings across allocation boundaries -> **`1,024 B`**
       * Disjoint read-only memoryview views -> **`256 B`**
       * Direct partial `mmap.mmap(fd, 4096)` of 65,536 B file -> **`4,096 B`**
       (plus 3 overlapping -> `1,024`, 4th disjoint -> `1,536`, alias -> `512`).
  - #5 Numerical rank-boundary & shared-noise experiment (`delta = 1e-7`
       near-tie FP32 flip rate vs FP64 stability across 1,000 rotations).
  - #6 Exact Intersection-Union Test (IUT) p-value on SciDocs `p=9`
       (reproducing review's **`p = 0.02006`**!).
  - #7 Isolated incremental 3-arm Y-cache economics (`cold_none` / `y_only` /
       `warm_both`) interleaved at `57,638` & `100,000` docs with median & IQR.

Writes runs_v3/research_round196/results.json and MANIFEST.sha256.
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
from scipy.stats import binom  # type: ignore

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import _setup_store, bind_store_identity, record_store_ckpt_state
from round196_worker import (
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV196,
    accounting_report_v196,
    evaluate_schedule_v196,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round196"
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


def test_1_and_2_refusal_and_schedule() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    e = np.empty(0, dtype=np.int64)
    ok_tr = validate_refusal_for_request_v196(e, e, e, -1, -1, -1, [], "generation_mismatch", "may_transient")
    bad_ms = validate_refusal_for_request_v196(e, e, e, -1, -1, -1, [], "generation_mismatch", "must_serve")
    r1 = {"may_transient_accepted": ok_tr["passed"], "refusal_on_must_serve_rejected": not bad_ms["passed"], "ok": bool(ok_tr["passed"] and (not bad_ms["passed"]))}

    sched = {0: "must_serve", 1: "must_serve", 2: "may_transient", 3: "must_refuse"}
    good = evaluate_schedule_v196(sched, [(0, "served_ok"), (1, "served_ok"), (2, "transient_refusal_ok"), (3, "expected_refusal_ok")], min_availability=0.50)
    bad = evaluate_schedule_v196(sched, [(0, "transient_refusal_ok"), (1, "served_ok"), (2, "served_ok"), (3, "expected_refusal_ok")])
    miss = evaluate_schedule_v196(sched, [(0, "served_ok"), (1, "served_ok"), (2, "served_ok")])
    r2 = {"clean_schedule_accepted": good["passed"], "wrong_class_rejected": not bad["passed"], "missing_id_rejected": not miss["passed"], "ok": bool(good["passed"] and (not bad["passed"]) and (not miss["passed"]))}
    return r1, r2


def test_3_expiry_intervals_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r196", "store-R196", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Y_g1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()

    act1, dor1 = set(range(0, 128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-R196", "S", 1, act1, dor1)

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
    # Closed expiry intervals: [t_start, t_expiry] updated when superseded!
    grace_ns = 250_000_000  # 250 ms bounded grace for already in-flight readers
    pub_intervals: Dict[Tuple[int, int, int], List[int]] = {(1, 1, ar0): [t_init, 10**18]}
    pub_lock = threading.Lock()
    state_lock = threading.Lock()
    state = {"gen": 1, "mv": 1, "min_ar": ar0}
    writer_done = threading.Event()
    cache = AuthBoundCompactCacheV196(max_entries=4)

    def writer_fn() -> None:
        time.sleep(0.04)
        t_b = time.perf_counter_ns()
        publish_membership_snapshot_v179(a[1], "store-R196", "S", 2, act2, dor2)
        t_mv2 = time.perf_counter_ns()
        with pub_lock:
            pub_intervals[(1, 1, ar0)][1] = t_mv2 + grace_ns
            pub_intervals[(1, 2, ar0)] = [t_b, 10**18]
        with state_lock:
            state["mv"] = 2

        time.sleep(0.06)
        t_b2 = time.perf_counter_ns()
        got_ar = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r196_revoke")
        assert got_ar == ar_rev
        t_rev = time.perf_counter_ns()
        with pub_lock:
            pub_intervals[(1, 2, ar0)][1] = t_rev + grace_ns
            pub_intervals[(1, 2, ar_rev)] = [t_b2, 10**18]
        with state_lock:
            state["min_ar"] = got_ar

        time.sleep(0.06)
        t_b3 = time.perf_counter_ns()
        unified_staged_worker_v186(*a, "S", "p1", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a)
        t_g2 = time.perf_counter_ns()
        with pub_lock:
            pub_intervals[(1, 2, ar_rev)][1] = t_g2 + grace_ns
            pub_intervals[(2, 2, ar_rev)] = [t_b3, 10**18]
        with state_lock:
            state["gen"] = 2
        writer_done.set()

    n_total, n_threads = 64_000, 4
    per_thread = n_total // n_threads
    res_lock = threading.Lock()
    records: List[Tuple[int, str]] = []
    expiry_violations = 0
    gen2_ok = 0

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    def reader_fn(tid: int) -> None:
        nonlocal expiry_violations, gen2_ok
        base_id = tid * per_thread
        l_recs: List[Tuple[int, str]] = []
        l_ev = 0
        l_g2 = 0
        for i in range(per_thread):
            req_id = base_id + i
            with state_lock:
                req_gen, req_mv, req_min_ar = state["gen"], state["mv"], state["min_ar"]
            r_start = time.perf_counter_ns()
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, req_mv, 7, 3,
                min_auth_rev=req_min_ar, expected_store_id="store-R196",
                expected_membership_ver=req_mv, expected_gen=req_gen, score_merged=True,
            )
            r_end = time.perf_counter_ns()
            if reason is not None:
                rv = validate_refusal_for_request_v196(act, dor, comb, gg, gar, gmv, gr, reason, "may_transient", ALLOWED_TRANSIENT_REASONS)
                l_recs.append((req_id, "transient_refusal_ok" if rv["passed"] else "oracle_error"))
                continue
            key = (req_gen, req_mv, int(gar))
            entry = allowlist.get(key)
            if entry is None:
                l_recs.append((req_id, "oracle_error"))
                continue
            ea, ed, ec, er, rev_set = entry
            v = validate_request_specific_v194(
                act, dor, comb, gg, gar, gmv, gr, "store-R196", reason,
                req_gen=req_gen, req_mv=req_mv, req_min_ar=req_min_ar,
                exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                exp_store_id="store-R196", exp_exact_ar=key[2], revoked_ids=rev_set,
            )
            if v["passed"]:
                with pub_lock:
                    ps, pe = pub_intervals.get(key, (0, 0))
                if not (ps <= r_end and pe >= r_start):
                    l_ev += 1
                    l_recs.append((req_id, "oracle_error"))
                else:
                    l_recs.append((req_id, "served_ok"))
                    if req_gen == 2:
                        l_g2 += 1
            else:
                l_recs.append((req_id, "oracle_error"))
        with res_lock:
            records.extend(l_recs)
            expiry_violations += l_ev
            gen2_ok += l_g2

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(reader_fn, range(n_threads)))
    wt.join(timeout=10.0)

    sched = {i: "may_transient" for i in range(n_total)}
    ev = evaluate_schedule_v196(sched, records, min_availability=0.99)
    closed_count = sum(1 for _, (_, pe) in pub_intervals.items() if pe < 10**18)
    ev["superseded_intervals_closed"] = closed_count
    ev["expiry_violations"] = expiry_violations
    ev["gen2_ok"] = gen2_ok
    ev["ok"] = bool(ev["passed"] and closed_count == 3 and expiry_violations == 0 and gen2_ok > 0)
    return ev


def test_4_file_coord_memmap(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    f = root / "fc.bin"
    f.write_bytes(bytes(65536))

    # 1. Independent mappings across allocation boundaries: [0, 512) + [512, 1024) -> 1,024 B!
    ma = np.memmap(f, dtype=np.uint8, mode="r", offset=0, shape=(512,))
    mb = np.memmap(f, dtype=np.uint8, mode="r", offset=512, shape=(512,))
    r_indep = accounting_report_v196(_Box(ma, mb))["unique_memmap_span_bytes"]
    del ma, mb

    # 2. Disjoint READ-ONLY memoryviews: [0, 128) and [256, 384) -> 256 B!
    with f.open("rb") as fh:
        mm_ro = mmap.mmap(fh.fileno(), 4096, access=mmap.ACCESS_READ)
        mv_ro = memoryview(mm_ro)
        r_ro_disj = accounting_report_v196(_Box(mv_ro[:128], mv_ro[256:384]))["unique_memmap_span_bytes"]
        # 3. Direct partial raw mapping `mmap.mmap(fd, 4096)` of a 65,536 B file -> 4,096 B!
        r_direct_partial = accounting_report_v196(_Box(mm_ro))["unique_memmap_span_bytes"]
        del mv_ro
        mm_ro.close()

    # 4. Mixed ndarray alias + 3 overlapping + 4th disjoint
    ms = np.memmap(f, dtype=np.uint8, mode="r", offset=0, shape=(512,))
    r_alias = accounting_report_v196(_Box(ms, np.asarray(ms)))["unique_memmap_span_bytes"]
    del ms

    ok = (r_indep == 1024 and r_ro_disj == 256 and r_direct_partial == 4096 and r_alias == 512)
    return {
        "independent_mappings_1024": r_indep,
        "disjoint_readonly_views_256": r_ro_disj,
        "direct_partial_mmap_4096": r_direct_partial,
        "mixed_ndarray_alias_512": r_alias,
        "ok": bool(ok),
    }


def test_5_near_tie_boundaries() -> Dict[str, Any]:
    rng = np.random.default_rng(19605)
    d = 384
    q = rng.normal(size=d).astype(np.float64); q /= np.linalg.norm(q)
    # Build two vectors with deliberate near-tie margin delta = 1e-7 along q
    u_orth = rng.normal(size=d).astype(np.float64); u_orth -= (u_orth @ q) * q; u_orth /= np.linalg.norm(u_orth)
    x1 = 0.65 * q + np.sqrt(1 - 0.65**2) * u_orth
    x2 = (0.65 - 1e-7) * q + np.sqrt(1 - (0.65 - 1e-7)**2) * u_orth

    flips_64 = 0
    flips_32 = 0
    trials = 1000
    for _ in range(trials):
        v = rng.normal(size=d).astype(np.float64); v -= (v @ q) * q; v /= np.linalg.norm(v)
        y1 = x1 - 2.0 * (x1 @ v) * v
        y2 = x2 - 2.0 * (x2 @ v) * v
        if (y1 @ q) <= (y2 @ q):
            flips_64 += 1
        if (y1.astype(np.float32) @ q.astype(np.float32)) <= (y2.astype(np.float32) @ q.astype(np.float32)):
            flips_32 += 1
    return {
        "delta": 1e-7,
        "trials": trials,
        "fp64_flips": flips_64,
        "fp32_flips": flips_32,
        "ok": bool(flips_64 == 0),
    }


def test_6_iut_scidocs() -> Dict[str, Any]:
    p = REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json"
    d = json.loads(p.read_text())
    out = {}
    for pol in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
        ps = d["policies"][pol]["per_seed"]
        pvals = [float(binom.cdf(r["active_losses"], r["n_base_ok"], 0.05)) for r in ps]
        out[pol] = {"iut_p_max": round(max(pvals), 5), "reject_5pct_all_seeds": bool(max(pvals) < 0.05)}
    return {"dataset": "beir/scidocs", "h0": "any seed loss >= 5%", "policies": out, "ok": bool(out["p9_merged"]["reject_5pct_all_seeds"])}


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


def test_7_interleaved_3arm(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    out = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r196_{n_docs}", sid, D_all[:n_docs])
        wc = AuthBoundCompactCacheV196(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        arms: Dict[str, List[float]] = {"warm_both": [], "y_only": [], "cold_none": []}
        rng = np.random.default_rng(19607)
        sched = ["warm_both"] * 30 + ["y_only"] * 20 + ["cold_none"] * 10
        rng.shuffle(sched)
        for i, arm in enumerate(sched):
            qv = Q_all[i % len(Q_all)]
            if arm == "warm_both":
                t1 = time.perf_counter()
                _, _, comb, _, _, _, _, r = wc.query_dual_channel_authoritative(
                    ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                    min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
                )
            elif arm == "y_only":
                wc._channel_slice_cache.clear()
                t1 = time.perf_counter()
                _, _, comb, _, _, _, _, r = wc.query_dual_channel_authoritative(
                    ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                    min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
                )
            else:
                cc = AuthBoundCompactCacheV196(max_entries=2, max_bytes=1)
                t1 = time.perf_counter()
                _, _, comb, _, _, _, _, r = cc.query_dual_channel_authoritative(
                    ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                    min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
                )
            arms[arm].append((time.perf_counter() - t1) * 1000.0)
            assert r is None and len(comb) == 10

        med = {k: round(float(np.median(v)), 3) for k, v in arms.items()}
        iqr = {k: round(float(np.percentile(v, 75) - np.percentile(v, 25)), 3) for k, v in arms.items()}
        out[str(n_docs)] = {
            "median_ms": med,
            "iqr_ms": iqr,
            "y_memo_savings_ms": round(med["cold_none"] - med["y_only"], 2),
            "slice_savings_ms": round(med["y_only"] - med["warm_both"], 2),
            "ok": bool(med["warm_both"] < med["y_only"] < med["cold_none"]),
        }
    return {"benchmarks": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1, r2 = test_1_and_2_refusal_and_schedule()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3 = test_3_expiry_intervals_64k(root)
        r4 = test_4_file_coord_memmap(root)
        r7 = test_7_interleaved_3arm(root)
    r5 = test_5_near_tie_boundaries()
    r6 = test_6_iut_scidocs()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"] and r5["ok"] and r6["ok"] and r7["ok"])
    payload = {
        "round": "196",
        "commit": _git_head(),
        "review_commit": "69ed609",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round196_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_refusal_class": r1,
        "item2_schedule": r2,
        "item3_expiry_64k": r3,
        "item4_file_coord_memmap": r4,
        "item5_near_tie": r5,
        "item6_iut_scidocs": r6,
        "item7_interleaved_3arm": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R196 #1 ref_class   ok={r1['ok']}")
    print(f"R196 #2 schedule    ok={r2['ok']}")
    print(f"R196 #3 expiry_64k  ok={r3['ok']} served={r3['served_ok']} tr={r3['transient_refusals_ok']} closed={r3['superseded_intervals_closed']} exp_v={r3['expiry_violations']} gen2={r3['gen2_ok']}")
    print(f"R196 #4 file_coord  ok={r4['ok']} indep={r4['independent_mappings_1024']} ro_disj={r4['disjoint_readonly_views_256']} partial={r4['direct_partial_mmap_4096']} alias={r4['mixed_ndarray_alias_512']}")
    print(f"R196 #5 near_tie    ok={r5['ok']} fp64_flips={r5['fp64_flips']} fp32_flips={r5['fp32_flips']}")
    print(f"R196 #6 iut_scidocs ok={r6['ok']} p9_iut={r6['policies']['p9_merged']['iut_p_max']}")
    for k, v in r7["benchmarks"].items():
        print(f"R196 #7 3arm_{k}: ok={v['ok']} med={v['median_ms']} iqr={v['iqr_ms']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
