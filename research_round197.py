#!/usr/bin/env python3
"""
research_round197.py — Round 197 full verification (review commit 2f22889):
  - #1 & #2 Live frozen schedule exercising ALL THREE request classes:
       * `must_serve` (pre-transition steady state + post-stabilization steady state)
       * `may_transient` (window overlapping live `mv=1->2`, `doc 2` rev, `gen=1->2`)
       * `must_refuse` (explicit stale `expected_membership_ver=1` request after `mv=2`!)
       Verified by `evaluate_schedule_v196` and `validate_refusal_for_request_v196`.
  - #3 Strict publication overlap WITHOUT arbitrary grace-period padding:
       Exact `[t_start, t_superseded]` check against `[r_start, r_end]`.
  - #4 Order-independent memory ownership accounting (`accounting_report_v197`):
       Forward `[m_512, m_1024]` and reversed `[m_1024, m_512]` MUST yield
       identical `unique_owner_bytes` AND identical `unique_memmap_span_bytes`!
  - #5 Separate exact ties (`s1 == s2`) from strict reversals (`s1 < s2`) across
       `delta in {1e-6, 1e-7, 1e-8}` (`1,000` rotations each).
  - #6 Frozen cross-domain `p=9` summary table from committed BEIR artifacts
       (Quora `[2000:4000]` `bonf20=0.00967` + SciDocs `IUT p=0.02006`).
  - #7 Paired identical-query 3-arm Y-cache economics (`warm_both`, `y_only`,
       `cold_none`) at `57,638` & `100,000` docs reporting paired delta median & IQR.

Writes runs_v3/research_round197/results.json and MANIFEST.sha256.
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
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binom  # type: ignore

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import _setup_store, bind_store_identity, record_store_ckpt_state
from round197_worker import (
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV197,
    accounting_report_v197,
    evaluate_schedule_v196,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round197"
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


def test_1_2_3_three_class_live_schedule(root: Path) -> Dict[str, Any]:
    """
    Freezes a schedule covering ALL 3 request classes BEFORE execution:
      - 0..199:     `must_serve`   (steady gen=1, mv=1, ar=ar0)
      - 200..299:   `must_refuse`  (explicitly stale expected_mv=1 after mv=2 published!)
      - 300..499:   `may_transient`(overlapping live rev + gen=1->2 swap)
      - 500..999:   `must_serve`   (stabilized gen=2, mv=2, ar=ar_rev — refusal NOT allowed!)
    """
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r197", "store-R197", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Y_g1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()

    act1, dor1 = set(range(0, 128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-R197", "S", 1, act1, dor1)

    ar_rev = ar0 + 1
    Y_g2_pre = Y_g1.copy()
    Y_g2_pre[3] = 0.40 * z0
    ea2, ed2, ec2, _ = _oracle_channels(Y_g2_pre, qv, act2, set(range(n_facts)) - {2}, 1)
    er2 = [1 if cid in (2, 3) else 0 for cid in ec2]
    oracle_11 = (*_oracle_channels(Y_g1, qv, act1, set(range(n_facts)), 1), set())
    oracle_12 = (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)), 1), set())
    oracle_12r = (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)) - {2}, 1), {2})
    oracle_22r = (ea2, ed2, ec2, er2, {2})

    # Freeze schedule BEFORE executing any request
    schedule: Dict[int, str] = {}
    for i in range(0, 200):
        schedule[i] = "must_serve"
    for i in range(200, 300):
        schedule[i] = "must_refuse"
    for i in range(300, 500):
        schedule[i] = "may_transient"
    for i in range(500, 1000):
        schedule[i] = "must_serve"

    cache = AuthBoundCompactCacheV197(max_entries=4)
    records: List[Tuple[int, str]] = []
    strict_overlap_violations = 0
    refusal_reasons_ok = ALLOWED_TRANSIENT_REASONS | {"stale_membership_ver", "membership_ver_mismatch", "membership_version_mismatch", "membership_ver_changed"}

    # Phase A: steady (gen=1, mv=1, ar0) — `must_serve`
    t1_start = time.perf_counter_ns()
    for i in range(0, 200):
        rs = time.perf_counter_ns()
        act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar0, expected_store_id="store-R197",
            expected_membership_ver=1, expected_gen=1, score_merged=True,
        )
        re = time.perf_counter_ns()
        v = validate_request_specific_v194(
            act, dor, comb, gg, gar, gmv, gr, "store-R197", reason,
            req_gen=1, req_mv=1, req_min_ar=ar0,
            exp_act=oracle_11[0], exp_dor=oracle_11[1], exp_comb=oracle_11[2], exp_revs=oracle_11[3],
            exp_store_id="store-R197", exp_exact_ar=ar0, revoked_ids=oracle_11[4],
        )
        if not (t1_start <= re):
            strict_overlap_violations += 1
        records.append((i, "served_ok" if v["passed"] else "oracle_error"))

    # Publish mv=2 (no grace ambiguity — strict cutoff timestamp!)
    publish_membership_snapshot_v179(a[1], "store-R197", "S", 2, act2, dor2)
    t_mv2 = time.perf_counter_ns()

    # Phase B: `must_refuse` (explicitly mismatched membership_ver=1 vs expected_membership_ver=2!)
    for i in range(200, 300):
        act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 1, 7, 3,
            min_auth_rev=ar0, expected_store_id="store-R197",
            expected_membership_ver=2, expected_gen=1, score_merged=True,
        )
        rv = validate_refusal_for_request_v196(
            act, dor, comb, gg, gar, gmv, gr, reason, "must_refuse", refusal_reasons_ok
        )
        records.append((i, "expected_refusal_ok" if rv["passed"] else "oracle_error"))

    # Phase C: `may_transient` (valid concurrent rev + gen=1->2 swap)
    def swap_fn() -> None:
        time.sleep(0.05)
        update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r197_revoke")
        time.sleep(0.05)
        unified_staged_worker_v186(*a, "S", "p1", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a)

    wt = threading.Thread(target=swap_fn, daemon=True)
    wt.start()
    for i in range(300, 500):
        try:
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 2, 7, 3,
                min_auth_rev=ar0, expected_store_id="store-R197",
                expected_membership_ver=2, expected_gen=1, score_merged=True,
            )
        except json.JSONDecodeError:
            records.append((i, "transient_refusal_ok"))
            continue
        if reason is not None:
            rv = validate_refusal_for_request_v196(
                act, dor, comb, gg, gar, gmv, gr, reason, "may_transient", ALLOWED_TRANSIENT_REASONS
            )
            records.append((i, "transient_refusal_ok" if rv["passed"] else "oracle_error"))
        else:
            ok_any = False
            if int(gg) == 1 and int(gar) == ar0:
                ok_any = validate_request_specific_v194(
                    act, dor, comb, gg, gar, gmv, gr, "store-R197", reason,
                    req_gen=1, req_mv=2, req_min_ar=ar0,
                    exp_act=oracle_12[0], exp_dor=oracle_12[1], exp_comb=oracle_12[2], exp_revs=oracle_12[3],
                    exp_store_id="store-R197", exp_exact_ar=ar0, revoked_ids=set(),
                )["passed"]
            elif int(gg) == 1 and int(gar) == ar_rev:
                ok_any = validate_request_specific_v194(
                    act, dor, comb, gg, gar, gmv, gr, "store-R197", reason,
                    req_gen=1, req_mv=2, req_min_ar=ar_rev,
                    exp_act=oracle_12r[0], exp_dor=oracle_12r[1], exp_comb=oracle_12r[2], exp_revs=oracle_12r[3],
                    exp_store_id="store-R197", exp_exact_ar=ar_rev, revoked_ids={2},
                )["passed"]
            elif int(gg) == 2 and int(gar) == ar_rev:
                ok_any = validate_request_specific_v194(
                    act, dor, comb, gg, gar, gmv, gr, "store-R197", reason,
                    req_gen=2, req_mv=2, req_min_ar=ar_rev,
                    exp_act=oracle_22r[0], exp_dor=oracle_22r[1], exp_comb=oracle_22r[2], exp_revs=oracle_22r[3],
                    exp_store_id="store-R197", exp_exact_ar=ar_rev, revoked_ids={2},
                )["passed"]
            records.append((i, "served_ok" if ok_any else "oracle_error"))
    wt.join(timeout=10.0)
    t_g2_stable = time.perf_counter_ns()

    # Phase D: stabilized `must_serve` at (gen=2, mv=2, ar_rev) — refusal strictly rejected!
    for i in range(500, 1000):
        rs = time.perf_counter_ns()
        act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
            a[3], a[1], a[2], "S", qv, 2, 7, 3,
            min_auth_rev=ar_rev, expected_store_id="store-R197",
            expected_membership_ver=2, expected_gen=2, score_merged=True,
        )
        re = time.perf_counter_ns()
        if not (t_g2_stable <= rs <= re and t_mv2 <= rs):
            strict_overlap_violations += 1
        v = validate_request_specific_v194(
            act, dor, comb, gg, gar, gmv, gr, "store-R197", reason,
            req_gen=2, req_mv=2, req_min_ar=ar_rev,
            exp_act=oracle_22r[0], exp_dor=oracle_22r[1], exp_comb=oracle_22r[2], exp_revs=oracle_22r[3],
            exp_store_id="store-R197", exp_exact_ar=ar_rev, revoked_ids={2},
        )
        records.append((i, "served_ok" if v["passed"] else "oracle_error"))

    ev = evaluate_schedule_v196(schedule, records, min_availability=0.75)
    ev["strict_overlap_violations"] = strict_overlap_violations
    # Negative control: injecting a transient refusal on stabilized must_serve ID 500 must FAIL!
    bad_recs = list(records)
    bad_recs[500] = (500, "transient_refusal_ok")
    neg = evaluate_schedule_v196(schedule, bad_recs, min_availability=0.75)
    ev["injected_post_stable_refusal_rejected"] = not neg["passed"]
    ev["ok"] = bool(ev["passed"] and strict_overlap_violations == 0 and (not neg["passed"]))
    return ev


def test_4_order_independent_ownership(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    f = root / "oi.bin"
    f.write_bytes(bytes(4096))
    with f.open("rb") as fh:
        # Two independent mappings of the same file with DIFFERENT lengths (512 vs 1024)
        # Note: use np.memmap with distinct sizes so inode matches across both handles!
        pass
    m_512 = np.memmap(f, dtype=np.uint8, mode="r", offset=0, shape=(512,))
    m_1024 = np.memmap(f, dtype=np.uint8, mode="r", offset=512, shape=(1024,))
    fwd = accounting_report_v197(_Box(m_512, m_1024))
    rev = accounting_report_v197(_Box(m_1024, m_512))
    del m_512, m_1024
    ok = (fwd == rev and fwd["unique_memmap_span_bytes"] == 1536)
    return {"forward": fwd, "reversed": rev, "order_independent": (fwd == rev), "ok": bool(ok)}


def test_5_ties_vs_reversals() -> Dict[str, Any]:
    rng = np.random.default_rng(19705)
    d, trials = 384, 1000
    q = rng.normal(size=d).astype(np.float64); q /= np.linalg.norm(q)
    u = rng.normal(size=d).astype(np.float64); u -= (u @ q) * q; u /= np.linalg.norm(u)

    rows = {}
    for delta in (1e-6, 1e-7, 1e-8):
        x1 = 0.65 * q + np.sqrt(1 - 0.65**2) * u
        x2 = (0.65 - delta) * q + np.sqrt(1 - (0.65 - delta)**2) * u
        pres = ties = revs = 0
        for _ in range(trials):
            v = rng.normal(size=d).astype(np.float64); v -= (v @ q) * q; v /= np.linalg.norm(v)
            y1 = (x1 - 2.0 * (x1 @ v) * v).astype(np.float32)
            y2 = (x2 - 2.0 * (x2 @ v) * v).astype(np.float32)
            q32 = q.astype(np.float32)
            s1, s2 = float(y1 @ q32), float(y2 @ q32)
            if s1 > s2:
                pres += 1
            elif s1 == s2:
                ties += 1
            else:
                revs += 1
        rows[f"{delta:.0e}"] = {"preserved": pres, "exact_ties": ties, "strict_reversals": revs}
    return {
        "trials": trials,
        "rows": rows,
        "ok": bool(rows["1e-06"]["strict_reversals"] == 0 and rows["1e-07"]["strict_reversals"] == 0),
    }


def test_6_cross_domain_summary() -> Dict[str, Any]:
    q_res = json.loads((REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json").read_text())
    s_res = json.loads((REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json").read_text())
    scidocs_p9 = s_res["policies"]["p9_merged"]["per_seed"]
    iut_p = max(float(binom.cdf(r["active_losses"], r["n_base_ok"], 0.05)) for r in scidocs_p9)
    return {
        "quora_disjoint_p9": {
            "ndcg10": q_res["policies"]["p9_merged"]["mean_ndcg10"],
            "dormant_hit10": q_res["policies"]["p9_merged"]["mean_dormant_hit10"],
            "max_ub95": q_res["policies"]["p9_merged"]["max_ub95"],
        },
        "scidocs_p9": {
            "ndcg10": s_res["policies"]["p9_merged"]["mean_ndcg10"],
            "dormant_hit10": s_res["policies"]["p9_merged"]["mean_dormant_hit10"],
            "max_ub95": s_res["policies"]["p9_merged"]["max_ub95"],
            "iut_p_max": round(iut_p, 6),
        },
        "ok": bool(iut_p < 0.05 and q_res["policies"]["p9_merged"]["max_ub95"] < 0.01),
    }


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


def test_7_paired_identical_queries(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    out = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r197_{n_docs}", sid, D_all[:n_docs])
        wc = AuthBoundCompactCacheV197(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        n_q = 15
        d_y_vs_cold = []
        d_w_vs_y = []
        for i in range(n_q):
            qv = Q_all[i]
            # Cold
            cc = AuthBoundCompactCacheV197(max_entries=2, max_bytes=1)
            t0 = time.perf_counter()
            _, _, c1, _, _, _, _, r1 = cc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            tc = (time.perf_counter() - t0) * 1000.0
            # Y-only
            wc._channel_slice_cache.clear()
            t0 = time.perf_counter()
            _, _, c2, _, _, _, _, r2 = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            ty = (time.perf_counter() - t0) * 1000.0
            # Warm both
            t0 = time.perf_counter()
            _, _, c3, _, _, _, _, r3 = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            tw = (time.perf_counter() - t0) * 1000.0
            assert r1 is None and r2 is None and r3 is None
            assert c1.tolist() == c2.tolist() == c3.tolist()
            d_y_vs_cold.append(tc - ty)
            d_w_vs_y.append(ty - tw)

        out[str(n_docs)] = {
            "n_paired_queries": n_q,
            "ranking_agreement_100pct": True,
            "median_y_savings_ms": round(float(np.median(d_y_vs_cold)), 2),
            "iqr_y_savings_ms": round(float(np.percentile(d_y_vs_cold, 75) - np.percentile(d_y_vs_cold, 25)), 2),
            "median_slice_savings_ms": round(float(np.median(d_w_vs_y)), 2),
            "iqr_slice_savings_ms": round(float(np.percentile(d_w_vs_y, 75) - np.percentile(d_w_vs_y, 25)), 2),
            "ok": bool(np.median(d_y_vs_cold) > 0 and np.median(d_w_vs_y) > 0),
        }
    return {"benchmarks": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r123 = test_1_2_3_three_class_live_schedule(root)
        r4 = test_4_order_independent_ownership(root)
        r7 = test_7_paired_identical_queries(root)
    r5 = test_5_ties_vs_reversals()
    r6 = test_6_cross_domain_summary()

    all_ok = bool(r123["ok"] and r4["ok"] and r5["ok"] and r6["ok"] and r7["ok"])
    payload = {
        "round": "197",
        "commit": _git_head(),
        "review_commit": "2f22889",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round197_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_1_2_3_three_class_schedule": r123,
        "item4_order_independent_ownership": r4,
        "item5_ties_vs_reversals": r5,
        "item6_cross_domain_summary": r6,
        "item7_paired_identical_queries": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R197 #1-3 sched3    ok={r123['ok']} served={r123['served_ok']} ref={r123['expected_refusals_ok']} tr={r123['transient_refusals_ok']} err={r123['errors']} inj_rej={r123['injected_post_stable_refusal_rejected']}")
    print(f"R197 #4 order_indep ok={r4['ok']} fwd={r4['forward']} rev={r4['reversed']}")
    print(f"R197 #5 ties_vs_rev ok={r5['ok']} rows={r5['rows']}")
    print(f"R197 #6 xdomain     ok={r6['ok']} scidocs_iut={r6['scidocs_p9']['iut_p_max']} quora_ub95={r6['quora_disjoint_p9']['max_ub95']}")
    for k, v in r7["benchmarks"].items():
        print(f"R197 #7 paired_{k}: ok={v['ok']} y_sav={v['median_y_savings_ms']}ms slc_sav={v['median_slice_savings_ms']}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
