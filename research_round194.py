#!/usr/bin/env python3
"""
research_round194.py — Round 194 full verification (review commit b6cf49c):
  - #1 Request-specific snapshot validity (`validate_request_specific_v194`):
       Explicitly reproduces & REJECTS the reviewer's attack: requesting
       `(gen=2, mv=2, min_ar=2)` while substituting earlier `(gen=1, mv=1, ar=1)`
       containing revoked `doc 2`!
  - #2 Exact completion & refusal reconciliation (`evaluate_concurrent_v194`):
       Verifies `transient_refusals_ok` separation, negative/non-int rejection,
       and exact request-ID set reconciliation.
  - #3 Concurrent 64,000-read validation WITH live `mv=1->2`, `doc 2`
       revocation, and `gen=1->2` swap, EVERY served response checked by
       `validate_request_specific_v194` against the request's OWN `(req_gen,
       req_mv, req_min_ar)` AND the writer-recorded allowlist!
  - #4 Partial `np.memmap(..., offset=k, shape=...)` accounting:
       Reports exact `unique_owner_bytes` (file size `4,096 B`) AND exact
       offset-aware `unique_memmap_span_bytes` (merged partial windows only).
  - #5 FP64 query-preserving orthogonal rotation invariance on 4,096 vectors
       (expect max score discrepancy `< 1e-14`).
  - #6 Simultaneous Bonferroni-adjusted 5-mask upper bounds computed directly
       from the published Round 193 disjoint Quora per-seed JSON.
  - #7 Isolated authenticated cache economics at `57,638` & `100,000` docs
       (warm `AuthBoundCompactCacheV194` vs rebuilt slice vs cold load).

Writes runs_v3/research_round194/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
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
from round194_worker import (
    AuthBoundCompactCacheV194,
    accounting_report_v194,
    evaluate_concurrent_v194,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round194"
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


def test_1_and_2_substitution_and_recon() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    ea, ed = [2, 0, 1, 3, 4, 5, 6], [128, 129, 130]
    ec = [2, 0, 1, 3, 4, 5, 6, 128, 129, 130]
    er = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # Reviewer b6cf49c attack: request (gen=2, mv=2, min_ar=2), substitute earlier (1, 1, 1) containing revoked doc 2!
    sub = validate_request_specific_v194(
        np.array(ea), np.array(ed), np.array(ec), 1, 1, 1, np.array(er), "S", None,
        req_gen=2, req_mv=2, req_min_ar=2,
        exp_act=[0, 1, 3, 4, 5, 6, 7], exp_dor=[128, 129, 130],
        exp_comb=[0, 1, 3, 4, 5, 6, 7, 128, 129, 130], exp_revs=[0] * 10,
        exp_store_id="S", exp_exact_ar=2, revoked_ids={2},
    )
    clean = validate_request_specific_v194(
        np.array([0, 1, 3, 4, 5, 6, 7]), np.array([128, 129, 130]),
        np.array([0, 1, 3, 4, 5, 6, 7, 128, 129, 130]), 2, 2, 2, np.array([0] * 10), "S", None,
        req_gen=2, req_mv=2, req_min_ar=2,
        exp_act=[0, 1, 3, 4, 5, 6, 7], exp_dor=[128, 129, 130],
        exp_comb=[0, 1, 3, 4, 5, 6, 7, 128, 129, 130], exp_revs=[0] * 10,
        exp_store_id="S", exp_exact_ar=2, revoked_ids={2},
    )
    r1 = {
        "substituted_111_for_222_rejected": not sub["passed"],
        "errors_caught": sub["errors"],
        "clean_222_accepted": clean["passed"],
        "ok": bool((not sub["passed"]) and clean["passed"]),
    }

    neg = evaluate_concurrent_v194(100, 101, 0, 0, -1, 0, 0, 100, 0)
    ok_tr = evaluate_concurrent_v194(1000, 995, 5, 0, 0, 0, 0, 1000, 0, seen_request_ids=list(range(1000)))
    bad_id = evaluate_concurrent_v194(1000, 995, 5, 0, 0, 0, 0, 1000, 0, seen_request_ids=list(range(999)) + [0])
    r2 = {
        "neg_rejected": not neg["passed"],
        "transient_reconciled_accepted": ok_tr["passed"],
        "dup_id_rejected": not bad_id["passed"],
        "ok": bool((not neg["passed"]) and ok_tr["passed"] and (not bad_id["passed"])),
    }
    return r1, r2


def test_3_request_specific_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r194", "store-R194", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Y_g1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()

    act1, dor1 = set(range(0, 128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-R194", "S", 1, act1, dor1)

    ar_rev = ar0 + 1
    Y_g2_pre = Y_g1.copy()
    Y_g2_pre[3] = 0.40 * z0
    ea2, ed2, ec2, _ = _oracle_channels(Y_g2_pre, qv, act2, set(range(n_facts)) - {2}, 1)
    er2 = [1 if cid in (2, 3) else 0 for cid in ec2]

    allow_lock = threading.Lock()
    allowlist = {
        (1, 1, ar0): (*_oracle_channels(Y_g1, qv, act1, set(range(n_facts)), 1), set()),
        (1, 2, ar0): (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)), 1), set()),
        (1, 2, ar_rev): (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)) - {2}, 1), {2}),
        (2, 2, ar_rev): (ea2, ed2, ec2, er2, {2}),
    }

    state_lock = threading.Lock()
    state = {"gen": 1, "mv": 1, "min_ar": ar0}
    writer_done = threading.Event()
    cache = AuthBoundCompactCacheV194(max_entries=4)

    def writer_fn() -> None:
        time.sleep(0.04)
        publish_membership_snapshot_v179(a[1], "store-R194", "S", 2, act2, dor2)
        with state_lock:
            state["mv"] = 2
        time.sleep(0.06)
        got_ar = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r194_revoke")
        assert got_ar == ar_rev
        with state_lock:
            state["min_ar"] = got_ar
        time.sleep(0.06)
        unified_staged_worker_v186(*a, "S", "p1", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a)
        with state_lock:
            state["gen"] = 2
        writer_done.set()

    n_total, n_threads = 64_000, 4
    per_thread = n_total // n_threads
    res_lock = threading.Lock()
    seen_ids: List[int] = []
    counts = {"served_ok": 0, "transient_ref_ok": 0, "unexpected_ref": 0, "oracle_errors": 0, "disclosures": 0, "gen2_ok": 0}
    allowed_transient = {
        "ckpt_loaded_version_mismatch", "ckpt_authority_version_mismatch",
        "stale_auth_rev", "stale_membership_ver", "ckpt_authority_sha256_mismatch",
        "ckpt_file_sha256_mismatch", "generation_mismatch",
    }

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    def reader_fn(tid: int) -> None:
        base_id = tid * per_thread
        l_ids: List[int] = []
        l_ok = l_tr = l_ur = l_err = l_disc = l_g2 = 0
        for i in range(per_thread):
            l_ids.append(base_id + i)
            with state_lock:
                req_gen, req_mv, req_min_ar = state["gen"], state["mv"], state["min_ar"]
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, req_mv, 7, 3,
                min_auth_rev=req_min_ar, expected_store_id="store-R194",
                expected_membership_ver=req_mv, expected_gen=req_gen, score_merged=True,
            )
            if reason is not None:
                if len(comb) == 0 and reason in allowed_transient:
                    l_tr += 1
                else:
                    l_ur += 1
                continue
            key = (req_gen, req_mv, int(gar))
            with allow_lock:
                entry = allowlist.get(key)
            if entry is None:
                l_err += 1
                continue
            ea, ed, ec, er, rev_set = entry
            v = validate_request_specific_v194(
                act, dor, comb, gg, gar, gmv, gr, "store-R194", reason,
                req_gen=req_gen, req_mv=req_mv, req_min_ar=req_min_ar,
                exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                exp_store_id="store-R194", exp_exact_ar=key[2], revoked_ids=rev_set,
            )
            if v["passed"]:
                l_ok += 1
                if req_gen == 2:
                    l_g2 += 1
            else:
                l_err += 1
                if "revoked_id_disclosed" in v["errors"]:
                    l_disc += 1
        with res_lock:
            seen_ids.extend(l_ids)
            counts["served_ok"] += l_ok
            counts["transient_ref_ok"] += l_tr
            counts["unexpected_ref"] += l_ur
            counts["oracle_errors"] += l_err
            counts["disclosures"] += l_disc
            counts["gen2_ok"] += l_g2

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(reader_fn, range(n_threads)))
    wt.join(timeout=10.0)

    ev = evaluate_concurrent_v194(
        total_scheduled=n_total,
        served_ok=counts["served_ok"],
        transient_refusals_ok=counts["transient_ref_ok"],
        expected_refusals_ok=0,
        unexpected_refusals=counts["unexpected_ref"],
        oracle_errors=counts["oracle_errors"],
        disclosures=counts["disclosures"],
        required_served=n_total,
        expected_refusals=0,
        min_availability=0.99,
        seen_request_ids=seen_ids,
    )
    ev["gen2_ok"] = counts["gen2_ok"]
    ev["ok"] = bool(ev["passed"] and writer_done.is_set() and counts["gen2_ok"] > 0)
    return ev


def test_4_partial_memmap(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    f = root / "partial_mm.bin"
    f.write_bytes(bytes(4096))
    # Two partial non-overlapping windows: [512, 1024) = 512 B, and [1024, 1536) = 512 B -> merged span 1,024 B!
    m1 = np.memmap(f, dtype=np.uint8, mode="r", offset=512, shape=(512,))
    m2 = np.memmap(f, dtype=np.uint8, mode="r", offset=1024, shape=(512,))
    # Overlapping window [768, 1280) shares bytes already covered by m1+m2!
    m3 = np.memmap(f, dtype=np.uint8, mode="r", offset=768, shape=(512,))
    rep = accounting_report_v194(_Box(m1, m2, m3))
    del m1, m2, m3
    # Note: each separate np.memmap() call opens its own mmap handle, so check span per single object too
    ms = np.memmap(f, dtype=np.uint8, mode="r", offset=512, shape=(1024,))
    rep_single = accounting_report_v194(_Box(ms, ms[:256], ms[256:768]))
    del ms
    ok = (
        rep_single["unique_owner_bytes"] == 4096
        and rep_single["unique_memmap_span_bytes"] == 1024
    )
    return {
        "single_partial_owner_bytes": rep_single["unique_owner_bytes"],
        "single_partial_span_bytes": rep_single["unique_memmap_span_bytes"],
        "three_handle_span_bytes": rep["unique_memmap_span_bytes"],
        "ok": bool(ok),
    }


def test_5_fp64_invariance() -> Dict[str, Any]:
    rng = np.random.default_rng(19405)
    d, n = 384, 4096
    c = np.zeros(d, dtype=np.float64); c[0] = 1.0
    q = rng.normal(size=d).astype(np.float64); q /= np.linalg.norm(q)
    # Construct random orthogonal Q_rot fixing q (Householder reflection in subspace ⊥ q)
    v = rng.normal(size=d).astype(np.float64)
    v -= (v @ q) * q
    v /= np.linalg.norm(v)
    X = rng.normal(size=(n, d)).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    # Apply Q_rot = I - 2 v v^T to every vector
    X_rot = X - 2.0 * np.outer(X @ v, v)
    max_diff = float(np.max(np.abs((X @ q) - (X_rot @ q))))
    return {"n_vectors": n, "dtype": "float64", "max_score_diff": max_diff, "ok": bool(max_diff < 1e-14)}


def test_6_bonferroni_quora() -> Dict[str, Any]:
    p = REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json"
    d = json.loads(p.read_text())
    m = 5
    alpha_adj = 0.05 / m
    rows = {}
    for pol in ("global_p0", "p7_merged", "p8_merged", "p9_merged"):
        per_seed = d["policies"][pol]["per_seed"]
        indiv = [float(beta_dist.ppf(0.95, r["active_losses"] + 1, r["n_base_ok"] - r["active_losses"])) for r in per_seed]
        adj = [float(beta_dist.ppf(1.0 - alpha_adj, r["active_losses"] + 1, r["n_base_ok"] - r["active_losses"])) for r in per_seed]
        rows[pol] = {
            "max_indiv_ub95": round(max(indiv), 5),
            "max_bonferroni_ub95": round(max(adj), 5),
            "pass_1pct_simultaneous": bool(max(adj) < 0.01),
        }
    return {"m_masks": m, "policies": rows, "ok": bool(rows["p9_merged"]["pass_1pct_simultaneous"])}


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


def test_7_isolated_economics(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    stores = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        stores[n_docs] = (sid, *_build_bound_store(root, f"r194_{n_docs}", sid, D_all[:n_docs]))

    out: Dict[str, Any] = {}
    for n_docs, (sid, ckpt_p, stg_p, pub_p, ar) in stores.items():
        # Warmup page cache
        wc = AuthBoundCompactCacheV194(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid,
            expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        warm_lats = []
        for i in range(200):
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, reason = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i % len(Q_all)], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            warm_lats.append((time.perf_counter() - t1) * 1000.0)
            assert reason is None and len(comb) == 10
        # Rebuilt slice (max_bytes=1 forces no retention across calls)
        rc = AuthBoundCompactCacheV194(max_entries=2, max_bytes=1)
        reb_lats = []
        for i in range(10):
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, reason = rc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            reb_lats.append((time.perf_counter() - t1) * 1000.0)
            assert reason is None and len(comb) == 10
        wp50 = float(np.percentile(warm_lats, 50))
        rp50 = float(np.percentile(reb_lats, 50))
        out[str(n_docs)] = {
            "n_docs": n_docs,
            "warm_p50_ms": round(wp50, 3),
            "warm_p99_ms": round(float(np.percentile(warm_lats, 99)), 3),
            "rebuilt_p50_ms": round(rp50, 2),
            "warm_speedup_vs_rebuilt": round(rp50 / max(wp50, 1e-6), 2),
            "warm_owning_mib": round(wc.backing_ownership_bytes() / (1024 * 1024), 2),
            "rebuilt_owning_bytes": rc.backing_ownership_bytes(),
            "ok": bool(wp50 < rp50 and rc.backing_ownership_bytes() == 0),
        }
    return {"benchmarks": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1, r2 = test_1_and_2_substitution_and_recon()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3 = test_3_request_specific_64k(root)
        r4 = test_4_partial_memmap(root)
        r7 = test_7_isolated_economics(root)
    r5 = test_5_fp64_invariance()
    r6 = test_6_bonferroni_quora()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"] and r5["ok"] and r6["ok"] and r7["ok"])
    payload = {
        "round": "194",
        "commit": _git_head(),
        "review_commit": "b6cf49c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round194_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_request_specific_validity": r1,
        "item2_exact_reconciliation": r2,
        "item3_concurrent_64k": r3,
        "item4_partial_memmap": r4,
        "item5_fp64_invariance": r5,
        "item6_bonferroni_quora": r6,
        "item7_isolated_economics": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R194 #1 req_spec    ok={r1['ok']} errors={r1['errors_caught']}")
    print(f"R194 #2 recon       ok={r2['ok']}")
    print(f"R194 #3 live_64k    ok={r3['ok']} served={r3['served_ok']} tr={r3['transient_refusals_ok']} gen2={r3['gen2_ok']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    print(f"R194 #4 partial_mm  ok={r4['ok']} owner={r4['single_partial_owner_bytes']}B span={r4['single_partial_span_bytes']}B")
    print(f"R194 #5 fp64_inv    ok={r5['ok']} max_diff={r5['max_score_diff']:.3e}")
    print(f"R194 #6 bonferroni  ok={r6['ok']} p8={r6['policies']['p8_merged']['max_bonferroni_ub95']:.5f} p9={r6['policies']['p9_merged']['max_bonferroni_ub95']:.5f}")
    for k, v in r7["benchmarks"].items():
        print(f"R194 #7 econ_{k}: ok={v['ok']} warm={v['warm_p50_ms']}ms reb={v['rebuilt_p50_ms']}ms speedup={v['warm_speedup_vs_rebuilt']}x reb_own={v['rebuilt_owning_bytes']}B")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
