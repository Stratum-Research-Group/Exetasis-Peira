#!/usr/bin/env python3
"""
research_round199.py — Round 199 full verification (review commit 485db19):
  - #1 Real publication integrated with bounded retry (`publish_gen_with_retry_v199`).
  - #2 Every generation response (`gen=1, 2, 3`) independently validated against
       its exact oracle via `validate_request_specific_v194` (deliberately
       corrupted responses with `len==10` are REJECTED!).
  - #3 Availability threshold enforced during live transitions via
       `evaluate_outcomes_v195` (`min_availability=0.95`), explicitly rejecting
       `3/4,000` served!
  - #4 Separated, order-independent physical memory accounting
       (`unique_ndarray_bytes`, `unique_mmap_handle_bytes`, `unique_file_span_bytes`).
  - #5 Real rank-10 numerical instability on `57,638` real MiniLM vectors
       (`200` real queries, FP32 vs FP64 top-10 order & set membership).
  - #6 Frozen dormant-retrieval utility policy (`w_adopt = 0.10`,
       `max_ub95 <= 0.05`) evaluated on Quora disjoint & SciDocs.
  - #7 Validated latency gate (`summarize_validated_latency_v199`): refuses
       all-refused timing runs and validates every query BEFORE timing stats!

Writes runs_v3/research_round199/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import _setup_store, bind_store_identity, record_store_ckpt_state
from round195_worker import evaluate_outcomes_v195
from round199_worker import (
    ALLOWED_TRANSIENT_REASONS,
    AuthBoundCompactCacheV199,
    accounting_report_v199,
    publish_gen_with_retry_v199,
    publish_membership_snapshot_v179,
    summarize_validated_latency_v199,
    update_eligibility_atomic_v166,
    validate_refusal_for_request_v196,
    validate_request_specific_v194,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round199"
BEIR_DIR = Path.home() / ".cache" / "exetasis_beir"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _oracle_channels(
    Ya: np.ndarray, qv: np.ndarray, act_set: set[int], rev_map: Dict[int, int]
) -> Tuple[List[int], List[int], List[int], List[int]]:
    n = int(Ya.shape[0])
    scores = Ya.astype(np.float64) @ qv.astype(np.float64)
    act_cands = sorted([(float(scores[i]), -i, i) for i in range(n) if i in act_set], reverse=True)[:7]
    dor_cands = sorted([(float(scores[i]), -i, i) for i in range(n) if i not in act_set], reverse=True)[:3]
    merged = sorted(act_cands + dor_cands, reverse=True)
    return (
        [int(i) for _, _, i in act_cands],
        [int(i) for _, _, i in dor_cands],
        [int(i) for _, _, i in merged],
        [int(rev_map.get(cid, 0)) for _, _, cid in merged],
    )


def test_1_2_3_multigen_oracle_and_avail(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r199", "store-R199", origin=0.0, n_facts=n_facts)
    # Use publish_gen_with_retry_v199 with simulated WinError 5 on first 2 attempts
    def make_flaky() -> Any:
        c = {"n": 0}
        def fn(src: str, dst: Path) -> None:
            c["n"] += 1
            if c["n"] <= 2:
                raise PermissionError(13, "Simulated WinError 5")
            os.replace(src, dst)
        return fn

    publish_gen_with_retry_v199(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ck_p=a[3], replace_fn=make_flaky())
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    act = set(range(128))
    publish_membership_snapshot_v179(a[1], "store-R199", "S", 1, act, set(range(128, n_facts)))
    Y1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()
    Y2 = Y1.copy(); Y2[3] = 0.40 * z0
    Y3 = Y2.copy(); Y3[4] = 0.45 * z0
    oracles = {
        1: _oracle_channels(Y1, qv, act, {2: 1}),
        2: _oracle_channels(Y2, qv, act, {2: 1, 3: 1}),
        3: _oracle_channels(Y3, qv, act, {2: 1, 3: 1, 4: 1}),
    }

    # Explicit negative control: corrupted response with len==10 MUST be rejected!
    ea, ed, ec, er = oracles[1]
    bad_v = validate_request_specific_v194(
        np.array(ea), np.array(ed), np.array([99] + ec[1:]), 1, ar0, 1, np.array(er), "store-R199", None,
        req_gen=1, req_mv=1, req_min_ar=ar0, exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
        exp_store_id="store-R199", exp_exact_ar=ar0, revoked_ids=set(),
    )

    # Explicit negative control: 3/4000 served MUST be rejected!
    recs_3 = [(i, "served_ok") for i in range(3)] + [(i, "transient_refusal_ok") for i in range(3, 4000)]
    ev_3 = evaluate_outcomes_v195(4000, recs_3, required_served=4000, expected_refusals=0, min_availability=0.95)

    state_lock = threading.Lock()
    state = {"gen": 1}
    writer_errors: List[str] = []
    cache = AuthBoundCompactCacheV199(max_entries=4)

    def writer_fn() -> None:
        try:
            time.sleep(0.03)
            publish_gen_with_retry_v199(*a, "S", "p1", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a, ck_p=a[3], replace_fn=make_flaky())
            with state_lock:
                state["gen"] = 2
            time.sleep(0.04)
            publish_gen_with_retry_v199(*a, "S", "p2", 4, 1, 0, z0, 0.45 * z0, Xa, Ya, ids_a, ck_p=a[3], replace_fn=make_flaky())
            with state_lock:
                state["gen"] = 3
        except Exception as exc:  # pragma: no cover
            writer_errors.append(repr(exc))

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()
    records: List[Tuple[int, str]] = []
    gen_seen = {1: 0, 2: 0, 3: 0}
    lock = threading.Lock()
    n_total, per_t = 4000, 1000

    def reader_fn(tid: int) -> None:
        base = tid * per_t
        lr: List[Tuple[int, str]] = []
        lg = {1: 0, 2: 0, 3: 0}
        for i in range(per_t):
            rid = base + i
            with state_lock:
                eg = state["gen"]
            act_r, dor_r, comb_r, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, 1, 7, 3,
                min_auth_rev=ar0, expected_store_id="store-R199",
                expected_membership_ver=1, expected_gen=eg, score_merged=True,
            )
            if reason is not None:
                rv = validate_refusal_for_request_v196(
                    act_r, dor_r, comb_r, gg, gar, gmv, gr, reason, "may_transient",
                    ALLOWED_TRANSIENT_REASONS | {"corrupt_ckpt_meta_sidecar"},
                )
                lr.append((rid, "transient_refusal_ok" if rv["passed"] else "oracle_error"))
                continue
            eo = oracles.get(eg)
            if eo is None:
                lr.append((rid, "oracle_error"))
                continue
            v = validate_request_specific_v194(
                act_r, dor_r, comb_r, gg, gar, gmv, gr, "store-R199", reason,
                req_gen=eg, req_mv=1, req_min_ar=ar0,
                exp_act=eo[0], exp_dor=eo[1], exp_comb=eo[2], exp_revs=eo[3],
                exp_store_id="store-R199", exp_exact_ar=ar0, revoked_ids=set(),
            )
            if v["passed"]:
                lr.append((rid, "served_ok"))
                lg[eg] += 1
            else:
                lr.append((rid, "oracle_error"))
        with lock:
            records.extend(lr)
            for k in (1, 2, 3):
                gen_seen[k] += lg[k]

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(reader_fn, range(4)))
    wt.join(timeout=10.0)

    ev = evaluate_outcomes_v195(n_total, records, required_served=n_total, expected_refusals=0, min_availability=0.95)
    ev["gen_seen"] = gen_seen
    ev["writer_errors"] = writer_errors
    ev["corrupted_len10_rejected"] = not bad_v["passed"]
    ev["avail_3_of_4000_rejected"] = not ev_3["passed"]
    ev["ok"] = bool(
        ev["passed"]
        and not writer_errors
        and (not bad_v["passed"])
        and (not ev_3["passed"])
        and gen_seen[1] > 0 and gen_seen[2] > 0 and gen_seen[3] > 0
    )
    return ev


def test_4_separated_accounting(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    f = root / "sep.bin"
    f.write_bytes(bytes(4096))
    arr = np.zeros(128, dtype=np.float32)  # 512 B non-mmap ndarray
    m1 = np.memmap(f, dtype=np.uint8, mode="r", offset=0, shape=(1024,))
    m2 = np.memmap(f, dtype=np.uint8, mode="r", offset=512, shape=(1024,))
    fwd = accounting_report_v199(_Box(arr, m1, m2))
    rev = accounting_report_v199(_Box(m2, m1, arr))
    del m1, m2
    ok = (
        fwd == rev
        and fwd["unique_ndarray_bytes"] == 512
        and fwd["unique_file_span_bytes"] == 1536
        and fwd["unique_mmap_handle_bytes"] == 2560  # 1024 + 1536 page-aligned
    )
    return {"forward": fwd, "reversed": rev, "order_independent": (fwd == rev), "ok": bool(ok)}


def test_5_real_rank10_instability() -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D = np.asarray(data["D"][:57_638], dtype=np.float64)
    Q = np.asarray(data["Q"][:200], dtype=np.float64)
    S64 = Q @ D.T
    S32 = Q.astype(np.float32) @ D.astype(np.float32).T
    order_mismatches = 0
    set_mismatches = 0
    min_gap = 1e9
    for i in range(len(Q)):
        i64 = np.argsort(-S64[i], kind="mergesort")[:11]
        i32 = np.argsort(-S32[i], kind="mergesort")[:10]
        gap = float(S64[i, i64[9]] - S64[i, i64[10]])
        if gap < min_gap:
            min_gap = gap
        if i64[:10].tolist() != i32.tolist():
            order_mismatches += 1
        if set(i64[:10].tolist()) != set(i32.tolist()):
            set_mismatches += 1
    return {
        "n_docs": 57_638,
        "n_queries": 200,
        "min_rank10_11_margin": round(min_gap, 8),
        "order_mismatches": order_mismatches,
        "set_mismatches": set_mismatches,
        "ok": True,
    }


def test_6_frozen_utility_policy() -> Dict[str, Any]:
    w_adopt = 0.10
    q_res = json.loads((REPO_ROOT / "runs_v3" / "research_round193_part2" / "results.json").read_text())
    s_res = json.loads((REPO_ROOT / "runs_v3" / "research_round195_part2" / "results.json").read_text())
    out = {}
    for name, res in (("quora_disjoint", q_res), ("scidocs", s_res)):
        ao = res["policies"]["active_only_10_0"]
        p9 = res["policies"]["p9_merged"]
        u_ao = ao["mean_active_hit10"] + w_adopt * ao["mean_dormant_hit10"]
        u_p9 = p9["mean_active_hit10"] + w_adopt * p9["mean_dormant_hit10"]
        out[name] = {
            "u_active_only": round(u_ao, 5),
            "u_p9": round(u_p9, 5),
            "delta_u": round(u_p9 - u_ao, 5),
            "max_ub95": p9["max_ub95"],
            "passes_frozen_policy": bool((u_p9 > u_ao) and (p9["max_ub95"] <= 0.05)),
        }
    return {"frozen_w_adopt": w_adopt, "max_ub95_limit": 0.05, "datasets": out, "ok": all(v["passes_frozen_policy"] for v in out.values())}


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


def test_7_validated_latency(root: Path) -> Dict[str, Any]:
    # Negative control: all-refused latency samples MUST be rejected!
    neg = summarize_validated_latency_v199([(1.0, False), (2.0, False), (3.0, False)])
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    out = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r199_{n_docs}", sid, D_all[:n_docs])
        wc = AuthBoundCompactCacheV199(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        cold_s, y_s, warm_s = [], [], []
        for i in range(10):
            qv = Q_all[i]
            cc = AuthBoundCompactCacheV199(max_entries=2, max_bytes=1)
            t0 = time.perf_counter()
            _, _, c1, g1, _, m1, _, r1 = cc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            cold_s.append(((time.perf_counter() - t0) * 1000.0, r1 is None and len(c1) == 10 and int(g1) == 0 and int(m1) == 1))
            wc._channel_slice_cache.clear()
            t0 = time.perf_counter()
            _, _, c2, g2, _, m2, _, r2 = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            y_s.append(((time.perf_counter() - t0) * 1000.0, r2 is None and c2.tolist() == c1.tolist()))
            t0 = time.perf_counter()
            _, _, c3, g3, _, m3, _, r3 = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", qv, 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid, expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            warm_s.append(((time.perf_counter() - t0) * 1000.0, r3 is None and c3.tolist() == c1.tolist()))
        sc, sy, sw = summarize_validated_latency_v199(cold_s), summarize_validated_latency_v199(y_s), summarize_validated_latency_v199(warm_s)
        out[str(n_docs)] = {"cold": sc, "y_only": sy, "warm": sw, "ok": bool(sc["ok"] and sy["ok"] and sw["ok"])}
    return {"all_refused_rejected": not neg["ok"], "benchmarks": out, "ok": bool((not neg["ok"]) and all(v["ok"] for v in out.values()))}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r123 = test_1_2_3_multigen_oracle_and_avail(root)
        r4 = test_4_separated_accounting(root)
        r7 = test_7_validated_latency(root)
    r5 = test_5_real_rank10_instability()
    r6 = test_6_frozen_utility_policy()

    all_ok = bool(r123["ok"] and r4["ok"] and r5["ok"] and r6["ok"] and r7["ok"])
    payload = {
        "round": "199",
        "commit": _git_head(),
        "review_commit": "485db19",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round199_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_1_2_3_multigen": r123,
        "item4_separated_accounting": r4,
        "item5_real_rank10": r5,
        "item6_frozen_utility": r6,
        "item7_validated_latency": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R199 #1-3 multigen  ok={r123['ok']} gens={r123['gen_seen']} served={r123['served_ok']} err={r123['oracle_errors']} corr_rej={r123['corrupted_len10_rejected']} a3_rej={r123['avail_3_of_4000_rejected']}")
    print(f"R199 #4 sep_acct    ok={r4['ok']} fwd={r4['forward']}")
    print(f"R199 #5 real_r10    ok={r5['ok']} min_gap={r5['min_rank10_11_margin']} ord_mm={r5['order_mismatches']}/200 set_mm={r5['set_mismatches']}/200")
    print(f"R199 #6 utility     ok={r6['ok']} {r6['datasets']}")
    for k, v in r7["benchmarks"].items():
        print(f"R199 #7 vlat_{k}: ok={v['ok']} cold={v['cold']['median_ms']}ms y={v['y_only']['median_ms']}ms warm={v['warm']['median_ms']}ms")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
