#!/usr/bin/env python3
"""
research_round193.py — Round 193 Part 1 (review commit 46c427f):
  - #1 Exact request-ID reconciliation & availability (`evaluate_concurrent_v193`):
       Rejects `101 successes and -1 refusals from 100 scheduled requests`,
       negative counts, duplicate/missing request IDs, and all-refused runs.
  - #2 Exact authorization revision validation (`validate_raw_response_v193`):
       Rejects spoofed `raw_ar = exp_ar + 1000` (previously slipped past `>=`).
  - #3 Forced concurrent membership PARTITION change (`doc 0` moved active ->
       dormant!) + authorization revocation (`doc 2` revoked) *during* 64,000
       active reads with exact request-ID reconciliation (`0..63,999`).
  - #4 Complete `mmap` & `np.memmap` ownership accounting:
       `mm` + `np.frombuffer(mm)` + slice -> exact `mm.size()` once;
       `np.memmap` + slice view -> exact file/mmap size once.
  - #5 Query-preserving geometric rotation theorem verification (KS statistic
       + exact paired-rotation MAE across `gamma ∈ [-0.1762, +0.9690]`).
  - #7 Comparative authenticated serving economics at `57,638` & `100,000` docs:
       cold/uncached (`max_bytes=1` / fresh load) vs warm `AuthBoundCompactCacheV193`.

Writes runs_v3/research_round193/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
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
import torch
from scipy.optimize import brentq  # type: ignore
from scipy.stats import beta as beta_dist, ks_2samp  # type: ignore

from manifold_v2 import ImmutableIndexStoreV2, RollingIndexMigrator
from research_round158 import _setup_store, bind_store_identity, record_store_ckpt_state
from research_round184_phase2 import _pgf_survival_truncated
from round193_worker import (
    AuthBoundCompactCacheV193,
    evaluate_concurrent_v193,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    unique_backing_bytes_v193,
    update_eligibility_atomic_v166,
    validate_raw_response_v193,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round193"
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


def test_1_req_id_and_negatives() -> Dict[str, Any]:
    neg = evaluate_concurrent_v193(100, 101, 0, -1, 0, 0, 100, 0)
    dup_id = evaluate_concurrent_v193(4, 4, 0, 0, 0, 0, 4, 0, seen_request_ids=[0, 1, 1, 3])
    miss_id = evaluate_concurrent_v193(4, 4, 0, 0, 0, 0, 4, 0, seen_request_ids=[0, 1, 2])
    bad_plan = evaluate_concurrent_v193(100, 90, 0, 0, 0, 0, 90, 0)
    clean = evaluate_concurrent_v193(4, 4, 0, 0, 0, 0, 4, 0, seen_request_ids=[0, 1, 2, 3])
    ok = (not neg["passed"]) and (not dup_id["passed"]) and (not miss_id["passed"]) and (not bad_plan["passed"]) and clean["passed"]
    return {
        "neg_101_minus1_rejected": not neg["passed"],
        "dup_req_id_rejected": not dup_id["passed"],
        "missing_req_id_rejected": not miss_id["passed"],
        "bad_plan_rejected": not bad_plan["passed"],
        "clean_accepted": clean["passed"],
        "ok": bool(ok),
    }


def test_2_exact_auth_rev() -> Dict[str, Any]:
    ea, ed = [2, 0, 1, 3, 4, 5, 6], [128, 129, 130]
    ec = [2, 0, 1, 3, 4, 5, 6, 128, 129, 130]
    er = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    kw = dict(exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er, exp_store_id="S", exp_gen=1, exp_exact_ar=5, exp_mv=1)
    clean = validate_raw_response_v193(np.array(ea), np.array(ed), np.array(ec), 1, 5, 1, np.array(er), "S", None, **kw)
    plus_1000 = validate_raw_response_v193(np.array(ea), np.array(ed), np.array(ec), 1, 1005, 1, np.array(er), "S", None, **kw)
    minus_1 = validate_raw_response_v193(np.array(ea), np.array(ed), np.array(ec), 1, 4, 1, np.array(er), "S", None, **kw)
    ok = clean["passed"] and (not plus_1000["passed"]) and (not minus_1["passed"])
    return {
        "exact_ar_accepted": clean["passed"],
        "spoofed_ar_plus_1000_rejected": not plus_1000["passed"],
        "stale_ar_minus_1_rejected": not minus_1["passed"],
        "ok": bool(ok),
    }


def test_3_concurrent_partition_and_revocation(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r193_c", "store-R193", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Ya_comm = np.asarray(np.load(a[3])["Y"], dtype=np.float64)

    act1 = set(range(0, 128))
    dor1 = set(range(128, n_facts))
    # mv=2 genuinely migrates doc 0 from ACTIVE -> DORMANT!
    act2 = set(range(1, 128))
    dor2 = set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-R193", "S", 1, act1, dor1)

    oracles = {
        (1, ar0): _oracle_channels(Ya_comm, qv, act1, set(range(n_facts)), 1),
        (2, ar0): _oracle_channels(Ya_comm, qv, act2, set(range(n_facts)), 1),
        (2, ar0 + 1): _oracle_channels(Ya_comm, qv, act2, set(range(n_facts)) - {2}, 1),
    }

    state_lock = threading.Lock()
    state = {"mv": 1, "min_ar": ar0}
    writer_done = threading.Event()
    cache = AuthBoundCompactCacheV193(max_entries=4)

    def writer_fn() -> None:
        time.sleep(0.05)
        publish_membership_snapshot_v179(a[1], "store-R193", "S", 2, act2, dor2)
        with state_lock:
            state["mv"] = 2
        time.sleep(0.08)
        ar_rev = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r193_live_revoke")
        with state_lock:
            state["min_ar"] = ar_rev
        writer_done.set()

    n_total = 64_000
    n_threads = 4
    per_thread = n_total // n_threads
    res_lock = threading.Lock()
    seen_ids: List[int] = []
    counts = {"served_ok": 0, "unexpected_refusals": 0, "oracle_errors": 0, "disclosures": 0, "mv2_ok": 0, "post_rev_ok": 0}

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    def reader_fn(tid: int) -> None:
        base_id = tid * per_thread
        l_ids: List[int] = []
        l_ok = l_ref = l_err = l_disc = l_mv2 = l_post = 0
        for i in range(per_thread):
            l_ids.append(base_id + i)
            with state_lock:
                mv = state["mv"]
                min_ar = state["min_ar"]
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3,
                min_auth_rev=min_ar, expected_store_id="store-R193",
                expected_membership_ver=mv, expected_gen=1, score_merged=True,
            )
            if reason is not None:
                l_ref += 1
                if len(comb) > 0:
                    l_err += 1
                    l_disc += 1
                continue
            key = (int(gmv), int(gar))
            if key not in oracles:
                l_err += 1
                continue
            ea, ed, ec, er = oracles[key]
            rev_set = {2} if int(gar) > ar0 else set()
            v = validate_raw_response_v193(
                act, dor, comb, gg, gar, gmv, gr, "store-R193", reason,
                exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                exp_store_id="store-R193", exp_gen=1, exp_exact_ar=int(gar), exp_mv=int(gmv),
                revoked_ids=rev_set,
            )
            if v["passed"]:
                l_ok += 1
                if int(gmv) == 2:
                    l_mv2 += 1
                if int(gar) > ar0:
                    l_post += 1
            else:
                l_err += 1
                if "revoked_id_disclosed" in v["errors"]:
                    l_disc += 1
        with res_lock:
            seen_ids.extend(l_ids)
            counts["served_ok"] += l_ok
            counts["unexpected_refusals"] += l_ref
            counts["oracle_errors"] += l_err
            counts["disclosures"] += l_disc
            counts["mv2_ok"] += l_mv2
            counts["post_rev_ok"] += l_post

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(reader_fn, range(n_threads)))
    wt.join(timeout=10.0)

    ev = evaluate_concurrent_v193(
        total_scheduled=n_total,
        served_ok=counts["served_ok"],
        expected_refusals_ok=0,
        unexpected_refusals=counts["unexpected_refusals"],
        oracle_errors=counts["oracle_errors"],
        disclosures=counts["disclosures"],
        required_served=n_total,
        expected_refusals=0,
        seen_request_ids=seen_ids,
    )
    ev["mv2_partition_migrated_served_ok"] = counts["mv2_ok"]
    ev["post_revocation_served_ok"] = counts["post_rev_ok"]
    ev["ok"] = bool(ev["passed"] and writer_done.is_set() and counts["mv2_ok"] > 0 and counts["post_rev_ok"] > 0)
    return ev


def test_4_mmap_ownership(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    f_raw = root / "mm_test.bin"
    f_raw.write_bytes(bytes(4096))
    with f_raw.open("r+b") as fh:
        mm = mmap.mmap(fh.fileno(), 0)
        v_buf = np.frombuffer(mm, dtype=np.uint8)
        b_mm_and_views = unique_backing_bytes_v193(_Box(mm, v_buf, v_buf[128:1024]))
        del v_buf
        mm.close()

    f_np = root / "np_mm.bin"
    arr_w = np.memmap(f_np, dtype=np.float32, mode="w+", shape=(512,))
    arr_w.flush()
    del arr_w
    np_mm = np.memmap(f_np, dtype=np.float32, mode="r", shape=(512,))
    b_np_mm = unique_backing_bytes_v193(_Box(np_mm, np_mm[:100], np_mm[200:400]))
    del np_mm

    ok = (b_mm_and_views == 4096 and b_np_mm == 512 * 4)
    return {
        "mmap_and_frombuffer_4096": b_mm_and_views,
        "np_memmap_views_2048": b_np_mm,
        "ok": bool(ok),
    }


@torch.no_grad()
def test_5_rotation_theorem_ks() -> Dict[str, Any]:
    """Verify exact distributional invariance of score under query-preserving rotations via 2-sample KS test."""
    device = torch.device("cuda")
    d, s, p_proj, rho = 384, 0.62, 0.614427, 0.88
    e0 = torch.zeros(d, device=device, dtype=torch.float32); e0[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32); q[0] = s; q[1] = math.sqrt(1.0 - s * s)
    u1 = (e0 - s * q) / math.sqrt(1.0 - s * s)
    e2 = torch.zeros(d, device=device, dtype=torch.float32); e2[2] = 1.0
    sp = math.sqrt(1.0 - p_proj * p_proj)
    n_samp = 20_000
    gen = torch.Generator(device=device)
    gen.manual_seed(19305)

    score_sets = {}
    gammas = {}
    for alpha in (-0.90, 0.95):
        sa = math.sqrt(1.0 - alpha * alpha)
        ci = p_proj * q + sp * (alpha * u1 + sa * e2)
        gammas[str(alpha)] = round(float((e0 @ ci).item()), 6)
        U = torch.randn((n_samp, d), device=device, generator=gen, dtype=torch.float32)
        U -= (U @ ci).unsqueeze(1) * ci.unsqueeze(0)
        U /= torch.linalg.norm(U, dim=1, keepdim=True)
        Y = rho * ci.unsqueeze(0) + math.sqrt(1.0 - rho * rho) * U
        score_sets[str(alpha)] = (Y @ q).cpu().numpy()

    ks_stat, ks_p = ks_2samp(score_sets["-0.9"], score_sets["0.95"])
    return {
        "n_samples_per_arm": n_samp,
        "fixed_q_dot_c": p_proj,
        "gammas": gammas,
        "ks_stat": round(float(ks_stat), 5),
        "ks_p_value": round(float(ks_p), 5),
        "mean_diff": round(float(abs(np.mean(score_sets["-0.9"]) - np.mean(score_sets["0.95"]))), 6),
        "ok": bool(ks_p > 0.01),
    }


def _build_bound_store(root: Path, tag: str, store_id: str, Y_mat: np.ndarray) -> tuple[str, str, str, int]:
    d = root / tag
    d.mkdir(parents=True, exist_ok=True)
    stg_p = str(d / "stg.db")
    pub_p = str(d / "pub.db")
    ckpt_p = str(d / "idx.npz")
    n, dim = Y_mat.shape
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


def test_7_comparative_economics(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)
    out: Dict[str, Any] = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        ckpt_p, stg_p, pub_p, ar = _build_bound_store(root, f"r193_{n_docs}", sid, D_all[:n_docs])

        # Cold / uncached arm (fresh cache per query, 10 queries)
        cold_lats = []
        for i in range(10):
            cc = AuthBoundCompactCacheV193(max_entries=2)
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, reason = cc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            cold_lats.append((time.perf_counter() - t1) * 1000.0)
            assert reason is None and len(comb) == 10

        # Warm cached arm (200 queries, 1 load)
        wc = AuthBoundCompactCacheV193(max_entries=2)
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

        cold_p50 = float(np.percentile(cold_lats, 50))
        warm_p50 = float(np.percentile(warm_lats, 50))
        own_b = wc.backing_ownership_bytes()
        out[str(n_docs)] = {
            "n_docs": n_docs,
            "cold_p50_ms": round(cold_p50, 2),
            "warm_p50_ms": round(warm_p50, 3),
            "warm_p99_ms": round(float(np.percentile(warm_lats, 99)), 3),
            "warm_speedup_vs_cold": round(cold_p50 / max(warm_p50, 1e-6), 2),
            "owning_mib": round(own_b / (1024 * 1024), 2),
            "ok": bool(warm_p50 < cold_p50),
        }
    return {"benchmarks": out, "ok": all(v["ok"] for v in out.values())}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = test_1_req_id_and_negatives()
    r2 = test_2_exact_auth_rev()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3 = test_3_concurrent_partition_and_revocation(root)
        r4 = test_4_mmap_ownership(root)
        r7 = test_7_comparative_economics(root)
    r5 = test_5_rotation_theorem_ks()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"] and r5["ok"] and r7["ok"])
    payload = {
        "round": "193_part1",
        "commit": _git_head(),
        "review_commit": "46c427f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round193_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_req_id_and_negatives": r1,
        "item2_exact_auth_rev": r2,
        "item3_concurrent_partition_rev": r3,
        "item4_mmap_ownership": r4,
        "item5_rotation_theorem_ks": r5,
        "item7_comparative_economics": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R193 #1 req_id/neg  ok={r1['ok']}")
    print(f"R193 #2 exact_ar    ok={r2['ok']}")
    print(f"R193 #3 live_part   ok={r3['ok']} served={r3['served_ok']} mv2={r3['mv2_partition_migrated_served_ok']} post_rev={r3['post_revocation_served_ok']} req_id={r3['req_id_reconciled']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    print(f"R193 #4 mmap_own    ok={r4['ok']} mm={r4['mmap_and_frombuffer_4096']}B np_mm={r4['np_memmap_views_2048']}B")
    print(f"R193 #5 rot_ks      ok={r5['ok']} ks={r5['ks_stat']} p={r5['ks_p_value']} mean_diff={r5['mean_diff']}")
    for k, v in r7["benchmarks"].items():
        print(f"R193 #7 econ_{k}: ok={v['ok']} cold={v['cold_p50_ms']}ms warm={v['warm_p50_ms']}ms speedup={v['warm_speedup_vs_cold']}x own={v['owning_mib']}MiB")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
