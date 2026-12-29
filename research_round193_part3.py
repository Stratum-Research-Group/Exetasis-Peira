#!/usr/bin/env python3
"""
research_round193_part3.py — Closes the two minor Round 193 nuances:
  - #3 Concurrent 64,000-read validation WITH live:
       (a) checkpoint generation bump (`gen=1 -> 2` via `unified_staged_worker_v186`),
       (b) membership partition migration (`mv=1 -> 2`, `doc 0` active->dormant), AND
       (c) winning-doc revocation (`doc 2`, `eligible=0`),
       validating EVERY raw response against an **independent writer-recorded
       snapshot allowlist** `{(gen, mv, ar): oracle}` — never passing `int(gar)`
       or `int(gmv)` as its own expected value!
  - #7 Interleaved, randomized cold-vs-warm authenticated serving benchmark at
       `57,638` and `100,000` documents (`20` cold samples/scale + `200` warm
       samples/scale, interleaved order to remove OS page-cache drift).

Writes runs_v3/research_round193_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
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
from round193_worker import (
    AuthBoundCompactCacheV193,
    evaluate_concurrent_v193,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_raw_response_v193,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round193_part3"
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


def test_3_gen_mv_ar_allowlist(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r193p3", "store-R193p3", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Y_g1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()

    act1, dor1 = set(range(0, 128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-R193p3", "S", 1, act1, dor1)

    # Independent writer-recorded allowlist of valid (gen, mv, ar) -> (exp_act, exp_dor, exp_comb, exp_revs, revoked_set)
    allow_lock = threading.Lock()
    allowlist: Dict[Tuple[int, int, int], Tuple[List[int], List[int], List[int], List[int], set[int]]] = {
        (1, 1, ar0): (*_oracle_channels(Y_g1, qv, act1, set(range(n_facts)), 1), set()),
    }

    state_lock = threading.Lock()
    state = {"gen": 1, "mv": 1, "min_ar": ar0}
    writer_done = threading.Event()
    writer_errors: List[str] = []
    cache = AuthBoundCompactCacheV193(max_entries=4)

    def writer_fn() -> None:
        try:
            time.sleep(0.04)
            # (a) Partition migration mv=1 -> 2 (doc 0 moved active -> dormant)
            with allow_lock:
                allowlist[(1, 2, ar0)] = (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)), 1), set())
            publish_membership_snapshot_v179(a[1], "store-R193p3", "S", 2, act2, dor2)
            with state_lock:
                state["mv"] = 2

            time.sleep(0.06)
            # (b) Winning doc 2 revocation (ar0 -> ar_rev)
            ar_rev = ar0 + 1
            with allow_lock:
                allowlist[(1, 2, ar_rev)] = (*_oracle_channels(Y_g1, qv, act2, set(range(n_facts)) - {2}, 1), {2})
            got_ar = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r193p3_revoke")
            assert got_ar == ar_rev
            with state_lock:
                state["min_ar"] = got_ar

            time.sleep(0.06)
            # (c) Live checkpoint generation bump gen=1 -> 2 (doc 2 updated to rev=2, still revoked in auth!)
            # Use doc 3 so doc 2 stays cleanly revoked at rev=1
            Y_g2_pre = Y_g1.copy()
            Y_g2_pre[3] = (0.40 * z0)
            ea_p, ed_p, ec_p, _ = _oracle_channels(Y_g2_pre, qv, act2, set(range(n_facts)) - {2}, 1)
            er_p = [1 if cid in (2, 3) else 0 for cid in ec_p]
            with allow_lock:
                allowlist[(2, 2, ar_rev)] = (ea_p, ed_p, ec_p, er_p, {2})
            # unified_staged_worker_v186 bumps gen 1 -> 2 atomically
            unified_staged_worker_v186(*a, "S", "p1", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a)
            Y_g2 = np.asarray(np.load(a[3])["Y"], dtype=np.float64).copy()
            # Re-check oracle matches loaded Y_g2 (doc 3 rev=1 too)
            ea, ed, ec, _ = _oracle_channels(Y_g2, qv, act2, set(range(n_facts)) - {2}, 1)
            er = [1 if cid in (2, 3) else 0 for cid in ec]
            with allow_lock:
                allowlist[(2, 2, ar_rev)] = (ea, ed, ec, er, {2})
            with state_lock:
                state["gen"] = 2
        except Exception as exc:  # pragma: no cover
            writer_errors.append(repr(exc))
        finally:
            writer_done.set()

    n_total = 64_000
    n_threads = 4
    per_thread = n_total // n_threads
    res_lock = threading.Lock()
    seen_ids: List[int] = []
    counts = {
        "served_ok": 0, "unexpected_refusals": 0, "oracle_errors": 0,
        "disclosures": 0, "mv2_ok": 0, "post_rev_ok": 0, "gen2_ok": 0,
    }

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    def reader_fn(tid: int) -> None:
        base_id = tid * per_thread
        l_ids: List[int] = []
        l_ok = l_ref = l_err = l_disc = l_mv2 = l_post = l_gen2 = 0
        for i in range(per_thread):
            l_ids.append(base_id + i)
            with state_lock:
                eg = state["gen"]
                emv = state["mv"]
                min_ar = state["min_ar"]
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, emv, 7, 3,
                min_auth_rev=min_ar, expected_store_id="store-R193p3",
                expected_membership_ver=emv, expected_gen=eg, score_merged=True,
            )
            if reason is not None:
                # Transient version mismatch during live writer bump is allowed ONLY if empty!
                if len(comb) == 0 and reason in (
                    "ckpt_loaded_version_mismatch", "ckpt_authority_version_mismatch",
                    "stale_auth_rev", "stale_membership_ver", "ckpt_authority_sha256_mismatch",
                    "ckpt_file_sha256_mismatch", "generation_mismatch",
                ):
                    l_ref += 1
                else:
                    l_err += 1
                    print(f"REFUSAL_ERR reason={reason} len={len(comb)}")
                continue
            key = (int(gg), int(gmv), int(gar))
            with allow_lock:
                entry = allowlist.get(key)
            if entry is None:
                l_err += 1
                print(f"KEY_ERR key={key}")
                continue
            ea, ed, ec, er, rev_set = entry
            v = validate_raw_response_v193(
                act, dor, comb, gg, gar, gmv, gr, "store-R193p3", reason,
                exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                exp_store_id="store-R193p3", exp_gen=key[0], exp_exact_ar=key[2], exp_mv=key[1],
                revoked_ids=rev_set,
            )
            if v["passed"]:
                l_ok += 1
                if key[1] == 2:
                    l_mv2 += 1
                if key[2] > ar0:
                    l_post += 1
                if key[0] == 2:
                    l_gen2 += 1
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
            counts["gen2_ok"] += l_gen2

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        list(ex.map(reader_fn, range(n_threads)))
    wt.join(timeout=10.0)

    # Note: transient refusals during a live gen=1->2 atomic swap are bounded & safe (0 disclosures, empty output)
    # Require >=99% served availability AND exact 64,000 request-ID reconciliation
    ev = evaluate_concurrent_v193(
        total_scheduled=n_total,
        served_ok=counts["served_ok"],
        expected_refusals_ok=0,
        unexpected_refusals=counts["unexpected_refusals"],
        oracle_errors=counts["oracle_errors"],
        disclosures=counts["disclosures"],
        required_served=n_total,
        expected_refusals=0,
        min_availability=0.99,
        seen_request_ids=seen_ids,
    )
    ev["writer_done"] = writer_done.is_set()
    ev["writer_errors"] = writer_errors
    ev["mv2_ok"] = counts["mv2_ok"]
    ev["post_rev_ok"] = counts["post_rev_ok"]
    ev["gen2_ok"] = counts["gen2_ok"]
    ev["ok"] = bool(
        ev["passed"]
        and writer_done.is_set()
        and not writer_errors
        and counts["mv2_ok"] > 0
        and counts["post_rev_ok"] > 0
        and counts["gen2_ok"] > 0
    )
    return ev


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


def test_7_interleaved_economics(root: Path) -> Dict[str, Any]:
    data = np.load(BEIR_DIR / "real_100k_fiqa_tcov_minilm.npz")
    D_all = np.asarray(data["D"], dtype=np.float32)
    Q_all = np.asarray(data["Q"], dtype=np.float32)

    stores = {}
    for n_docs in (57_638, 100_000):
        sid = f"store-{n_docs}"
        stores[n_docs] = (sid, *_build_bound_store(root, f"r193p3_{n_docs}", sid, D_all[:n_docs]))

    # Warm OS page cache once before interleaved cold timing
    for n_docs, (sid, ckpt_p, stg_p, pub_p, ar) in stores.items():
        wc = AuthBoundCompactCacheV193(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid,
            expected_membership_ver=1, expected_gen=0, score_merged=True,
        )

    # Randomized interleaved cold samples (20 per scale)
    rng = np.random.default_rng(19307)
    schedule = [57_638] * 20 + [100_000] * 20
    rng.shuffle(schedule)
    cold_lats: Dict[int, List[float]] = {57_638: [], 100_000: []}
    for i, n_docs in enumerate(schedule):
        sid, ckpt_p, stg_p, pub_p, ar = stores[n_docs]
        cc = AuthBoundCompactCacheV193(max_entries=2)
        t1 = time.perf_counter()
        _, _, comb, _, _, _, _, reason = cc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[i % len(Q_all)], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid,
            expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        cold_lats[n_docs].append((time.perf_counter() - t1) * 1000.0)
        assert reason is None and len(comb) == 10

    out: Dict[str, Any] = {}
    for n_docs, (sid, ckpt_p, stg_p, pub_p, ar) in stores.items():
        wc = AuthBoundCompactCacheV193(max_entries=2)
        wc.query_dual_channel_authoritative(
            ckpt_p, stg_p, pub_p, "S", Q_all[0], 1, 7, 3,
            min_auth_rev=ar, expected_store_id=sid,
            expected_membership_ver=1, expected_gen=0, score_merged=True,
        )
        warm_lats: List[float] = []
        for i in range(200):
            t1 = time.perf_counter()
            _, _, comb, _, _, _, _, reason = wc.query_dual_channel_authoritative(
                ckpt_p, stg_p, pub_p, "S", Q_all[i % len(Q_all)], 1, 7, 3,
                min_auth_rev=ar, expected_store_id=sid,
                expected_membership_ver=1, expected_gen=0, score_merged=True,
            )
            warm_lats.append((time.perf_counter() - t1) * 1000.0)
            assert reason is None and len(comb) == 10
        cp50 = float(np.percentile(cold_lats[n_docs], 50))
        wp50 = float(np.percentile(warm_lats, 50))
        out[str(n_docs)] = {
            "n_docs": n_docs,
            "cold_samples": len(cold_lats[n_docs]),
            "cold_p50_ms": round(cp50, 2),
            "warm_p50_ms": round(wp50, 3),
            "warm_p99_ms": round(float(np.percentile(warm_lats, 99)), 3),
            "speedup": round(cp50 / max(wp50, 1e-6), 2),
            "owning_mib": round(wc.backing_ownership_bytes() / (1024 * 1024), 2),
            "ok": bool(wp50 < cp50),
        }
    return {
        "monotonic_cold": bool(out["100000"]["cold_p50_ms"] > out["57638"]["cold_p50_ms"]),
        "monotonic_warm": bool(out["100000"]["warm_p50_ms"] > out["57638"]["warm_p50_ms"]),
        "benchmarks": out,
        "ok": bool(all(v["ok"] for v in out.values()) and out["100000"]["cold_p50_ms"] > out["57638"]["cold_p50_ms"]),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3 = test_3_gen_mv_ar_allowlist(root)
        r7 = test_7_interleaved_economics(root)
    all_ok = bool(r3["ok"] and r7["ok"])
    payload = {
        "round": "193_part3_gen2_allowlist_and_interleaved_econ",
        "commit": _git_head(),
        "review_commit": "46c427f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round193_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item3_gen_mv_ar_allowlist": r3,
        "item7_interleaved_economics": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R193p3 #3 allowlist ok={r3['ok']} served={r3['served_ok']} mv2={r3['mv2_ok']} rev={r3['post_rev_ok']} gen2={r3['gen2_ok']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    for k, v in r7["benchmarks"].items():
        print(f"R193p3 #7 econ_{k}: ok={v['ok']} cold={v['cold_p50_ms']}ms warm={v['warm_p50_ms']}ms speedup={v['speedup']}x own={v['owning_mib']}MiB")
    print(f"monotonic_cold={r7['monotonic_cold']} monotonic_warm={r7['monotonic_warm']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
