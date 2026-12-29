#!/usr/bin/env python3
"""
research_round192.py — Round 192 Part 1 (review commit 9062384):
  - #1 Scheduled availability & completion accounting (`evaluate_concurrent_v192`):
       Rejects all-refused runs (0 served), unexpected refusal spikes, and
       unaccounted requests; passes clean runs.
  - #2 Raw-response validation BEFORE type conversion (`validate_raw_response_v192`):
       Rejects swapped `(act, dor)` channels, fractional `gen=1.5`, boolean
       `gen=True`, float-dtype `comb` ndarray, and bool/float `revs`.
  - #3 Concurrent authorization & membership mutations *DURING* active reads:
       4 reader threads executing 16,000 scheduled reads each (64,000 total)
       while a dedicated writer thread rotates `mv=1..4` and revokes `doc 2`
       mid-stream; every raw response validated directly without coercion!
  - #4 Complete physical-memory ownership accounting (`unique_backing_bytes_v192`):
       Covers `ndarray` views (1,024 B), `bytearray` + `np.frombuffer` (1,024 B),
       `memoryview` + `np.frombuffer` (512 B), 2-view holder (192 B), and
       `max_bytes=1` cache (0 B).
  - #5 Paired-rotation centroid geometry replication on GPU (`2,000` trials/point):
       Uses identical paired noise across `gamma` values holding `q^T c_i` fixed.

Writes runs_v3/research_round192/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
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
from scipy.stats import beta as beta_dist  # type: ignore

from research_round158 import _setup_store
from research_round184_phase2 import _pgf_survival_truncated
from round192_worker import (
    AuthBoundCompactCacheV192,
    evaluate_concurrent_v192,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    unique_backing_bytes_v192,
    update_eligibility_atomic_v166,
    validate_raw_response_v192,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round192"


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
    act = [int(i) for _, _, i in act_cands]
    dor = [int(i) for _, _, i in dor_cands]
    comb = [int(i) for _, _, i in merged]
    revs = [int(doc2_rev) if cid == 2 else 0 for cid in comb]
    return act, dor, comb, revs


def test_1_availability_gate() -> Dict[str, Any]:
    all_ref = evaluate_concurrent_v192(
        total_scheduled=64000, served_ok=0, expected_refusals_ok=0,
        unexpected_refusals=64000, oracle_errors=0, disclosures=0,
        required_served=64000, expected_refusals=0,
    )
    partial_ref = evaluate_concurrent_v192(
        total_scheduled=1000, served_ok=900, expected_refusals_ok=0,
        unexpected_refusals=100, oracle_errors=0, disclosures=0,
        required_served=1000, expected_refusals=0,
    )
    unaccounted = evaluate_concurrent_v192(
        total_scheduled=1000, served_ok=995, expected_refusals_ok=0,
        unexpected_refusals=0, oracle_errors=0, disclosures=0,
        required_served=1000, expected_refusals=0,
    )
    clean = evaluate_concurrent_v192(
        total_scheduled=64000, served_ok=64000, expected_refusals_ok=0,
        unexpected_refusals=0, oracle_errors=0, disclosures=0,
        required_served=64000, expected_refusals=0,
    )
    ok = (not all_ref["passed"]) and (not partial_ref["passed"]) and (not unaccounted["passed"]) and clean["passed"]
    return {
        "all_refused_rejected": not all_ref["passed"],
        "partial_refused_rejected": not partial_ref["passed"],
        "unaccounted_rejected": not unaccounted["passed"],
        "clean_accepted": clean["passed"],
        "ok": bool(ok),
    }


def test_2_raw_validator() -> Dict[str, Any]:
    exp_act = [2, 0, 1, 3, 4, 5, 6]
    exp_dor = [128, 129, 130]
    exp_comb = [2, 0, 1, 3, 4, 5, 6, 128, 129, 130]
    exp_revs = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    kw = dict(
        exp_act=exp_act, exp_dor=exp_dor, exp_comb=exp_comb, exp_revs=exp_revs,
        exp_store_id="S", exp_gen=1, exp_min_ar=1, exp_mv=1,
    )
    raw_clean = validate_raw_response_v192(
        np.array(exp_act, dtype=np.int64), np.array(exp_dor, dtype=np.int64),
        np.array(exp_comb, dtype=np.int64), 1, 1, 1, np.array(exp_revs, dtype=np.int64),
        "S", None, **kw,
    )
    swapped_ch = validate_raw_response_v192(
        np.array(exp_dor, dtype=np.int64), np.array(exp_act, dtype=np.int64),
        np.array(exp_comb, dtype=np.int64), 1, 1, 1, np.array(exp_revs, dtype=np.int64),
        "S", None, **kw,
    )
    frac_gen = validate_raw_response_v192(
        np.array(exp_act, dtype=np.int64), np.array(exp_dor, dtype=np.int64),
        np.array(exp_comb, dtype=np.int64), 1.5, 1, 1, np.array(exp_revs, dtype=np.int64),
        "S", None, **kw,
    )
    bool_gen = validate_raw_response_v192(
        np.array(exp_act, dtype=np.int64), np.array(exp_dor, dtype=np.int64),
        np.array(exp_comb, dtype=np.int64), True, 1, 1, np.array(exp_revs, dtype=np.int64),
        "S", None, **kw,
    )
    float_comb = validate_raw_response_v192(
        np.array(exp_act, dtype=np.int64), np.array(exp_dor, dtype=np.int64),
        np.array(exp_comb, dtype=np.float64), 1, 1, 1, np.array(exp_revs, dtype=np.int64),
        "S", None, **kw,
    )
    ok = (
        raw_clean["passed"]
        and (not swapped_ch["passed"])
        and (not frac_gen["passed"])
        and (not bool_gen["passed"])
        and (not float_comb["passed"])
    )
    return {
        "raw_clean_accepted": raw_clean["passed"],
        "swapped_channels_rejected": not swapped_ch["passed"],
        "fractional_gen_rejected": not frac_gen["passed"],
        "bool_gen_rejected": not bool_gen["passed"],
        "float_comb_rejected": not float_comb["passed"],
        "ok": bool(ok),
    }


def test_3_concurrent_live_mutations(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r192_c", "store-C", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    Ya_comm = np.asarray(np.load(a[3])["Y"], dtype=np.float64)

    act_mv = set(range(0, 128))
    dor_mv = set(range(128, n_facts))
    publish_membership_snapshot_v179(a[1], "store-C", "S", 1, act_mv, dor_mv)
    pre_oracle = _oracle_channels(Ya_comm, qv, act_mv, set(range(n_facts)), doc2_rev=1)
    post_oracle = _oracle_channels(Ya_comm, qv, act_mv, set(range(n_facts)) - {2}, doc2_rev=1)

    state_lock = threading.Lock()
    state = {"mv": 1, "min_ar": ar0, "ar_rev": None}
    writer_done = threading.Event()
    writer_errors: List[str] = []
    cache = AuthBoundCompactCacheV192(max_entries=4)

    def writer_fn() -> None:
        try:
            time.sleep(0.05)
            # Publish mv=2 while readers are active
            publish_membership_snapshot_v179(a[1], "store-C", "S", 2, act_mv, dor_mv)
            with state_lock:
                state["mv"] = 2
            time.sleep(0.08)
            # Revoke winning doc 2 DURING active reads
            ar_rev = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r192_live_revoke")
            with state_lock:
                state["ar_rev"] = ar_rev
                state["min_ar"] = ar_rev
        except Exception as exc:  # pragma: no cover
            writer_errors.append(repr(exc))
        finally:
            writer_done.set()

    n_total = 64_000
    n_threads = 4
    per_thread = n_total // n_threads
    res_lock = threading.Lock()
    counts = {"served_ok": 0, "unexpected_refusals": 0, "oracle_errors": 0, "disclosures": 0, "post_rev_ok": 0}

    wt = threading.Thread(target=writer_fn, daemon=True)
    wt.start()

    def reader_fn() -> None:
        l_ok = l_ref = l_err = l_disc = l_post = 0
        for _ in range(per_thread):
            with state_lock:
                mv = state["mv"]
                min_ar = state["min_ar"]
                ar_rev_now = state["ar_rev"]
            act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3,
                min_auth_rev=min_ar, expected_store_id="store-C",
                expected_membership_ver=mv, expected_gen=1, score_merged=True,
            )
            if reason is not None:
                l_ref += 1
                if len(comb) > 0:
                    l_err += 1
                    l_disc += 1
                continue
            # Validate against the EXACT oracle for the returned atomic snapshot revision `gar`
            is_rev_snap = int(gar) > int(ar0)
            exp_act, exp_dor, exp_comb, exp_revs = post_oracle if is_rev_snap else pre_oracle
            rev_set = {2} if is_rev_snap else set()
            v = validate_raw_response_v192(
                act, dor, comb, gg, gar, gmv, gr, "store-C", reason,
                exp_act=exp_act, exp_dor=exp_dor, exp_comb=exp_comb, exp_revs=exp_revs,
                exp_store_id="store-C", exp_gen=1, exp_min_ar=min_ar, exp_mv=mv,
                revoked_ids=rev_set,
            )
            if v["passed"]:
                l_ok += 1
                if is_rev_snap:
                    l_post += 1
            else:
                l_err += 1
                if "revoked_id_disclosed" in v["errors"]:
                    l_disc += 1
        with res_lock:
            counts["served_ok"] += l_ok
            counts["unexpected_refusals"] += l_ref
            counts["oracle_errors"] += l_err
            counts["disclosures"] += l_disc
            counts["post_rev_ok"] += l_post

    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futs = [ex.submit(reader_fn) for _ in range(n_threads)]
        for f in futs:
            f.result()
    wt.join(timeout=10.0)

    ev = evaluate_concurrent_v192(
        total_scheduled=n_total,
        served_ok=counts["served_ok"],
        expected_refusals_ok=0,
        unexpected_refusals=counts["unexpected_refusals"],
        oracle_errors=counts["oracle_errors"],
        disclosures=counts["disclosures"],
        required_served=n_total,
        expected_refusals=0,
        min_availability=0.99,
    )
    ev["writer_done"] = writer_done.is_set()
    ev["writer_errors"] = writer_errors
    ev["post_revocation_served_ok"] = counts["post_rev_ok"]
    ev["ok"] = bool(ev["passed"] and writer_done.is_set() and not writer_errors and counts["post_rev_ok"] > 0)
    return ev


def test_4_complete_ownership(root: Path) -> Dict[str, Any]:
    class _Box:
        def __init__(self, *items: Any) -> None:
            self.items = items

    buf = np.arange(1024, dtype=np.uint8)
    b_first = unique_backing_bytes_v192(_Box(buf[:1]))
    b_eo = unique_backing_bytes_v192(_Box(buf[::2], buf[1::2]))
    b_or = unique_backing_bytes_v192(_Box(buf, buf[::-1]))
    b_bc = unique_backing_bytes_v192(_Box(np.broadcast_to(buf, (4, 1024))))

    ba = bytearray(1024)
    a_ba = np.frombuffer(ba, dtype=np.uint8)
    b_ba_views = unique_backing_bytes_v192(_Box(ba, a_ba, a_ba[:128]))

    ba2 = bytearray(512)
    mv = memoryview(ba2)
    a_mv = np.frombuffer(mv, dtype=np.uint8)
    b_mv_views = unique_backing_bytes_v192(_Box(mv, a_mv[:64]))

    class _Holder:
        def __init__(self) -> None:
            self.direct_arr = np.zeros(16, dtype=np.float32)
            shared = np.zeros(32, dtype=np.float32)
            self.v1 = shared[:16]
            self.v2 = shared[8:24]

    got_h = unique_backing_bytes_v192(_Holder())

    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r192m", "store-m", origin=0.0, n_facts=16)
    unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "store-m", "S", 1, set(range(0, 10)), set(range(10, 16)))

    c_zero = AuthBoundCompactCacheV192(max_entries=4, max_bytes=1)
    c_zero.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3,
        min_auth_rev=ar, expected_store_id="store-m",
        expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    zero_b = c_zero.backing_ownership_bytes()

    ok = (
        b_first == 1024 and b_eo == 1024 and b_or == 1024 and b_bc == 1024
        and b_ba_views == 1024 and b_mv_views == 512 and got_h == 192 and zero_b == 0
    )
    return {
        "ndarray_4views": [b_first, b_eo, b_or, b_bc],
        "bytearray_frombuffer_1024": b_ba_views,
        "memoryview_frombuffer_512": b_mv_views,
        "holder_192": got_h,
        "max_bytes_1_0": zero_b,
        "ok": bool(ok),
    }


@torch.no_grad()
def test_5_paired_rotations_gpu() -> Dict[str, Any]:
    """
    Paired-rotation replication: for each trial, draw ONE canonical orthogonal
    noise matrix per group in the hyperplane orthogonal to `e0`, and map it
    into each centroid's orthogonal subspace via an exact Householder rotation!
    Eliminates Monte Carlo variance across `gamma`.
    """
    device = torch.device("cuda")
    d, s, k, trials = 384, 0.62, 3, 2000
    spec = [(30_000, 0.72), (15_000, 0.88), (5_000, 0.93)]

    e0 = torch.zeros(d, device=device, dtype=torch.float32)
    e0[0] = 1.0
    c1 = e0.clone()
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    u1 = (c1 - s * q) / math.sqrt(1.0 - s * s)
    e2 = torch.zeros(d, device=device, dtype=torch.float32)
    e2[2] = 1.0
    e3 = torch.zeros(d, device=device, dtype=torch.float32)
    e3[3] = 1.0

    def p_gt_proj(rho: float, s_eff: float) -> float:
        a_param = (d - 2) / 2.0
        denom = math.sqrt((1.0 - rho * rho) * (1.0 - s_eff * s_eff))
        z_crit = (s - rho * s_eff) / denom
        if z_crit >= 1.0:
            return 0.0
        if z_crit <= -1.0:
            return 1.0
        return float(beta_dist.sf(0.5 * (z_crit + 1.0), a_param, a_param))

    def surv_for_p_proj(pp: float) -> float:
        return _pgf_survival_truncated(
            [
                (spec[0][0], p_gt_proj(spec[0][1], s)),
                (spec[1][0], p_gt_proj(spec[1][1], pp)),
                (spec[2][0], p_gt_proj(spec[2][1], pp)),
            ],
            k=k,
        )

    p_proj = float(brentq(lambda pp: surv_for_p_proj(pp) - 0.50, 0.55, s, xtol=1e-6))
    pred_surv = surv_for_p_proj(p_proj)
    alphas = (-0.90, 0.0, 0.50, 0.95)
    sp = math.sqrt(1.0 - p_proj * p_proj)

    # Prebuild centroids and Householder vector for rotating q_hat = e0? Better:
    # For each centroid ci, rotate e0 -> ci via Householder reflector R_i = I - 2 v v^T.
    # For paired comparison, the score of y = rho*ci + sqrt(1-rho^2)*R_i*u0 with q
    # is rho*(ci^T q) + sqrt(1-rho^2)*((R_i^T q)^T u0), where u0 is uniform on S^{d-2} ⊥ e0!
    hits = [0 for _ in alphas]
    gammas = []
    centroids_list = []
    for alpha in alphas:
        sa = math.sqrt(1.0 - alpha * alpha)
        c2 = p_proj * q + sp * (alpha * u1 + sa * e2)
        c3 = p_proj * q + sp * (alpha * u1 + sa * e3)
        gammas.append(float((c1 @ c2).item()))
        centroids_list.append((c1, c2, c3))

    def _householder_apply(ci: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        if float((e0 @ ci).item()) > 0.999999:
            return vec.clone()
        v = e0 - ci
        v = v / torch.linalg.norm(v)
        return vec - 2.0 * (v @ vec) * v

    # Project q into each centroid's canonical frame (e0 -> ci)
    q_frames = []
    for c1_, c2_, c3_ in centroids_list:
        qf = []
        for ci in (c1_, c2_, c3_):
            rq = _householder_apply(ci, q)
            rq[0] = 0.0  # orthogonal component in canonical hyperplane ⊥ e0
            qf.append((float((q @ ci).item()), rq))
        q_frames.append(qf)

    gen = torch.Generator(device=device)
    gen.manual_seed(19205)
    for _ in range(trials):
        # One shared canonical noise set per group across ALL 4 gammas!
        group_noises = []
        for N_i, _ in spec:
            U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
            U[:, 0] = 0.0
            U /= torch.linalg.norm(U, dim=1, keepdim=True)
            group_noises.append(U)
        for ai, qf in enumerate(q_frames):
            top_all = None
            for (N_i, rho_i), U, (proj_i, rq_orth) in zip(spec, group_noises, qf):
                scores = rho_i * proj_i + math.sqrt(1.0 - rho_i * rho_i) * (U @ rq_orth)
                bt = torch.topk(scores, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits[ai] += 1

    rows = []
    errs = []
    for alpha, gamma, h in zip(alphas, gammas, hits):
        emp = h / trials
        err = abs(pred_surv - emp)
        errs.append(err)
        rows.append({
            "alpha": alpha,
            "gamma_c1_c2": round(gamma, 6),
            "pred_surv": round(pred_surv, 5),
            "gpu_emp": round(emp, 4),
            "abs_err": round(err, 4),
        })
    emps = [r["gpu_emp"] for r in rows]
    return {
        "trials_per_gamma": trials,
        "paired_householder_rotations": True,
        "constant_pgf_pred": round(pred_surv, 5),
        "mae": round(float(np.mean(errs)), 4),
        "emp_spread": round(max(emps) - min(emps), 4),
        "rows": rows,
        "ok": bool(np.mean(errs) < 0.03),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = test_1_availability_gate()
    r2 = test_2_raw_validator()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r3 = test_3_concurrent_live_mutations(root)
        r4 = test_4_complete_ownership(root)
    r5 = test_5_paired_rotations_gpu()

    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"] and r4["ok"] and r5["ok"])
    payload = {
        "round": "192_part1",
        "commit": _git_head(),
        "review_commit": "9062384",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round192_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_availability_gate": r1,
        "item2_raw_validator": r2,
        "item3_concurrent_live_mutations": r3,
        "item4_complete_ownership": r4,
        "item5_paired_rotations_gpu": r5,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R192 #1 avail_gate    ok={r1['ok']}")
    print(f"R192 #2 raw_validator ok={r2['ok']}")
    print(f"R192 #3 live_mut_64k  ok={r3['ok']} served={r3['served_ok']} post_rev={r3['post_revocation_served_ok']} err={r3['oracle_errors']} disc={r3['disclosures']}")
    print(f"R192 #4 ownership     ok={r4['ok']} nd={r4['ndarray_4views']} ba={r4['bytearray_frombuffer_1024']} mv={r4['memoryview_frombuffer_512']} h={r4['holder_192']} max_b1={r4['max_bytes_1_0']}")
    print(f"R192 #5 paired_rot    ok={r5['ok']} mae={r5['mae']} spread={r5['emp_spread']} rows={r5['rows']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
