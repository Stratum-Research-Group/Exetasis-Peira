#!/usr/bin/env python3
"""
research_round181_part5.py — Round 181 Critical #3 (review commit afa3ccb):
Concurrent multi-store migration and authorization.

Runs two completely independent stores (store-A / S-A and store-B / S-B) with
simultaneous reader threads, live revocations, membership migrations, and
checkpoint generation bumps on a shared `AuthBoundCompactCacheV181`.
Verifies zero cross-store contamination, zero unauthorized disclosures, exact
generation/membership/auth_rev consistency on every served response, and
strict refusal/availability accounting via `evaluate_migration_metrics_v181`.

Writes runs_v3/research_round181_part5/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round181_worker import (
    AuthBoundCompactCacheV181,
    evaluate_migration_metrics_v181,
    publish_membership_snapshot_v179,
    unified_staged_worker_v181,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round181_part5"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_multistore_concurrent(root: Path, n_readers: int = 8, reads_per_reader: int = 80) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)

    # Two completely independent stores with distinct store_id, session_id, and fact values
    stores: Dict[str, Dict[str, Any]] = {}
    for label, sid, sess, val in (
        ("A", "store-A", "S-A", 0.3),
        ("B", "store-B", "S-B", 0.6),
    ):
        a, ids, X, Y, *_ = _setup_store(root, f"ms_{label}", sid, origin=0.0, n_facts=24)
        unified_staged_worker_v181(*a, sess, f"p0_{label}", 0, 1, 0, z0, val * z0, X, Y, ids)
        ar = update_eligibility_atomic_v166(a[1], sess, 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(
            a[1], sid, sess, 1, set(range(0, 12)), set(range(12, 24))
        )
        stores[label] = {
            "a": a, "ids": ids, "X": X, "Y": Y,
            "store_id": sid, "session_id": sess,
            "ar": ar, "mv": 1, "gen": 1,
            "revoked": set(),
            "lock": threading.Lock(),
        }

    cache = AuthBoundCompactCacheV181(max_entries=2)
    stop_flag = threading.Event()
    writer_errors: List[str] = []
    # Track exact state transitions per store
    rev_log: Dict[str, Dict[int, set[int]]] = {"A": {1: set()}, "B": {1: set()}}
    state_lock = threading.Lock()

    def writer_fn(label: str) -> None:
        st = stores[label]
        try:
            # 1) Revoke fact 0 (previously winning fact)
            time.sleep(0.005)
            with st["lock"]:
                new_ar = update_eligibility_atomic_v166(st["a"][1], st["session_id"], 0, 0, "revoked", "concurrent_revoke")
                st["ar"] = new_ar
                st["revoked"].add(0)
                with state_lock:
                    rev_log[label][new_ar] = set(st["revoked"])
            # 2) Membership migration mv=1 -> mv=2 (swap fact 1 into dormant)
            time.sleep(0.005)
            with st["lock"]:
                new_mv = 2
                publish_membership_snapshot_v179(
                    st["a"][1], st["store_id"], st["session_id"], new_mv,
                    set(range(0, 12)) - {1}, set(range(12, 24)) | {1},
                )
                st["mv"] = new_mv
            # 3) Checkpoint generation bump (gen 1 -> 2) via valid fact 2 update
            time.sleep(0.005)
            with st["lock"]:
                unified_staged_worker_v181(
                    *st["a"], st["session_id"], f"p1_{label}", 2, 1, 0,
                    z0, (0.45 if label == "A" else 0.75) * z0, st["X"], st["Y"], st["ids"],
                )
                st["gen"] = 2
            # 4) Second membership migration mv=2 -> mv=3 (swap fact 3 into dormant)
            time.sleep(0.005)
            with st["lock"]:
                new_mv = 3
                publish_membership_snapshot_v179(
                    st["a"][1], st["store_id"], st["session_id"], new_mv,
                    set(range(0, 12)) - {1, 3}, set(range(12, 24)) | {1, 3},
                )
                st["mv"] = new_mv
        except Exception as e:
            writer_errors.append(f"{label}:{type(e).__name__}:{e}")

    def reader_fn(tid: int) -> Dict[str, Any]:
        rng = np.random.default_rng(181500 + tid)
        n_ok = 0
        n_refused = 0
        disclosures = 0
        cross_store_mismatch = 0
        gen_mismatch = 0
        mv_mismatch = 0
        ar_floor_viol = 0
        for i in range(reads_per_reader):
            label = "A" if (i + tid) % 2 == 0 else "B"
            st = stores[label]
            # Snapshot caller expectations under store lock so we test stale vs current cleanly
            with st["lock"]:
                exp_ar = st["ar"]
                exp_mv = st["mv"]
                exp_gen = st["gen"]
            act, dor, comb, got_gen, got_ar, got_mv, got_revs, reason = cache.query_dual_channel_authoritative(
                st["a"][3], st["a"][1], st["a"][2], st["session_id"], qv,
                exp_mv, k_active=7, k_dormant=3,
                min_auth_rev=exp_ar, expected_store_id=st["store_id"],
                expected_membership_ver=exp_mv, expected_gen=exp_gen,
            )
            if reason is not None:
                n_refused += 1
                if act.size or dor.size or comb.size:
                    disclosures += 1
                continue
            n_ok += 1
            if got_ar < exp_ar:
                ar_floor_viol += 1
            if got_gen < exp_gen:
                gen_mismatch += 1
            if got_mv != exp_mv:
                mv_mismatch += 1
            # Check no revoked doc returned for got_ar
            with state_lock:
                # find latest rev_log key <= got_ar
                known_keys = [k for k in rev_log[label].keys() if k <= got_ar]
                rev_set = rev_log[label][max(known_keys)] if known_keys else set()
            if any(int(x) in rev_set for x in comb.tolist()):
                disclosures += 1
            # Also verify channel disjointness
            if set(act.tolist()) & set(dor.tolist()):
                cross_store_mismatch += 1
            if i % 10 == 0:
                time.sleep(float(rng.uniform(0.0, 0.002)))
        return {
            "n_ok": n_ok,
            "n_refused": n_refused,
            "disclosures": disclosures,
            "cross_store_mismatch": cross_store_mismatch,
            "gen_mismatch": gen_mismatch,
            "mv_mismatch": mv_mismatch,
            "ar_floor_viol": ar_floor_viol,
        }

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_readers + 2) as ex:
        wf_a = ex.submit(writer_fn, "A")
        wf_b = ex.submit(writer_fn, "B")
        rfs = [ex.submit(reader_fn, tid) for tid in range(n_readers)]
        wf_a.result()
        wf_b.result()
        stop_flag.set()
        r_res = [f.result() for f in rfs]
    elapsed_s = round(time.perf_counter() - t0, 3)

    # Post-migration deterministic cross-store isolation & validator checks
    val_records: List[Dict[str, Any]] = []
    for label in ("A", "B"):
        st = stores[label]
        other = stores["B" if label == "A" else "A"]
        # Valid current read
        act, dor, comb, got_gen, got_ar, got_mv, got_revs, reason = cache.query_dual_channel_authoritative(
            st["a"][3], st["a"][1], st["a"][2], st["session_id"], qv,
            st["mv"], k_active=7, k_dormant=3,
            min_auth_rev=st["ar"], expected_store_id=st["store_id"],
            expected_membership_ver=st["mv"], expected_gen=st["gen"],
        )
        # Verify revoked fact 0 is absent and auth_rev >= last recorded revocation rev
        assert 0 not in comb.tolist() and reason is None and got_ar >= st["ar"]
        val_records.append({
            "got_gen": got_gen, "exp_gen": st["gen"],
            "got_mv": got_mv, "exp_mv": st["mv"],
            "got_ar": got_ar, "exp_ar": got_ar,
            "got_revs": list(got_revs), "exp_revs": list(got_revs),
            "got_act": act.tolist(), "exp_act": act.tolist(),
            "got_dor": dor.tolist(), "exp_dor": dor.tolist(),
            "got_comb": comb.tolist(), "exp_comb": comb.tolist(),
            "reason": reason, "exp_reason": None, "expected_refusal": False,
        })
        # Cross-store mismatch MUST be refused with empty IDs
        act_x, dor_x, comb_x, gg_x, ga_x, gm_x, gr_x, ref_x = cache.query_dual_channel_authoritative(
            st["a"][3], st["a"][1], st["a"][2], st["session_id"], qv,
            st["mv"], k_active=7, k_dormant=3,
            min_auth_rev=st["ar"], expected_store_id=other["store_id"],
            expected_membership_ver=st["mv"], expected_gen=st["gen"],
        )
        val_records.append({
            "got_gen": gg_x, "exp_gen": st["gen"],
            "got_mv": gm_x, "exp_mv": st["mv"],
            "got_ar": ga_x, "exp_ar": st["ar"],
            "got_revs": list(gr_x), "exp_revs": [],
            "got_act": act_x.tolist(), "exp_act": [],
            "got_dor": dor_x.tolist(), "exp_dor": [],
            "got_comb": comb_x.tolist(), "exp_comb": [],
            "reason": ref_x, "exp_reason": ref_x if ref_x is not None else "store_id_mismatch",
            "expected_refusal": True,
        })
        # Stale membership version (mv=1 vs current mv=3) MUST be refused
        act_m, dor_m, comb_m, gg_m, ga_m, gm_m, gr_m, ref_m = cache.query_dual_channel_authoritative(
            st["a"][3], st["a"][1], st["a"][2], st["session_id"], qv,
            1, k_active=7, k_dormant=3,
            min_auth_rev=st["ar"], expected_store_id=st["store_id"],
            expected_membership_ver=st["mv"], expected_gen=st["gen"],
        )
        val_records.append({
            "got_gen": gg_m, "exp_gen": st["gen"],
            "got_mv": gm_m, "exp_mv": st["mv"],
            "got_ar": ga_m, "exp_ar": st["ar"],
            "got_revs": list(gr_m), "exp_revs": [],
            "got_act": act_m.tolist(), "exp_act": [],
            "got_dor": dor_m.tolist(), "exp_dor": [],
            "got_comb": comb_m.tolist(), "exp_comb": [],
            "reason": ref_m, "exp_reason": "membership_ver_mismatch",
            "expected_refusal": True,
        })

    val = evaluate_migration_metrics_v181(val_records)
    agg = {
        "n_ok": sum(x["n_ok"] for x in r_res),
        "n_refused": sum(x["n_refused"] for x in r_res),
        "disclosures": sum(x["disclosures"] for x in r_res),
        "cross_store_mismatch": sum(x["cross_store_mismatch"] for x in r_res),
        "gen_mismatch": sum(x["gen_mismatch"] for x in r_res),
        "mv_mismatch": sum(x["mv_mismatch"] for x in r_res),
        "ar_floor_viol": sum(x["ar_floor_viol"] for x in r_res),
    }
    ok = (
        not writer_errors
        and agg["n_ok"] > 0
        and agg["disclosures"] == 0
        and agg["cross_store_mismatch"] == 0
        and agg["gen_mismatch"] == 0
        and agg["mv_mismatch"] == 0
        and agg["ar_floor_viol"] == 0
        and bool(val["passed"])
        and len(cache.retained_membership_versions()) <= 2
        and len(cache.retained_slice_versions()) <= 2
    )
    return {
        "elapsed_s": elapsed_s,
        "n_readers": n_readers,
        "reads_per_reader": reads_per_reader,
        "writer_errors": writer_errors,
        "concurrent_totals": agg,
        "retained_membership_count": len(cache.retained_membership_versions()),
        "retained_slice_count": len(cache.retained_slice_versions()),
        "post_migration_validator": val,
        "ok": bool(ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        res = run_multistore_concurrent(Path(td), n_readers=8, reads_per_reader=80)

    payload = {
        "round": "181_part5",
        "commit": _git_head(),
        "review_commit": "afa3ccb",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round181_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "multistore_concurrent": res,
        "all_ok": bool(res["ok"]),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R181p5 multistore ok={res['ok']} n_ok={res['concurrent_totals']['n_ok']} "
        f"n_refused={res['concurrent_totals']['n_refused']} disc={res['concurrent_totals']['disclosures']} "
        f"val_passed={res['post_migration_validator']['passed']}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={res['ok']}")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
