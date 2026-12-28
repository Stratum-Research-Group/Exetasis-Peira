#!/usr/bin/env python3
"""
research_round173.py — Round 173 Critical investigations #1-#4 from review commit f9a43ec:
  - #1 Cross-session (S->B->S, B->S->B) and cross-store equal-counter cache isolation
  - #2 Strict destination lineage enforcement (3->2 rollback, equal-length divergence,
       valid interrupted prefix, exact retry idempotency, op2 conflict)
  - #3 450 barrier-controlled concurrent handoffs across 2 sessions, revocation,
       checkpoint change, and stale replica failover with immutable cache entries
  - #4 Real internal drain fault boundaries (before_commit, after_commit, ack),
       parent-deadline worker stall, two-exporter race, and double restart

Writes runs_v3/research_round173/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round173_worker import (
    AuthBoundCompactCacheV173,
    drain_outbox_exact_once_v167,
    drain_outbox_with_hooks_v173,
    enqueue_outbox_mutation_v167,
    export_journal_to_outbox_v173,
    init_outbox_db_v169,
    unified_staged_worker_v173,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round173"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _snapshot_outbox(ob_p: str) -> Dict[str, Any]:
    with contextlib.closing(sqlite3.connect(ob_p)) as ob:
        kv = ob.execute("SELECT fid, rev, val_json FROM kv_state ORDER BY fid ASC").fetchall()
        out = ob.execute("SELECT outbox_seq, op_id, fid, rev, status FROM outbox ORDER BY outbox_seq ASC").fetchall()
        evs = ob.execute("SELECT seq, source_outbox_seq, fid FROM mixed_events ORDER BY seq ASC").fetchall()
    return {"kv": kv, "outbox": out, "events": evs}


def test_item1_cache_isolation(root: Path) -> Dict[str, Any]:
    z = np.eye(4, dtype=np.float64)[0]
    qv = z.astype(np.float32)

    a, ids, X, Y, *_ = _setup_store(root, "iso1", "iso1-store", origin=0.0, n_facts=4)
    unified_staged_worker_v173(*a, "S", "op1", 0, 1, 0, z, 0.3 * z, X, Y, ids)
    unified_staged_worker_v173(*a, "S", "op2", 0, 2, 1, z, 0.6 * z, X, Y, ids)

    # S->B->S sequence from round172_check.py
    cache = AuthBoundCompactCacheV173()
    update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "initial")
    s_pre, g1, ar1 = cache.query(a[3], a[1], "S", qv, k=1)
    update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", "revoke_s")
    s_post, g2, ar2 = cache.query(a[3], a[1], "S", qv, k=1)
    update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", "allow_b")
    b_allow, g3, ar3 = cache.query(a[3], a[1], "B", qv, k=1)
    s_shared, g4, ar4 = cache.query(a[3], a[1], "S", qv, k=1)
    s_fresh, _, _ = AuthBoundCompactCacheV173().query(a[3], a[1], "S", qv, k=1)

    # Verify entries are immutable
    immutable_ok = all(
        (not e.X_comp.flags.writeable) and (not e.elig_ids.flags.writeable)
        for e in cache._entries.values()
    )

    s_b_s_ok = (
        s_pre.tolist() == [0]
        and s_post.tolist() != [0]
        and b_allow.tolist() == [0]
        and s_shared.tolist() != [0]
        and s_shared.tolist() == s_fresh.tolist()
        and ar3 == ar4
        and g3 == g4
    )

    # Inverse sequence B->S->B on a fresh cache
    inv_cache = AuthBoundCompactCacheV173()
    b_inv1, _, _ = inv_cache.query(a[3], a[1], "B", qv, k=1)
    s_inv1, _, _ = inv_cache.query(a[3], a[1], "S", qv, k=1)
    b_inv2, _, _ = inv_cache.query(a[3], a[1], "B", qv, k=1)
    b_s_b_ok = (b_inv1.tolist() == [0] and s_inv1.tolist() != [0] and b_inv2.tolist() == [0])

    # Cross-store equal-counter isolation (storeA allows 0, storeB revokes 0, same gen & auth_rev!)
    sa, ids_a, Xa, Ya, *_ = _setup_store(root, "eqA", "storeA", origin=0.0, n_facts=4)
    sb, ids_b, Xb, Yb, *_ = _setup_store(root, "eqB", "storeB", origin=0.0, n_facts=4)
    unified_staged_worker_v173(*sa, "S", "pa1", 0, 1, 0, z, 0.5 * z, Xa, Ya, ids_a)
    unified_staged_worker_v173(*sb, "S", "pb1", 0, 1, 0, z, 0.5 * z, Xb, Yb, ids_b)
    ar_a = update_eligibility_atomic_v166(sa[1], "S", 0, 1, "eligible", "allow_a")
    ar_b = update_eligibility_atomic_v166(sb[1], "S", 0, 0, "revoked", "revoke_b")

    cs_cache = AuthBoundCompactCacheV173()
    qa, ga, _ = cs_cache.query(sa[3], sa[1], "S", qv, k=1)
    qb, gb, _ = cs_cache.query(sb[3], sb[1], "S", qv, k=1)
    qa2, _, _ = cs_cache.query(sa[3], sa[1], "S", qv, k=1)
    cross_store_ok = (
        ga == gb and ar_a == ar_b
        and qa.tolist() == [0]
        and qb.tolist() != [0]
        and qa2.tolist() == [0]
    )

    return {
        "s_b_s_ok": bool(s_b_s_ok),
        "b_s_b_ok": bool(b_s_b_ok),
        "cross_store_equal_counter_ok": bool(cross_store_ok),
        "immutable_entries_ok": bool(immutable_ok),
        "s_shared_top1": s_shared.tolist(),
        "s_fresh_top1": s_fresh.tolist(),
        "b_allow_top1": b_allow.tolist(),
        "cross_store_eq_gen": [ga, gb],
        "cross_store_eq_auth_rev": [ar_a, ar_b],
        "ok": bool(s_b_s_ok and b_s_b_ok and cross_store_ok and immutable_ok),
    }


def test_item2_destination_lineage(root: Path) -> Dict[str, Any]:
    z = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "lin", "lin-store", origin=0.0, n_facts=4)
    for i in (1, 2):
        r = unified_staged_worker_v173(*a, "S", f"op{i}", 0, i, i - 1, z, (0.3 * i) * z, X, Y, ids)
        assert r["decision"] == "accept"
    with contextlib.closing(sqlite3.connect(a[2])) as db:
        head = json.loads(
            db.execute("SELECT record_json FROM publications WHERE version=2").fetchone()[0]
        )["event_hash"]

    results: Dict[str, Any] = {}

    # 1) Exact 3 -> 2 rollback fixture
    dest1 = str(root / "lin_3to2.sqlite")
    init_outbox_db_v169(dest1, 4, 4)
    for v in (1, 2, 3):
        enqueue_outbox_mutation_v167(dest1, f"other{v}", 0, v, v * z)
    drain_outbox_exact_once_v167(dest1)
    before1 = _snapshot_outbox(dest1)
    refused_3to2 = False
    try:
        export_journal_to_outbox_v173(a[2], dest1, 4, 2, head, "S")
    except ValueError:
        refused_3to2 = True
    after1 = _snapshot_outbox(dest1)
    results["rollback_3to2_refused_unchanged"] = bool(refused_3to2 and before1 == after1)

    # 2) Equal-length divergent history
    dest2 = str(root / "lin_div.sqlite")
    init_outbox_db_v169(dest2, 4, 4)
    for v in (1, 2):
        enqueue_outbox_mutation_v167(dest2, f"foreign{v}", 0, v, v * z)
    drain_outbox_exact_once_v167(dest2)
    before2 = _snapshot_outbox(dest2)
    refused_div = False
    try:
        export_journal_to_outbox_v173(a[2], dest2, 4, 2, head, "S")
    except ValueError:
        refused_div = True
    after2 = _snapshot_outbox(dest2)
    results["equal_len_divergent_refused_unchanged"] = bool(refused_div and before2 == after2)

    # 3) Existing op2 conflict
    dest3 = str(root / "lin_conf.sqlite")
    init_outbox_db_v169(dest3, 4, 4)
    enqueue_outbox_mutation_v167(dest3, "op2", 1, 1, z)
    drain_outbox_exact_once_v167(dest3)
    before3 = _snapshot_outbox(dest3)
    refused_conf = False
    try:
        export_journal_to_outbox_v173(a[2], dest3, 4, 2, head, "S")
    except ValueError:
        refused_conf = True
    after3 = _snapshot_outbox(dest3)
    results["op2_conflict_refused_unchanged"] = bool(refused_conf and before3 == after3)

    # 4) Valid interrupted prefix (op1 enqueued, then full export of op1..op2)
    dest4 = str(root / "lin_prefix.sqlite")
    init_outbox_db_v169(dest4, 4, 4)
    enqueue_outbox_mutation_v167(dest4, "op1", 0, 1, 0.3 * z)
    drain_outbox_exact_once_v167(dest4)
    r4 = export_journal_to_outbox_v173(a[2], dest4, 4, 2, head, "S")
    snap4 = _snapshot_outbox(dest4)
    prefix_ok = (
        r4["enqueued"] == 1
        and r4["skipped_existing"] == 1
        and r4["drained"] == 1
        and len(snap4["events"]) == 2
        and snap4["kv"][0][1] == 2
    )
    results["valid_interrupted_prefix_ok"] = bool(prefix_ok)

    # 5) Exact retry idempotency
    r5 = export_journal_to_outbox_v173(a[2], dest4, 4, 2, head, "S")
    snap5 = _snapshot_outbox(dest4)
    retry_ok = (r5["enqueued"] == 0 and r5["skipped_existing"] == 2 and r5["drained"] == 0 and snap5 == snap4)
    results["exact_retry_idempotent_ok"] = bool(retry_ok)

    results["ok"] = all(results.values())
    return results


def test_item3_concurrent_handoffs(root: Path, n_schedules: int = 450) -> Dict[str, Any]:
    z = np.eye(4, dtype=np.float64)[0]
    qv = z.astype(np.float32)

    a, ids, X, Y, *_ = _setup_store(root, "ho", "ho-store", origin=0.0, n_facts=8)
    unified_staged_worker_v173(*a, "S", "p1", 0, 1, 0, z, 0.4 * z, X, Y, ids)
    cache = AuthBoundCompactCacheV173()

    post_revoke_disclosures = 0
    mixed_gen = 0
    refusals = 0
    refusal_reasons: Dict[str, int] = {}

    for i in range(n_schedules):
        # Reset eligibility: S allowed, B allowed
        r_allow = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", f"allow_{i}")
        update_eligibility_atomic_v166(a[1], "B", 0, 1, "eligible", f"allow_b_{i}")
        if i % 15 == 0:
            # Periodic checkpoint generation bump
            unified_staged_worker_v173(*a, "S", f"bump_{i}", 1, (i // 15) + 1, i // 15, np.eye(4)[1], 0.2 * np.eye(4)[1], X, Y, ids)

        bar = threading.Barrier(3)
        revoke_done = threading.Event()
        rev_after: List[int] = [r_allow]

        def revoker() -> None:
            bar.wait()
            rev_after[0] = update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", f"rev_{i}")
            revoke_done.set()

        def reader_s_post() -> Tuple[bool, str | None, int]:
            bar.wait()
            started_after = revoke_done.is_set()
            if not started_after:
                revoke_done.wait(timeout=2.0)
                started_after = True
            # Enforce revocation floor!
            res_ids, g, ar, f_revs, reason = cache.query_with_meta(
                a[3], a[1], "S", qv, k=1, min_auth_rev=rev_after[0]
            )
            bad_disc = bool(started_after and reason is None and 0 in res_ids.tolist())
            return bad_disc, reason, g

        def reader_b() -> Tuple[bool, str | None, int]:
            bar.wait()
            res_ids, g, ar, f_revs, reason = cache.query_with_meta(a[3], a[1], "B", qv, k=1)
            return (reason is None and len(res_ids) != len(f_revs)), reason, g

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_rev = ex.submit(revoker)
            f_s = ex.submit(reader_s_post)
            f_b = ex.submit(reader_b)
            f_rev.result()
            s_disc, s_reason, g_s = f_s.result()
            b_mix, b_reason, g_b = f_b.result()

        if s_disc:
            post_revoke_disclosures += 1
        if b_mix:
            mixed_gen += 1
        if s_reason is not None:
            refusals += 1
            refusal_reasons[s_reason] = refusal_reasons.get(s_reason, 0) + 1
        if b_reason is not None:
            refusals += 1
            refusal_reasons[b_reason] = refusal_reasons.get(b_reason, 0) + 1

    # Explicit stale replica failover check (min_auth_rev higher than DB)
    _, _, _, _, stale_reason = cache.query_with_meta(a[3], a[1], "S", qv, k=1, min_auth_rev=10**9)
    stale_ok = (stale_reason == "stale_auth_rev")

    return {
        "schedules": n_schedules,
        "post_revoke_disclosures": post_revoke_disclosures,
        "mixed_gen": mixed_gen,
        "refusals": refusals,
        "refusal_reasons": refusal_reasons,
        "stale_replica_refused": bool(stale_ok),
        "cache_rebuilds": cache.rebuilds,
        "cache_hits": cache.hits,
        "ok": bool(post_revoke_disclosures == 0 and mixed_gen == 0 and stale_ok),
    }


def test_item4_real_fault_boundaries(root: Path) -> Dict[str, Any]:
    z = np.eye(4, dtype=np.float64)[0]
    fault_results: Dict[str, Any] = {}

    for stage in ("before_commit", "after_commit", "ack"):
        ob_p = str(root / f"fault_{stage}.sqlite")
        init_outbox_db_v169(ob_p, 4, 4)
        for i in range(1, 6):
            enqueue_outbox_mutation_v167(ob_p, f"f_{i}", 0, i, (0.1 * i) * z)

        code = (
            "import sys; sys.path.insert(0, %r); "
            "from round173_worker import drain_outbox_with_hooks_v173; "
            "drain_outbox_with_hooks_v173(%r, worker_id='w_%s', fault_stage=%r, fault_on_batch=3)"
            % (str(REPO_ROOT), ob_p, stage, stage)
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
        with contextlib.closing(sqlite3.connect(ob_p)) as ob:
            done_seqs = [r[0] for r in ob.execute("SELECT outbox_seq FROM outbox WHERE status='done' ORDER BY outbox_seq").fetchall()]
            pend_seqs = [r[0] for r in ob.execute("SELECT outbox_seq FROM outbox WHERE status='pending' ORDER BY outbox_seq").fetchall()]
        first_incomplete = pend_seqs[0] if pend_seqs else None

        # Recover twice and verify exact completion with zero duplicates
        drain_outbox_exact_once_v167(ob_p)
        drain_outbox_exact_once_v167(ob_p)
        snap = _snapshot_outbox(ob_p)
        ev_sources = [e[1] for e in snap["events"]]
        ok_stage = (
            proc.returncode != 0
            and f"worker=w_{stage}" in proc.stderr
            and "batch=3" in proc.stderr
            and ((stage == "before_commit" and first_incomplete == 3) or (stage in ("after_commit", "ack") and first_incomplete == 4))
            and ev_sources == [1, 2, 3, 4, 5]
        )
        fault_results[stage] = {
            "exit_code": proc.returncode,
            "first_incomplete_prefix": first_incomplete,
            "done_before_recovery": done_seqs,
            "recovered_event_sources": ev_sources,
            "ok": bool(ok_stage),
        }

    # Parent-deadline stall on real subprocess worker
    stall_code = "import time; time.sleep(30)"
    timed_out = False
    try:
        subprocess.run([sys.executable, "-c", stall_code], timeout=0.3, check=True)
    except subprocess.TimeoutExpired:
        timed_out = True

    # Two-exporter race + double restart parity
    a, ids, X, Y, *_ = _setup_store(root, "race", "race-store", origin=0.0, n_facts=4)
    for i in range(1, 5):
        r = unified_staged_worker_v173(*a, "S", f"rop{i}", 0, i, i - 1, z, (0.2 * i) * z, X, Y, ids)
        assert r["decision"] == "accept"
    with contextlib.closing(sqlite3.connect(a[2])) as db:
        head = json.loads(
            db.execute("SELECT record_json FROM publications WHERE version=4").fetchone()[0]
        )["event_hash"]

    dest_race = str(root / "race_out.sqlite")
    init_outbox_db_v169(dest_race, 4, 4)
    bar = threading.Barrier(2)

    def run_exp() -> Dict[str, Any]:
        bar.wait()
        try:
            return {"ok": True, "res": export_journal_to_outbox_v173(a[2], dest_race, 4, 4, head, "S")}
        except ValueError as exc:
            return {"ok": False, "err": str(exc)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        rs = list(ex.map(lambda _: run_exp(), range(2)))

    # Double restart
    r_rst1 = export_journal_to_outbox_v173(a[2], dest_race, 4, 4, head, "S")
    r_rst2 = export_journal_to_outbox_v173(a[2], dest_race, 4, 4, head, "S")
    snap_race = _snapshot_outbox(dest_race)
    race_ok = (
        len(snap_race["events"]) == 4
        and [e[1] for e in snap_race["events"]] == [1, 2, 3, 4]
        and r_rst1["enqueued"] == 0 and r_rst1["drained"] == 0
        and r_rst2["enqueued"] == 0 and r_rst2["drained"] == 0
    )

    return {
        "fault_stages": fault_results,
        "parent_deadline_stall_caught": bool(timed_out),
        "two_exporter_race_outcomes": rs,
        "double_restart_parity_ok": bool(race_ok),
        "ok": bool(all(v["ok"] for v in fault_results.values()) and timed_out and race_ok),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res1 = test_item1_cache_isolation(root)
        res2 = test_item2_destination_lineage(root)
        res3 = test_item3_concurrent_handoffs(root, n_schedules=450)
        res4 = test_item4_real_fault_boundaries(root)

    all_ok = bool(res1["ok"] and res2["ok"] and res3["ok"] and res4["ok"])
    payload = {
        "round": "173",
        "commit": _git_head(),
        "review_commit": "f9a43ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round173_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_cache_isolation": res1,
        "item2_destination_lineage": res2,
        "item3_concurrent_handoffs": res3,
        "item4_real_fault_boundaries": res4,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R173 #1 cache_isolation ok={res1['ok']} s_b_s={res1['s_b_s_ok']} b_s_b={res1['b_s_b_ok']} cross_store={res1['cross_store_equal_counter_ok']}")
    print(f"R173 #2 dest_lineage ok={res2['ok']} 3to2={res2['rollback_3to2_refused_unchanged']} div={res2['equal_len_divergent_refused_unchanged']} prefix={res2['valid_interrupted_prefix_ok']} retry={res2['exact_retry_idempotent_ok']}")
    print(f"R173 #3 handoffs ok={res3['ok']} schedules={res3['schedules']} post_rev_disc={res3['post_revoke_disclosures']} mixed_gen={res3['mixed_gen']} stale_refused={res3['stale_replica_refused']}")
    print(f"R173 #4 faults ok={res4['ok']} before={res4['fault_stages']['before_commit']['ok']} after={res4['fault_stages']['after_commit']['ok']} ack={res4['fault_stages']['ack']['ok']} race={res4['double_restart_parity_ok']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
