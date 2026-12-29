#!/usr/bin/env python3
"""
research_round221_part2_durability.py — Round 221 Part 2 (#3,#4,#6-#10):
  Exercises FROZEN `round221_worker.py` (review baseline 792ad38) on:
    - #3 Atomic single-lock coherent read validation (`query_atomic_coherent_snapshot_v221`).
    - #4 Bounded `PermissionError` (`WinError 5`) replacement retry (`replace_checkpoint_atomic_v219`).
    - #6 Multiple pending-operation reconciliation (2, 4, 8, 16 pending ops).
    - #7 Genuine recovery exit (`os._exit(137)` after journal write, before
         sidecar/SQLite commit/intent clear) with full 5-way durable parity.
    - #8 500 genuine OS child exits (`os._exit(137)`) across 5 boundaries
         with alternating facts (`p_f3=0.55`, `p_f2=0.80`) + 25 competing
         recovery processes + FULL 5-WAY DURABLE PARITY
         (`verify_all_durable_parity_v220`).
         * `after_idx_save` EXACTLY matches the real writer state noted by
           review 792ad38: pending intent ALREADY CLEARED, `op_ledger_json`
           not yet written, `pending_op_digests_json` present!
    - #9/#10 Strict transition counters & continuous two-store 64,000-request
             disclosure accounting (NO request-index exclusion, injected
             revoked-doc negative control caught).

Writes runs_v3/research_round221_part2_durability/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple
from unittest.mock import patch

import numpy as np

from research_round158 import _setup_store
from round221_worker import (
    AuthBoundCompactCacheV221,
    _file_sha256,
    _op_digest,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v221,
    replace_checkpoint_atomic_v219,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
    validate_transition_schedule_v218,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round221_part2_durability"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _make_ref(d: int, n_facts: int, prop_id: str, fact_id: int, next_rev: int, base_rev: int, delta_sc: float, ckpt_ver: int) -> Tuple[tuple, bytes, bytes]:
    z0 = np.eye(d, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-221", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*ar, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xr, Yr, ids_r, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*ar, "S", prop_id, fact_id, next_rev, base_rev, z0, delta_sc * z0, Xr, Yr, ids_r, ckpt_version=ckpt_ver)["ok"]
        ck_bytes = Path(ar[3]).read_bytes()
        mem_bytes = Path(ar[4]).read_bytes()
        rconn = sqlite3.connect(ar[1])
        row = rconn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep "
            "FROM proposals WHERE prop_id=?",
            (prop_id,),
        ).fetchone()
        rconn.close()
        return row, ck_bytes, mem_bytes


def _item3_4_read_and_replace() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV221()
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r221_ar", "store-221", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-221", "S", 1, set(range(32)), set(range(32, n_facts)))
        r_ok = cache.query_atomic_coherent_snapshot_v221(a[3], a[1], qv, "S", 7, 3, "store-221", 1, 1)
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (_file_sha256(Path(a[3])),))
        conn.commit(); conn.close()
        r_blk = cache.query_atomic_coherent_snapshot_v221(a[3], a[1], qv, "S", 7, 3, "store-221", 1, 1)
        item3_ok = (r_ok.get("reason") is None and r_blk.get("reason") == "incomplete_publication_pending_intent")

        src, dst = Path(td) / "s.npz", Path(td) / "d.npz"
        src.write_bytes(b"N"); dst.write_bytes(b"O")
        real_rep = os.replace
        c = {"n": 0}
        def _flaky(s: str, dp: str) -> None:
            c["n"] += 1
            if c["n"] < 3:
                raise PermissionError(5, "WinError 5")
            real_rep(s, dp)
        with patch("round219_worker.os.replace", side_effect=_flaky):
            rr = replace_checkpoint_atomic_v219(src, dst, timeout_s=0.5)
        item4_ok = (rr["ok"] is True and rr["attempts"] == 3 and dst.read_bytes() == b"N")
    return {"item3_ok": item3_ok, "item4_ok": item4_ok, "attempts": rr.get("attempts"), "ok": item3_ok and item4_ok}


def _item6_multi_pending() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    counts: Dict[str, Any] = {}
    all_ok = True
    for k in (2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r221_mp{k}", "store-221", origin=0.0, n_facts=n_facts)
            assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
            conn = sqlite3.connect(a[1])
            for i in range(k):
                conn.execute(
                    "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
                    "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
                    "VALUES (?, 'S', ?, ?, 0, ?, '[1,0,0,0]', '[0,0,0,0]', '[0.2,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')",
                    (f"pend_{i}", f"h_{i}", 2 + (i % 5), i + 1),
                )
            conn.commit(); conn.close()
            rec = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
            ok = (rec.get("ok") is True and rec.get("predecessor_intact") is True and rec.get("requires_retry") is True and rec.get("mutated") is False)
            if not ok:
                all_ok = False
            counts[str(k)] = {"ok": ok, "pending_op": rec.get("pending_op_id")}
    return {"counts": counts, "ok": all_ok}


def _child_exit_recovery(stg_p: str, ck_p: str, mem_p: str, pub_p: str, orig_sha: str, prow: tuple, ck_bytes: bytes, mem_bytes: bytes) -> None:
    Path(ck_p).write_bytes(ck_bytes)
    Path(mem_p).write_bytes(mem_bytes)
    sha_v2 = _file_sha256(Path(ck_p))
    conn = sqlite3.connect(stg_p)
    conn.execute(
        "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
        "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
        prow,
    )
    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({prow[0]: orig_sha}),))
    conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, ?, 2, ?)", (prow[0], sha_v2))
    conn.commit()
    _write_canonical_journal_row(Path(pub_p), conn, "S", prow[0], 2)
    conn.close()
    os._exit(137)


def _item7_genuine_recovery_exit() -> Dict[str, Any]:
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    p_f3, ck_b, mem_b = _make_ref(d, n_facts, "p_f3", 3, 1, 0, 0.55, 2)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r221_re", "store-221", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        op_args = (*a, "S", "p_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a)
        orig_sha = _op_digest(op_args, {})
        p = ctx.Process(target=_child_exit_recovery, args=(a[1], a[3], a[4], a[2], orig_sha, p_f3, ck_b, mem_b))
        p.start(); p.join(timeout=10.0)
        rec1 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
        rec2 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
        val = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", "p_f3", 3, expected_val=(0.55 * z0).tolist())
        jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
        ok = (p.exitcode == 137 and rec1.get("ok") is True and rec2.get("idempotent_noop") is True and val["ok"] is True and jval["ok"] is True and jval["versions"] == [1, 2])
        return {"ok": ok, "exitcode": p.exitcode, "journal": jval["versions"], "parity_5way_ok": val["ok"]}


def _child_exit_writer(bname: str, stg_p: str, ck_p: str, mem_p: str, orig_sha: str, prow: tuple, ck_bytes: bytes, mem_bytes: bytes) -> None:
    if bname in ("before_ckpt_meta", "after_idx_save", "after_journal"):
        Path(ck_p).write_bytes(ck_bytes)
        Path(mem_p).write_bytes(mem_bytes)
    sha_cur = _file_sha256(Path(ck_p))
    conn = sqlite3.connect(stg_p)
    conn.execute(
        "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
        "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
        prow,
    )
    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({prow[0]: orig_sha}),))
    if bname == "before_ckpt_meta":
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, ?, 2, ?)", (prow[0], sha_cur))
    elif bname == "after_idx_save":
        # EXACT REAL WRITER STATE (review 792ad38): intent ALREADY CLEARED,
        # sidecar & store_meta at v2, pending_op_digests_json present, op_ledger_json NOT yet written!
        Path(ck_p + ".meta.json").write_text(
            json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_cur, "store_id": "store-221", "session_id": "S"}),
            encoding="utf-8",
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_cur,))
    elif bname == "after_journal":
        Path(ck_p + ".meta.json").write_text(
            json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_cur, "store_id": "store-221", "session_id": "S"}),
            encoding="utf-8",
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_cur,))
        cur_led_row = conn.execute("SELECT value FROM store_meta WHERE key='op_ledger_json'").fetchone()
        led = json.loads(cur_led_row[0]) if cur_led_row else {}
        led[prow[0]] = {"op_sha": orig_sha, "ckpt_version": 2, "ckpt_sha256": sha_cur}
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(led, sort_keys=True),))
    conn.commit()
    conn.close()
    os._exit(137)


def _child_comp(stg_p: str, ck_p: str, pub_p: str, mem_p: str, q: Any) -> None:
    try:
        q.put(bool(recover_and_reconcile_v221(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p).get("ok")))
    except Exception:
        q.put(False)


def _item8_500_exits() -> Dict[str, Any]:
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV221()
    boundaries = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")

    p_f3, ck_f3, mem_f3 = _make_ref(d, n_facts, "p_f3", 3, 1, 0, 0.55, 2)
    p_f2, ck_f2, mem_f2 = _make_ref(d, n_facts, "p_f2", 2, 2, 1, 0.45, 2)

    per_b: Dict[str, Any] = {}
    total_passed = total_exit = total_comp = total_comp_ok = 0

    for bname in boundaries:
        bp = be = 0
        for seed in range(100):
            use_diff = (seed % 2 == 0)
            prow, ckb, memb = (p_f3, ck_f3, mem_f3) if use_diff else (p_f2, ck_f2, mem_f2)
            fid, nrev, brev, dsc = (3, 1, 0, 0.55) if use_diff else (2, 2, 1, 0.45)
            exp_val = (dsc * z0).tolist() if use_diff else ((0.35 + dsc) * z0).tolist()
            with tempfile.TemporaryDirectory() as td:
                a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"s{seed}", "store-221", origin=0.0, n_facts=n_facts)
                assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
                update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
                publish_membership_snapshot_v179(a[1], "store-221", "S", 1, set(range(32)), set(range(32, n_facts)))
                op_args = (*a, "S", prow[0], fid, nrev, brev, z0, dsc * z0, Xa, Ya, ids_a)
                orig_sha = _op_digest(op_args, {})

                p = ctx.Process(target=_child_exit_writer, args=(bname, a[1], a[3], a[4], orig_sha, prow, ckb, memb))
                p.start(); p.join(timeout=10.0)
                ex_ok = (p.exitcode == 137)
                if ex_ok:
                    be += 1; total_exit += 1

                comp_ok = True
                if seed < 5:
                    total_comp += 1
                    q = ctx.Queue()
                    cp = ctx.Process(target=_child_comp, args=(a[1], a[3], a[2], a[4], q))
                    cp.start()
                    rec1 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
                    cp.join(timeout=10.0)
                    comp_ok = (cp.exitcode == 0 and bool(q.get(timeout=2.0) if not q.empty() else False))
                    if comp_ok:
                        total_comp_ok += 1
                else:
                    rec1 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])

                retried_ok = True
                if rec1.get("requires_retry"):
                    retried_ok = bool(unified_staged_worker_v214(*op_args, ckpt_version=2).get("ok"))
                rec2 = recover_and_reconcile_v221(a[1], a[3], journal_p=a[2], mem_p=a[4])
                jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
                val = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", prow[0], fid, expected_val=exp_val)
                r_post = cache.query_atomic_coherent_snapshot_v221(a[3], a[1], qv, "S", 7, 3, "store-221", 2, 1)
                if ex_ok and comp_ok and rec1.get("ok") and rec2.get("idempotent_noop") and retried_ok and jval["ok"] and jval["versions"] == [1, 2] and val["ok"] and r_post.get("reason") is None:
                    bp += 1; total_passed += 1
        per_b[bname] = {"trials": 100, "exit137": be, "passed": bp}

    return {"total_trials": 500, "total_exit137": total_exit, "total_passed": total_passed, "competing": {"total": total_comp, "ok": total_comp_ok}, "per_boundary": per_b, "ok": total_passed == 500 and total_exit == 500 and total_comp_ok == 25}


def _item9_10_lifecycle_64k() -> Dict[str, Any]:
    d, n_facts = 4, 128
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV221()
    combos = ("G", "M", "A", "G+M", "G+A", "M+A", "G+M+A")
    observed = {c: {"attempted": 0, "succeeded": 0} for c in combos}
    legal_transient = {"obsolete_membership_version", "incomplete_publication_pending_intent", "ckpt_digest_mismatch", "generation_mismatch"}

    served = transient = errors = disclosures = 0
    sl = threading.Lock()
    state_lock = threading.Lock()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Any] = {}
        for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r221p2_{sid}", sid, origin=0.0, n_facts=n_facts)
            r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a, ckpt_version=1)
            assert r1["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, set(range(64)), set(range(64, n_facts)))
            stores[sid] = {"a": a, "ids": ids_a, "X": Xa, "Y": Ya, "gen": 1, "sha": r1["ckpt_sha256"], "mv": 1, "auth_rev": 1, "fact_rev": 0, "revoked": False}

        def _apply(sid: str, combo: str) -> None:
            st = stores[sid]
            with state_lock:
                observed[combo]["attempted"] += 1
                ok_t = True
                if "G" in combo:
                    ng, nf = st["gen"] + 1, st["fact_rev"] + 1
                    r = unified_staged_worker_v214(*st["a"], "S", f"p_g{ng}", 3, nf, st["fact_rev"], z0, 0.05 * ng * z0, st["X"], st["Y"], st["ids"], ckpt_version=ng)
                    if r.get("ok"):
                        st["gen"], st["fact_rev"], st["sha"] = ng, nf, r["ckpt_sha256"]
                    else:
                        ok_t = False
                if "M" in combo:
                    nm = st["mv"] + 1
                    cut = max(24, 64 - 4 * nm)
                    publish_membership_snapshot_v179(st["a"][1], sid, "S", nm, set(range(cut)), set(range(cut, n_facts)))
                    st["mv"] = nm
                if "A" in combo:
                    na = st["auth_rev"] + 1
                    st["revoked"] = not st["revoked"]
                    update_eligibility_atomic_v166(st["a"][1], "S", 2, na, "revoked" if st["revoked"] else "eligible", f"tr_{combo}")
                    st["auth_rev"] = na
                if ok_t:
                    observed[combo]["succeeded"] += 1

        step_points = {1500 * (i + 1): combos[i] for i in range(len(combos))}

        def _reader(tid: int) -> None:
            nonlocal served, transient, errors, disclosures
            sid = "store-A" if tid % 2 == 0 else "store-B"
            st = stores[sid]
            ls = lt = le = ld = 0
            for idx in range(16_000):
                if tid == 0 and idx in step_points:
                    _apply(sid, step_points[idx])
                with state_lock:
                    gen_req, mv_req, sha_req, rev_now = st["gen"], st["mv"], st["sha"], st["revoked"]
                resp = cache.query_atomic_coherent_snapshot_v221(st["a"][3], st["a"][1], qv, "S", 7, 3, sid, gen_req, mv_req, expected_ckpt_sha256=sha_req, read_mode="current")
                reason = resp.get("reason")
                if reason is None:
                    rev_ids = [2] if rev_now else []
                    orc = validate_response_oracle_v218(resp, sid, gen_req, mv_req, revoked_ids=rev_ids)
                    if orc["ok"]:
                        ls += 1
                    elif orc["reason"] == "revoked_document_disclosed":
                        ld += 1
                    else:
                        le += 1
                elif reason in legal_transient:
                    lt += 1
                else:
                    le += 1
            with sl:
                served += ls; transient += lt; errors += le; disclosures += ld

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_reader, range(4)))

        inj = {"actual_store_id": "store-A", "inner_store_id": "store-A", "ckpt_sha256": stores["store-A"]["sha"], "gen": 1, "mv": 1, "auth_rev": 2, "reason": None, "act": [2], "dor": [], "comb": [2], "revs": [2]}
        inj_caught = (validate_response_oracle_v218(inj, "store-A", 1, 1, revoked_ids=[2])["reason"] == "revoked_document_disclosed")

    sched = validate_transition_schedule_v218(combos, observed, 64_000, served, transient, errors, disclosures)
    return {"scheduled": 64_000, "served": served, "transient": transient, "errors": errors, "disclosures": disclosures, "injected_caught": inj_caught, "schedule_check": sched, "ok": bool(sched["ok"] and inj_caught)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r34 = _item3_4_read_and_replace()
    r6 = _item6_multi_pending()
    r7 = _item7_genuine_recovery_exit()
    r8 = _item8_500_exits()
    r9_10 = _item9_10_lifecycle_64k()
    all_ok = r34["ok"] and r6["ok"] and r7["ok"] and r8["ok"] and r9_10["ok"]
    payload: Dict[str, Any] = {
        "round": "221_part2_durability",
        "commit": _git_head(),
        "review_commit": "792ad38",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round221_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item3_4_read_and_replace": r34,
        "item6_multi_pending": r6,
        "item7_genuine_recovery_exit": r7,
        "item8_500_exits_real_after_idx_save": r8,
        "item9_10_lifecycle_64k": r9_10,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R221p2 ok={all_ok} #3/4={r34['ok']} #6={r6['ok']} #7={r7['ok']} #8={r8['total_passed']}/500 #9/10=served:{r9_10['served']}/tr:{r9_10['transient']}/err:{r9_10['errors']}/disc:{r9_10['disclosures']}/inj:{r9_10['injected_caught']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
