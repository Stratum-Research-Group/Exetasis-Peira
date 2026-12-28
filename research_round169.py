#!/usr/bin/env python3
"""
research_round169.py — Round 169 addressing Critical items #1-#4, High #6
(partial index in initializer), and High #8 (exact unrounded penalty precision)
from review commit 0b3053e.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round169/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round169_worker import (
    compute_min_feasible_penalty_v169,
    enqueue_outbox_mutation_v167,
    export_journal_to_outbox_v169,
    init_outbox_db_v169,
    retrieve_consistent_read_v169,
    unified_staged_worker_v169,
    update_eligibility_atomic_v166,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round169"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _expect_reject(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "UNEXPECTED_ACCEPT"
    except ValueError as exc:
        return True, str(exc)


def test_item_1_delayed_export_exact_history() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    z = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "de1", "de1-store", origin=0.0, n_facts=4)
        # Commit BOTH op1 (0.30) and op2 (0.60) BEFORE any export to outbox!
        unified_staged_worker_v169(*a, "S", "op1", 0, 1, 0, z, 0.30 * z, X, Y, ids)
        unified_staged_worker_v169(*a, "S", "op2", 0, 2, 1, z, 0.30 * z, X, Y, ids)

        ob = str(root / "ob.sqlite")
        init_outbox_db_v169(ob, n_facts=4, dim=4)
        exp1 = export_journal_to_outbox_v169(a[2], ob)
        exp2 = export_journal_to_outbox_v169(a[2], ob)  # double retry MUST add 0

        conn = sqlite3.connect(ob)
        try:
            evs = [
                json.loads(r[0])
                for r in conn.execute("SELECT payload_json FROM mixed_events ORDER BY seq ASC").fetchall()
            ]
        finally:
            conn.close()
        r_vals, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, ob, 4, expected_seq=2)
        seq_vals = [float(e["value"][0]) for e in evs]
        seq_revs = [int(e["rev"]) for e in evs]
        ok = (
            exp1 == {"enqueued": 2, "skipped_existing": 0, "drained": 2}
            and exp2 == {"enqueued": 0, "skipped_existing": 2, "drained": 0}
            and seq_revs == [1, 2]
            and [round(v, 6) for v in seq_vals] == [0.3, 0.6]
            and r_revs == [2, 0, 0, 0]
            and abs(float(r_vals[0, 0]) - 0.60) < 1e-12
        )
        return {"ok": bool(ok), "exp1": exp1, "exp2": exp2, "seq_revs": seq_revs, "seq_vals": seq_vals}


def test_item_2_concurrent_init_races_100() -> Dict[str, Any]:
    match_ok = conflict_ok = unhandled = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(50):
            db_p = str(root / f"match_{i}.sqlite")
            bar = threading.Barrier(2)
            errs: List[str] = []

            def _w():
                bar.wait()
                try:
                    init_outbox_db_v169(db_p, n_facts=4, dim=4)
                except Exception as exc:
                    errs.append(f"{type(exc).__name__}:{exc}")

            t1 = threading.Thread(target=_w)
            t2 = threading.Thread(target=_w)
            t1.start(); t2.start(); t1.join(); t2.join()
            if not errs:
                match_ok += 1
            else:
                unhandled += 1

        for i in range(50):
            db_p = str(root / f"conf_{i}.sqlite")
            bar = threading.Barrier(2)
            wins = [0, 0]
            rejs = [0, 0]
            other: List[str] = []

            def _c(idx: int, dim: int):
                bar.wait()
                try:
                    init_outbox_db_v169(db_p, n_facts=4, dim=dim)
                    wins[idx] = 1
                except ValueError:
                    rejs[idx] = 1
                except Exception as exc:
                    other.append(f"{type(exc).__name__}:{exc}")

            t1 = threading.Thread(target=_c, args=(0, 4))
            t2 = threading.Thread(target=_c, args=(1, 1))
            t1.start(); t2.start(); t1.join(); t2.join()
            if sum(wins) == 1 and sum(rejs) == 1 and not other:
                conflict_ok += 1
            else:
                unhandled += 1

    ok = (match_ok == 50 and conflict_ok == 50 and unhandled == 0)
    return {"ok": ok, "matching_passed": match_ok, "conflicting_passed": conflict_ok, "unhandled": unhandled}


def test_item_3_incomplete_schema_recovery() -> Dict[str, Any]:
    cases: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = str(root / "base.sqlite")
        init_outbox_db_v169(base, n_facts=4, dim=4)
        enqueue_outbox_mutation_v167(base, "op1", 0, 1, np.array([0.3, 0.0, 0.0, 0.0]))

        for name, sql in (
            ("missing_dim", "DELETE FROM outbox_meta WHERE key='dim'"),
            ("missing_n_facts", "DELETE FROM outbox_meta WHERE key='n_facts'"),
            ("missing_schema_version", "DELETE FROM outbox_meta WHERE key='schema_version'"),
            ("missing_all_meta", "DELETE FROM outbox_meta"),
        ):
            cp = str(root / f"{name}.sqlite")
            shutil.copy2(base, cp)
            c = sqlite3.connect(cp)
            try:
                with c:
                    c.execute(sql)
            finally:
                c.close()
            ok_r, msg = _expect_reject(lambda cp=cp: init_outbox_db_v169(cp, n_facts=4, dim=4))
            cases[name] = {"ok": ok_r, "reason": msg[:100]}
            all_ok &= ok_r

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_4_live_failover_floor() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "lf", "lf-store", origin=0.0, n_facts=16)
        unified_staged_worker_v169(*a, "S", "p1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
        rev0 = update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")
        stale = str(root / "stale.sqlite")
        shutil.copy2(a[1], stale)
        rev1 = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "rev")

        ok_omit, _ = _expect_reject(lambda: retrieve_consistent_read_v169(a[3], a[1], "S", q, k=1))
        ok_stale, _ = _expect_reject(lambda: retrieve_consistent_read_v169(a[3], stale, "S", q, k=1, expected_min_auth_rev=rev1))
        r_curr = retrieve_consistent_read_v169(a[3], a[1], "S", q, k=1, expected_min_auth_rev=rev1)
        ok_curr = (int(r_curr["auth_rev"]) == rev1) and (int(r_curr["results"][0]["fact_id"]) != 2)
        return {"ok": bool(ok_omit and ok_stale and ok_curr), "omit_refused": ok_omit, "stale_refused": ok_stale, "curr_ok": ok_curr}


def test_item_6_fresh_init_pending_index() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "fresh_qp.sqlite")
        init_outbox_db_v169(db_p, n_facts=4, dim=4)
        c = sqlite3.connect(db_p)
        try:
            plan = [
                str(r[3])
                for r in c.execute(
                    "EXPLAIN QUERY PLAN SELECT outbox_seq, op_id, fid, rev, val_json FROM outbox "
                    "WHERE status='pending' ORDER BY outbox_seq ASC LIMIT 1"
                ).fetchall()
            ]
        finally:
            c.close()
        ok = any("idx_outbox_pending" in p for p in plan)
        return {"ok": ok, "plan": plan}


def test_item_8_exact_penalty_precision() -> Dict[str, Any]:
    margins = np.concatenate([[0.20, 0.11, 0.0400004], -0.10 * np.ones(197)])
    res = compute_min_feasible_penalty_v169(margins, alpha=0.01)
    # Round-trip through JSON to verify serialized value preserves exact precision
    c_ser = float(json.loads(json.dumps(res["min_feasible_c"])))
    deployed_losses = int(np.sum(margins > c_ser))
    ok_nan, _ = _expect_reject(lambda: compute_min_feasible_penalty_v169(np.array([0.1, float("nan")]), alpha=0.01))
    ok = (
        abs(c_ser - 0.0400004) < 1e-12
        and res["min_feasible_losses"] == 2
        and deployed_losses == 2
        and ok_nan
    )
    return {
        "ok": bool(ok),
        "exact_c": c_ser,
        "reported_losses": res["min_feasible_losses"],
        "deployed_losses": deployed_losses,
        "nan_rejected": ok_nan,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_delayed_export_exact_history()
    it2 = test_item_2_concurrent_init_races_100()
    it3 = test_item_3_incomplete_schema_recovery()
    it4 = test_item_4_live_failover_floor()
    it6 = test_item_6_fresh_init_pending_index()
    it8 = test_item_8_exact_penalty_precision()
    all_ok = bool(it1["ok"] and it2["ok"] and it3["all_ok"] and it4["ok"] and it6["ok"] and it8["ok"])

    payload = {
        "round": 169,
        "commit": _git_head(),
        "review_commit": "0b3053e",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round169_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_delayed_export_exact_history": it1,
        "item_2_concurrent_init_races_100": it2,
        "item_3_incomplete_schema_recovery": it3,
        "item_4_live_failover_floor": it4,
        "item_6_fresh_init_pending_index": it6,
        "item_8_exact_penalty_precision": it8,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R169 #1 delayed_export ok={it1['ok']} revs={it1['seq_revs']} vals={it1['seq_vals']} exp2={it1['exp2']}")
    print(f"R169 #2 init_races_100 ok={it2['ok']} match={it2['matching_passed']}/50 conf={it2['conflicting_passed']}/50 un={it2['unhandled']}")
    print(f"R169 #3 incomplete_schema all_ok={it3['all_ok']} cases={len(it3['cases'])}")
    print(f"R169 #4 live_failover_floor ok={it4['ok']}")
    print(f"R169 #6 fresh_pending_idx ok={it6['ok']} plan={it6['plan']}")
    print(f"R169 #8 exact_penalty ok={it8['ok']} c={it8['exact_c']} rep={it8['reported_losses']} dep={it8['deployed_losses']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
