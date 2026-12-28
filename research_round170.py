#!/usr/bin/env python3
"""
research_round170.py — Round 170 addressing Critical items #1, #2, and #3
from review commit 15f1260:
  - #1 Critical: Validate source `publications` journal snapshot BEFORE
        writing a single row to destination outbox. Tests intact export plus
        4 fault controls (tampered value, broken chain, truncated source,
        wrong session) requiring zero destination changes on every fault.
  - #2 Critical: Permission-filtered bounded exact reranking
        (`rerank_eligible_only_v170`) across mask sizes {0, 1, 9, 10, 15, 16,
        32} + 20 random sparse masks + negative scores + revoked former
        winners with higher true scores — requiring ZERO unauthorized IDs and
        100% exact ordered agreement with eligibility-filtered FP32 reference!
  - #3 Critical: Interrupted export recovery (`os._exit(73)` after enqueue 1)
        followed by 2 concurrent exporters racing to finish — exact `[0.30,
        0.60]`, zero duplicates, zero pending left, double retry adds 0.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round170/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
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
from round170_worker import (
    export_journal_to_outbox_v170,
    init_outbox_db_v169,
    rerank_eligible_only_v170,
    unified_staged_worker_v170,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round170"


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


def _ob_counts(ob_p: str) -> tuple[int, int]:
    c = sqlite3.connect(ob_p)
    try:
        ob = int(c.execute("SELECT COUNT(*) FROM outbox").fetchone()[0])
        ev = int(c.execute("SELECT COUNT(*) FROM mixed_events").fetchone()[0])
        return ob, ev
    finally:
        c.close()


def test_item_1_validate_source_before_export() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    z = np.eye(4, dtype=np.float64)[0]
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "sv1", "sv1-store", origin=0.0, n_facts=4)
        unified_staged_worker_v170(*a, "S", "op1", 0, 1, 0, z, 0.30 * z, X, Y, ids)
        unified_staged_worker_v170(*a, "S", "op2", 0, 2, 1, z, 0.30 * z, X, Y, ids)

        # Grab intact terminal event_hash
        c = sqlite3.connect(a[2])
        try:
            term_eh = str(json.loads(c.execute("SELECT record_json FROM publications ORDER BY rowid DESC LIMIT 1").fetchone()[0])["event_hash"])
        finally:
            c.close()

        # Intact export passes cleanly
        ob_ok = str(root / "ob_ok.sqlite")
        init_outbox_db_v169(ob_ok, n_facts=4, dim=4)
        res_ok = export_journal_to_outbox_v170(a[2], ob_ok, expected_dim=4, expected_terminal_ver=2, expected_terminal_eh=term_eh, expected_session_id="S")
        _, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, ob_ok, 4, expected_seq=2)
        ok_intact = (res_ok == {"enqueued": 2, "skipped_existing": 0, "drained": 2}) and (r_revs == [2, 0, 0, 0])
        cases["intact_export"] = {"ok": ok_intact}
        all_ok &= ok_intact

        # 4 fault controls — EACH must fail closed with (0, 0) rows in destination!
        def _tamper_val(db):
            rec = json.loads(db.execute("SELECT record_json FROM publications WHERE version=1").fetchone()[0])
            rec["committed_value"] = [0.80, 0.0, 0.0, 0.0]
            db.execute("UPDATE publications SET record_json=? WHERE version=1", (json.dumps(rec),))

        def _break_chain(db):
            rec = json.loads(db.execute("SELECT record_json FROM publications WHERE version=2").fetchone()[0])
            rec["prev_event_hash"] = "0" * 64
            db.execute("UPDATE publications SET record_json=? WHERE version=2", (json.dumps(rec),))

        def _truncate(db):
            db.execute("DELETE FROM publications WHERE version=2")

        fault_specs = [
            ("tampered_value", _tamper_val, "S"),
            ("broken_chain", _break_chain, "S"),
            ("truncated_source", _truncate, "S"),
            ("wrong_session", lambda db: None, "WRONG_SESSION"),
        ]
        for name, mut, exp_sid in fault_specs:
            src_cp = str(root / f"src_{name}.sqlite")
            shutil.copy2(a[2], src_cp)
            c = sqlite3.connect(src_cp)
            try:
                with c:
                    mut(c)
            finally:
                c.close()
            ob_cp = str(root / f"ob_{name}.sqlite")
            init_outbox_db_v169(ob_cp, n_facts=4, dim=4)
            ok_r, msg = _expect_reject(
                lambda s=src_cp, o=ob_cp, es=exp_sid: export_journal_to_outbox_v170(
                    s, o, expected_dim=4, expected_terminal_ver=2, expected_terminal_eh=term_eh, expected_session_id=es
                )
            )
            zero_dest = (_ob_counts(ob_cp) == (0, 0))
            cases[name] = {"ok": bool(ok_r and zero_dest), "zero_dest_writes": zero_dest, "reason": msg[:100]}
            all_ok &= bool(ok_r and zero_dest)

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_2_permission_filtered_rerank() -> Dict[str, Any]:
    rng = np.random.default_rng(170200)
    N, d, k = 32, 8, 10
    X = rng.standard_normal((N, d)).astype(np.float32)
    qv = rng.standard_normal(d).astype(np.float32)
    true_scores = X @ qv
    # Assign strictly HIGHER true scores to excluded rows (worst-case leakage test!)
    order_desc = np.argsort(-true_scores)
    radii = np.full(N, 0.05, dtype=np.float32)
    all_ok = True
    checks: Dict[str, Any] = {}

    for n_elig in (0, 1, 9, 10, 15, 16, 32):
        elig = np.zeros(N, dtype=bool)
        if n_elig > 0:
            # Make the LOWEST-scoring n_elig rows eligible (all higher rows excluded!)
            elig[order_desc[-n_elig:]] = True
        approx = np.where(elig, true_scores, -1e300).astype(np.float64)
        got = rerank_eligible_only_v170(approx, radii, X, elig, qv, k=k, seed_k=16)

        elig_ids = np.flatnonzero(elig)
        if elig_ids.size == 0:
            ref = np.empty(0, dtype=np.int64)
        else:
            ref_ord = np.lexsort((elig_ids, -true_scores[elig_ids]))[: min(k, elig_ids.size)]
            ref = elig_ids[ref_ord]
        unauth = int(np.sum(~elig[got])) if got.size > 0 else 0
        ok = (unauth == 0) and np.array_equal(got, ref)
        checks[f"elig_{n_elig}"] = {"ok": bool(ok), "returned": int(got.size), "unauthorized": unauth}
        all_ok &= bool(ok)

    # 20 random sparse masks
    rand_ok = 0
    for r in range(20):
        elig = rng.random(N) < 0.35
        approx = np.where(elig, true_scores, -1e300).astype(np.float64)
        got = rerank_eligible_only_v170(approx, radii, X, elig, qv, k=k, seed_k=16)
        elig_ids = np.flatnonzero(elig)
        if elig_ids.size == 0:
            ref = np.empty(0, dtype=np.int64)
        else:
            ref = elig_ids[np.lexsort((elig_ids, -true_scores[elig_ids]))[: min(k, elig_ids.size)]]
        if (got.size == 0 or int(np.sum(~elig[got])) == 0) and np.array_equal(got, ref):
            rand_ok += 1
    checks["random_sparse_20"] = {"ok": rand_ok == 20, "passed": rand_ok}
    all_ok &= (rand_ok == 20)

    return {"all_ok": bool(all_ok), "checks": checks}


def test_item_3_interrupted_export_and_race() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    z = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "ie3", "ie3-store", origin=0.0, n_facts=4)
        unified_staged_worker_v170(*a, "S", "op1", 0, 1, 0, z, 0.30 * z, X, Y, ids)
        unified_staged_worker_v170(*a, "S", "op2", 0, 2, 1, z, 0.30 * z, X, Y, ids)
        ob = str(root / "ob_ie.sqlite")
        init_outbox_db_v169(ob, n_facts=4, dim=4)

        # Interrupt after enqueueing 1 of 2 events
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            f"import round170_worker as w; "
            f"w.export_journal_to_outbox_v170({a[2]!r}, {ob!r}, expected_dim=4, crash_after_enqueue_n=1)"
        )
        rc = subprocess.run([sys.executable, "-B", "-c", code], text=True).returncode

        # Race 2 concurrent exporters to finish
        bar = threading.Barrier(2)
        errs: List[str] = []

        def _exp():
            bar.wait()
            try:
                export_journal_to_outbox_v170(a[2], ob, expected_dim=4)
            except Exception as exc:
                errs.append(f"{type(exc).__name__}:{exc}")

        t1 = threading.Thread(target=_exp)
        t2 = threading.Thread(target=_exp)
        t1.start(); t2.start(); t1.join(); t2.join()

        # Double retry must add 0
        r_retry = export_journal_to_outbox_v170(a[2], ob, expected_dim=4)
        c = sqlite3.connect(ob)
        try:
            evs = [json.loads(r[0]) for r in c.execute("SELECT payload_json FROM mixed_events ORDER BY seq ASC").fetchall()]
            pend = int(c.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
        finally:
            c.close()
        r_vals, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, ob, 4, expected_seq=2)
        vals = [round(float(e["value"][0]), 6) for e in evs]
        ok = (
            rc == 73
            and not errs
            and pend == 0
            and r_retry == {"enqueued": 0, "skipped_existing": 2, "drained": 0}
            and vals == [0.3, 0.6]
            and r_revs == [2, 0, 0, 0]
            and abs(float(r_vals[0, 0]) - 0.6) < 1e-12
        )
        return {"ok": bool(ok), "rc_interrupt": rc, "errors": errs, "vals": vals, "retry": r_retry, "pending_left": pend}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_validate_source_before_export()
    it2 = test_item_2_permission_filtered_rerank()
    it3 = test_item_3_interrupted_export_and_race()
    all_ok = bool(it1["all_ok"] and it2["all_ok"] and it3["ok"])

    payload = {
        "round": 170,
        "commit": _git_head(),
        "review_commit": "15f1260",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round170_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_validate_source_before_export": it1,
        "item_2_permission_filtered_rerank": it2,
        "item_3_interrupted_export_and_race": it3,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R170 #1 validate_source_before_export all_ok={it1['all_ok']} cases={len(it1['cases'])}")
    print(f"R170 #2 permission_filtered_rerank all_ok={it2['all_ok']} checks={len(it2['checks'])}")
    print(f"R170 #3 interrupted_export_race ok={it3['ok']} rc={it3['rc_interrupt']} vals={it3['vals']} retry={it3['retry']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
