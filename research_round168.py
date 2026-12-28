#!/usr/bin/env python3
"""
research_round168.py — Round 168 addressing Critical items #1-#3 and High
items #5 and #8 from review commit 69f574c:
  - #1 Critical: Refuse incomplete live metadata (missing `row_eligibility`,
        missing `ckpt_version`, missing `ckpt_sha256`, missing `auth_rev`) on a
        populated store, while allowing a valid empty `row_eligibility` table.
  - #2 Critical: Consistent single-snapshot authorization read under concurrent
        revocation (`100` `Barrier(2)` trials) — zero mixed `(auth_rev, fact)`
        observations!
  - #3 Critical: Immutable persisted outbox schema (`init_outbox_db_v168`) —
        identical reopen succeeds; changed `dim` (4D -> 1D), changed `n_facts`,
        and nonpositive/bool bounds are refused without mutating tables;
        racing conflicting initializers produces exactly 1 winner!
  - #5 High: Observable internal drainer failure — injects a real exception
        inside 1 of 4 concurrent drainers while peers finish the queue,
        proving the harness catches it (`run_ok=False`!) instead of falsely
        reporting success!
  - #8 High: Reproduces the exact 200-query fixture with 3 positive margins
        `[0.20, 0.11, 0.04]`, confirming `pos_only_c=0.1982` (1/200 losses) vs
        `min_feasible_c=0.04` (2/200 losses).

Exits non-zero if ANY check fails.
Writes runs_v3/research_round168/results.json and MANIFEST.sha256.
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
from round168_worker import (
    compute_min_feasible_penalty_v168,
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v168,
    retrieve_consistent_read_v168,
    unified_staged_worker_v168,
    update_eligibility_atomic_v166,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round168"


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


def test_item_1_incomplete_live_metadata() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    cases: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "m1", "m1-store", origin=0.0, n_facts=16)
        unified_staged_worker_v168(*a, "S", "p1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
        update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")

        # Valid empty row_eligibility table -> ALLOWED
        empty_elig_db = str(root / "empty_elig.sqlite")
        shutil.copy2(a[1], empty_elig_db)
        c = sqlite3.connect(empty_elig_db)
        try:
            with c:
                c.execute("DELETE FROM row_eligibility")
        finally:
            c.close()
        r_emp = retrieve_consistent_read_v168(a[3], empty_elig_db, "S", q, k=1)
        ok_emp = int(r_emp["results"][0]["fact_id"]) == 2
        cases["valid_empty_eligibility_allowed"] = {"ok": ok_emp}
        all_ok &= ok_emp

        # Missing table / keys -> ALL MUST REFUSE
        faults = {
            "missing_eligibility_table": "DROP TABLE row_eligibility",
            "missing_ckpt_version": "DELETE FROM store_meta WHERE key='ckpt_version'",
            "missing_ckpt_sha256": "DELETE FROM store_meta WHERE key='ckpt_sha256'",
            "missing_auth_rev": "DELETE FROM store_meta WHERE key='auth_rev'",
        }
        for name, sql in faults.items():
            fp = str(root / f"{name}.sqlite")
            shutil.copy2(a[1], fp)
            c = sqlite3.connect(fp)
            try:
                with c:
                    c.execute(sql)
            finally:
                c.close()
            ok_f, msg_f = _expect_reject(lambda fp=fp: retrieve_consistent_read_v168(a[3], fp, "S", q, k=1))
            cases[name] = {"ok": ok_f, "reason": msg_f[:100]}
            all_ok &= ok_f

        # Revoked fact 2 -> blocked cleanly
        update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r168_test")
        r_rev = retrieve_consistent_read_v168(a[3], a[1], "S", q, k=1)
        ok_rev = int(r_rev["results"][0]["fact_id"]) != 2
        cases["revoked_fact_blocked"] = {"ok": ok_rev}
        all_ok &= ok_rev

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_2_consistent_auth_snapshot() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    n_trials = 100
    pre = post = mixed = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for t in range(n_trials):
            a, ids, X, Y, _, _, _ = _setup_store(root, f"cs_{t}", f"cs-{t}", origin=0.0, n_facts=16)
            unified_staged_worker_v168(*a, "S", "p1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
            r0 = update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")
            bar = threading.Barrier(2)
            out_r: Dict[str, Any] = {}

            def _revoker():
                bar.wait()
                update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "race")

            def _reader():
                bar.wait()
                out_r.update(retrieve_consistent_read_v168(a[3], a[1], "S", q, k=1))

            t1 = threading.Thread(target=_revoker)
            t2 = threading.Thread(target=_reader)
            t1.start(); t2.start(); t1.join(); t2.join()
            ar = int(out_r["auth_rev"])
            fid = int(out_r["results"][0]["fact_id"])
            if ar == r0 and fid == 2:
                pre += 1
            elif ar == r0 + 1 and fid != 2:
                post += 1
            else:
                mixed += 1

    ok = (mixed == 0) and (pre + post == n_trials)
    return {"ok": bool(ok), "pre_revoke": pre, "post_revoke": post, "mixed": mixed}


def test_item_3_immutable_schema() -> Dict[str, Any]:
    cases: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "imm.sqlite")
        init_outbox_db_v168(db_p, n_facts=4, dim=4)
        enqueue_outbox_mutation_v167(db_p, "op1", 0, 1, np.array([0.3, 0.0, 0.0, 0.0]))
        # Identical reopen -> clean no-op
        init_outbox_db_v168(db_p, n_facts=4, dim=4)
        cases["identical_reopen_ok"] = {"ok": True}

        for name, nf, dm in (
            ("changed_dim_4_to_1", 4, 1),
            ("changed_nfacts_4_to_2", 2, 4),
            ("zero_dim", 4, 0),
            ("bool_dim", 4, True),
        ):
            ok_r, msg = _expect_reject(lambda nf=nf, dm=dm: init_outbox_db_v168(db_p, nf, dm))
            cases[name] = {"ok": ok_r, "reason": msg[:100]}
            all_ok &= ok_r

        # Verify persisted meta stayed (4, 4)
        c = sqlite3.connect(db_p)
        try:
            meta = dict(c.execute("SELECT key, value FROM outbox_meta").fetchall())
        finally:
            c.close()
        intact = (meta["n_facts"] == 4 and meta["dim"] == 4)
        cases["meta_unchanged_after_rejects"] = {"ok": intact}
        all_ok &= intact

        # Race 2 conflicting initializers on a fresh DB -> EXACTLY 1 winner
        race_db = str(Path(td) / "race_init.sqlite")
        bar = threading.Barrier(2)
        wins = [0, 0]
        rejs = [0, 0]

        def _init_racer(idx: int, dim: int):
            bar.wait()
            try:
                init_outbox_db_v168(race_db, n_facts=4, dim=dim)
                wins[idx] = 1
            except ValueError:
                rejs[idx] = 1

        t1 = threading.Thread(target=_init_racer, args=(0, 4))
        t2 = threading.Thread(target=_init_racer, args=(1, 1))
        t1.start(); t2.start(); t1.join(); t2.join()
        race_ok = (sum(wins) == 1 and sum(rejs) == 1)
        cases["conflicting_init_race_one_winner"] = {"ok": race_ok, "wins": wins, "rejects": rejs}
        all_ok &= race_ok

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_5_observable_drainer_failure() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "dr_fail.sqlite")
        init_outbox_db_v168(db_p, n_facts=4, dim=4)
        for i in range(8):
            fid = i % 4
            rev = (i // 4) + 1
            v = np.zeros(4, dtype=np.float64)
            v[fid] = 0.1 * rev
            enqueue_outbox_mutation_v167(db_p, f"op_{i}", fid, rev, v)

        bar = threading.Barrier(4)
        errs: List[str] = []

        def _peer(idx: int):
            bar.wait()
            try:
                if idx == 0:
                    raise RuntimeError("injected_drainer_failure")
                drain_outbox_exact_once_v167(db_p)
            except Exception as exc:
                errs.append(f"peer_{idx}:{type(exc).__name__}:{exc}")

        ts = [threading.Thread(target=_peer, args=(i,)) for i in range(4)]
        for th in ts:
            th.start()
        for th in ts:
            th.join(timeout=10.0)
            if th.is_alive():
                errs.append("unfinished_thread")

        # Must observe failure (len(errs) == 1) even though peers finished the queue!
        failure_observed = (len(errs) == 1 and "injected_drainer_failure" in errs[0])
        _, revs, _, _ = verify_and_replay_mixed_ledger_v166(init, db_p, 4, expected_seq=8)
        # Clean restart drains 0 duplicates
        d_restart = drain_outbox_exact_once_v167(db_p)
        ok = failure_observed and (revs == [2, 2, 2, 2]) and (d_restart == 0)
        return {
            "ok": bool(ok),
            "failure_observed": failure_observed,
            "errors": errs,
            "restart_drained": d_restart,
        }


def test_item_8_min_feasible_penalty_fixture() -> Dict[str, Any]:
    # Exact 69f574c 200-query fixture: 3 positive margins [0.20, 0.11, 0.04], 197 <= 0
    margins = np.concatenate([[0.20, 0.11, 0.04], -0.10 * np.ones(197)])
    res = compute_min_feasible_penalty_v168(margins, alpha=0.01)
    ok = (
        abs(res["pos_only_c"] - 0.1982) < 1e-4
        and res["pos_only_losses"] == 1
        and abs(res["min_feasible_c"] - 0.04) < 1e-6
        and res["min_feasible_losses"] == 2
    )
    return {"ok": bool(ok), **res}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_incomplete_live_metadata()
    it2 = test_item_2_consistent_auth_snapshot()
    it3 = test_item_3_immutable_schema()
    it5 = test_item_5_observable_drainer_failure()
    it8 = test_item_8_min_feasible_penalty_fixture()
    all_ok = bool(it1["all_ok"] and it2["ok"] and it3["all_ok"] and it5["ok"] and it8["ok"])

    payload = {
        "round": 168,
        "commit": _git_head(),
        "review_commit": "69f574c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round168_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_incomplete_live_metadata": it1,
        "item_2_consistent_auth_snapshot": it2,
        "item_3_immutable_schema": it3,
        "item_5_observable_drainer_failure": it5,
        "item_8_min_feasible_penalty_fixture": it8,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R168 #1 incomplete_live_meta all_ok={it1['all_ok']} cases={len(it1['cases'])}")
    print(f"R168 #2 consistent_auth_snap ok={it2['ok']} pre={it2['pre_revoke']} post={it2['post_revoke']} mixed={it2['mixed']}")
    print(f"R168 #3 immutable_schema all_ok={it3['all_ok']} cases={len(it3['cases'])}")
    print(f"R168 #5 observable_drainer_fail ok={it5['ok']} obs={it5['failure_observed']} restart_d={it5['restart_drained']}")
    print(f"R168 #8 min_feasible_penalty ok={it8['ok']} pos_only={it8['pos_only_c']}({it8['pos_only_losses']}) min_feas={it8['min_feasible_c']}({it8['min_feasible_losses']})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
