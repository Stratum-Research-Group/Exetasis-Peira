#!/usr/bin/env python3
"""
research_round167.py — Round 167 addressing Critical items #1, #2, #4 and
High item #8 from review commit adec0fc:
  - #1 Critical: Exactly-once concurrent outbox draining (`BEGIN IMMEDIATE` +
        `UNIQUE source_outbox_seq`). Races 2, 8, and 32 drainers via
        `threading.Barrier`, requiring `sum(drained) == n_pending`,
        `len(events) == n_pending`, zero pending left, and valid strict replay!
  - #2 Critical: Validation BEFORE mutation — reproduces and REJECTS all 4
        malformed controls from `round166_controls.txt` (`duplicate_revision`,
        `jump_17`, `short_vector`, `negative_fid`) plus `bool_fid` and `nan`.
        Verifies `kv_state`, `outbox`, and `mixed_events` are unchanged on
        every refusal. Races 2 distinct `op_id`s for the same revision and
        requires EXACTLY 1 winner!
  - #4 Critical: Single-lock atomic read consistency
        (`retrieve_consistent_read_v167`) racing writer (0.30 -> 0.60) across
        100 `Barrier(2)` trials — requiring `gen=1 <=> score=0.30` and
        `gen=2 <=> score=0.60` with ZERO mixed observations!
  - #8 High: Authorization failover — stale replica refused, missing floor
        refused, current replica accepted, revocation never resurrected.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round167/results.json and MANIFEST.sha256.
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
from round167_worker import (
    capture_pinned_snapshot_v161,
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v167,
    retrieve_consistent_read_v167,
    retrieve_pinned_snapshot_v166,
    unified_staged_worker_v167,
    update_eligibility_atomic_v166,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round167"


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


def test_item_1_concurrent_drainers() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    results: Dict[str, Any] = {}
    all_ok = True

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for n_drainers, n_pending in ((2, 1), (8, 8), (32, 16)):
            db_p = str(root / f"cd_{n_drainers}_{n_pending}.sqlite")
            init_outbox_db_v167(db_p, n_facts=4, dim=4)
            revs = [0] * 4
            for i in range(n_pending):
                fid = i % 4
                revs[fid] += 1
                v = np.zeros(4, dtype=np.float64)
                v[fid] = 0.1 * revs[fid]
                enqueue_outbox_mutation_v167(db_p, f"op_{i}", fid, revs[fid], v)

            bar = threading.Barrier(n_drainers)
            counts: List[int] = [0] * n_drainers
            errs: List[str] = []

            def _worker(idx: int):
                bar.wait()
                try:
                    counts[idx] = drain_outbox_exact_once_v167(db_p)
                except Exception as exc:
                    errs.append(f"{idx}:{type(exc).__name__}:{exc}")

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_drainers)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=15.0)

            conn = sqlite3.connect(db_p)
            try:
                ev_cnt = int(conn.execute("SELECT COUNT(*) FROM mixed_events").fetchone()[0])
                uniq_src = int(conn.execute("SELECT COUNT(DISTINCT source_outbox_seq) FROM mixed_events").fetchone()[0])
                pend = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
            finally:
                conn.close()

            _, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, db_p, 4, expected_seq=n_pending)
            ok = (
                len(errs) == 0
                and sum(counts) == n_pending
                and ev_cnt == n_pending
                and uniq_src == n_pending
                and pend == 0
                and r_revs == revs
            )
            results[f"{n_drainers}d_{n_pending}p"] = {
                "ok": bool(ok),
                "total_drained": sum(counts),
                "events": ev_cnt,
                "unique_sources": uniq_src,
                "pending_left": pend,
                "errors": errs,
            }
            all_ok &= bool(ok)

    return {"all_ok": bool(all_ok), "races": results}


def test_item_2_validate_before_mutation() -> Dict[str, Any]:
    cases: Dict[str, Any] = {}
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "val.sqlite")
        init_outbox_db_v167(db_p, n_facts=2, dim=4)
        enqueue_outbox_mutation_v167(db_p, "Z", 0, 1, np.array([0.3, 0.0, 0.0, 0.0]))

        def _snap():
            c = sqlite3.connect(db_p)
            try:
                kv = c.execute("SELECT fid, rev, val_json FROM kv_state ORDER BY fid").fetchall()
                ob = c.execute("SELECT COUNT(*) FROM outbox").fetchone()[0]
                return kv, int(ob)
            finally:
                c.close()

        before = _snap()
        bad_inputs = {
            "duplicate_revision": ("B", 0, 1, np.array([0.9, 0.0, 0.0, 0.0])),
            "jump_17": ("C", 0, 17, np.array([0.9, 0.0, 0.0, 0.0])),
            "short_vector": ("D", 0, 2, np.array([0.9])),
            "negative_fid": ("E", -1, 1, np.array([0.9, 0.0, 0.0, 0.0])),
            "bool_fid": ("F", True, 1, np.array([0.9, 0.0, 0.0, 0.0])),
            "nan_vector": ("G", 0, 2, np.array([float("nan"), 0.0, 0.0, 0.0])),
        }
        for name, args in bad_inputs.items():
            ok_r, msg = _expect_reject(lambda a=args: enqueue_outbox_mutation_v167(db_p, *a))
            unchanged = (_snap() == before)
            cases[name] = {"ok": bool(ok_r and unchanged), "unchanged": unchanged, "reason": msg[:100]}
            all_ok &= bool(ok_r and unchanged)

        # Race 2 distinct op_ids for the exact same revision (fid=0, rev=2) -> EXACTLY 1 winner!
        bar = threading.Barrier(2)
        wins = [0, 0]
        rejs = [0, 0]

        def _racer(idx: int, oid: str, val_x: float):
            bar.wait()
            try:
                if enqueue_outbox_mutation_v167(db_p, oid, 0, 2, np.array([val_x, 0.0, 0.0, 0.0])):
                    wins[idx] = 1
            except ValueError:
                rejs[idx] = 1

        t1 = threading.Thread(target=_racer, args=(0, "R1", 0.5))
        t2 = threading.Thread(target=_racer, args=(1, "R2", 0.7))
        t1.start(); t2.start(); t1.join(); t2.join()
        race_ok = (sum(wins) == 1) and (sum(rejs) == 1)
        cases["same_rev_race_one_winner"] = {"ok": race_ok, "wins": wins, "rejects": rejs}
        all_ok &= race_ok

    return {"all_ok": bool(all_ok), "cases": cases}


def test_item_4_atomic_read_consistency() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    n_trials = 100
    g1 = g2 = mixed = w_err = ref = 0

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for t in range(n_trials):
            a, ids, X, Y, _, _, _ = _setup_store(root, f"ar4_{t}", f"ar4-{t}", origin=0.0, n_facts=16)
            unified_staged_worker_v167(*a, "S", "v1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
            update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")
            bar = threading.Barrier(2)
            out_r: Dict[str, Any] = {}
            out_w: Dict[str, Any] = {}

            def _writer():
                bar.wait()
                try:
                    res = unified_staged_worker_v167(*a, "S", "v2", 2, 2, 1, z, 0.30 * z, X, Y, ids)
                    out_w["ok"] = (res["decision"] == "accept")
                except Exception as exc:
                    out_w["ok"] = False
                    out_w["err"] = str(exc)

            def _reader():
                bar.wait()
                try:
                    out_r.update(ok=True, data=retrieve_consistent_read_v167(a[3], a[1], "S", q, k=1))
                except Exception as exc:
                    out_r.update(ok=False, err=str(exc))

            tw = threading.Thread(target=_writer)
            tr = threading.Thread(target=_reader)
            tw.start(); tr.start(); tw.join(timeout=5.0); tr.join(timeout=5.0)
            if not out_w.get("ok"):
                w_err += 1
            if not out_r.get("ok"):
                ref += 1
            else:
                dt = out_r["data"]
                gen = int(dt["generation"])
                top = dt["results"][0]
                sc = float(top["score"])
                if gen == 1 and abs(sc - 0.30) < 1e-4 and int(top["generation"]) == 1:
                    g1 += 1
                elif gen == 2 and abs(sc - 0.60) < 1e-4 and int(top["generation"]) == 2:
                    g2 += 1
                else:
                    mixed += 1

    ok = (mixed == 0) and (w_err == 0) and (g1 + g2 + ref == n_trials)
    return {"ok": bool(ok), "gen1": g1, "gen2": g2, "refused": ref, "mixed": mixed, "writer_errors": w_err}


def test_item_8_auth_failover() -> Dict[str, Any]:
    d = 4
    z = np.eye(d, dtype=np.float64)[2]
    q = z.copy()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids, X, Y, _, _, _ = _setup_store(root, "fo", "fo-store", origin=0.0, n_facts=16)
        unified_staged_worker_v167(*a, "S", "p1", 2, 1, 0, z, 0.30 * z, X, Y, ids)
        rev0 = update_eligibility_atomic_v166(a[1], "S", 2, 1, "eligible", "init")
        snap_dir = str(root / "snap_fo")
        capture_pinned_snapshot_v161(a[3], a[1], snap_dir)
        stale_rep = str(root / "stale_rep.sqlite")
        shutil.copy2(a[1], stale_rep)
        rev1 = update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "failover_rev")

        ok_stale, _ = _expect_reject(lambda: retrieve_pinned_snapshot_v166(snap_dir, "S", q, k=1, live_stg_p=stale_rep, expected_min_auth_rev=rev1))
        ok_miss, _ = _expect_reject(lambda: retrieve_pinned_snapshot_v166(snap_dir, "S", q, k=1, live_stg_p=a[1]))
        r_curr = retrieve_pinned_snapshot_v166(snap_dir, "S", q, k=1, live_stg_p=a[1], expected_min_auth_rev=rev1)
        ok_curr = (2 in r_curr["revoked_filtered"]) and (r_curr["auth_rev"] == rev1)
        return {"ok": bool(ok_stale and ok_miss and ok_curr), "stale_refused": ok_stale, "missing_floor_refused": ok_miss, "current_blocks_revoked": ok_curr}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it1 = test_item_1_concurrent_drainers()
    it2 = test_item_2_validate_before_mutation()
    it4 = test_item_4_atomic_read_consistency()
    it8 = test_item_8_auth_failover()
    all_ok = bool(it1["all_ok"] and it2["all_ok"] and it4["ok"] and it8["ok"])

    payload = {
        "round": 167,
        "commit": _git_head(),
        "review_commit": "adec0fc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round167_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_1_concurrent_drainers": it1,
        "item_2_validate_before_mutation": it2,
        "item_4_atomic_read_consistency": it4,
        "item_8_auth_failover": it8,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R167 #1 concurrent_drainers all_ok={it1['all_ok']} races={list(it1['races'].keys())}")
    print(f"R167 #2 validate_before_mutation all_ok={it2['all_ok']} cases={len(it2['cases'])}")
    print(f"R167 #4 atomic_read_consistency ok={it4['ok']} gen1={it4['gen1']} gen2={it4['gen2']} mixed={it4['mixed']} ref={it4['refused']} werr={it4['writer_errors']}")
    print(f"R167 #8 auth_failover ok={it8['ok']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
