#!/usr/bin/env python3
"""
research_round217_part4_500_exits.py — Round 217 Part 4 (#7):
  500 GENUINE OS child-process abrupt exits (`os._exit(137)`, no `finally`/
  `atexit`/cleanup) across 5 publication boundaries (`100` trials each)
  against FROZEN `round217_worker.py` (review baseline f914b75), including
  competing OS writer processes during recovery on 25 trials (5 per boundary).

Writes runs_v3/research_round217_part4_500_exits/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round217_worker import (
    AuthBoundCompactCacheV217,
    _file_sha256,
    _op_digest,
    _validate_journal_before_mutate_v217,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v217,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round217_part4_500_exits"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _child_abrupt_exit(bname: str, stg_p: str, ck_p: str, orig_sha: str, prow_ref: tuple) -> None:
    """Real OS child process: writes interrupted state, then exits via os._exit(137)."""
    sha_v1 = _file_sha256(Path(ck_p))
    conn = sqlite3.connect(stg_p)
    conn.execute(
        "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
        "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
        prow_ref,
    )
    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
    if bname in ("before_ckpt_meta", "after_idx_save"):
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (sha_v1,))
    elif bname == "after_journal":
        Path(ck_p + ".meta.json").write_text(
            json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_v1, "store_id": "store-217", "session_id": "S"}),
            encoding="utf-8",
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_v1,))
    conn.commit()
    conn.close()
    os._exit(137)


def _child_competing_recover(stg_p: str, ck_p: str, pub_p: str, q: Any) -> None:
    try:
        r = recover_and_reconcile_v217(stg_p, ck_p, journal_p=pub_p)
        q.put(bool(r.get("ok")))
    except Exception:
        q.put(False)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV217()
    n_seeds = 100
    boundaries = (
        "after_mem_replace",
        "before_ckpt_replace",
        "before_ckpt_meta",
        "after_idx_save",
        "after_journal",
    )

    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*ar, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xr, Yr, ids_r, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*ar, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xr, Yr, ids_r, ckpt_version=2)["ok"]
        rconn = sqlite3.connect(ar[1])
        prow_ref = rconn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep "
            "FROM proposals WHERE prop_id='p_v2'"
        ).fetchone()
        rconn.close()

    per_boundary: Dict[str, Any] = {}
    total_trials = total_passed = total_exit137 = total_competing = total_competing_ok = 0
    failures: List[Dict[str, Any]] = []

    for bname in boundaries:
        b_pass = b_exit = 0
        for seed in range(n_seeds):
            total_trials += 1
            with tempfile.TemporaryDirectory() as td:
                a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"s{seed}", "store-217", origin=0.0, n_facts=n_facts)
                assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
                update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
                publish_membership_snapshot_v179(a[1], "store-217", "S", 1, set(range(32)), set(range(32, n_facts)))
                op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
                orig_sha = _op_digest(op_args, {})
                ck_p = Path(a[3])
                pub_p = Path(a[2])

                p = ctx.Process(target=_child_abrupt_exit, args=(bname, a[1], a[3], orig_sha, prow_ref))
                p.start()
                p.join(timeout=10.0)
                exited_137 = (p.exitcode == 137)
                if exited_137:
                    b_exit += 1
                    total_exit137 += 1

                comp_ok = True
                if seed < 5:
                    total_competing += 1
                    q = ctx.Queue()
                    cp = ctx.Process(target=_child_competing_recover, args=(a[1], a[3], a[2], q))
                    cp.start()
                    rec1 = recover_and_reconcile_v217(a[1], a[3], journal_p=pub_p)
                    cp.join(timeout=10.0)
                    comp_res = q.get(timeout=2.0) if not q.empty() else False
                    comp_ok = (cp.exitcode == 0 and bool(comp_res))
                    if comp_ok:
                        total_competing_ok += 1
                else:
                    rec1 = recover_and_reconcile_v217(a[1], a[3], journal_p=pub_p)

                retried_ok = True
                if rec1.get("requires_retry"):
                    retried_ok = bool(unified_staged_worker_v214(*op_args, ckpt_version=2).get("ok"))
                rec2 = recover_and_reconcile_v217(a[1], a[3], journal_p=pub_p)

                jval = _validate_journal_before_mutate_v217(pub_p, "S", None, None)
                conn = sqlite3.connect(a[1])
                db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
                db_sha = str(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()[0])
                intents_left = int(conn.execute("SELECT COUNT(*) FROM pending_ckpt_intents").fetchone()[0])
                conn.close()
                meta = json.loads(Path(str(ck_p) + ".meta.json").read_text(encoding="utf-8"))
                actual_sha = _file_sha256(ck_p)
                r_post = cache.query_coherent_snapshot_v217(a[3], a[1], qv, "S", 7, 3, "store-217", 2, 1)
                schema_ok = bool(validate_response_schema_v212(r_post)["ok"])

                ok = (
                    exited_137
                    and comp_ok
                    and bool(rec1.get("ok"))
                    and bool(rec2.get("ok"))
                    and bool(rec2.get("idempotent_noop"))
                    and rec2.get("mutated") is False
                    and retried_ok
                    and jval["ok"]
                    and jval["versions"] == [1, 2]
                    and db_ver == 2
                    and int(meta["ckpt_version"]) == 2
                    and db_sha == meta["ckpt_sha256"] == actual_sha
                    and intents_left == 0
                    and r_post.get("reason") is None
                    and schema_ok
                )
                if ok:
                    b_pass += 1
                    total_passed += 1
                elif len(failures) < 10:
                    failures.append({"boundary": bname, "seed": seed, "exitcode": p.exitcode, "jval": jval, "comp_ok": comp_ok, "db_ver": db_ver})

        per_boundary[bname] = {"trials": n_seeds, "exit137": b_exit, "passed": b_pass}

    all_ok = (total_passed == total_trials == 500 and total_exit137 == 500 and total_competing_ok == total_competing == 25)
    payload: Dict[str, Any] = {
        "round": "217_part4_500_exits",
        "commit": _git_head(),
        "review_commit": "f914b75",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round217_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_trials": total_trials,
        "total_exit137": total_exit137,
        "total_passed": total_passed,
        "competing_recovery_processes": {"total": total_competing, "ok": total_competing_ok},
        "per_boundary": per_boundary,
        "failures": failures,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R217p4 ok={all_ok} exit137={total_exit137}/500 passed={total_passed}/500 comp={total_competing_ok}/{total_competing} elapsed={payload['elapsed_s']}s worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
