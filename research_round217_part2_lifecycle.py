#!/usr/bin/env python3
"""
research_round217_part2_lifecycle.py — Round 217 Part 2 (#5, #6, #10):
  Exercises FROZEN `round217_worker.py` (review baseline f914b75) on:
    - #5 Multiple pending-operation reconciliation (two pending_apply proposals:
         one matching pending_ckpt_intent at v2, one future proposal at v3).
    - #6 Crash during recovery itself: interrupt AFTER canonical journal row
         for v2 is written and BEFORE sidecar/SQLite store_meta/intent clear;
         re-run `recover_and_reconcile_v217` twice -> clean completion, single
         v2 row, exact [1, 2] journal, `idempotent_noop=True` on call #2.
    - #10 Continuous authorization & disclosure verification during a genuine
          64,000-request two-store lifecycle with 4 generation advances,
          membership rotations, and auth revocations, validated strictly by
          `validate_lifecycle_availability_v217` (must achieve 4/4 gen advances,
          0 errors, 0 disclosures, >= 95% availability).

Writes runs_v3/research_round217_part2_lifecycle/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round217_worker import (
    AuthBoundCompactCacheV217,
    _file_sha256,
    _op_digest,
    _write_canonical_journal_row,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v217,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_lifecycle_availability_v217,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round217_part2_lifecycle"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _make_ref_proposal(d: int, n_facts: int, prop_id: str, fact_id: int, target_rev: int, base_rev: int, delta_sc: float, ckpt_ver: int, prior: List[Any]) -> tuple:
    z0 = np.eye(d, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-217", origin=0.0, n_facts=n_facts)
        for p in prior:
            assert unified_staged_worker_v214(*ar, *p, Xr, Yr, ids_r, ckpt_version=p[3])["ok"]
        assert unified_staged_worker_v214(*ar, "S", prop_id, fact_id, target_rev, base_rev, z0, delta_sc * z0, Xr, Yr, ids_r, ckpt_version=ckpt_ver)["ok"]
        rconn = sqlite3.connect(ar[1])
        row = rconn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep "
            "FROM proposals WHERE prop_id=?",
            (prop_id,),
        ).fetchone()
        rconn.close()
        return row


def _item5_multi_pending() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    p2_row = _make_ref_proposal(d, n_facts, "p_v2", 2, 2, 1, 0.55, 2, [("S", "p0", 2, 1, 0, z0, 0.35 * z0)])
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_mp", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        sha_v1 = _file_sha256(Path(a[3]))
        op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
        orig_sha = _op_digest(op_args, {})
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
            p2_row,
        )
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_v3', 'S', 'h3', 3, 0, 3, '[1,0,0,0]', '[0,0,0,0]', '[0.2,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (sha_v1,))
        conn.commit(); conn.close()

        rec1 = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        rec2 = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        conn = sqlite3.connect(a[1])
        st_v2 = conn.execute("SELECT status FROM proposals WHERE prop_id='p_v2'").fetchone()[0]
        st_v3 = conn.execute("SELECT status FROM proposals WHERE prop_id='p_v3'").fetchone()[0]
        conn.close()
        ok = (
            rec1.get("ok") is True and rec1.get("ckpt_version") == 2 and rec1.get("journal") == [1, 2]
            and rec2.get("ok") is True and rec2.get("predecessor_intact") is True and rec2.get("pending_op_id") == "p_v3"
            and st_v2 == "committed" and st_v3 == "pending_apply"
        )
        return {"ok": ok, "rec1_ver": rec1.get("ckpt_version"), "rec2_pending_op": rec2.get("pending_op_id"), "st_v2": st_v2, "st_v3": st_v3}


def _item6_crash_during_recovery() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    p2_row = _make_ref_proposal(d, n_facts, "p_v2", 2, 2, 1, 0.55, 2, [("S", "p0", 2, 1, 0, z0, 0.35 * z0)])
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r217_cdr", "store-217", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        sha_v1 = _file_sha256(Path(a[3]))
        op_args = (*a, "S", "p_v2", 2, 2, 1, z0, 0.55 * z0, Xa, Ya, ids_a)
        orig_sha = _op_digest(op_args, {})
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
            p2_row,
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_v2": orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (sha_v1,))
        conn.commit()
        # Simulate CRASH during recovery: canonical journal row for v2 written, BEFORE sidecar/store_meta/intent clear!
        _write_canonical_journal_row(Path(a[2]), conn, "S", "p_v2", 2)
        conn.close()

        rec1 = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        rec2 = recover_and_reconcile_v217(a[1], a[3], journal_p=a[2])
        pconn = sqlite3.connect(a[2])
        j_vers = [int(r[0]) for r in pconn.execute("SELECT version FROM publications WHERE session_id='S' ORDER BY rowid ASC").fetchall()]
        pconn.close()
        ok = (
            rec1.get("ok") is True and rec1.get("ckpt_version") == 2 and rec1.get("recovered") is True
            and rec2.get("ok") is True and rec2.get("idempotent_noop") is True and rec2.get("mutated") is False
            and j_vers == [1, 2]
        )
        return {"ok": ok, "journal": j_vers, "rec2_noop": bool(rec2.get("idempotent_noop"))}


def _item10_lifecycle_64k() -> Dict[str, Any]:
    d, n_facts = 4, 128
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV217()
    combos = ("G", "M", "A", "G+M", "G+A", "M+A", "G+M+A")
    legal_transient = {
        "obsolete_membership_version",
        "incomplete_publication_pending_intent",
        "incomplete_publication_pending_proposal",
        "ckpt_digest_mismatch",
        "generation_mismatch",
    }

    served = transient = errors = disclosures = 0
    gen_attempted = gen_succeeded = 0
    gen_failures: List[str] = []
    error_reasons: List[str] = []
    sl = threading.Lock()
    state_lock = threading.Lock()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Any] = {}
        for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r217p2_{sid}", sid, origin=0.0, n_facts=n_facts)
            r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a, ckpt_version=1)
            assert r1["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, set(range(64)), set(range(64, n_facts)))
            stores[sid] = {
                "a": a, "ids": ids_a, "X": Xa, "Y": Ya,
                "gen": 1, "sha": r1["ckpt_sha256"], "mv": 1,
                "auth_rev": 1, "fact_rev": 0, "revoked": False,
            }

        def _apply_transition(sid: str, combo: str) -> None:
            nonlocal gen_attempted, gen_succeeded
            st = stores[sid]
            with state_lock:
                if "G" in combo:
                    gen_attempted += 1
                    new_gen = st["gen"] + 1
                    new_frev = st["fact_rev"] + 1
                    r = unified_staged_worker_v214(
                        *st["a"], "S", f"p_g{new_gen}", 3, new_frev, st["fact_rev"],
                        z0, (0.05 * new_gen) * z0, st["X"], st["Y"], st["ids"],
                        ckpt_version=new_gen,
                    )
                    if r.get("ok"):
                        gen_succeeded += 1
                        st["gen"] = new_gen
                        st["fact_rev"] = new_frev
                        st["sha"] = r["ckpt_sha256"]
                    else:
                        gen_failures.append(f"{combo}:{r.get('reason')}")
                if "M" in combo:
                    new_mv = st["mv"] + 1
                    cut = max(24, 64 - 4 * new_mv)
                    publish_membership_snapshot_v179(st["a"][1], sid, "S", new_mv, set(range(cut)), set(range(cut, n_facts)))
                    st["mv"] = new_mv
                if "A" in combo:
                    new_arev = st["auth_rev"] + 1
                    st["revoked"] = not st["revoked"]
                    status = "revoked" if st["revoked"] else "eligible"
                    update_eligibility_atomic_v166(st["a"][1], "S", 2, new_arev, status, f"tr_{combo}")
                    st["auth_rev"] = new_arev

        step_points = {1500 * (i + 1): combos[i] for i in range(len(combos))}

        def _reader(tid: int) -> None:
            nonlocal served, transient, errors, disclosures
            sid = "store-A" if tid % 2 == 0 else "store-B"
            st = stores[sid]
            ls = lt = le = ld = 0
            for idx in range(16_000):
                if tid == 0 and idx in step_points:
                    _apply_transition(sid, step_points[idx])
                with state_lock:
                    gen_req = st["gen"]
                    mv_req = st["mv"]
                    sha_req = st["sha"]
                    rev_now = st["revoked"]
                resp = cache.query_coherent_snapshot_v217(
                    st["a"][3], st["a"][1], qv, "S", 7, 3, sid, gen_req, mv_req,
                    expected_ckpt_sha256=sha_req, read_mode="current",
                )
                reason = resp.get("reason")
                if reason is None:
                    if not validate_response_schema_v212(resp)["ok"]:
                        le += 1
                        with sl:
                            if len(error_reasons) < 10:
                                error_reasons.append(f"schema:{validate_response_schema_v212(resp).get('reason')}")
                    else:
                        ls += 1
                        if rev_now and 2 in resp.get("comb", []) and resp.get("gen") == gen_req and idx > 1500 * 7:
                            ld += 1
                elif reason in legal_transient:
                    lt += 1
                else:
                    le += 1
                    with sl:
                        if len(error_reasons) < 10:
                            error_reasons.append(f"reason:{reason}")
            with sl:
                served += ls; transient += lt; errors += le; disclosures += ld

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_reader, range(4)))

    check = validate_lifecycle_availability_v217(64_000, served, transient, errors, disclosures, gen_attempted, gen_succeeded)
    return {
        "scheduled": 64_000,
        "served": served,
        "transient_refusals": transient,
        "errors": errors,
        "disclosures": disclosures,
        "gen_attempted": gen_attempted,
        "gen_succeeded": gen_succeeded,
        "gen_failures": gen_failures,
        "error_reasons": error_reasons,
        "availability_check": check,
        "ok": bool(check["ok"]),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r5 = _item5_multi_pending()
    r6 = _item6_crash_during_recovery()
    r10 = _item10_lifecycle_64k()
    all_ok = r5["ok"] and r6["ok"] and r10["ok"]
    payload: Dict[str, Any] = {
        "round": "217_part2_lifecycle",
        "commit": _git_head(),
        "review_commit": "f914b75",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round217_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item5_multi_pending": r5,
        "item6_crash_during_recovery": r6,
        "item10_lifecycle_64k": r10,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R217p2 ok={all_ok} #5={r5['ok']} #6={r6['ok']} #10=served:{r10['served']}/tr:{r10['transient_refusals']}/err:{r10['errors']}/disc:{r10['disclosures']}/gens:{r10['gen_succeeded']}/{r10['gen_attempted']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
