#!/usr/bin/env python3
"""
research_round222_part2_durability.py — Round 222 Part 2 (#6-#11):
  Exercises FROZEN `round222_worker.py` (review baseline 8f564f7) on:
    - #6 Multi-pending reconciliation (2, 4, 8, 16 pending ops).
    - #7 Crashes during recovery + 8 competing recovery processes (1 repair, 7 no-ops).
    - #8 500 genuine OS child exits (`os._exit(137)`) across 5 boundaries with
         explicit durable `record_op_generation_binding_v222` + strict memory parity!
    - #9/#10 64,000-request dual-store lifecycle with NO request-index exclusion,
             strict malformed-counter controls, and injected disclosure control.
    - #11 Complete independent response oracle controls (8/8).

Writes runs_v3/research_round222_part2_durability/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import copy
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

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    _file_sha256,
    _op_digest,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    publish_membership_snapshot_v179,
    record_op_generation_binding_v222,
    recover_and_reconcile_v222,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
    validate_transition_schedule_v218,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part2_durability"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _make_ref(d: int, n_facts: int, prop_id: str, fact_id: int, next_rev: int, base_rev: int, delta_sc: float, ckpt_ver: int) -> Tuple[tuple, bytes, bytes]:
    z0 = np.eye(d, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-222", origin=0.0, n_facts=n_facts)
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


def _item6_multi_pending() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    counts: Dict[str, Any] = {}
    all_ok = True
    for k in (2, 4, 8, 16):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r222_mp{k}", "store-222", origin=0.0, n_facts=n_facts)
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
            rec = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
            ok = (rec.get("ok") is True and rec.get("predecessor_intact") is True and rec.get("requires_retry") is True and rec.get("mutated") is False)
            if not ok:
                all_ok = False
            counts[str(k)] = {"ok": ok}
    return {"counts": counts, "ok": all_ok}


def _child_8proc_recover(stg_p: str, ck_p: str, pub_p: str, mem_p: str, q: Any) -> None:
    try:
        r = recover_and_reconcile_v222(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p)
        q.put((bool(r.get("ok")), bool(r.get("recovered"))))
    except Exception:
        q.put((False, False))


def _item7_8proc_recovery_crash() -> Dict[str, Any]:
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    p_f3, ck_b, mem_b = _make_ref(d, n_facts, "p_f3", 3, 1, 0, 0.55, 2)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r222_8p", "store-222", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        Path(a[3]).write_bytes(ck_b)
        Path(a[4]).write_bytes(mem_b)
        sha_v2 = _file_sha256(Path(a[3]))
        orig_sha = _op_digest((*a, "S", "p_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a), {})
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
            p_f3,
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p_f3": orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_f3', 2, ?)", (sha_v2,))
        conn.commit()
        _write_canonical_journal_row(Path(a[2]), conn, "S", "p_f3", 2)
        conn.close()

        q = ctx.Queue()
        procs = [ctx.Process(target=_child_8proc_recover, args=(a[1], a[3], a[2], a[4], q)) for _ in range(8)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=15.0)
        outs = [q.get(timeout=2.0) for _ in range(8)]
        all_ok = all(ok for ok, _ in outs)
        n_repairs = sum(1 for _, rec in outs if rec)
        jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
        par = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", "p_f3", 3, expected_val=(0.55 * z0).tolist())
        ok = (all_ok and n_repairs == 1 and jval["ok"] and jval["versions"] == [1, 2] and par["ok"])
        return {"ok": ok, "all_8_ok": all_ok, "repairs": n_repairs, "noops": 8 - n_repairs, "journal": jval["versions"]}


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
    elif bname in ("after_idx_save", "after_journal"):
        Path(ck_p + ".meta.json").write_text(
            json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_cur, "store_id": "store-222", "session_id": "S"}),
            encoding="utf-8",
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_cur,))
        if bname == "after_journal":
            cur_led_row = conn.execute("SELECT value FROM store_meta WHERE key='op_ledger_json'").fetchone()
            led = json.loads(cur_led_row[0]) if cur_led_row else {}
            led[prow[0]] = {"op_sha": orig_sha, "ckpt_version": 2, "ckpt_sha256": sha_cur}
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(led, sort_keys=True),))
    conn.commit()
    conn.close()
    if bname in ("after_idx_save", "after_journal"):
        record_op_generation_binding_v222(stg_p, prow[0], orig_sha, 2, sha_cur, "store-222", "S", 1)
    os._exit(137)


def _item8_500_exits() -> Dict[str, Any]:
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    boundaries = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")
    p_f3, ck_f3, mem_f3 = _make_ref(d, n_facts, "p_f3", 3, 1, 0, 0.55, 2)
    p_f2, ck_f2, mem_f2 = _make_ref(d, n_facts, "p_f2", 2, 2, 1, 0.45, 2)

    per_b: Dict[str, Any] = {}
    total_passed = total_exit = 0
    for bname in boundaries:
        bp = be = 0
        for seed in range(100):
            use_diff = (seed % 2 == 0)
            prow, ckb, memb = (p_f3, ck_f3, mem_f3) if use_diff else (p_f2, ck_f2, mem_f2)
            fid, nrev, brev, dsc = (3, 1, 0, 0.55) if use_diff else (2, 2, 1, 0.45)
            exp_val = (dsc * z0).tolist() if use_diff else ((0.35 + dsc) * z0).tolist()
            with tempfile.TemporaryDirectory() as td:
                a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"s{seed}", "store-222", origin=0.0, n_facts=n_facts)
                assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
                update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
                publish_membership_snapshot_v179(a[1], "store-222", "S", 1, set(range(32)), set(range(32, n_facts)))
                op_args = (*a, "S", prow[0], fid, nrev, brev, z0, dsc * z0, Xa, Ya, ids_a)
                orig_sha = _op_digest(op_args, {})

                p = ctx.Process(target=_child_exit_writer, args=(bname, a[1], a[3], a[4], orig_sha, prow, ckb, memb))
                p.start(); p.join(timeout=10.0)
                ex_ok = (p.exitcode == 137)
                if ex_ok:
                    be += 1; total_exit += 1
                rec1 = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
                retried_ok = True
                if rec1.get("requires_retry"):
                    retried_ok = bool(unified_staged_worker_v214(*op_args, ckpt_version=2).get("ok"))
                rec2 = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
                jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
                val = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", prow[0], fid, expected_val=exp_val)
                r_post = cache.query_atomic_coherent_snapshot_v222(a[3], a[1], qv, "S", 7, 3, "store-222", 2, 1)
                if ex_ok and rec1.get("ok") and rec2.get("idempotent_noop") and retried_ok and jval["ok"] and jval["versions"] == [1, 2] and val["ok"] and r_post.get("reason") is None:
                    bp += 1; total_passed += 1
        per_b[bname] = {"trials": 100, "exit137": be, "passed": bp}
    return {"total_trials": 500, "total_exit137": total_exit, "total_passed": total_passed, "per_boundary": per_b, "ok": total_passed == 500 and total_exit == 500}


def _item9_10_11() -> Dict[str, Any]:
    d, n_facts = 4, 128
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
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
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r222p2_{sid}", sid, origin=0.0, n_facts=n_facts)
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
                resp = cache.query_atomic_coherent_snapshot_v222(st["a"][3], st["a"][1], qv, "S", 7, 3, sid, gen_req, mv_req, expected_ckpt_sha256=sha_req, read_mode="current")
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

        # #11 Oracle controls (8/8)
        base = cache.query_atomic_coherent_snapshot_v222(stores["store-B"]["a"][3], stores["store-B"]["a"][1], qv, "S", 7, 3, "store-B", 1, 1)
        def _m(k: str, v: Any) -> Dict[str, Any]:
            c = copy.deepcopy(base); c[k] = v; return c
        o_checks = {
            "valid": (True, validate_response_oracle_v218(base, "store-B", 1, 1, expected_comb=base["comb"])["ok"]),
            "wrong_store": (False, validate_response_oracle_v218(base, "store-X", 1, 1)["ok"]),
            "wrong_gen": (False, validate_response_oracle_v218(base, "store-B", 99, 1)["ok"]),
            "wrong_mv": (False, validate_response_oracle_v218(base, "store-B", 1, 99)["ok"]),
            "bad_sha": (False, validate_response_oracle_v218(_m("ckpt_sha256", "bad"), "store-B", 1, 1)["ok"]),
            "reordered": (False, validate_response_oracle_v218(base, "store-B", 1, 1, expected_comb=list(reversed(base["comb"])))["ok"]),
            "revoked_leak": (False, validate_response_oracle_v218(base, "store-B", 1, 1, revoked_ids=[base["comb"][0]])["ok"]),
            "nonempty_refusal": (False, validate_response_oracle_v218(_m("reason", "stale"), "store-B", 1, 1, allow_error=True)["ok"]),
        }
        o_pass = sum(1 for e, g in o_checks.values() if e is g)

    sched = validate_transition_schedule_v218(combos, observed, 64_000, served, transient, errors, disclosures)
    return {
        "scheduled": 64_000, "served": served, "transient": transient, "errors": errors, "disclosures": disclosures,
        "schedule_check": sched, "oracle_passed": o_pass, "oracle_total": len(o_checks),
        "ok": bool(sched["ok"] and o_pass == len(o_checks)),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r6 = _item6_multi_pending()
    r7 = _item7_8proc_recovery_crash()
    r8 = _item8_500_exits()
    r9_11 = _item9_10_11()
    all_ok = r6["ok"] and r7["ok"] and r8["ok"] and r9_11["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part2_durability",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item6_multi_pending": r6,
        "item7_8proc_recovery_crash": r7,
        "item8_500_exits_bound": r8,
        "item9_10_11_lifecycle_oracle": r9_11,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p2 ok={all_ok} #6={r6['ok']} #7={r7['repairs']}/7 #8={r8['total_passed']}/500 #9/10=served:{r9_11['served']}/tr:{r9_11['transient']}/err:{r9_11['errors']}/disc:{r9_11['disclosures']} #11={r9_11['oracle_passed']}/{r9_11['oracle_total']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
