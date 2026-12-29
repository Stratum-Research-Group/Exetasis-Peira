#!/usr/bin/env python3
"""
research_round222_phaseA.py — Round 222 Phase A (review commit 8f564f7):
  Verifies all 5 critical Phase A requirements in FROZEN `round222_worker.py`:
    1. #1 All 3 small-pending-update counterexamples with preceding journal
       entry removed:
         - (0.35, 0.70)        -> Refuse
         - (0.35, 0.3500001)   -> Refuse
         - (0.00, 0.0000001)   -> Refuse
    2. #2 Durable operation-to-generation binding (`record_op_generation_binding_v222`)
       across gens 2, 5, 20, 100 (valid binding recovers; unowned refuses).
    3. #3 Single-lock atomic coherent read validation (`query_atomic_coherent_snapshot_v222`).
    4. #4 Bounded `PermissionError` (`WinError 5`) replacement retry.
    5. #5 Complete 6 x 3 = 18-cell mandatory durable memory parity matrix:
       boundaries: before_ckpt_meta, after_idx_save, after_journal
       cases: missing_explicit, missing_auto, empty_json, short_array, stale_value, correct_value.

Writes runs_v3/research_round222_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    AuthBoundCompactCacheV222,
    _file_sha256,
    _op_digest,
    publish_membership_snapshot_v179,
    record_op_generation_binding_v222,
    recover_and_reconcile_v222,
    replace_checkpoint_atomic_v219,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item1_small_delta_counterexamples() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    cases = [
        ("0.35_vs_0.70", 2, 0.35, 0.70),
        ("0.35_vs_0.3500001", 2, 0.35, 0.3500001),
        ("0.00_vs_0.0000001", 3, 0.00, 0.0000001),
    ]
    res: Dict[str, Any] = {}
    all_ok = True
    for name, fid, base_v, pend_v in cases:
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r222_{name}", "store-222", origin=0.0, n_facts=n_facts)
            assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
            assert unified_staged_worker_v214(*a, "S", "p1", 3, 1, 0, z0, 0.10 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
            # Remove preceding journal entry v2 so ownership is ambiguous!
            pconn = sqlite3.connect(a[2])
            pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=2")
            pconn.commit(); pconn.close()
            conn = sqlite3.connect(a[1])
            conn.execute(
                "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
                "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
                "VALUES ('p_amb', 'S', 'ha', ?, 1, 2, '[1,0,0,0]', ?, ?, 0.01, '[]', '[]', 1, 'pending_apply')",
                (fid, json.dumps([base_v, 0.0, 0.0, 0.0]), json.dumps([pend_v, 0.0, 0.0, 0.0])),
            )
            conn.commit(); conn.close()
            r = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
            conn = sqlite3.connect(a[1])
            st = conn.execute("SELECT status FROM proposals WHERE prop_id='p_amb'").fetchone()[0]
            conn.close()
            ok = (r["ok"] is False and r["mutated"] is False and st == "pending_apply")
            if not ok:
                all_ok = False
            res[name] = {"ok": ok, "reason": r.get("reason"), "prop_status": st}
    return {"cases": res, "ok": all_ok}


def _item2_durable_bindings() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    gens: Dict[str, Any] = {}
    all_ok = True
    for tg in (2, 5, 20, 100):
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"r222_b{tg}", "store-222", origin=0.0, n_facts=n_facts)
            for g in range(1, tg + 1):
                assert unified_staged_worker_v214(*a, "S", f"p{g}", 2, g, g - 1, z0, 0.005 * z0, Xa, Ya, ids_a, ckpt_version=g)["ok"]
            op_id = f"p{tg}"
            ck_sha = _file_sha256(Path(a[3]))
            op_sha = _op_digest((*a, "S", op_id, 2, tg, tg - 1, z0, 0.005 * z0, Xa, Ya, ids_a), {})
            # Drop journal row & ledger entry, then persist explicit durable binding -> MUST recover!
            pconn = sqlite3.connect(a[2])
            pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=?", (tg,))
            pconn.commit(); pconn.close()
            conn = sqlite3.connect(a[1])
            led = json.loads(conn.execute("SELECT value FROM store_meta WHERE key='op_ledger_json'").fetchone()[0])
            led.pop(op_id, None)
            conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(led, sort_keys=True),))
            conn.execute("UPDATE proposals SET status='pending_apply' WHERE prop_id=?", (op_id,))
            conn.commit(); conn.close()
            rb = record_op_generation_binding_v222(a[1], op_id, op_sha, tg, ck_sha, "store-222", "S", tg - 1)
            r1 = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
            r2 = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
            par = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", op_id, 2)
            ok = (rb["ok"] and r1.get("ok") is True and r1.get("journal") == list(range(1, tg + 1)) and r2.get("idempotent_noop") is True and par["ok"] is True)
            if not ok:
                all_ok = False
            gens[f"gen_{tg}"] = {"ok": ok, "ckpt_version": r1.get("ckpt_version")}
    return {"gens": gens, "ok": all_ok}


def _item3_4() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV222()
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r222_34", "store-222", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-222", "S", 1, set(range(32)), set(range(32, n_facts)))
        r_clean = cache.query_atomic_coherent_snapshot_v222(a[3], a[1], qv, "S", 7, 3, "store-222", 1, 1)
        conn = sqlite3.connect(a[1])
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p_v2', 2, ?)", (_file_sha256(Path(a[3])),))
        conn.commit(); conn.close()
        r_blk = cache.query_atomic_coherent_snapshot_v222(a[3], a[1], qv, "S", 7, 3, "store-222", 1, 1)
        i3_ok = (r_clean.get("reason") is None and r_blk.get("reason") == "incomplete_publication_pending_intent")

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
        src2, dst2 = Path(td) / "s2.npz", Path(td) / "d2.npz"
        src2.write_bytes(b"N2"); dst2.write_bytes(b"O2")
        with patch("round219_worker.os.replace", side_effect=PermissionError(5, "WinError 5")):
            rt = replace_checkpoint_atomic_v219(src2, dst2, timeout_s=0.02)
        i4_ok = (rr["ok"] and rr["attempts"] == 3 and not rt["ok"] and dst2.read_bytes() == b"O2")
    return {"item3_ok": i3_ok, "item4_ok": i4_ok, "ok": i3_ok and i4_ok}


def _item5_18_cell_matrix() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    boundaries = ("before_ckpt_meta", "after_idx_save", "after_journal")
    cases = ("missing_explicit", "missing_auto", "empty_json", "short_array", "stale_value", "correct_value")
    matrix: Dict[str, Any] = {}
    passed = total = 0
    for bname in boundaries:
        for cname in cases:
            total += 1
            with tempfile.TemporaryDirectory() as td:
                a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"m_{bname}_{cname}", "store-222", origin=0.0, n_facts=n_facts)
                assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
                assert unified_staged_worker_v214(*a, "S", "p1_f3", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a, ckpt_version=2)["ok"]
                ck_sha = _file_sha256(Path(a[3]))
                op_sha = _op_digest((*a, "S", "p1_f3", 3, 1, 0, z0, 0.40 * z0, Xa, Ya, ids_a), {})

                conn = sqlite3.connect(a[1])
                conn.execute("UPDATE proposals SET status='pending_apply' WHERE prop_id='p1_f3'")
                if bname == "before_ckpt_meta":
                    pconn = sqlite3.connect(a[2])
                    pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=2")
                    pconn.commit(); pconn.close()
                    conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p1_f3', 2, ?)", (ck_sha,))
                elif bname == "after_idx_save":
                    pconn = sqlite3.connect(a[2])
                    pconn.execute("DELETE FROM publications WHERE session_id='S' AND version=2")
                    pconn.commit(); pconn.close()
                    led = json.loads(conn.execute("SELECT value FROM store_meta WHERE key='op_ledger_json'").fetchone()[0])
                    led.pop("p1_f3", None)
                    conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('op_ledger_json', ?)", (json.dumps(led, sort_keys=True),))
                    conn.commit()
                    record_op_generation_binding_v222(a[1], "p1_f3", op_sha, 2, ck_sha, "store-222", "S", 1)
                conn.commit(); conn.close()

                mem_arg: Any = a[4]
                if cname == "missing_explicit":
                    mem_arg = Path(td) / "does_not_exist.json"
                elif cname == "missing_auto":
                    Path(a[4]).unlink()
                    mem_arg = None
                elif cname == "empty_json":
                    Path(a[4]).write_text("{}", encoding="utf-8")
                elif cname == "short_array":
                    Path(a[4]).write_text(json.dumps({"mem": [[0.0, 0.0, 0.0, 0.0]]}), encoding="utf-8")
                elif cname == "stale_value":
                    mdata = json.loads(Path(a[4]).read_text())
                    mdata["mem"][3] = [0.0, 0.0, 0.0, 0.0]
                    Path(a[4]).write_text(json.dumps(mdata))

                r = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=mem_arg)
                expect_ok = (cname == "correct_value")
                ok = (r.get("ok") is expect_ok) if expect_ok else (r.get("ok") is False and r.get("mutated") is False)
                if ok:
                    passed += 1
                matrix[f"{bname}:{cname}"] = {"ok": ok, "reason": r.get("reason")}
    return {"passed": passed, "total": total, "matrix": matrix, "ok": passed == total == 18}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = _item1_small_delta_counterexamples()
    r2 = _item2_durable_bindings()
    r34 = _item3_4()
    r5 = _item5_18_cell_matrix()
    all_ok = r1["ok"] and r2["ok"] and r34["ok"] and r5["ok"]
    payload: Dict[str, Any] = {
        "round": "222_phaseA",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_small_delta_counterexamples": r1,
        "item2_durable_bindings": r2,
        "item3_4_atomic_and_replace": r34,
        "item5_18_cell_matrix": r5,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222A ok={all_ok} #1={r1['ok']}(3/3) #2={r2['ok']}(4/4) #3/4={r34['ok']} #5={r5['passed']}/18 worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
