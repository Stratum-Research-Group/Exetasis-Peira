#!/usr/bin/env python3
"""
research_round264_phaseA_fixes.py — Round 264 Phase A & B (#1–#8, #11–#14, #16–#17)
referencing frozen `round241_worker.py`, `round263_worker.py`, and new `round264_worker.py`.

Directly verifies EVERY defect reproduced on native Windows in review 9866f1d:
  1. #1–#4 Authoritative dimension validation: rejects `delta` len 1, len 3,
     `x_q` len 1, len 5 BEFORE creating any durable pending intent; proves a
     subsequent valid operation (`p1`) commits IMMEDIATELY afterward.
  2. #11–#14 Authoritative stranded-generation detector: reads real
     `stg.db:store_meta` `op_ledger_json` and `op_receipt_ledger_json`; catches
     missing `op_ledger_json`, missing `op_receipt_ledger_json`, both missing,
     AND receipt-content mismatch with valid key!
  3. #7–#8 Empty/invalid stored `target_json`: returns structured
     `reason="malformed_proposal_record"` (NO unhandled `JSONDecodeError`).
  4. #16–#17 SQLite connection-shortcut cursor clamping: verifies cursors
     returned by `conn.execute`, `conn.executemany`, and `conn.executescript`
     ALL clamp `PRAGMA busy_timeout=468` to `0`, leaving unrelated connections
     at `3000 ms`.
  5. #5–#6 Exact IEEE-754 byte identity: signed zero `-0.0` vs `+0.0` distinguished.

Writes runs_v3/research_round264_phaseA_fixes/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round264_worker as w264
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round264_phaseA_fixes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_dim_validation_and_next_write(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "dim264", "st-d264", origin=0.0, n_facts=8)
    stg_p = Path(a[1])
    assert w264.unified_staged_worker_v264(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    pend_before = w264._read_pending_dict(stg_p)

    bad_cases = {
        "delta_len_1": w264.unified_staged_worker_v264(*a, "S", "bad1", 1, 1, 0, z0, np.array([0.3]), X, Y, ids, lock_timeout_s=2.0, ckpt_version=2),
        "delta_len_3": w264.unified_staged_worker_v264(*a, "S", "bad2", 1, 1, 0, z0, np.array([0.3, 0.0, 0.0]), X, Y, ids, lock_timeout_s=2.0, ckpt_version=2),
        "xq_len_1": w264.unified_staged_worker_v264(*a, "S", "bad3", 1, 1, 0, np.array([1.0]), 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2),
        "xq_len_5": w264.unified_staged_worker_v264(*a, "S", "bad4", 1, 1, 0, np.ones(5), 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2),
    }
    pend_after = w264._read_pending_dict(stg_p)
    all_rejected_clean = all(
        (not r.get("ok"))
        and r.get("mutated") is False
        and r.get("requires_recovery") is False
        for r in bad_cases.values()
    ) and (pend_after == pend_before)

    # Subsequent unrelated valid write MUST commit immediately!
    r_valid = w264.unified_staged_worker_v264(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    return {
        "all_4_malformed_rejected_zero_mutation": all_rejected_clean,
        "reasons": {k: v.get("reason") for k, v in bad_cases.items()},
        "subsequent_valid_write_ok": bool(r_valid.get("ok")),
    }


def _test_stranded_detector(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "str264", "st-s264", origin=0.0, n_facts=8)
    stg_p = Path(a[1])
    assert w264.unified_staged_worker_v264(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    baseline = w264.detect_stranded_generation_v264(stg_p)

    def _mutate_meta(fn: Any) -> Dict[str, Any]:
        copy_p = root / f"stg_mut_{time.perf_counter_ns()}.db"
        src = sqlite3.connect(str(stg_p))
        dst = sqlite3.connect(str(copy_p))
        src.backup(dst)
        src.close()
        fn(dst)
        dst.commit()
        dst.close()
        return w264.detect_stranded_generation_v264(copy_p)

    miss_op = _mutate_meta(lambda c: c.execute("DELETE FROM store_meta WHERE key='op_ledger_json'"))
    miss_rec = _mutate_meta(lambda c: c.execute("DELETE FROM store_meta WHERE key='op_receipt_ledger_json'"))
    miss_both = _mutate_meta(lambda c: c.execute("DELETE FROM store_meta WHERE key IN ('op_ledger_json', 'op_receipt_ledger_json')"))

    def _tamper_receipt_content(c: sqlite3.Connection) -> None:
        raw = c.execute("SELECT value FROM store_meta WHERE key='op_receipt_ledger_json'").fetchone()[0]
        d = json.loads(raw)
        for k in list(d.keys()):
            if isinstance(d[k], dict):
                d[k]["tampered"] = True
            else:
                d[k] = "tampered"
        c.execute("UPDATE store_meta SET value=? WHERE key='op_receipt_ledger_json'", (json.dumps(d),))

    bad_content = _mutate_meta(_tamper_receipt_content)

    ok = (
        baseline["is_consistent"] is True
        and miss_op["is_consistent"] is False
        and miss_rec["is_consistent"] is False
        and miss_both["is_consistent"] is False
        and bad_content["is_consistent"] is False
        and len(bad_content.get("receipt_content_mismatches", [])) > 0
    )
    return {
        "baseline_consistent": baseline["is_consistent"],
        "missing_op_ledger_caught": not miss_op["is_consistent"],
        "missing_receipt_ledger_caught": not miss_rec["is_consistent"],
        "missing_both_caught": not miss_both["is_consistent"],
        "tampered_receipt_content_caught": not bad_content["is_consistent"],
        "all_ok": ok,
    }


def _test_malformed_stored_target_json(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    results = {}
    all_ok = True
    for label, bad_val in (("empty_str", ""), ("whitespace", "   "), ("invalid_json", "{bad")):
        a, ids, X, Y, *_ = _setup_store(root, f"mj_{label}", f"st-mj-{label}", origin=0.0, n_facts=8)
        stg_p = Path(a[1])
        assert w264.unified_staged_worker_v264(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
        c = sqlite3.connect(str(stg_p))
        c.execute("UPDATE proposals SET target_json=? WHERE prop_id='p0'", (bad_val,))
        c.commit()
        c.close()
        r = w264.unified_staged_worker_v264(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)
        ok = (not r.get("ok")) and r.get("reason") == "malformed_proposal_record"
        all_ok = all_ok and ok
        results[label] = {"reason": r.get("reason"), "detail": r.get("detail"), "structured_reject": ok}
    return {"all_3_structured_reject": all_ok, "cases": results}


def _test_shortcut_cursors_and_signed_zero(root: Path) -> Dict[str, Any]:
    db = root / "shortcut.db"
    with w264._scoped_zero_busy_connect_v264():
        c = sqlite3.connect(str(db), timeout=5.0)
        c.execute("CREATE TABLE t (x INTEGER)")
        cur_exec = c.execute("SELECT 1")
        cur_exec.executescript("PRAGMA busy_timeout=468;")
        bt_exec = cur_exec.execute("PRAGMA busy_timeout").fetchone()[0]

        cur_many = c.executemany("INSERT INTO t VALUES (?)", [(1,), (2,)])
        cur_many.executescript("PRAGMA busy_timeout=468;")
        bt_many = cur_many.execute("PRAGMA busy_timeout").fetchone()[0]

        cur_scr = c.executescript("SELECT 1;")
        cur_scr.executescript("PRAGMA busy_timeout=468;")
        bt_scr = cur_scr.execute("PRAGMA busy_timeout").fetchone()[0]
        c.close()

    c2 = sqlite3.connect(str(db), timeout=3.0)
    bt_unrelated = c2.execute("PRAGMA busy_timeout").fetchone()[0]
    c2.close()

    # Signed zero check (#5)
    pos0 = np.array([0.0, 1.0], dtype=np.float64)
    neg0 = np.array([-0.0, 1.0], dtype=np.float64)
    signed_zero_distinguished = not w264._exact_f64_equal(pos0, neg0)

    return {
        "bt_from_conn_execute_cursor": int(bt_exec),
        "bt_from_conn_executemany_cursor": int(bt_many),
        "bt_from_conn_executescript_cursor": int(bt_scr),
        "unrelated_bt_preserved": int(bt_unrelated),
        "signed_zero_distinguished": signed_zero_distinguished,
        "all_ok": (
            int(bt_exec) == 0
            and int(bt_many) == 0
            and int(bt_scr) == 0
            and int(bt_unrelated) == 3000
            and signed_zero_distinguished
        ),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_dim = _test_dim_validation_and_next_write(root)
        r_str = _test_stranded_detector(root)
        r_mj = _test_malformed_stored_target_json(root)
        r_sql = _test_shortcut_cursors_and_signed_zero(root)

    all_ok = (
        r_dim["all_4_malformed_rejected_zero_mutation"]
        and r_dim["subsequent_valid_write_ok"]
        and r_str["all_ok"]
        and r_mj["all_3_structured_reject"]
        and r_sql["all_ok"]
    )
    out = {
        "round": "264_phaseA_fixes",
        "commit": _git_head(),
        "review_commit": "9866f1d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "worker_v264_sha256": _sha256_file(REPO_ROOT / "round264_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "dim_validation_1_4": r_dim,
        "stranded_detector_11_14": r_str,
        "malformed_stored_json_7_8": r_mj,
        "shortcut_cursors_and_signed_zero_5_6_16_17": r_sql,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
