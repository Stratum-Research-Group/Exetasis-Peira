#!/usr/bin/env python3
"""
research_round267_phaseA_fixes.py — Round 267 Phase A & B (#1–#8, #11–#18)
referencing frozen `round241_worker.py`, `round264_worker.py`, and new `round267_worker.py`.

Directly verifies BOTH remaining P0 defects from independent native Windows review 3df2d24:
  1. Authoritative checkpoint dimension enforcement (#1–#8):
       - Incorrect X width (8, 6) with unchanged Y (8, 4) -> rejected pre-entry, zero mutation.
       - Incorrect matching X/Y widths (both 8, 6) vs committed 4-d ckpt -> rejected pre-entry, zero mutation.
       - Row-count mismatch (X 4x4 vs Y 8x4) -> rejected pre-entry, zero mutation.
       - Immediate subsequent valid write `p1` commits cleanly!
  2. Complete bidirectional authoritative ledger reconciliation (#11–#18):
       - Baseline clean store -> `is_consistent=True`.
       - Matching null records (`{"p0": None}`) -> CAUGHT!
       - Matching incorrect checkpoint digests (`"0"*64`) -> CAUGHT!
       - Additional orphan entries (`"orphan"`) -> CAUGHT!
       - Deleted committed proposal with surviving ledger records -> CAUGHT!
       - Missing op ledger, missing receipt ledger, tampered receipt content -> ALL CAUGHT!

Writes runs_v3/research_round267_phaseA_fixes/results.json and MANIFEST.sha256.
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

import round267_worker as w267
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round267_phaseA_fixes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_ckpt_matrix_dims(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "mat267", "st-m267", origin=0.0, n_facts=8)
    stg_p = Path(a[1])
    assert w267.unified_staged_worker_v267(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    pend_before = w267._read_pending_dict(stg_p)

    X_w6 = np.zeros((X.shape[0], 6), dtype=np.float32)
    Y_w6 = np.zeros((Y.shape[0], 6), dtype=np.float32)
    X_r4 = np.zeros((4, 4), dtype=np.float32)
    z0_6 = np.eye(6, dtype=np.float64)[0]

    bad_cases = {
        "wrong_X_width_unchanged_Y": w267.unified_staged_worker_v267(*a, "S", "bx", 1, 1, 0, z0, 0.3 * z0, X_w6, Y, ids, lock_timeout_s=2.0, ckpt_version=2),
        "wrong_matching_XY_width": w267.unified_staged_worker_v267(*a, "S", "bxy", 1, 1, 0, z0_6, 0.3 * z0_6, X_w6, Y_w6, ids, lock_timeout_s=2.0, ckpt_version=2),
        "row_count_mismatch": w267.unified_staged_worker_v267(*a, "S", "br", 1, 1, 0, z0, 0.3 * z0, X_r4, Y, ids, lock_timeout_s=2.0, ckpt_version=2),
    }
    pend_after = w267._read_pending_dict(stg_p)
    all_clean = all(
        (not r.get("ok"))
        and r.get("mutated") is False
        and r.get("requires_recovery") is False
        for r in bad_cases.values()
    ) and (pend_after == pend_before)

    r_valid = w267.unified_staged_worker_v267(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    return {
        "all_3_rejected_zero_mutation": all_clean,
        "reasons": {k: v.get("reason") for k, v in bad_cases.items()},
        "subsequent_valid_write_ok": bool(r_valid.get("ok")),
    }


def _test_bidirectional_ledger_reconciliation(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "led267", "st-l267", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    assert w267.unified_staged_worker_v267(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    baseline = w267.detect_stranded_generation_v267(stg_p, ck_p)

    def _run_mut(fn: Any) -> Dict[str, Any]:
        cp = root / f"stg_{time.perf_counter_ns()}.db"
        src = sqlite3.connect(str(stg_p))
        dst = sqlite3.connect(str(cp))
        src.backup(dst)
        src.close()
        fn(dst)
        dst.commit()
        dst.close()
        return w267.detect_stranded_generation_v267(cp, ck_p)

    def _null_entries(c: sqlite3.Connection) -> None:
        val = json.dumps({"p0": None})
        c.execute("UPDATE store_meta SET value=? WHERE key IN ('op_ledger_json', 'op_receipt_ledger_json')", (val,))

    def _bad_ckpt_digest(c: sqlite3.Connection) -> None:
        for k in ("op_ledger_json", "op_receipt_ledger_json"):
            d = json.loads(c.execute("SELECT value FROM store_meta WHERE key=?", (k,)).fetchone()[0])
            d["p0"]["ckpt_sha256"] = "0" * 64
            c.execute("UPDATE store_meta SET value=? WHERE key=?", (json.dumps(d), k))

    def _add_orphan(c: sqlite3.Connection) -> None:
        for k in ("op_ledger_json", "op_receipt_ledger_json"):
            d = json.loads(c.execute("SELECT value FROM store_meta WHERE key=?", (k,)).fetchone()[0])
            d["orphan_op"] = {"ckpt_sha256": "a" * 64, "ckpt_version": 1, "op_sha": "b" * 64}
            c.execute("UPDATE store_meta SET value=? WHERE key=?", (json.dumps(d), k))

    def _delete_proposal(c: sqlite3.Connection) -> None:
        c.execute("DELETE FROM proposals WHERE prop_id='p0'")

    def _tamper_content(c: sqlite3.Connection) -> None:
        d = json.loads(c.execute("SELECT value FROM store_meta WHERE key='op_receipt_ledger_json'").fetchone()[0])
        d["p0"]["op_sha"] = "f" * 64
        c.execute("UPDATE store_meta SET value=? WHERE key='op_receipt_ledger_json'", (json.dumps(d),))

    neg = {
        "matching_null_entries": _run_mut(_null_entries),
        "matching_bad_ckpt_digest": _run_mut(_bad_ckpt_digest),
        "orphan_extra_entries": _run_mut(_add_orphan),
        "deleted_committed_proposal": _run_mut(_delete_proposal),
        "missing_op_ledger": _run_mut(lambda c: c.execute("DELETE FROM store_meta WHERE key='op_ledger_json'")),
        "missing_receipt_ledger": _run_mut(lambda c: c.execute("DELETE FROM store_meta WHERE key='op_receipt_ledger_json'")),
        "tampered_receipt_content": _run_mut(_tamper_content),
    }
    all_caught = baseline["is_consistent"] is True and all(not v["is_consistent"] for v in neg.values())
    return {
        "baseline_consistent": baseline["is_consistent"],
        "all_7_negative_controls_caught": all_caught,
        "reasons": {k: v["reason"] for k, v in neg.items()},
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_mat = _test_ckpt_matrix_dims(root)
        r_led = _test_bidirectional_ledger_reconciliation(root)

    all_ok = (
        r_mat["all_3_rejected_zero_mutation"]
        and r_mat["subsequent_valid_write_ok"]
        and r_led["all_7_negative_controls_caught"]
    )
    out = {
        "round": "267_phaseA_fixes",
        "commit": _git_head(),
        "review_commit": "3df2d24",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v264_sha256": _sha256_file(REPO_ROOT / "round264_worker.py"),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checkpoint_matrix_dims_1_8": r_mat,
        "bidirectional_ledger_11_18": r_led,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
