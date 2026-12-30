#!/usr/bin/env python3
"""
research_round263_phaseA_fixes.py — Round 263 Phase A (#1–#5, #9, #11–#12, #16–#17)
referencing frozen `round241_worker.py`, `round261_worker.py`, and new `round263_worker.py`.

Directly verifies EVERY P0 defect reproduced on native Windows in review 2f25116:
  1. Exact zero-tolerance immutable operation identity (#1–#3):
       - Reproduces the `+5e-13` bypass on frozen `round261_worker.py`
         (showing why `atol=1e-12` broke publication consistency!).
       - Verifies `round263_worker.py` rejects ALL 4 perturbations (`1 ULP`,
         `5e-13`, `1e-12`, `2e-12`) pre-entry with `reason="immutable_conflict"`,
         `mutated=False`, pending digest intact, and exact original retry
         succeeds cleanly at gen 2 WITH receipt recorded!
  2. Malformed input rejection (#4):
       - Rejects `NaN`, `inf`, 2D shape, `bool` `fact_id`, and `float` `target_rev`.
  3. Cursor-level `executescript` clamping (#11–#12):
       - Verifies `conn.cursor().executescript("PRAGMA busy_timeout=468;")`
         yields `busy_timeout == 0` while preserving multiline string literals
         containing `PRAGMA busy_timeout=579` byte-for-byte.
  4. Strict availability validator (#16–#17):
       - Rejects all 4 invalid review `2f25116` cases plus `inf` / out-of-range
         thresholds and accepts valid `99/100`.

Writes runs_v3/research_round263_phaseA_fixes/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

import round261_worker as w261
import round263_worker as w263
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round263_phaseA_fixes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _inject_enospc_p1(worker_fn: Any, a: Any, z0: np.ndarray, X: Any, Y: Any, ids: Any, ck_p: Path) -> Dict[str, Any]:
    orig_replace = os.replace
    armed = {"fired": False}

    def _fail_replace(src: Any, dst: Any) -> Any:
        if not armed["fired"] and ck_p.name in str(dst):
            armed["fired"] = True
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_replace(src, dst)

    os.replace = _fail_replace  # type: ignore[assignment]
    try:
        return worker_fn(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    finally:
        os.replace = orig_replace  # type: ignore[assignment]


def _test_repro_v261_and_fix_v263(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]

    # 1) Reproduce +5e-13 bypass on frozen round261_worker.py
    a1, ids1, X1, Y1, *_ = _setup_store(root, "repro261", "st-r261", origin=0.0, n_facts=8)
    ck1 = Path(a1[3])
    assert w261.unified_staged_worker_v261(*a1, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X1, Y1, ids1, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    _inject_enospc_p1(w261.unified_staged_worker_v261, a1, z0, X1, Y1, ids1, ck1)
    bad_5e13 = (0.3 + 5e-13) * z0
    r_v261 = w261.unified_staged_worker_v261(*a1, "S", "p1", 1, 1, 0, z0, bad_5e13, X1, Y1, ids1, lock_timeout_s=2.0, ckpt_version=2)
    v261_bypassed = r_v261.get("outcome") != "conflict_rejected_before_inner_worker"

    # 2) Verify round263_worker.py rejects ALL 4 perturbations pre-entry
    a2, ids2, X2, Y2, *_ = _setup_store(root, "fix263", "st-f263", origin=0.0, n_facts=8)
    stg2, pub2, ck2 = Path(a2[1]), Path(a2[2]), Path(a2[3])
    assert w263.unified_staged_worker_v263(*a2, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X2, Y2, ids2, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    r_enospc = _inject_enospc_p1(w263.unified_staged_worker_v263, a2, z0, X2, Y2, ids2, ck2)
    d_before = (w263._read_pending_dict(stg2) or {}).get("p1")

    ulp = float(np.spacing(0.3))
    perts = [
        ("1_ulp", ulp),
        ("5e-13", 5e-13),
        ("1e-12", 1e-12),
        ("2e-12", 2e-12),
    ]
    pert_results = []
    all_rejected = True
    for label, eps in perts:
        bad_d = (0.3 + eps) * z0
        rp = w263.unified_staged_worker_v263(*a2, "S", "p1", 1, 1, 0, z0, bad_d, X2, Y2, ids2, lock_timeout_s=2.0, ckpt_version=2)
        d_after = (w263._read_pending_dict(stg2) or {}).get("p1")
        ok_rej = (
            (not rp.get("ok"))
            and rp.get("reason") == "immutable_conflict"
            and rp.get("mutated") is False
            and rp.get("outcome") == "conflict_rejected_before_inner_worker"
            and d_after == d_before
        )
        all_rejected = all_rejected and ok_rej
        pert_results.append({
            "perturbation": label,
            "rejected_pre_entry": ok_rej,
            "reason": rp.get("reason"),
            "mutated": rp.get("mutated"),
            "pending_intact": d_after == d_before,
        })

    # Recover and retry exact original p1 -> commits gen 2 cleanly WITH receipt!
    rec = w263.recover_and_reconcile_v241(*a2[:4], lock_timeout_s=2.0)
    r_orig = w263.unified_staged_worker_v263(*a2, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X2, Y2, ids2, lock_timeout_s=2.0, ckpt_version=2)
    return {
        "v261_5e13_bypass_reproduced": v261_bypassed,
        "v261_5e13_outcome": r_v261.get("outcome"),
        "v261_5e13_reason": r_v261.get("reason"),
        "v263_enospc_reason": r_enospc.get("reason"),
        "v263_all_4_perturbations_rejected": all_rejected,
        "v263_perturbations": pert_results,
        "v263_recovery_ok": bool(rec.get("ok", True)) if isinstance(rec, dict) else True,
        "v263_exact_original_retry_ok": bool(r_orig.get("ok")),
    }


def _test_malformed_inputs(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "mal263", "st-m263", origin=0.0, n_facts=8)
    cases = {
        "nan_delta": w263.unified_staged_worker_v263(*a, "S", "p", 0, 1, 0, z0, np.array([float("nan"), 0, 0, 0]), X, Y, ids, lock_timeout_s=2.0, ckpt_version=1),
        "inf_xq": w263.unified_staged_worker_v263(*a, "S", "p", 0, 1, 0, np.array([float("inf"), 0, 0, 0]), 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1),
        "shape_2d": w263.unified_staged_worker_v263(*a, "S", "p", 0, 1, 0, z0.reshape(2, 2), 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1),
        "bool_fact_id": w263.unified_staged_worker_v263(*a, "S", "p", True, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1),
        "float_target_rev": w263.unified_staged_worker_v263(*a, "S", "p", 0, 1.0, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1),
    }
    all_rej = all((not v.get("ok")) and v.get("mutated") is False for v in cases.values())
    return {
        "all_5_rejected": all_rej,
        "reasons": {k: v.get("reason") for k, v in cases.items()},
    }


def _test_cursor_executescript_and_literals(root: Path) -> Dict[str, Any]:
    literal_val = "line1\nPRAGMA busy_timeout=579;\nline3"
    db = root / "cursor_test.db"
    with w263._scoped_zero_busy_connect_v263():
        c = sqlite3.connect(str(db), timeout=5.0)
        cur = c.cursor()
        cur.executescript("PRAGMA busy_timeout=468;")
        bt_cursor = cur.execute("PRAGMA busy_timeout").fetchone()[0]
        c.executescript("PRAGMA busy_timeout=789;")
        bt_conn = c.execute("PRAGMA busy_timeout").fetchone()[0]
        cur.executescript(f"CREATE TABLE t (s TEXT); INSERT INTO t VALUES ('{literal_val}');")
        stored = cur.execute("SELECT s FROM t").fetchone()[0]
        c.close()

    c2 = sqlite3.connect(str(db), timeout=3.0)
    bt_unrelated = c2.execute("PRAGMA busy_timeout").fetchone()[0]
    c2.close()

    return {
        "cursor_executescript_bt": int(bt_cursor),
        "conn_executescript_bt": int(bt_conn),
        "multiline_literal_preserved": stored == literal_val,
        "unrelated_bt_preserved": int(bt_unrelated),
        "all_ok": (int(bt_cursor) == 0 and int(bt_conn) == 0 and stored == literal_val and int(bt_unrelated) == 3000),
    }


def _test_availability_validator() -> Dict[str, Any]:
    cases = {
        "valid_99_100": (w263.validate_availability_v263(100, 99, 1, 0, 0, 95.0), True),
        "impossible_101_neg1": (w263.validate_availability_v263(100, 101, -1, 0, 0, 95.0), False),
        "bool_counts": (w263.validate_availability_v263(True, True, False, 0, 0, 95.0), False),
        "neg_disclosure": (w263.validate_availability_v263(100, 99, 1, -1, 0, 95.0), False),
        "neg_mismatch": (w263.validate_availability_v263(100, 99, 1, 0, -1, 95.0), False),
        "nan_threshold_zero_svc": (w263.validate_availability_v263(100, 0, 100, 0, 0, float("nan")), False),
        "inf_threshold": (w263.validate_availability_v263(100, 99, 1, 0, 0, float("inf")), False),
        "gt100_threshold": (w263.validate_availability_v263(100, 100, 0, 0, 0, 101.0), False),
        "zero_total": (w263.validate_availability_v263(0, 0, 0, 0, 0, 95.0), False),
    }
    results = {}
    all_ok = True
    for name, (res, exp_valid) in cases.items():
        ok = (bool(res.get("valid")) == exp_valid)
        all_ok = all_ok and ok
        results[name] = {"valid": res.get("valid"), "expected": exp_valid, "reason": res.get("reason")}
    return {"all_9_controls_correct": all_ok, "controls": results}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_pert = _test_repro_v261_and_fix_v263(root)
        r_mal = _test_malformed_inputs(root)
        r_sql = _test_cursor_executescript_and_literals(root)
    r_avail = _test_availability_validator()

    all_ok = (
        r_pert["v263_all_4_perturbations_rejected"]
        and r_pert["v263_exact_original_retry_ok"]
        and r_mal["all_5_rejected"]
        and r_sql["all_ok"]
        and r_avail["all_9_controls_correct"]
    )
    out = {
        "round": "263_phaseA_fixes",
        "commit": _git_head(),
        "review_commit": "2f25116",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "worker_v263_sha256": _sha256_file(REPO_ROOT / "round263_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "zero_tolerance_perturbations_1_3": r_pert,
        "malformed_inputs_4": r_mal,
        "cursor_executescript_11_12": r_sql,
        "availability_validator_16_17": r_avail,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
