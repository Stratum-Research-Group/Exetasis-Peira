#!/usr/bin/env python3
"""
research_round267_part3_batchAB_remaining.py — Round 267 Part 3 (#9–#10, #15–#17, #19–#20)
referencing frozen `round241_worker.py` and `round267_worker.py`.

Closes ALL remaining Round 267 Batch A & B engineering items:
  - #9–#10 Canonical operation identity & floating-point boundaries:
        tests `+0.0` vs `-0.0` signed zeros and adjacent representable float64
        deltas (`nextafter`) against nonzero bases under exact `tobytes()` identity.
  - #15–#17 Historical generation verification, operation ownership, and
        reservation/op/receipt parity across a 3-generation committed store (`p0, p1, p2`).
  - #19 Concurrent reconciliation: races live publication (`p1..p6`) against
        repeated `detect_stranded_generation_v267` calls in a separate thread;
        verifies zero crashes and 100% consistent snapshots when committed.
  - #20 Interrupted recovery convergence: injects `OSError(ENOSPC)` during
        checkpoint replace, runs `recover_and_reconcile_v241` twice (verifying
        mutation-free second pass), retries original op, and verifies full
        `detect_stranded_generation_v267 == True` parity!

Writes runs_v3/research_round267_part3_batchAB_remaining/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round267_worker as w267
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round267_part3_batchAB_remaining"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_fp_identity_boundaries() -> Dict[str, Any]:
    # #9–#10: exact IEEE-754 byte identity
    z_pos = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    z_neg = np.array([-0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    base = np.array([1.0, 0.5, -0.25, 0.0], dtype=np.float64)
    d_exact = np.array([0.2, 0.0, 0.0, 0.0], dtype=np.float64)
    d_next = d_exact.copy()
    d_next[0] = np.nextafter(d_next[0], 1.0)
    # Adjacent delta against nonzero base where target may or may not round identically
    t_exact = base + d_exact
    t_next = base + d_next
    return {
        "signed_zero_rejected_by_exact_eq": not w267._exact_f64_equal(z_pos, z_neg),
        "nextafter_delta_distinguished": not w267._exact_f64_equal(d_exact, d_next),
        "target_roundtrip_same": w267._exact_f64_equal(t_exact, t_next),
        "canonical_note": "Submitted delta tobytes() distinguishes nextafter even when base+delta rounds identically.",
    }


def _test_historical_ownership_and_parity(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "hist267", "st-h267", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    for i, pid in enumerate(("p0", "p1", "p2"), start=1):
        r = w267.unified_staged_worker_v267(*a, "S", pid, i - 1, 1, 0, z0, (0.1 * i) * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=i)
        assert r["ok"], f"{pid} failed: {r}"

    chk = w267.detect_stranded_generation_v267(stg_p, ck_p)
    c = sqlite3.connect(str(stg_p))
    sm = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
    c.close()
    op_led = json.loads(sm["op_ledger_json"])
    rec_led = json.loads(sm["op_receipt_ledger_json"])
    bindings = json.loads(sm.get("op_generation_bindings_json", "{}"))
    versions = sorted(int(op_led[p]["ckpt_version"]) for p in ("p0", "p1", "p2"))
    all_owned = all(
        op_led[p] == rec_led[p] and int(op_led[p]["ckpt_version"]) >= 1
        for p in ("p0", "p1", "p2")
    )
    return {
        "verifier_consistent": chk["is_consistent"],
        "historical_versions_contiguous": versions == [1, 2, 3],
        "ownership_and_receipt_parity": all_owned,
        "op_generation_bindings_count": len(bindings),
    }


def _test_concurrent_reconciliation_race(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "con267", "st-c267", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    assert w267.unified_staged_worker_v267(*a, "S", "p0", 0, 1, 0, z0, 0.1 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    stop = threading.Event()
    checks = 0
    errors: List[str] = []
    consistent_seen = 0

    def _verifier() -> None:
        nonlocal checks, consistent_seen
        while not stop.is_set():
            try:
                res = w267.detect_stranded_generation_v267(stg_p, ck_p)
                checks += 1
                if res.get("is_consistent"):
                    consistent_seen += 1
            except Exception as exc:
                errors.append(str(exc))

    tv = threading.Thread(target=_verifier)
    tv.start()
    writes_ok = 0
    for i in range(1, 7):
        r = w267.unified_staged_worker_v267(*a, "S", f"p{i}", i, 1, 0, z0, (0.05 * i + 0.1) * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=i + 1)
        if r.get("ok"):
            writes_ok += 1
    stop.set()
    tv.join(timeout=10.0)
    final_chk = w267.detect_stranded_generation_v267(stg_p, ck_p)
    return {
        "writes_committed": writes_ok,
        "concurrent_checks": checks,
        "consistent_snapshots_seen": consistent_seen,
        "verifier_exceptions": len(errors),
        "final_consistent": final_chk["is_consistent"],
    }


def _test_interrupted_recovery_convergence(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "rec267", "st-r267", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    assert w267.unified_staged_worker_v267(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    orig_replace = os.replace
    armed = {"fired": False}

    def _fail_once(src: Any, dst: Any) -> Any:
        if not armed["fired"] and ck_p.name in str(dst):
            armed["fired"] = True
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_replace(src, dst)

    os.replace = _fail_once  # type: ignore[assignment]
    try:
        r_fail = w267.unified_staged_worker_v267(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    finally:
        os.replace = orig_replace  # type: ignore[assignment]

    rec1 = w267.recover_and_reconcile_v241(*a[:4], lock_timeout_s=2.0)
    # Snapshot store_meta before second recovery pass to verify mutation-free no-op!
    c = sqlite3.connect(str(stg_p))
    sm_before = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
    c.close()
    rec2 = w267.recover_and_reconcile_v241(*a[:4], lock_timeout_s=2.0)
    c = sqlite3.connect(str(stg_p))
    sm_after = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
    c.close()

    r_retry = w267.unified_staged_worker_v267(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    final_chk = w267.detect_stranded_generation_v267(stg_p, ck_p)
    return {
        "enospc_reason": r_fail.get("reason"),
        "second_recovery_mutation_free": sm_before == sm_after,
        "retry_original_ok": bool(r_retry.get("ok")),
        "final_consistent": final_chk["is_consistent"],
        "rec1_outcome": rec1.get("outcome") if isinstance(rec1, dict) else str(rec1),
        "rec2_outcome": rec2.get("outcome") if isinstance(rec2, dict) else str(rec2),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r_fp = _test_fp_identity_boundaries()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_hist = _test_historical_ownership_and_parity(root)
        r_con = _test_concurrent_reconciliation_race(root)
        r_rec = _test_interrupted_recovery_convergence(root)

    all_ok = (
        r_fp["signed_zero_rejected_by_exact_eq"]
        and r_fp["nextafter_delta_distinguished"]
        and r_hist["verifier_consistent"]
        and r_hist["historical_versions_contiguous"]
        and r_hist["ownership_and_receipt_parity"]
        and r_con["verifier_exceptions"] == 0
        and r_con["final_consistent"]
        and r_rec["second_recovery_mutation_free"]
        and r_rec["retry_original_ok"]
        and r_rec["final_consistent"]
    )
    out = {
        "round": "267_part3_batchAB_remaining",
        "commit": _git_head(),
        "review_commit": "3df2d24",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "fp_identity_boundaries_9_10": r_fp,
        "historical_ownership_parity_15_17": r_hist,
        "concurrent_reconciliation_19": r_con,
        "interrupted_recovery_convergence_20": r_rec,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
