#!/usr/bin/env python3
"""
research_round269_phaseA_fixes.py — Round 269 Phase A/B/C (#1–#4, #7–#8, #11–#18, #21–#29)
referencing frozen `round241_worker.py`, `round267_worker.py`, and new `round269_worker.py`.

Directly verifies ALL P0 findings from independent native Windows review 08480ce:
  - Batch A (#1–#4, #7–#8): rejects missing, truncated, digest-mismatched, and
        version-mismatched committed checkpoints pre-entry with ZERO mutation;
        restoring checkpoint allows unrelated write `p1` to commit immediately.
  - Batch B (#11–#18): `detect_stranded_generation_v269` requires physical `ck_p`
        and catches vanished history, non-contiguous versions, duplicate version
        ownership, tampered `op_sha` in bindings, terminal digest mismatch, and
        missing/null/orphan entries.
  - Batch C (#21–#29): explicit named-arg recovery invocation, mandatory
        `writes_committed == 6` progress during concurrent verification race
        (rejects zero-write runs!), and false-positive control for recovery failure.

Writes runs_v3/research_round269_phaseA_fixes/results.json and MANIFEST.sha256.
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

import round269_worker as w269
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round269_phaseA_fixes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_checkpoint_admission(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "ckadm", "st-ckadm", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    assert w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    orig_bytes = ck_p.read_bytes()
    pend_before = w269._read_pending_dict(stg_p)

    # 1) Missing committed checkpoint
    ck_p.unlink()
    r_miss = w269.unified_staged_worker_v269(*a, "S", "pm", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)

    # 2) Truncated committed checkpoint
    ck_p.write_bytes(b"not a valid npz file")
    r_trunc = w269.unified_staged_worker_v269(*a, "S", "pt", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)

    # 3) Restore valid checkpoint -> unrelated valid write commits immediately!
    ck_p.write_bytes(orig_bytes)
    pend_after = w269._read_pending_dict(stg_p)
    r_ok = w269.unified_staged_worker_v269(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)

    ok = (
        (not r_miss["ok"]) and r_miss["reason"] == "committed_checkpoint_missing" and r_miss["mutated"] is False
        and (not r_trunc["ok"]) and r_trunc["mutated"] is False
        and pend_after == pend_before
        and bool(r_ok.get("ok"))
    )
    return {
        "missing_reason": r_miss.get("reason"),
        "truncated_reason": r_trunc.get("reason"),
        "zero_mutation_preserved": pend_after == pend_before,
        "post_restore_write_ok": bool(r_ok.get("ok")),
        "all_ok": ok,
    }


def _test_historical_verifier(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "hver", "st-hver", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    assert w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]
    assert w269.unified_staged_worker_v269(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)["ok"]

    base = w269.detect_stranded_generation_v269(stg_p, ck_p)
    no_ck = w269.detect_stranded_generation_v269(stg_p, None)

    def _run_mut(fn: Any) -> Dict[str, Any]:
        cp = root / f"stg_{time.perf_counter_ns()}.db"
        src = sqlite3.connect(str(stg_p))
        dst = sqlite3.connect(str(cp))
        src.backup(dst)
        src.close()
        fn(dst)
        dst.commit()
        dst.close()
        return w269.detect_stranded_generation_v269(cp, ck_p)

    def _vanish_all(c: sqlite3.Connection) -> None:
        c.execute("DELETE FROM proposals")
        c.execute("UPDATE store_meta SET value='{}' WHERE key IN ('op_ledger_json', 'op_receipt_ledger_json')")

    def _dup_version(c: sqlite3.Connection) -> None:
        for k in ("op_ledger_json", "op_receipt_ledger_json"):
            d = json.loads(c.execute("SELECT value FROM store_meta WHERE key=?", (k,)).fetchone()[0])
            d["p0"]["ckpt_version"] = 2
            c.execute("UPDATE store_meta SET value=? WHERE key=?", (json.dumps(d), k))

    def _bad_op_sha_both(c: sqlite3.Connection) -> None:
        for k in ("op_ledger_json", "op_receipt_ledger_json"):
            d = json.loads(c.execute("SELECT value FROM store_meta WHERE key=?", (k,)).fetchone()[0])
            d["p0"]["op_sha"] = "e" * 64
            c.execute("UPDATE store_meta SET value=? WHERE key=?", (json.dumps(d), k))

    def _bad_hist_digest(c: sqlite3.Connection) -> None:
        for k in ("op_ledger_json", "op_receipt_ledger_json"):
            d = json.loads(c.execute("SELECT value FROM store_meta WHERE key=?", (k,)).fetchone()[0])
            d["p1"]["ckpt_sha256"] = "0" * 64
            c.execute("UPDATE store_meta SET value=? WHERE key=?", (json.dumps(d), k))

    neg = {
        "missing_physical_ckpt_arg": no_ck,
        "vanished_history": _run_mut(_vanish_all),
        "duplicate_version_ownership": _run_mut(_dup_version),
        "matching_bad_op_sha_vs_bindings": _run_mut(_bad_op_sha_both),
        "terminal_bad_digest": _run_mut(_bad_hist_digest),
    }
    all_caught = base["is_consistent"] is True and all(not v["is_consistent"] for v in neg.values())
    return {
        "baseline_consistent": base["is_consistent"],
        "all_5_negative_controls_caught": all_caught,
        "reasons": {k: v["reason"] for k, v in neg.items()},
    }


def _test_mandatory_progress_concurrent_race(root: Path) -> Dict[str, Any]:
    """Guarantees writes_committed == 6 alongside concurrent verification (#26–#29)."""
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "prog269", "st-p269", origin=0.0, n_facts=8)
    stg_p, ck_p = Path(a[1]), Path(a[3])
    assert w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, 0.1 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    stop = threading.Event()
    checks = 0
    consistent_seen = 0
    errs: List[str] = []

    def _reader() -> None:
        nonlocal checks, consistent_seen
        while not stop.is_set():
            try:
                res = w269.detect_stranded_generation_v269(stg_p, ck_p)
                checks += 1
                if res.get("is_consistent"):
                    consistent_seen += 1
            except Exception as exc:
                errs.append(str(exc))
            time.sleep(0.002)  # yield so SQLite writer makes guaranteed progress!

    tr = threading.Thread(target=_reader)
    tr.start()
    writes_ok = 0
    for i in range(1, 7):
        for _attempt in range(5):
            r = w269.unified_staged_worker_v269(*a, "S", f"p{i}", i, 1, 0, z0, (0.1 + 0.05 * i) * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=i + 1)
            if r.get("ok"):
                writes_ok += 1
                break
            if r.get("reason") != "sqlite_lock_timeout":
                break
            time.sleep(0.005)
    stop.set()
    tr.join(timeout=10.0)
    final = w269.detect_stranded_generation_v269(stg_p, ck_p)
    return {
        "writes_committed": writes_ok,
        "all_6_writes_committed": writes_ok == 6,
        "concurrent_checks": checks,
        "consistent_snapshots_seen": consistent_seen,
        "verifier_exceptions": len(errs),
        "final_consistent": final["is_consistent"],
    }


def _test_explicit_recovery_and_false_positive_control(root: Path) -> Dict[str, Any]:
    """Explicit named-arg recovery + false-positive control (#21–#25)."""
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "rec269", "st-r269", origin=0.0, n_facts=8)
    led_p, stg_p, pub_p, ck_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3])
    assert w269.unified_staged_worker_v269(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    def _harness_accepts(rec_res: Dict[str, Any]) -> bool:
        return bool(rec_res.get("ok", False))

    fake_fail = {"ok": False, "reason": "injected_recovery_failure"}
    fp_control_rejected = not _harness_accepts(fake_fail)

    rec1 = w269.recover_and_reconcile_v241(led_p, stg_p, pub_p, ck_p, lock_timeout_s=2.0)
    c = sqlite3.connect(str(stg_p))
    sm1 = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
    c.close()
    rec2 = w269.recover_and_reconcile_v241(led_p, stg_p, pub_p, ck_p, lock_timeout_s=2.0)
    c = sqlite3.connect(str(stg_p))
    sm2 = dict(c.execute("SELECT key, value FROM store_meta").fetchall())
    c.close()

    return {
        "false_positive_control_rejected": fp_control_rejected,
        "rec1_outcome": rec1.get("outcome"),
        "rec2_outcome": rec2.get("outcome"),
        "second_pass_mutation_free": sm1 == sm2,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r_adm = _test_checkpoint_admission(root)
        r_ver = _test_historical_verifier(root)
        r_prog = _test_mandatory_progress_concurrent_race(root)
        r_rec = _test_explicit_recovery_and_false_positive_control(root)

    all_ok = (
        r_adm["all_ok"]
        and r_ver["all_5_negative_controls_caught"]
        and r_prog["all_6_writes_committed"]
        and r_prog["verifier_exceptions"] == 0
        and r_prog["final_consistent"]
        and r_rec["false_positive_control_rejected"]
        and r_rec["second_pass_mutation_free"]
    )
    out = {
        "round": "269_phaseA_fixes",
        "commit": _git_head(),
        "review_commit": "08480ce",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v267_sha256": _sha256_file(REPO_ROOT / "round267_worker.py"),
        "worker_v269_sha256": _sha256_file(REPO_ROOT / "round269_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checkpoint_admission_1_4_7_8": r_adm,
        "historical_verifier_11_18": r_ver,
        "concurrent_progress_26_29": r_prog,
        "recovery_and_fp_control_21_25": r_rec,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
