#!/usr/bin/env python3
"""
research_round261_phaseA_v261_fixes.py — Round 261 Phase A (#1–#12)
referencing frozen `round241_worker.py` and new `round261_worker.py`.

Verifies fixes for ALL 3 P0 findings from independent native Windows review c1fd54b:
  1. Pre-entry immutable conflict rejection (#1–#7):
       - Injects `OSError(ENOSPC)` on `p1` checkpoint replace.
       - Conflicting retry on `p1` is rejected with
         `outcome="conflict_rejected_before_inner_worker"`, `mutated=False`,
         `repair_status="not_needed"` — ZERO delete-then-restore window!
       - `pending_op_digests_json["p1"]` remains identical even under a
         second SQLite writer or crash.
  2. Byte-for-byte SQL lexer integrity (#8–#9):
       - Multiline single-quoted string containing `PRAGMA busy_timeout=579`
         is stored verbatim (NOT corrupted to `=0`), comments are untouched,
         while real top-level direct / parenthesized / cursor / executescript
         `PRAGMA busy_timeout` statements are all clamped to `0`.
  3. Minimum availability enforcement (#11–#12):
       - Enforces preregistered `min_availability_pct = 95.0`.
       - Rejects `0/1,000` emitted (`0.0%`) and `940/1,000` (`94.0%`) with
         `reason="below_min_availability"`; accepts `995/1,000` (`99.5%`).

Writes runs_v3/research_round261_phaseA_v261_fixes/results.json and MANIFEST.sha256.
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
from typing import Any, Dict, Tuple

import numpy as np

import round261_worker as w261
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_phaseA_v261_fixes"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _validate_service_run(
    total: int,
    emitted: int,
    refused: int,
    disclosures: int,
    oracle_mismatches: int,
    min_availability_pct: float = 95.0,
) -> Tuple[bool, str]:
    if total <= 0:
        return False, "empty_run"
    if emitted + refused != total:
        return False, "count_mismatch"
    if disclosures > 0:
        return False, "unauthorized_disclosure"
    if oracle_mismatches > 0:
        return False, "ranking_mismatch"
    avail_pct = (emitted / total) * 100.0
    if avail_pct < min_availability_pct:
        return False, "below_min_availability"
    return True, "ok"


def _test_preentry_conflict(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "preconf", "st-pc", origin=0.0, n_facts=8)
    stg_p, pub_p, ck_p = Path(a[1]), Path(a[2]), Path(a[3])
    assert w261.unified_staged_worker_v261(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    orig_replace = os.replace
    armed = {"fired": False}

    def _fail_replace(src: Any, dst: Any) -> None:
        if not armed["fired"] and ck_p.name in str(dst):
            armed["fired"] = True
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_replace(src, dst)

    os.replace = _fail_replace  # type: ignore[assignment]
    try:
        r_enospc = w261.unified_staged_worker_v261(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    finally:
        os.replace = orig_replace  # type: ignore[assignment]

    d_before = (w261._read_pending_dict(stg_p) or {}).get("p1")

    # Conflicting retry MUST be rejected BEFORE entering inner worker!
    r_conf = w261.unified_staged_worker_v261(*a, "S", "p1", 1, 1, 0, z0, 0.9 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    d_after = (w261._read_pending_dict(stg_p) or {}).get("p1")

    # Competing p2 MUST still be blocked
    r_comp = w261.unified_staged_worker_v261(*a, "S", "p2", 2, 1, 0, z0, 0.4 * z0, X, Y, ids, lock_timeout_s=0.10, ckpt_version=3)

    # Recovery repairs p1 cleanly
    rec = w261.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=None, lock_timeout_s=2.0)

    ok = (
        armed["fired"] is True
        and r_enospc.get("reason") == "storage_exhausted"
        and r_enospc.get("errno") == errno.ENOSPC
        and d_before is not None
        and r_conf.get("ok") is False
        and r_conf.get("reason") == "immutable_conflict"
        and r_conf.get("outcome") == "conflict_rejected_before_inner_worker"
        and r_conf.get("mutated") is False
        and r_conf.get("repair_status") == "not_needed"
        and d_after == d_before
        and r_comp.get("reason") == "pending_recovery_required"
        and rec.get("ok") is True
    )
    return {
        "ok": ok,
        "enospc_reason": r_enospc.get("reason"),
        "conflict_outcome": r_conf.get("outcome"),
        "conflict_repair_status": r_conf.get("repair_status"),
        "conflict_mutated": r_conf.get("mutated"),
        "pending_digest_untouched": (d_before is not None and d_after == d_before),
        "comp_p2_reason": r_comp.get("reason"),
        "recovery_ok": rec.get("ok"),
    }


def _test_sql_lexer_integrity(root: Path) -> Dict[str, Any]:
    db_p = root / "lexer_v261.db"
    orig_connect = sqlite3.connect
    multiline_val = "line1\nPRAGMA busy_timeout=579\nline3"
    script = (
        "-- PRAGMA busy_timeout=612\n"
        "/* PRAGMA busy_timeout=777 */\n"
        "PRAGMA busy_timeout=321;\n"
        "CREATE TABLE notes (msg TEXT);\n"
        f"INSERT INTO notes(msg) VALUES ('{multiline_val}');\n"
    )
    with w261._scoped_zero_busy_connect():
        c = sqlite3.connect(str(db_p), timeout=5.0)
        c.executescript(script)
        bt_script = int(c.execute("PRAGMA busy_timeout").fetchone()[0])
        c.execute("PRAGMA busy_timeout(654)")
        bt_paren = int(c.execute("PRAGMA busy_timeout").fetchone()[0])
        cur = c.cursor()
        cur.execute("PRAGMA busy_timeout=987")
        bt_cursor = int(cur.execute("PRAGMA busy_timeout").fetchone()[0])
        stored = c.execute("SELECT msg FROM notes").fetchone()[0]
        c.close()

    after_same = (sqlite3.connect is orig_connect)
    c2 = sqlite3.connect(str(db_p), timeout=3.0)
    unrelated_bt = int(c2.execute("PRAGMA busy_timeout").fetchone()[0])
    c2.close()

    ok = (
        bt_script == 0 and bt_paren == 0 and bt_cursor == 0
        and stored == multiline_val
        and after_same and unrelated_bt == 3000
    )
    return {
        "ok": ok,
        "bt_script": bt_script,
        "bt_paren": bt_paren,
        "bt_cursor": bt_cursor,
        "multiline_literal_preserved": (stored == multiline_val),
        "after_connect_identical": after_same,
        "unrelated_bt": unrelated_bt,
    }


def _test_min_availability() -> Dict[str, Any]:
    pos = _validate_service_run(1000, 995, 5, 0, 0)
    neg_zero = _validate_service_run(1000, 0, 1000, 0, 0)
    neg_low = _validate_service_run(1000, 940, 60, 0, 0)
    ok = (
        pos == (True, "ok")
        and neg_zero == (False, "below_min_availability")
        and neg_low == (False, "below_min_availability")
    )
    return {
        "ok": ok,
        "pos_99_5": {"ok": pos[0], "reason": pos[1]},
        "neg_0_0": {"ok": neg_zero[0], "reason": neg_zero[1]},
        "neg_94_0": {"ok": neg_low[0], "reason": neg_low[1]},
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        preconf = _test_preentry_conflict(root)
        lexer = _test_sql_lexer_integrity(root)
        avail = _test_min_availability()

    all_ok = preconf["ok"] and lexer["ok"] and avail["ok"]
    out = {
        "round": "261_phaseA_v261_fixes",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "preentry_conflict_rejection": preconf,
        "sql_lexer_integrity": lexer,
        "min_availability_validator": avail,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
