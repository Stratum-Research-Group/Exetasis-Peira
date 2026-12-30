#!/usr/bin/env python3
"""
research_round239_part6_interrupted_recovery.py — Round 239 Part 6 (#6)
referencing frozen `round239_worker.py` (`79cbdaece742...`):
  Genuine OS process-exit (`os._exit`) interrupted recovery matrix on Linux:
    - 5 real writer crash boundaries (`after_mem_replace`, `before_ckpt_replace`,
      `before_ckpt_meta`, `after_idx_save`, `after_journal`) where Child 1
      commits `p0` at generation 1 and crashes (`os._exit(91)`) during `p1`
      at generation 2.
    - 2 real recovery interruption points per boundary (`before_ledger_commit`
      -> `os._exit(77)`, `after_ledger_commit` -> `os._exit(78)`) in Child 2.
    - Parent then runs:
        1. First post-kill recovery (`recover_and_reconcile_v239`)
        2. Second recovery (must be `idempotent_noop=True, mutated=False`)
        3. Identical idempotent retries of `p0` and `p1`
    - Compares every interrupted case against an uninterrupted recovery
      baseline at the same writer crash boundary for exact parity across:
        * `ckpt_version`
        * checkpoint SHA-256
        * `op_ledger_json == op_receipt_ledger_json` (and exact key/entry parity)
        * `pending_op_digests_json == {}`
        * `p0`/`p1` retry outcomes (zero duplicate charges)

Writes runs_v3/research_round239_part6_interrupted_recovery/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import round239_worker as w239
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round239_part6_interrupted_recovery"

BOUNDARIES = (
    "after_mem_replace",
    "before_ckpt_replace",
    "before_ckpt_meta",
    "after_idx_save",
    "after_journal",
)
RECOVERY_CUTS = ("before_ledger_commit", "after_ledger_commit")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _child_writer_crash(store_root: str, boundary: str) -> None:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(Path(store_root), "ir", "st-ir", origin=0.0, n_facts=8)
    r0 = w239.unified_staged_worker_v239(
        *a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1
    )
    if not r0.get("ok"):
        os._exit(90)

    def _hook(stage: str) -> None:
        if stage == boundary:
            os._exit(91)

    w239.unified_staged_worker_v239(
        *a, "S", "p1", 1, 1, 0, z0, 0.5 * z0, X, Y, ids,
        ckpt_version=2, hook=_hook,
    )
    # Should never reach here if boundary fired.
    os._exit(92)


def _child_recovery_kill(store_root: str, cut: str) -> None:
    ir = Path(store_root) / "ir"
    stg_p, pub_p, ck_p, mem_p = ir / "stg.db", ir / "pub.db", ir / "idx.npz", ir / "mem.json"

    if cut == "before_ledger_commit":
        def _kill_before(conn: sqlite3.Connection) -> Dict[str, Any]:
            _ = conn
            os._exit(77)

        w239._reconcile_receipts_diff_in_txn = _kill_before  # type: ignore[assignment]
    elif cut == "after_ledger_commit":
        orig_rec = w239.reconcile_and_isolate_receipts_v239

        def _kill_after(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            res = orig_rec(*args, **kwargs)
            if res.get("ok"):
                os._exit(78)
            os._exit(79)

        w239.reconcile_and_isolate_receipts_v239 = _kill_after  # type: ignore[assignment]

    w239.recover_and_reconcile_v239(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
    os._exit(80)


def _snapshot_store(stg_p: Path, ck_p: Path) -> Dict[str, Any]:
    conn = sqlite3.connect(str(stg_p))
    try:
        sm = w239._read_store_meta_rw(conn)
    finally:
        conn.close()
    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    pend = json.loads(sm.get("pending_op_digests_json", "{}"))
    return {
        "ckpt_version": int(sm["ckpt_version"]) if "ckpt_version" in sm else -1,
        "ckpt_sha256": _sha256_file(ck_p) if ck_p.exists() else "",
        "op_ledger": la,
        "op_receipt_ledger": lb,
        "ledgers_equal": (la == lb),
        "ledger_keys": sorted(la.keys()),
        "pending_count": len(pend),
    }


def _run_case(boundary: str, cut: str | None) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        store_root = Path(td) / "live"
        tmpl_root = Path(td) / "tmpl"
        store_root.mkdir(parents=True, exist_ok=True)
        tmpl_root.mkdir(parents=True, exist_ok=True)

        p1 = subprocess.run(
            [sys.executable, __file__, "--child-writer", str(store_root), boundary],
            check=False,
        )
        writer_rc = int(p1.returncode)

        rec_rc: int | None = None
        if cut is not None:
            p2 = subprocess.run(
                [sys.executable, __file__, "--child-recovery", str(store_root), cut],
                check=False,
            )
            rec_rc = int(p2.returncode)

        ir = store_root / "ir"
        led_p, stg_p, pub_p, ck_p, mem_p = ir / "led.db", ir / "stg.db", ir / "pub.db", ir / "idx.npz", ir / "mem.json"
        # Use a separate temp directory only to obtain identical deterministic arrays/tail args.
        a_tmpl, ids, X, Y, *_ = _setup_store(tmpl_root, "ir", "st-ir", origin=0.0, n_facts=8)
        a_live = (str(led_p), str(stg_p), str(pub_p), str(ck_p), str(mem_p), *a_tmpl[5:])

        r_rec1 = w239.recover_and_reconcile_v239(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
        r_rec2 = w239.recover_and_reconcile_v239(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)

        snap = _snapshot_store(stg_p, ck_p)

        retry_p0 = w239.unified_staged_worker_v239(
            *a_live, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, ckpt_version=1
        )
        retry_p1 = w239.unified_staged_worker_v239(
            *a_live, "S", "p1", 1, 1, 0, z0, 0.5 * z0, X, Y, ids, ckpt_version=2
        )
        snap_after = _snapshot_store(stg_p, ck_p)

        return {
            "boundary": boundary,
            "recovery_cut": cut or "uninterrupted",
            "writer_exit_code": writer_rc,
            "recovery_kill_exit_code": rec_rc,
            "rec1_ok": bool(r_rec1.get("ok")),
            "rec1_mutated": r_rec1.get("mutated"),
            "rec2_ok": bool(r_rec2.get("ok")),
            "rec2_mutated": r_rec2.get("mutated"),
            "rec2_noop": r_rec2.get("idempotent_noop"),
            "retry_p0_ok": bool(retry_p0.get("ok")),
            "retry_p0_reason": retry_p0.get("reason"),
            "retry_p1_ok": bool(retry_p1.get("ok")),
            "retry_p1_reason": retry_p1.get("reason"),
            "ckpt_version": snap["ckpt_version"],
            "ckpt_sha256": snap["ckpt_sha256"],
            "ledgers_equal": snap["ledgers_equal"],
            "ledger_keys": snap["ledger_keys"],
            "pending_count": snap["pending_count"],
            "post_retry_ckpt_version": snap_after["ckpt_version"],
            "post_retry_ckpt_sha256": snap_after["ckpt_sha256"],
            "post_retry_ledger_keys": snap_after["ledger_keys"],
            "post_retry_ledgers_equal": snap_after["ledgers_equal"],
            "post_retry_pending_count": snap_after["pending_count"],
        }


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--child-writer":
        _child_writer_crash(sys.argv[2], sys.argv[3])
        return 0
    if len(sys.argv) == 4 and sys.argv[1] == "--child-recovery":
        _child_recovery_kill(sys.argv[2], sys.argv[3])
        return 0

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    passed = 0
    total = 0

    for boundary in BOUNDARIES:
        base = _run_case(boundary, None)
        base_ok = bool(
            base["writer_exit_code"] == 91
            and base["rec1_ok"]
            and base["rec2_ok"]
            and base["rec2_mutated"] is False
            and base["rec2_noop"] is True
            and base["ledgers_equal"]
            and base["pending_count"] == 0
            and base["post_retry_ledgers_equal"]
            and base["post_retry_pending_count"] == 0
        )
        base["parity_with_baseline"] = True
        base["pass"] = base_ok
        rows.append(base)

        for cut in RECOVERY_CUTS:
            total += 1
            expected_kill = 77 if cut == "before_ledger_commit" else 78
            res = _run_case(boundary, cut)
            parity = bool(
                res["ckpt_version"] == base["ckpt_version"]
                and res["ckpt_sha256"] == base["ckpt_sha256"]
                and res["ledger_keys"] == base["ledger_keys"]
                and res["post_retry_ckpt_version"] == base["post_retry_ckpt_version"]
                and res["post_retry_ckpt_sha256"] == base["post_retry_ckpt_sha256"]
                and res["post_retry_ledger_keys"] == base["post_retry_ledger_keys"]
                and res["retry_p0_ok"] == base["retry_p0_ok"]
                and res["retry_p1_ok"] == base["retry_p1_ok"]
            )
            ok = bool(
                base_ok
                and res["writer_exit_code"] == 91
                and res["recovery_kill_exit_code"] == expected_kill
                and res["rec1_ok"]
                and res["rec2_ok"]
                and res["rec2_mutated"] is False
                and res["rec2_noop"] is True
                and res["ledgers_equal"]
                and res["pending_count"] == 0
                and res["post_retry_ledgers_equal"]
                and res["post_retry_pending_count"] == 0
                and parity
            )
            res["parity_with_baseline"] = parity
            res["pass"] = ok
            if ok:
                passed += 1
            rows.append(res)

    all_ok = bool(passed == total and total == len(BOUNDARIES) * len(RECOVERY_CUTS))
    payload: Dict[str, Any] = {
        "round": "239_part6_interrupted_recovery",
        "commit": _git_head(),
        "review_commit": "f41b639",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round239_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "boundaries": list(BOUNDARIES),
        "recovery_cuts": list(RECOVERY_CUTS),
        "interrupted_cases_passed": passed,
        "interrupted_cases_total": total,
        "cases": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R239p6 ok={all_ok} passed={passed}/{total} elapsed={payload['elapsed_s']}s")
    for r in rows:
        if r["recovery_cut"] != "uninterrupted":
            print(
                f"  {r['boundary']:20s} {r['recovery_cut']:21s} "
                f"wrc={r['writer_exit_code']} rrc={r['recovery_kill_exit_code']} "
                f"ver={r['ckpt_version']}->{r['post_retry_ckpt_version']} "
                f"keys={r['ledger_keys']}->{r['post_retry_ledger_keys']} "
                f"rec2_noop={r['rec2_noop']} parity={r['parity_with_baseline']} pass={r['pass']}"
            )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
