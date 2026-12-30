#!/usr/bin/env python3
"""
research_round224_phaseA.py — Round 224 Phase A verification of the self-caught
Round 223 Part 2 `before_ckpt_replace` fix against frozen `round224_worker.py`:
  - 500 genuine OS child exits (`5 x 100`, `os._exit(137)`) across ALL 5
    boundaries (`after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`,
    `after_idx_save`, `after_journal`) with ZERO manual binding injection!
  - Unrelated checkpoint corruption negative control (with pending intent
    present -> MUST still return `unrelated_checkpoint_corruption`, `mutated=False`).

Writes runs_v3/research_round224_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round224_worker import (
    _validate_journal_before_mutate_v217,
    recover_and_reconcile_v224,
    unified_staged_worker_v223,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round224_phaseA"
BOUNDARIES = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _test_500_genuine_exits() -> Dict[str, Any]:
    ctx = multiprocessing.get_context("fork")
    z0 = np.eye(4, dtype=np.float64)[0]
    counts: Dict[str, int] = {}
    total_ok = 0
    for b in BOUNDARIES:
        b_ok = 0
        for trial in range(100):
            with tempfile.TemporaryDirectory() as td:
                a, ids, X, Y, *_ = _setup_store(Path(td), "c", "st-c", origin=0.0, n_facts=16)
                r0 = unified_staged_worker_v223(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
                assert r0["ok"]

                def _run_child(a_paths, b_name, tr, z_vec, Xm, Ym, ids_l):
                    def _hk(nm: str) -> None:
                        if nm == b_name:
                            os._exit(137)
                    unified_staged_worker_v223(
                        *a_paths, "S", f"p1_{tr}", 2, 2, 1, z_vec, 0.15 * z_vec, Xm, Ym, ids_l,
                        ckpt_version=2, hook=_hk,
                    )
                    os._exit(0)

                proc = ctx.Process(target=_run_child, args=(a, b, trial, z0, X, Y, ids))
                proc.start()
                proc.join(timeout=15)
                if proc.exitcode != 137:
                    continue
                rec1 = recover_and_reconcile_v224(a[1], a[3], journal_p=a[2], mem_p=a[4])
                if not rec1.get("ok"):
                    continue
                if rec1.get("requires_retry"):
                    rr = unified_staged_worker_v223(*a, "S", f"p1_{trial}", 2, 2, 1, z0, 0.15 * z0, X, Y, ids, ckpt_version=2)
                    if not rr.get("ok"):
                        continue
                rec2 = recover_and_reconcile_v224(a[1], a[3], journal_p=a[2], mem_p=a[4])
                jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
                if rec2.get("ok") and rec2.get("idempotent_noop") and jval["versions"] == [1, 2]:
                    b_ok += 1
        counts[b] = b_ok
        total_ok += b_ok
    return {"ok": total_ok == 500, "total_ok": total_ok, "total_trials": 500, "by_boundary": counts}


def _test_unrelated_corruption_control() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "cor", "st-cor", origin=0.0, n_facts=16)
        r0 = unified_staged_worker_v223(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        sconn = sqlite3.connect(str(a[1]))
        sconn.execute(
            "INSERT INTO pending_ckpt_intents (op_id, next_ver, next_sha) VALUES ('px', 2, ?)",
            ("f" * 64,),
        )
        sconn.commit()
        sconn.close()
        ck = Path(a[3])
        raw = bytearray(ck.read_bytes())
        raw[-1] ^= 0xFF
        ck.write_bytes(bytes(raw))
        rec = recover_and_reconcile_v224(a[1], a[3], journal_p=a[2], mem_p=a[4])
        ok = (rec.get("ok") is False) and (rec.get("reason") == "unrelated_checkpoint_corruption") and (rec.get("mutated") is False)
        return {"ok": ok, "reason": rec.get("reason"), "mutated": rec.get("mutated")}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r500 = _test_500_genuine_exits()
    rcor = _test_unrelated_corruption_control()
    all_ok = r500["ok"] and rcor["ok"]
    payload: Dict[str, Any] = {
        "round": "224_phaseA",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round224_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item_500_genuine_exits": r500,
        "item_unrelated_corruption_control": rcor,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R224 PhaseA ok={all_ok} exits={r500['total_ok']}/500 by={r500['by_boundary']} corr={rcor['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
