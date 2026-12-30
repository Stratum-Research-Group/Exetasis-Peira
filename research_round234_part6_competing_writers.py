#!/usr/bin/env python3
"""
research_round234_part6_competing_writers.py — Round 234 Part 6 (#6)
referencing frozen `round234_worker.py` (`1d1a425ad702...`):
  Races 2, 8, and 32 competing writers against the EXACT SAME store and
  target generation `ckpt_version=1` (distinct operation IDs and updates).
  Requires:
    - Exactly 1 winner (`ok=True, committed=True, ckpt_version=1`)
    - Exactly (n - 1) clean rejections (`ok=False, committed=False`)
    - Durable SQLite `ckpt_version == 1`, `len(ledger) == 1`, sidecar
      matches winner's `ckpt_sha256`, `pending_op_digests_json == {}`,
      and process-wide `os.replace` untouched.

Writes runs_v3/research_round234_part6_competing_writers/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round234_worker import _read_store_meta_rw, unified_staged_worker_v234

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round234_part6_competing_writers"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _race(n_writers: int) -> Dict[str, Any]:
    orig = os.replace
    z0 = np.eye(4, dtype=np.float64)[0]
    barrier = threading.Barrier(n_writers)
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), f"race{n_writers}", f"st-r{n_writers}", origin=0.0, n_facts=8)
        stg_p = Path(a[1])
        meta_p = Path(str(a[3]) + ".meta.json")

        def _worker(i: int) -> Dict[str, Any]:
            barrier.wait()
            delta = (0.1 + 0.01 * i) * z0
            return unified_staged_worker_v234(
                *a, "S", f"w{i}", 0, 1, 0, z0, delta, X, Y, ids, ckpt_version=1, lock_timeout_s=5.0
            )

        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n_writers) as ex:
            results: List[Dict[str, Any]] = list(ex.map(_worker, range(n_writers)))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        winners = [r for r in results if r.get("ok") is True and r.get("committed") is True]
        losers = [r for r in results if r.get("ok") is False and r.get("committed") is False]

        conn = sqlite3.connect(str(stg_p))
        try:
            sm = _read_store_meta_rw(conn)
        finally:
            conn.close()
        db_ver = int(sm["ckpt_version"]) if "ckpt_version" in sm else -1
        ledger = json.loads(sm.get("op_receipt_ledger_json", "{}"))
        pend = json.loads(sm.get("pending_op_digests_json", "{}"))
        sidecar = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        win_sha = winners[0]["ckpt_sha256"] if len(winners) == 1 else ""

        ok = bool(
            len(winners) == 1
            and len(losers) == (n_writers - 1)
            and db_ver == 1
            and len(ledger) == 1
            and len(pend) == 0
            and sidecar.get("ckpt_version") == 1
            and sidecar.get("ckpt_sha256") == win_sha
            and (os.replace is orig)
        )
        return {
            "n_writers": n_writers,
            "winners": len(winners),
            "losers": len(losers),
            "db_version": db_ver,
            "ledger_entries": len(ledger),
            "pending_ops_remaining": len(pend),
            "sidecar_matches_winner": (sidecar.get("ckpt_sha256") == win_sha and sidecar.get("ckpt_version") == 1),
            "elapsed_ms": round(elapsed_ms, 2),
            "ok": ok,
        }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    races = [_race(n) for n in (2, 8, 32)]
    all_ok = all(r["ok"] for r in races)
    payload: Dict[str, Any] = {
        "round": "234_part6_competing_writers",
        "commit": _git_head(),
        "review_commit": "e0b0ea9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round234_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "races": races,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    for r in races:
        print(f"[#6 n={r['n_writers']:>2d}] ok={r['ok']} winners={r['winners']} losers={r['losers']} db_ver={r['db_version']} ledger={r['ledger_entries']} pend={r['pending_ops_remaining']} elapsed={r['elapsed_ms']}ms")
    print(f"R234p6 ok={all_ok} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
