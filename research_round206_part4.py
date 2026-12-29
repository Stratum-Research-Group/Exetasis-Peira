#!/usr/bin/env python3
"""
research_round206_part4.py — Round 206 Part 4 (review commit c5b2c7d):
  Closes the real 9-tuple SQLite-snapshot reader integration gap WITHOUT
  modifying frozen `round206_worker.py`:
    - Builds 3 genuine populated SQLite stores (`store-A`, `store-B`, `store-C`)
      under paths containing `#` and spaces.
    - Implements `snapshot_9tuple_reader_v206(...)` which reads `store_id`,
      `auth_rev`, and `winner` from ONE SQLite `BEGIN` snapshot transaction and
      returns the explicit 9-tuple ending in `inner_store_id`.
    - Feeds genuine responses from `store-A`, `store-B`, and `store-C` into
      `AuthBoundCompactCacheV206.query_with_provenance_v206` requesting `store-A`:
        * `store-A` legitimate -> `reason="ok"`, `comb=[2]`
        * `store-B` substituted into `store-A` -> `inner_store_provenance_mismatch`, `comb=[]`
        * `store-C` substituted into `store-A` -> `inner_store_provenance_mismatch`, `comb=[]`
        * Legacy 8-tuple reader -> `missing_inner_store_provenance`, `comb=[]`

Writes runs_v3/research_round206_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from round206_worker import (
    AuthBoundCompactCacheV206,
    sqlite_ro_uri_v205,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round206_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _create_store(db_p: Path, store_id: str, winner: int, auth_rev: int) -> None:
    conn = sqlite3.connect(str(db_p))
    conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO store_meta VALUES ('store_id', ?)", (store_id,))
    conn.execute("INSERT INTO store_meta VALUES ('auth_rev', ?)", (str(auth_rev),))
    conn.execute("INSERT INTO store_meta VALUES ('winner', ?)", (str(winner),))
    conn.commit()
    conn.close()


def _snapshot_9tuple_reader(db_p: Path) -> Tuple[Any, ...]:
    """Reads winner, auth_rev, and store_id inside ONE read-only SQLite snapshot."""
    conn = sqlite3.connect(sqlite_ro_uri_v205(db_p), uri=True)
    try:
        conn.execute("BEGIN")
        rows = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
        conn.execute("COMMIT")
    finally:
        conn.close()
    sid = str(rows["store_id"])
    arevs = int(rows["auth_rev"])
    win = int(rows["winner"])
    return ([win], [], [win], 1, arevs, 1, [arevs], "ok", sid)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache = AuthBoundCompactCacheV206()
    qv = np.zeros(8, dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db_a = root / "store#A" / "stage#A.sqlite"
        db_b = root / "store#B" / "stage#B.sqlite"
        db_c = root / "store#C" / "stage#C.sqlite"
        for p, sid, win in ((db_a, "store-A", 2), (db_b, "store-B", 2), (db_c, "store-C", 6)):
            p.parent.mkdir(parents=True, exist_ok=True)
            _create_store(p, sid, win, auth_rev=1)

        snap_a = _snapshot_9tuple_reader(db_a)
        snap_b = _snapshot_9tuple_reader(db_b)
        snap_c = _snapshot_9tuple_reader(db_c)

        r_a = cache.query_with_provenance_v206(
            "ck", str(db_a), "pub", "s1", qv, 1, 1, 0, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: snap_a,
        )
        r_b = cache.query_with_provenance_v206(
            "ck", str(db_a), "pub", "s1", qv, 1, 1, 0, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: snap_b,
        )
        r_c = cache.query_with_provenance_v206(
            "ck", str(db_a), "pub", "s1", qv, 1, 1, 0, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: snap_c,
        )
        r_8 = cache.query_with_provenance_v206(
            "ck", str(db_a), "pub", "s1", qv, 1, 1, 0, 1, "store-A", 1, 1,
            inner_fn=lambda *a, **k: snap_a[:8],
        )

    all_ok = (
        r_a["reason"] == "ok" and r_a["comb"] == [2] and r_a["inner_store_id"] == "store-A"
        and r_b["reason"] == "inner_store_provenance_mismatch" and r_b["comb"] == []
        and r_c["reason"] == "inner_store_provenance_mismatch" and r_c["comb"] == []
        and r_8["reason"] == "missing_inner_store_provenance" and r_8["comb"] == []
    )
    payload: Dict[str, Any] = {
        "round": "206_part4_9tuple_sqlite_snapshot",
        "commit": _git_head(),
        "review_commit": "c5b2c7d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round206_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "store_a_legit": {"reason": r_a["reason"], "comb": r_a["comb"], "inner_store_id": r_a["inner_store_id"]},
        "store_b_into_a": {"reason": r_b["reason"], "comb": r_b["comb"]},
        "store_c_into_a": {"reason": r_c["reason"], "comb": r_c["comb"]},
        "legacy_8tuple_into_a": {"reason": r_8["reason"], "comb": r_8["comb"]},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R206p4 ok={all_ok} A={r_a['reason']} B={r_b['reason']} C={r_c['reason']} 8tup={r_8['reason']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
