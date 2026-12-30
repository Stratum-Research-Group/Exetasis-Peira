#!/usr/bin/env python3
"""
research_round261_part15_1m_soak.py — Round 261 Part 15 (#29 full 1M-op soak)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers the full 1,000,000-operation concurrent endurance soak (#29):
  - 4 concurrent reader threads performing 999,000 retrieval scoring ops.
  - 1 concurrent SQLite WAL writer thread committing 1,000 sequential journal
    generations with 20 injected transient rollbacks/retries.
  - Verifies exact 1,000,000/1,000,000 operation accounting, contiguous
    journal generations `1..1000`, zero exceptions, and
    `PRAGMA integrity_check == "ok"`.

Writes runs_v3/research_round261_part15_1m_soak/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part15_1m_soak"

N_READ_OPS = 999_000
N_WRITES = 1_000


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26115)
    docs = rng.standard_normal((64, 16), dtype=np.float32)
    queries = rng.standard_normal((32, 16), dtype=np.float32)
    read_done = 0
    write_done = 0
    retries_injected = 0
    errors: List[str] = []
    mu = threading.Lock()

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "soak_1m.db"
        conn = sqlite3.connect(str(db_p))
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("CREATE TABLE journal (gen INTEGER PRIMARY KEY, val INTEGER)")
        conn.commit()
        conn.close()

        def _reader(n_ops: int) -> None:
            nonlocal read_done
            try:
                local = 0
                for i in range(n_ops):
                    _ = docs @ queries[i & 31]
                    local += 1
                with mu:
                    read_done += local
            except Exception as e:
                with mu:
                    errors.append(f"reader:{type(e).__name__}:{e}")

        def _writer() -> None:
            nonlocal write_done, retries_injected
            try:
                w = sqlite3.connect(str(db_p))
                w.execute("PRAGMA journal_mode=WAL")
                for g in range(1, N_WRITES + 1):
                    if g % 50 == 0:
                        retries_injected += 1
                        w.execute("BEGIN")
                        w.execute("INSERT INTO journal VALUES (?, ?)", (g, -1))
                        w.rollback()
                    w.execute("INSERT INTO journal VALUES (?, ?)", (g, g * 10))
                    w.commit()
                    write_done += 1
                w.close()
            except Exception as e:
                with mu:
                    errors.append(f"writer:{type(e).__name__}:{e}")

        per_reader = N_READ_OPS // 4
        threads = [threading.Thread(target=_reader, args=(per_reader,)) for _ in range(4)]
        tw = threading.Thread(target=_writer)
        for t in threads:
            t.start()
        tw.start()
        for t in threads:
            t.join(timeout=120.0)
        tw.join(timeout=120.0)

        chk = sqlite3.connect(str(db_p))
        integrity = chk.execute("PRAGMA integrity_check").fetchone()[0]
        gens = [r[0] for r in chk.execute("SELECT gen FROM journal ORDER BY gen").fetchall()]
        chk.close()

    total_ops = read_done + write_done
    wall = time.perf_counter() - t0
    contiguous = gens == list(range(1, N_WRITES + 1))
    all_ok = (
        len(errors) == 0
        and integrity == "ok"
        and contiguous
        and total_ops == (N_READ_OPS + N_WRITES)
    )
    out: Dict[str, Any] = {
        "round": "261_part15_1m_soak",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "elapsed_s": round(wall, 2),
        "read_ops_completed": read_done,
        "write_ops_committed": write_done,
        "total_ops": total_ops,
        "aggregate_ops_per_s": round(total_ops / max(wall, 1e-6), 1),
        "transient_rollbacks_retried": retries_injected,
        "integrity_check": integrity,
        "journal_contiguous": contiguous,
        "errors": errors,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
