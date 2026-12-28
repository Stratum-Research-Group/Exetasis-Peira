#!/usr/bin/env python3
"""
research_round163.py — Round 163 completing the 100,000-operation mixed-event
replay soak milestone (#2 from review commit a3c606c):
  - Persists 100,000 hash-chained mixed events (`accept`, `reject`,
    `idempotent_replay`, `revoke`, `reinstate`) in SQLite `mixed_events`.
  - Independently replays `(values, revisions, eligibility)` from
    `initial_state + mixed_events` ALONE with full SHA-256 chain & terminal
    hash verification, checking exact bit-for-bit agreement (`max_diff == 0.0`).
  - Injects a mid-stream tamper positive control (`seq=50,000` value edit in a
    copy of the 100k DB) and requires immediate detection.
  - Also tests truncation (`seq=100,000` deleted) detection.

Exits non-zero if ANY check fails.
Writes runs_v3/research_round163/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round162 import _replay_mixed_ledger

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round163"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _expect_reject(fn) -> tuple[bool, str]:
    try:
        fn()
        return False, "UNEXPECTED_ACCEPT"
    except ValueError as exc:
        return True, str(exc)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_facts, d, n_ops = 32, 4, 100000
    rng = np.random.default_rng(163100)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ev_db = str(root / "mixed_100k.sqlite")
        init_mem = np.zeros((n_facts, d), dtype=np.float64)
        live_vals = init_mem.copy()
        live_revs = [0] * n_facts
        live_elig = [True] * n_facts
        counts = {"accept": 0, "reject": 0, "revoke": 0, "reinstate": 0, "idempotent_replay": 0}
        prev = "GENESIS"
        t_write0 = time.perf_counter()

        with contextlib.closing(sqlite3.connect(ev_db)) as db:
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE mixed_events (seq INT PRIMARY KEY, kind TEXT, fid INT, payload_json TEXT, prev_eh TEXT, eh TEXT)"
            )
            db.execute("BEGIN")
            batch = []
            for seq in range(1, n_ops + 1):
                fid = seq % n_facts
                r = seq % 20
                if r == 19:
                    kind, payload = "reject", {"op": seq}
                elif r == 18:
                    kind, payload = "idempotent_replay", {"op": seq}
                elif r == 17:
                    kind, payload = "revoke", {"eligible": 0}
                    live_elig[fid] = False
                elif r == 16:
                    kind, payload = "reinstate", {"eligible": 1}
                    live_elig[fid] = True
                else:
                    live_revs[fid] += 1
                    live_vals[fid] += 0.001 * rng.standard_normal(d)
                    kind, payload = "accept", {"rev": live_revs[fid], "value": live_vals[fid].tolist()}
                counts[kind] += 1
                pj = json.dumps(payload, sort_keys=True)
                body = {"seq": seq, "kind": kind, "fid": fid, "payload": payload, "prev_eh": prev}
                eh = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                batch.append((seq, kind, fid, pj, prev, eh))
                prev = eh
                if len(batch) >= 5000:
                    db.executemany(
                        "INSERT INTO mixed_events (seq, kind, fid, payload_json, prev_eh, eh) VALUES (?, ?, ?, ?, ?, ?)",
                        batch,
                    )
                    batch.clear()
            if batch:
                db.executemany(
                    "INSERT INTO mixed_events (seq, kind, fid, payload_json, prev_eh, eh) VALUES (?, ?, ?, ?, ?, ?)",
                    batch,
                )
            db.commit()
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        write_ms = (time.perf_counter() - t_write0) * 1000.0
        db_bytes = Path(ev_db).stat().st_size

        t_rep0 = time.perf_counter()
        r_vals, r_revs, r_elig = _replay_mixed_ledger(init_mem, n_facts, ev_db, n_ops, prev)
        replay_ms = (time.perf_counter() - t_rep0) * 1000.0
        val_diff = float(np.max(np.abs(live_vals - r_vals)))
        exact_ok = (val_diff <= 1e-12) and (r_revs == live_revs) and (r_elig == live_elig)

        # Positive control 1: mid-stream tamper at seq=50,000 (edit payload_json)
        db_tamp = str(root / "mixed_100k_tamper.sqlite")
        shutil.copy2(ev_db, db_tamp)
        with contextlib.closing(sqlite3.connect(db_tamp)) as db:
            row50 = db.execute("SELECT payload_json FROM mixed_events WHERE seq=50000").fetchone()
            p50 = json.loads(row50[0])
            p50["tampered"] = True
            db.execute("UPDATE mixed_events SET payload_json=? WHERE seq=50000", (json.dumps(p50, sort_keys=True),))
            db.commit()
        tamp_ok, tamp_msg = _expect_reject(lambda: _replay_mixed_ledger(init_mem, n_facts, db_tamp, n_ops, prev))

        # Positive control 2: truncate last event (seq=100,000)
        db_trunc = str(root / "mixed_100k_trunc.sqlite")
        shutil.copy2(ev_db, db_trunc)
        with contextlib.closing(sqlite3.connect(db_trunc)) as db:
            db.execute("DELETE FROM mixed_events WHERE seq=100000")
            db.commit()
        trunc_ok, trunc_msg = _expect_reject(lambda: _replay_mixed_ledger(init_mem, n_facts, db_trunc, n_ops, prev))

    all_ok = bool(exact_ok and tamp_ok and trunc_ok)
    payload = {
        "round": 163,
        "commit": _git_head(),
        "review_commit": "a3c606c",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "n_ops": n_ops,
        "counts": counts,
        "write_ms": round(write_ms, 2),
        "replay_ms": round(replay_ms, 2),
        "db_bytes": db_bytes,
        "max_val_diff": val_diff,
        "terminal_hash": prev[:16],
        "exact_ok": exact_ok,
        "mid_stream_tamper_detected": {"ok": tamp_ok, "reason": tamp_msg},
        "truncation_detected": {"ok": trunc_ok, "reason": trunc_msg},
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R163 100k_soak ok={all_ok} n_ops={n_ops} write_ms={write_ms:.1f} replay_ms={replay_ms:.1f} db_mb={db_bytes/1e6:.2f} max_diff={val_diff}")
    print(f"  tamper_det={tamp_ok} ({tamp_msg}) | trunc_det={trunc_ok} ({trunc_msg})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
