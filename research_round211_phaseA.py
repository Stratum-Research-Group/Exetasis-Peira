#!/usr/bin/env python3
"""
research_round211_phaseA.py — Round 211 Phase A:
  Verifies the real Round 210 Phase B `#9` defect is CLOSED in frozen `round211_worker.py`:
    1. Non-commit (`awaiting_evidence` on zero `Xa, Ya`):
       `unified_staged_worker_v211` refuses with `reason="staged_not_committed"`
       and leaves `db_ver == meta_ver == 1` (NO `meta_ver=2` drift!).
    2. 8-process barrier race (`mp.Barrier(8)`) with valid evidence arrays:
       Exactly `1` winner, `7` rejected, `db_ver == 2 == meta_ver`,
       `db_sha == meta_sha == ck_sha`!

Writes runs_v3/research_round211_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round211_worker import _file_sha256, unified_staged_worker_v211

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round211_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _mp_race_worker(a: tuple[Any, ...], Xa: np.ndarray, Ya: np.ndarray, ids_a: list[int], wid: int, bar: Any, q: mp.Queue) -> None:
    z0 = np.eye(4, dtype=np.float64)[0]
    bar.wait()
    r = unified_staged_worker_v211(
        *a, "S", f"mp_race_{wid}", 2, 2, 1, z0, (0.40 + 0.01 * wid) * z0, Xa, Ya, ids_a,
        ckpt_version=2, lock_timeout_s=5.0,
    )
    q.put(bool(r.get("ok")))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]

    # 1. Non-commit (`awaiting_evidence` on zero Xa, Ya) leaves db_ver == meta_ver == 1!
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r211_nc", "store-NC", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v211(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        r_nc = unified_staged_worker_v211(*a, "S", "p_nc", 2, 2, 1, z0, 0.40 * z0, np.zeros((n_facts, d)), np.zeros((n_facts, d)), ids_a, ckpt_version=2)
        conn = sqlite3.connect(a[1])
        db_v_nc = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        conn.close()
        m_nc = json.loads(Path(str(a[3]) + ".meta.json").read_text(encoding="utf-8"))
        nc_ok = (r_nc["ok"] is False and r_nc["reason"] == "staged_not_committed" and db_v_nc == 1 and int(m_nc["ckpt_version"]) == 1)

    # 2. 8-process barrier race with REAL evidence arrays -> 1 winner, db_ver == meta_ver == 2!
    ctx = mp.get_context("fork")
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r211_race", "store-R", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v211(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        bar = ctx.Barrier(8)
        q: mp.Queue = ctx.Queue()
        procs = [ctx.Process(target=_mp_race_worker, args=(a, Xa, Ya, ids_a, wid, bar, q)) for wid in range(8)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=20.0)
        wins = [q.get(timeout=2.0) for _ in procs]
        conn = sqlite3.connect(a[1])
        db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        db_sha = str(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_sha256'").fetchone()[0])
        conn.close()
        m = json.loads(Path(str(a[3]) + ".meta.json").read_text(encoding="utf-8"))
        race_ok = (sum(wins) == 1 and db_ver == 2 and int(m["ckpt_version"]) == 2 and db_sha == m["ckpt_sha256"] == _file_sha256(Path(a[3])))

    all_ok = nc_ok and race_ok
    payload: Dict[str, Any] = {
        "round": "211_phaseA",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round211_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "non_commit_guard": {"reason": r_nc["reason"], "db_ver": db_v_nc, "meta_ver": int(m_nc["ckpt_version"]), "ok": bool(nc_ok)},
        "eight_proc_barrier_race": {"winners": sum(wins), "db_ver": db_ver, "meta_ver": int(m["ckpt_version"]), "sha_consistent": db_sha == m["ckpt_sha256"], "ok": bool(race_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R211A ok={all_ok} nc={nc_ok}(db={db_v_nc},meta={m_nc['ckpt_version']}) race_wins={sum(wins)}(db={db_ver},meta={m['ckpt_version']}) worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
