#!/usr/bin/env python3
"""
research_round209_phaseB.py — Round 209 Phase B (review commit 3b1b4c6):
  Durable-state reconciliation, competing-writer single ownership, live SQLite
  revocation enforcement & 5-boundary SIGKILL recovery reusing FROZEN round209_worker.py.

Writes runs_v3/research_round209_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import signal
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
from round209_worker import (
    AuthBoundCompactCacheV209,
    _file_sha256,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v209,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
    write_sidecar_v207,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round209_phaseB"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _crash_child(ck_str: str, real_sha: str, stage: str) -> None:
    ck = Path(ck_str)
    meta_p = Path(ck_str + ".meta.json")
    data = (json.dumps({"ckpt_version": 2, "ckpt_sha256": real_sha}, sort_keys=True) + "\n").encode("utf-8")
    if stage == "before_lock_acquire":
        os.kill(os.getpid(), signal.SIGKILL)
    with cross_process_and_local_lock_deadline_v206(ck, deadline=time.monotonic() + 2.0, budget_ms=2000.0):
        if stage == "after_lock_before_tmp_write":
            os.kill(os.getpid(), signal.SIGKILL)
        fd, tmp_name = tempfile.mkstemp(prefix=".meta_tmp_", dir=str(ck.parent))
        with os.fdopen(fd, "wb") as fh:
            fh.write(data); fh.flush(); os.fsync(fh.fileno())
        if stage == "after_tmp_write_before_replace":
            os.kill(os.getpid(), signal.SIGKILL)
        os.replace(tmp_name, meta_p)
        if stage == "after_replace_before_unlock":
            os.kill(os.getpid(), signal.SIGKILL)
    if stage == "after_unlock_before_return":
        os.kill(os.getpid(), signal.SIGKILL)


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(32))
    dorm = set(range(32, n_facts))
    cache = AuthBoundCompactCacheV209()

    # 1. Competing writers claiming version 2 simultaneously (exactly 1 wins, 7 rejected, ZERO extra proposals)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a, ids_a, Xa, Ya, *_ = _setup_store(root, "r209b_c", "store-C", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v209(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        bar = threading.Barrier(8)
        def _race(wid: int) -> bool:
            bar.wait()
            r = unified_staged_worker_v209(*a, "S", f"race_{wid}", 2, 2, 1, z0, (0.40 + 0.01 * wid) * z0, Xa, Ya, ids_a, ckpt_version=2)
            return bool(r.get("ok"))
        with ThreadPoolExecutor(max_workers=8) as ex:
            wins = list(ex.map(_race, range(8)))
        conn = sqlite3.connect(a[1])
        db_ver = int(conn.execute("SELECT value FROM store_meta WHERE key='ckpt_version'").fetchone()[0])
        n_prop = int(conn.execute("SELECT COUNT(*) FROM proposals").fetchone()[0])
        conn.close()
        m = json.loads(Path(str(a[3]) + ".meta.json").read_text(encoding="utf-8"))
        race_ok = (sum(wins) == 1 and db_ver == 2 and int(m["ckpt_version"]) == 2 and n_prop == 2 and m["ckpt_sha256"] == _file_sha256(Path(a[3])))

        # 2. Live mid-run revocation enforcement across 1,000 authoritative snapshot queries
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-C", "S", 1, act, dorm)
        disclosures = 0
        schema_errs = 0
        for qi in range(1000):
            if qi == 200:
                update_eligibility_atomic_v166(a[1], "S", 2, 2, "revoked", "live_rev")
            resp = cache.query_authoritative_snapshot_v209(a[3], a[1], qv, "S", 7, 3, "store-C", 2, 1)
            if not validate_response_schema_v208(resp)["ok"] or resp["reason"] is not None:
                schema_errs += 1
            if qi >= 200 and 2 in resp["comb"]:
                disclosures += 1
        live_rev_ok = (disclosures == 0 and schema_errs == 0)

    # 3. 5-boundary Linux SIGKILL hard-crash recovery
    stages = (
        "before_lock_acquire",
        "after_lock_before_tmp_write",
        "after_tmp_write_before_replace",
        "after_replace_before_unlock",
        "after_unlock_before_return",
    )
    ctx = mp.get_context("fork")
    ok_sig = 0
    with tempfile.TemporaryDirectory() as td:
        for st in stages:
            dd = Path(td) / st
            dd.mkdir(parents=True, exist_ok=True)
            ck = dd / "idx.npz"
            ck.write_bytes(f"r209-{st}".encode("utf-8"))
            real_sha = _file_sha256(ck)
            meta_p = Path(str(ck) + ".meta.json")
            assert write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": real_sha}, allow_create=True)["ok"]
            p = ctx.Process(target=_crash_child, args=(str(ck), real_sha, st))
            p.start(); p.join(timeout=10.0)
            cv = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            rec = write_sidecar_v207(ck, {"ckpt_version": 2, "ckpt_sha256": real_sha}, allow_create=False)
            dup = write_sidecar_v207(ck, {"ckpt_version": 2, "ckpt_sha256": real_sha}, allow_create=False)
            fv = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            if p.exitcode == -signal.SIGKILL and cv in (1, 2) and rec["ok"] and dup.get("idempotent_noop") is True and fv == 2:
                ok_sig += 1
    sigkill_ok = (ok_sig == 5)

    all_ok = race_ok and live_rev_ok and sigkill_ok
    payload: Dict[str, Any] = {
        "round": "209_phaseB",
        "commit": _git_head(),
        "review_commit": "3b1b4c6",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round209_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "competing_version_2_race": {"winners": sum(wins), "db_ver": db_ver, "meta_ver": int(m["ckpt_version"]), "proposals_total": n_prop, "ok": bool(race_ok)},
        "live_mid_run_revocation_1000": {"disclosures": disclosures, "schema_errors": schema_errs, "ok": bool(live_rev_ok)},
        "sigkill_5_boundaries": {"recovered": f"{ok_sig}/5", "ok": bool(sigkill_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R209B ok={all_ok} race_wins={sum(wins)} props={n_prop} rev_disc={disclosures} sigkill={ok_sig}/5 worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
