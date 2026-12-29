#!/usr/bin/env python3
"""
research_round205_phaseA.py — Round 205 Phase A (review commit cb82d7b):
  Tests all 5 independent Windows review defects fixed in frozen round205_worker.py:
    1. Inner response provenance substitution (`inner_store_id="store-B"` injected
       while SQLite `store_meta` says `"store-A"`) -> rejected closed with
       `inner_store_provenance_mismatch`!
    2. Local mutex bounded deadline (another thread holds in-process `box.lock`
       for 350 ms; caller requests `timeout_s=0.05`) -> raises `TimeoutError`
       promptly (~50 ms, eliminating the 306 ms overshoot in review cb82d7b!).
    3. Empty schedule & missing required phase validation -> rejected closed!
    4. Version-only metadata (`{"ckpt_version": 2}` without `ckpt_sha256`, plus
       empty/non-str `ckpt_sha256`) -> rejected on BOTH incoming & disk metadata!
    5. SQLite path containing `#` (`store#1/stage#A.sqlite`) -> read cleanly via
       RFC-3986 `Path.resolve().as_uri() + "?mode=ro"`!
    6. Plus 5-boundary Linux `SIGKILL` hard-crash recovery using
       `cross_process_and_local_lock_v205` and `write_sidecar_v205`!

Writes runs_v3/research_round205_phaseA/results.json and MANIFEST.sha256.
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
from pathlib import Path
from typing import Any, Dict

import numpy as np

from round205_worker import (
    AuthBoundCompactCacheV205,
    _get_path_lock_v202,
    cross_process_and_local_lock_v205,
    sqlite_ro_uri_v205,
    validate_accounting_v205,
    write_sidecar_v205,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round205_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _crash_child_v205(ck_str: str, stage: str) -> None:
    ck = Path(ck_str)
    meta_p = Path(ck_str + ".meta.json")
    payload = {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")

    if stage == "before_lock_acquire":
        os.kill(os.getpid(), signal.SIGKILL)

    with cross_process_and_local_lock_v205(ck, timeout_s=2.0):
        if stage == "after_lock_before_tmp_write":
            os.kill(os.getpid(), signal.SIGKILL)
        fd, tmp_name = tempfile.mkstemp(prefix=".meta_tmp_", dir=str(ck.parent))
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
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

    # 1 & 5: SQLite path containing `#` + inner response provenance rejection
    with tempfile.TemporaryDirectory() as td:
        special_dir = Path(td) / "store#1 space"
        special_dir.mkdir(parents=True, exist_ok=True)
        db_p = special_dir / "stage#A.sqlite"
        conn = sqlite3.connect(str(db_p))
        conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO store_meta VALUES ('store_id', 'store-A')")
        conn.commit()
        conn.close()

        # Verify URI-safe RO read succeeds on path with `#` and space
        ro = sqlite3.connect(sqlite_ro_uri_v205(db_p), uri=True)
        got_id = ro.execute("SELECT value FROM store_meta WHERE key='store_id'").fetchone()[0]
        ro.close()
        hash_path_ok = (got_id == "store-A")

        cache = AuthBoundCompactCacheV205()
        qv = np.zeros(8, dtype=np.float32)

        def _fake_inner_good(*args: Any, **kwargs: Any) -> Any:
            return ([1], [2], [1, 2], 1, 1, 1, [1, 1], "ok", "store-A")

        def _fake_inner_spoof(*args: Any, **kwargs: Any) -> Any:
            return ([9], [8], [9, 8], 1, 1, 1, [1, 1], "ok", "store-B")

        r_good = cache.query_with_provenance_v205(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1, inner_fn=_fake_inner_good
        )
        r_spoof = cache.query_with_provenance_v205(
            "ck", str(db_p), "pub", "s1", qv, 1, 1, 1, 1, "store-A", 1, 1, inner_fn=_fake_inner_spoof
        )
        inner_prov_ok = (
            r_good["reason"] == "ok"
            and r_good["comb"] == [1, 2]
            and r_spoof["reason"] == "inner_store_provenance_mismatch"
            and r_spoof["comb"] == []
        )

    # 2: Local mutex bounded deadline (hold box.lock for 350 ms, request 50 ms)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "mutex.npz"
        ck.write_bytes(b"stub")
        box = _get_path_lock_v202(ck)
        held = threading.Event()
        release = threading.Event()

        def _holder() -> None:
            with box.lock:
                held.set()
                release.wait(timeout=1.0)

        t = threading.Thread(target=_holder, daemon=True)
        t.start()
        held.wait(timeout=1.0)
        tm0 = time.perf_counter()
        local_timed_out = False
        try:
            with cross_process_and_local_lock_v205(ck, timeout_s=0.05):
                pass
        except TimeoutError:
            local_timed_out = True
        local_elapsed_ms = round((time.perf_counter() - tm0) * 1000.0, 2)
        release.set()
        t.join(timeout=2.0)
        local_deadline_ok = local_timed_out and (local_elapsed_ms < 120.0)

    # 3: Empty schedule & missing required phase rejected
    r_empty = validate_accounting_v205([], [])
    r_miss_ph = validate_accounting_v205(
        [{"req_id": 0, "phase": "stable_gen1"}],
        [{"req_id": 0, "status": "served"}],
    )
    r_clean = validate_accounting_v205(
        [
            {"req_id": 0, "phase": "stable_gen1"},
            {"req_id": 1, "phase": "transition_1_to_2"},
            {"req_id": 2, "phase": "stable_gen2"},
        ],
        [
            {"req_id": 0, "status": "served"},
            {"req_id": 1, "status": "served"},
            {"req_id": 2, "status": "served"},
        ],
    )
    empty_sched_ok = (not r_empty["ok"]) and (not r_miss_ph["ok"]) and r_clean["ok"]

    # 4: Version-only metadata rejected on BOTH incoming & disk metadata
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "meta.npz"
        ck.write_bytes(b"stub")
        meta_p = Path(str(ck) + ".meta.json")
        r_ver_only = write_sidecar_v205(ck, {"ckpt_version": 1}, allow_create=True)
        r_empty_sha = write_sidecar_v205(ck, {"ckpt_version": 1, "ckpt_sha256": "   "}, allow_create=True)
        meta_p.write_text('{"ckpt_version": 1}\n', encoding="utf-8")
        r_disk_ver_only = write_sidecar_v205(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}, allow_create=False)
        meta_schema_ok = (
            (not r_ver_only["ok"])
            and r_ver_only["reason"] == "invalid_meta_schema"
            and (not r_empty_sha["ok"])
            and (not r_disk_ver_only["ok"])
            and r_disk_ver_only["reason"] == "corrupt_existing_meta_schema"
        )

    # 6: 5-boundary Linux SIGKILL hard-crash recovery
    stages = (
        "before_lock_acquire",
        "after_lock_before_tmp_write",
        "after_tmp_write_before_replace",
        "after_replace_before_unlock",
        "after_unlock_before_return",
    )
    ctx = mp.get_context("fork")
    boundaries: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for st in stages:
            d = Path(td) / st
            d.mkdir(parents=True, exist_ok=True)
            ck = d / "idx.npz"
            ck.write_bytes(b"stub")
            meta_p = Path(str(ck) + ".meta.json")
            r0 = write_sidecar_v205(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"}, allow_create=True)
            assert r0["ok"]
            p = ctx.Process(target=_crash_child_v205, args=(str(ck), st))
            p.start()
            p.join(timeout=10.0)
            crash_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            rec = write_sidecar_v205(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}, allow_create=False)
            dup = write_sidecar_v205(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}, allow_create=False)
            final_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            boundaries[st] = {
                "exitcode": p.exitcode,
                "post_crash_version": crash_ver,
                "final_version": final_ver,
                "dup_idempotent": bool(dup.get("idempotent_noop")),
                "ok": (p.exitcode == -signal.SIGKILL and crash_ver in (1, 2) and rec["ok"] and dup.get("idempotent_noop") is True and final_ver == 2),
            }
    sigkill_ok = all(v["ok"] for v in boundaries.values())

    all_ok = all((hash_path_ok, inner_prov_ok, local_deadline_ok, empty_sched_ok, meta_schema_ok, sigkill_ok))
    payload = {
        "round": "205_phaseA",
        "commit": _git_head(),
        "review_commit": "cb82d7b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round205_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "sqlite_hash_path": {"got_store_id": got_id, "ok": bool(hash_path_ok)},
        "inner_response_provenance": {"good_reason": r_good["reason"], "spoof_reason": r_spoof["reason"], "ok": bool(inner_prov_ok)},
        "local_mutex_deadline": {"timed_out": local_timed_out, "elapsed_ms": local_elapsed_ms, "timeout_ms": 50.0, "ok": bool(local_deadline_ok)},
        "empty_schedule_validation": {"empty_rejected": not r_empty["ok"], "missing_phase_rejected": not r_miss_ph["ok"], "clean_ok": r_clean["ok"], "ok": bool(empty_sched_ok)},
        "meta_schema_validation": {"incoming_ver_only_rej": not r_ver_only["ok"], "empty_sha_rej": not r_empty_sha["ok"], "disk_ver_only_rej": not r_disk_ver_only["ok"], "ok": bool(meta_schema_ok)},
        "sigkill_5_boundaries": {"boundaries": boundaries, "recovered_count": f"{sum(1 for v in boundaries.values() if v['ok'])}/5", "ok": bool(sigkill_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(
        f"R205A ok={all_ok} hash_path={hash_path_ok} inner_prov={inner_prov_ok} "
        f"local_dl={local_elapsed_ms:.1f}ms empty_sched={empty_sched_ok} "
        f"meta_schema={meta_schema_ok} sigkill={payload['sigkill_5_boundaries']['recovered_count']}"
    )
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
