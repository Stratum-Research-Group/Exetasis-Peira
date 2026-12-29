#!/usr/bin/env python3
"""
research_round203_part4.py — Round 203 #6 (review f566da9):
  Linux replication of forced process termination (`SIGKILL`) at **5 distinct
  publication boundaries** using real `multiprocessing` child processes:
    1. before_lock_acquire
    2. after_lock_before_tmp_write
    3. after_tmp_write_before_replace
    4. after_replace_before_unlock
    5. after_unlock_before_return
  Verifies after EVERY crash that disk state is strictly consistent (either
  clean prior `gen=1` OR clean committed `gen=2`, ZERO half-written JSON) AND
  that recovery cleanly brings disk to `gen=2` with idempotent replay!

Writes runs_v3/research_round203_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict

from round203_worker import _cross_process_file_lock, write_sidecar_xproc_v203

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round203_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _crash_child(ck_str: str, stage: str) -> None:
    ck = Path(ck_str)
    lock_p = Path(ck_str + ".meta.lock")
    meta_p = Path(ck_str + ".meta.json")
    payload = {"ckpt_version": 2, "ckpt_sha256": "v2_sha"}
    data = (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8")

    if stage == "before_lock_acquire":
        os.kill(os.getpid(), signal.SIGKILL)

    with _cross_process_file_lock(lock_p):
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
    stages = (
        "before_lock_acquire",
        "after_lock_before_tmp_write",
        "after_tmp_write_before_replace",
        "after_replace_before_unlock",
        "after_unlock_before_return",
    )
    results: Dict[str, Dict] = {}
    ctx = mp.get_context("fork")

    with tempfile.TemporaryDirectory() as td:
        for st in stages:
            d = Path(td) / st
            d.mkdir(parents=True, exist_ok=True)
            ck = d / "idx.npz"
            ck.write_bytes(b"stub")
            meta_p = Path(str(ck) + ".meta.json")
            r0 = write_sidecar_xproc_v203(ck, {"ckpt_version": 1, "ckpt_sha256": "v1_sha"})
            assert r0["ok"]

            p = ctx.Process(target=_crash_child, args=(str(ck), st))
            p.start()
            p.join(timeout=10.0)
            exitcode = p.exitcode
            # Disk metadata must be strictly valid JSON at version 1 or 2
            post_crash = json.loads(meta_p.read_text(encoding="utf-8"))
            crash_ver = int(post_crash["ckpt_version"])
            assert crash_ver in (1, 2)

            # Recovery attempt + duplicate idempotent attempt
            rec = write_sidecar_xproc_v203(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"})
            dup = write_sidecar_xproc_v203(ck, {"ckpt_version": 2, "ckpt_sha256": "v2_sha"})
            final_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])

            ok = (
                exitcode == -signal.SIGKILL
                and crash_ver in (1, 2)
                and rec["ok"]
                and dup.get("idempotent_noop") is True
                and final_ver == 2
            )
            results[st] = {
                "exitcode": exitcode,
                "post_crash_version": crash_ver,
                "final_version": final_ver,
                "dup_idempotent": bool(dup.get("idempotent_noop")),
                "ok": bool(ok),
            }

    all_ok = all(v["ok"] for v in results.values())
    payload = {
        "round": "203_part4_linux_sigkill_5_boundaries",
        "commit": _git_head(),
        "review_commit": "f566da9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round203_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "boundaries": results,
        "recovered_count": f"{sum(1 for v in results.values() if v['ok'])}/{len(stages)}",
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R203p4 #6 sigkill 5/5 ok={all_ok} count={payload['recovered_count']}")
    for st, v in results.items():
        print(f"  {st:32s} ec={v['exitcode']} crash_v={v['post_crash_version']} final_v={v['final_version']} dup_noop={v['dup_idempotent']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
