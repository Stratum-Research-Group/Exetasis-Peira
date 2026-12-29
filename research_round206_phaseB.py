#!/usr/bin/env python3
"""
research_round206_phaseB.py — Round 206 Phase B (review commit c5b2c7d):
  Numerical, memory, deadline & SIGKILL durability reusing FROZEN round206_worker.py:
    1. 12-process deadline storm (50.0 ms) + 8 x 25 concurrent monotonic advance
       using REAL 64-hex SHA-256 digest verification (`verify_file_digest=True`).
    2. 5-boundary Linux `SIGKILL` hard-crash recovery using
       `cross_process_and_local_lock_deadline_v206` & `write_sidecar_v206`.
    3. Tie-safe FP64 reference (`argpart_fp64_tiesafe_v206`) vs selective FP64
       (`v203`) on boundary ties + `57,638`-doc real MiniLM matrix (`n_queries=30`).

Writes runs_v3/research_round206_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import random
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from round206_worker import (
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    rerank_selective_fp64_v203,
    weak_lock_table_size_v202,
    write_sidecar_v206,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round206_phaseB"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _storm_child(ck_str: str, timeout_s: float, q: mp.Queue) -> None:
    t0 = time.perf_counter()
    timed_out = False
    err = ""
    try:
        dl = time.monotonic() + timeout_s
        with cross_process_and_local_lock_deadline_v206(ck_str, deadline=dl, budget_ms=timeout_s * 1000.0):
            pass
    except TimeoutError:
        timed_out = True
    except Exception as exc:  # pragma: no cover
        err = repr(exc)
    q.put({"timed_out": timed_out, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2), "err": err})


def _writer_child(ck_str: str, real_sha: str, n_iters: int, q: mp.Queue) -> None:
    ok_w = 0; stale = 0; corrupt = 0; errs: List[str] = []
    for step in range(1, n_iters + 1):
        ver = 1 + step
        try:
            r = write_sidecar_v206(
                ck_str, {"ckpt_version": ver, "ckpt_sha256": real_sha},
                allow_create=False, lock_timeout_s=2.0, verify_file_digest=True,
            )
            if r.get("ok"):
                ok_w += 1
            elif r.get("skipped_stale"):
                stale += 1
            elif r.get("reason") in ("unreadable_existing_meta", "corrupt_existing_meta_schema"):
                corrupt += 1
            else:
                errs.append(str(r))
        except Exception as exc:
            errs.append(repr(exc))
    q.put({"ok_w": ok_w, "stale": stale, "corrupt": corrupt, "errs": errs})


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
    ctx = mp.get_context("fork")

    # 1. Deadline storm + concurrent monotonic advance with real SHA-256 verification
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "storm.npz"
        ck.write_bytes(b"checkpoint-storm")
        q1: mp.Queue = ctx.Queue()
        procs: List[mp.Process] = []
        with cross_process_and_local_lock_deadline_v206(ck, deadline=time.monotonic() + 1.0, budget_ms=1000.0):
            for _ in range(12):
                p = ctx.Process(target=_storm_child, args=(str(ck), 0.05, q1))
                p.start()
                procs.append(p)
            time.sleep(0.20)
        for p in procs:
            p.join(timeout=5.0)
        res1 = [q1.get(timeout=2.0) for _ in procs]
    n_to = sum(1 for r in res1 if r["timed_out"])
    min_ms = min(r["elapsed_ms"] for r in res1)
    max_ms = max(r["elapsed_ms"] for r in res1)
    storm_ok = (n_to == 12) and all(r["err"] == "" for r in res1) and (max_ms < 200.0)

    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "race.npz"
        ck.write_bytes(b"checkpoint-race-data")
        real_sha = _sha256_file(ck)
        meta_p = Path(str(ck) + ".meta.json")
        assert write_sidecar_v206(ck, {"ckpt_version": 1, "ckpt_sha256": real_sha}, allow_create=True)["ok"]
        q2: mp.Queue = ctx.Queue()
        procs2 = [ctx.Process(target=_writer_child, args=(str(ck), real_sha, 25, q2)) for _ in range(8)]
        for p in procs2:
            p.start()
        for p in procs2:
            p.join(timeout=20.0)
        res2 = [q2.get(timeout=2.0) for _ in procs2]
        final_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    corrupt = sum(r["corrupt"] for r in res2)
    errs = sum(len(r["errs"]) for r in res2)
    race_ok = (final_ver == 26 and corrupt == 0 and errs == 0 and retained == 0)

    # 2. 5-boundary SIGKILL hard-crash recovery with real SHA-256 verification
    stages = (
        "before_lock_acquire",
        "after_lock_before_tmp_write",
        "after_tmp_write_before_replace",
        "after_replace_before_unlock",
        "after_unlock_before_return",
    )
    boundaries: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for st in stages:
            d = Path(td) / st
            d.mkdir(parents=True, exist_ok=True)
            ck = d / "idx.npz"
            ck.write_bytes(f"ckpt-{st}".encode("utf-8"))
            real_sha = _sha256_file(ck)
            meta_p = Path(str(ck) + ".meta.json")
            assert write_sidecar_v206(ck, {"ckpt_version": 1, "ckpt_sha256": real_sha}, allow_create=True)["ok"]
            p = ctx.Process(target=_crash_child, args=(str(ck), real_sha, st))
            p.start()
            p.join(timeout=10.0)
            crash_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            rec = write_sidecar_v206(ck, {"ckpt_version": 2, "ckpt_sha256": real_sha}, allow_create=False)
            dup = write_sidecar_v206(ck, {"ckpt_version": 2, "ckpt_sha256": real_sha}, allow_create=False)
            final_v = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            boundaries[st] = {
                "exitcode": p.exitcode,
                "post_crash_version": crash_ver,
                "final_version": final_v,
                "dup_idempotent": bool(dup.get("idempotent_noop")),
                "ok": (p.exitcode == -signal.SIGKILL and crash_ver in (1, 2) and rec["ok"] and dup.get("idempotent_noop") is True and final_v == 2),
            }
    sigkill_ok = all(v["ok"] for v in boundaries.values())

    # 3. Tie-safe FP64 reference vs selective FP64 on real 57,638-doc matrix
    npz = np.load(str(REAL_NPZ))
    D57 = np.ascontiguousarray(npz["D"][:57_638], dtype=np.float32)
    Q_sub = np.ascontiguousarray(npz["Q"][:30], dtype=np.float32)
    rng = random.Random(20612)
    t_v, t_a = [], []
    mm = 0
    for qi in range(Q_sub.shape[0]):
        q = Q_sub[qi]
        order = ["v203", "ts64"]
        rng.shuffle(order)
        out: Dict[str, List[int]] = {}
        for arm in order:
            ts = time.perf_counter()
            if arm == "v203":
                ids, _ = rerank_selective_fp64_v203(D57, q, k=10, tau=1e-5)
                t_v.append((time.perf_counter() - ts) * 1000.0)
            else:
                ids = argpart_fp64_tiesafe_v206(D57, q, k=10)
                t_a.append((time.perf_counter() - ts) * 1000.0)
            out[arm] = ids
        if out["v203"] != out["ts64"]:
            mm += 1
    mv = float(np.median(t_v))
    ma = float(np.median(t_a))
    bench_ok = (mm == 0)

    all_ok = all((storm_ok, race_ok, sigkill_ok, bench_ok))
    payload = {
        "round": "206_phaseB",
        "commit": _git_head(),
        "review_commit": "c5b2c7d",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round206_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "deadline_storm": {"timed_out": f"{n_to}/12", "min_ms": min_ms, "max_ms": max_ms, "ok": bool(storm_ok)},
        "concurrent_advance_verified_sha": {"final_version": final_ver, "corrupt": corrupt, "errors": errs, "retained": retained, "ok": bool(race_ok)},
        "sigkill_5_boundaries": {"boundaries": boundaries, "recovered_count": f"{sum(1 for v in boundaries.values() if v['ok'])}/5", "ok": bool(sigkill_ok)},
        "tiesafe_bench_57638": {"n_queries": 30, "mismatches": mm, "v203_ms": round(mv, 3), "ts64_ms": round(ma, 3), "speedup": round(ma / mv, 2), "ok": bool(bench_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R206B ok={all_ok} storm={n_to}/12 [{min_ms:.2f},{max_ms:.2f}]ms final_v={final_ver} sigkill={payload['sigkill_5_boundaries']['recovered_count']} mm={mm} {mv:.3f}vs{ma:.3f}ms ({ma/mv:.2f}x)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} worker={payload['worker_sha256'][:12]}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
