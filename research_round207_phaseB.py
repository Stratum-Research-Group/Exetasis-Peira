#!/usr/bin/env python3
"""
research_round207_phaseB.py — Round 207 Phase B (review commit e653920):
  Live serving, in-lock SHA-256 concurrency & SIGKILL recovery reusing
  FROZEN round207_worker.py:
    1. LIVE 64,000-request two-store serving (`32,000` per store) using the
       DEFAULT `AuthBoundCompactCacheV207.query_with_provenance_v207` (NO
       `inner_fn` override!), validated against independent per-store oracles.
    2. 8 x 25 concurrent monotonic advance with `write_sidecar_v207` (in-lock
       digest check), confirming `final_version=26`, `corrupt=0`, `errors=0`,
       `retained=0`.
    3. 5-boundary Linux `SIGKILL` hard-crash recovery with `write_sidecar_v207`.

Writes runs_v3/research_round207_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round207_worker import (
    AuthBoundCompactCacheV207,
    _file_sha256,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    weak_lock_table_size_v202,
    write_sidecar_v207,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round207_phaseB"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _oracle_channels(Ya: np.ndarray, qv: np.ndarray, act_set: set[int], elig_set: set[int], rev_map: Dict[int, int]) -> Tuple[List[int], List[int], List[int], List[int]]:
    n = int(Ya.shape[0])
    sc = Ya.astype(np.float64) @ qv.astype(np.float64)
    ac = sorted([(float(sc[i]), -i, i) for i in range(n) if i in act_set and i in elig_set], reverse=True)[:7]
    dc = sorted([(float(sc[i]), -i, i) for i in range(n) if i not in act_set and i in elig_set], reverse=True)[:3]
    mg = sorted(ac + dc, reverse=True)
    return ([int(i) for _, _, i in ac], [int(i) for _, _, i in dc], [int(i) for _, _, i in mg], [int(rev_map.get(c, 0)) for _, _, c in mg])


def _writer_child(ck_str: str, real_sha: str, n_iters: int, q: mp.Queue) -> None:
    ok_w = stale = corrupt = 0
    errs: List[str] = []
    for step in range(1, n_iters + 1):
        ver = 1 + step
        try:
            r = write_sidecar_v207(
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

    # 1. LIVE 64,000-request default 9-tuple serving across 2 stores
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(128))
    dorm = set(range(128, n_facts))
    served = errors = 0
    sl = threading.Lock()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Dict[str, Any]] = {}
        for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r207b_{sid}", sid, origin=0.0, n_facts=n_facts)
            unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a)
            ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, act, dorm)
            Y1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64)
            stores[sid] = {"a": a, "ar": ar, "oracle": _oracle_channels(Y1, qv, act, set(range(n_facts)), {2: 1})}
        cache = AuthBoundCompactCacheV207(max_entries=4)

        def _reader(tid: int) -> None:
            nonlocal served, errors
            req_sid = "store-A" if (tid % 2 == 0) else "store-B"
            st = stores[req_sid]
            ea, ed, ec, er = st["oracle"]
            ls = le = 0
            for _ in range(16_000):
                resp = cache.query_with_provenance_v207(
                    st["a"][3], st["a"][1], st["a"][2], "S", qv, 1, 7, 3,
                    min_auth_rev=st["ar"], expected_store_id=req_sid, expected_membership_ver=1, expected_gen=1,
                    score_merged=True,
                )
                ok_v = validate_request_specific_v194(
                    resp["act"], resp["dor"], resp["comb"], resp["gen"], resp["auth_rev"], resp["mv"], resp["revs"],
                    resp["actual_store_id"], resp["reason"],
                    req_gen=1, req_mv=1, req_min_ar=st["ar"],
                    exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                    exp_store_id=req_sid, exp_exact_ar=st["ar"], revoked_ids=set(),
                )["passed"]
                if ok_v and resp["inner_store_id"] == req_sid and resp["reason"] is None:
                    ls += 1
                else:
                    le += 1
            with sl:
                served += ls; errors += le

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_reader, range(4)))
    live_ok = (served == 64_000 and errors == 0)

    # 2. 8 x 25 concurrent monotonic advance with in-lock SHA-256 verification
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "race207.npz"
        ck.write_bytes(b"checkpoint-race-207")
        real_sha = _file_sha256(ck)
        meta_p = Path(str(ck) + ".meta.json")
        assert write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": real_sha}, allow_create=True)["ok"]
        q2: mp.Queue = ctx.Queue()
        procs = [ctx.Process(target=_writer_child, args=(str(ck), real_sha, 25, q2)) for _ in range(8)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=20.0)
        res2 = [q2.get(timeout=2.0) for _ in procs]
        final_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    corrupt = sum(r["corrupt"] for r in res2)
    errs = sum(len(r["errs"]) for r in res2)
    race_ok = (final_ver == 26 and corrupt == 0 and errs == 0 and retained == 0)

    # 3. 5-boundary Linux SIGKILL hard-crash recovery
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
            dd = Path(td) / st
            dd.mkdir(parents=True, exist_ok=True)
            ck = dd / "idx.npz"
            ck.write_bytes(f"ckpt207-{st}".encode("utf-8"))
            real_sha = _file_sha256(ck)
            meta_p = Path(str(ck) + ".meta.json")
            assert write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": real_sha}, allow_create=True)["ok"]
            p = ctx.Process(target=_crash_child, args=(str(ck), real_sha, st))
            p.start()
            p.join(timeout=10.0)
            crash_ver = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            rec = write_sidecar_v207(ck, {"ckpt_version": 2, "ckpt_sha256": real_sha}, allow_create=False)
            dup = write_sidecar_v207(ck, {"ckpt_version": 2, "ckpt_sha256": real_sha}, allow_create=False)
            final_v = int(json.loads(meta_p.read_text(encoding="utf-8"))["ckpt_version"])
            boundaries[st] = {
                "exitcode": p.exitcode,
                "post_crash_version": crash_ver,
                "final_version": final_v,
                "dup_idempotent": bool(dup.get("idempotent_noop")),
                "ok": (p.exitcode == -signal.SIGKILL and crash_ver in (1, 2) and rec["ok"] and dup.get("idempotent_noop") is True and final_v == 2),
            }
    sigkill_ok = all(v["ok"] for v in boundaries.values())

    all_ok = live_ok and race_ok and sigkill_ok
    payload = {
        "round": "207_phaseB",
        "commit": _git_head(),
        "review_commit": "e653920",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round207_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "live_64k_default_9tuple": {"served": served, "errors": errors, "ok": bool(live_ok)},
        "concurrent_advance_inlock_sha": {"final_version": final_ver, "corrupt": corrupt, "errors": errs, "retained": retained, "ok": bool(race_ok)},
        "sigkill_5_boundaries": {"boundaries": boundaries, "recovered_count": f"{sum(1 for v in boundaries.values() if v['ok'])}/5", "ok": bool(sigkill_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R207B ok={all_ok} live64k={served}/{errors} final_v={final_ver} retained={retained} sigkill={payload['sigkill_5_boundaries']['recovered_count']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
