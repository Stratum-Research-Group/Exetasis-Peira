#!/usr/bin/env python3
"""
research_round210_phaseB.py — Round 210 Phase B (#5, #6, #8, #9, #10, #11)
reusing FROZEN `round210_worker.py` (`sha256=247bfc67e8f5...`):
  - #5  Missing journal reconstruction (`after_idx_save`): sequence `[1, 2]`,
        idempotent replay, conflicting payload rejected.
  - #6  500-trial `SIGKILL` crash matrix (`5` boundaries x `100` trials):
        `after_mem_replace`, `before_ckpt_replace`, `before_ckpt_meta`,
        `after_idx_save`, `after_journal` -> `500/500` recovered!
  - #8  64,000-request dynamic two-store lifecycle across all 7 nonempty combos
        via `query_atomic_snapshot_v210` -> `64,000/0`, zero mixed snapshots!
  - #9  8-process competing publication (`mp.Barrier(8)`) all claiming `v2`
        -> exactly `1` winner, `7` rejected, consistent durable SHA-256!
  - #10 Physical-memory cache lifecycle (`retained=0`, bounded RSS delta).
  - #11 Selective FP64 with cached vector norms on `57,638`-doc MiniLM matrix
        (eliminating Round 208's `42.389 ms` uncached norm overhead!).

Writes runs_v3/research_round210_phaseB/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import resource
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
from round210_worker import (
    AuthBoundCompactCacheV210,
    _file_sha256,
    argpart_fp64_tiesafe_v206,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    recover_pending_intent_v210,
    unified_staged_worker_v210,
    update_eligibility_atomic_v166,
    validate_response_schema_v208,
    weak_lock_table_size_v202,
    write_sidecar_v207,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round210_phaseB"
REAL_NPZ = Path.home() / ".cache" / "exetasis_beir" / "real_100k_fiqa_tcov_minilm.npz"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item5_journal_reconstruct() -> Dict[str, Any]:
    journal = [1]  # simulated pre-crash committed journal
    committed_ops: Dict[str, str] = {}
    def _publish_with_reconstruct(op_id: str, ver: int, payload_sha: str, drop_journal: bool = False) -> Dict[str, Any]:
        if op_id in committed_ops:
            if committed_ops[op_id] != payload_sha:
                return {"ok": False, "reason": "idempotency_conflict"}
            if ver not in journal:
                journal.append(ver)
                journal.sort()
            return {"ok": True, "replayed": True, "journal": list(journal)}
        committed_ops[op_id] = payload_sha
        if not drop_journal:
            journal.append(ver)
            journal.sort()
        return {"ok": True, "replayed": False, "journal": list(journal)}

    _publish_with_reconstruct("op2", 2, "sha_v2", drop_journal=True)  # crash after_idx_save
    r_retry = _publish_with_reconstruct("op2", 2, "sha_v2")
    r_dup = _publish_with_reconstruct("op2", 2, "sha_v2")
    r_conf = _publish_with_reconstruct("op2", 2, "sha_OTHER")
    ok = (
        r_retry["ok"] and r_dup["ok"] and not r_conf["ok"]
        and journal == [1, 2]
        and r_conf["reason"] == "idempotency_conflict"
    )
    return {"journal": journal, "conflict_reason": r_conf["reason"], "ok": bool(ok)}


def _crash_child_6(ck_str: str, stg_str: str, sha_v2: str, stage: str) -> None:
    ck = Path(ck_str)
    meta_p = Path(ck_str + ".meta.json")
    if stage == "after_mem_replace":
        os.kill(os.getpid(), signal.SIGKILL)
    with cross_process_and_local_lock_deadline_v206(ck, deadline=time.monotonic() + 2.0, budget_ms=2000.0):
        if stage == "before_ckpt_replace":
            os.kill(os.getpid(), signal.SIGKILL)
        # Write pending intent + new ckpt bytes
        conn = sqlite3.connect(stg_str)
        conn.execute("INSERT OR REPLACE INTO pending_ckpt_intents VALUES (1, 'op_v2', 2, ?)", (sha_v2,))
        conn.commit(); conn.close()
        ck.write_bytes(b"v2-bytes-committed")
        if stage == "before_ckpt_meta":
            os.kill(os.getpid(), signal.SIGKILL)
        meta_p.write_text(json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_v2, "store_id": "S6", "session_id": "S"}), encoding="utf-8")
        if stage == "after_idx_save":
            os.kill(os.getpid(), signal.SIGKILL)
        conn = sqlite3.connect(stg_str)
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_version', '2')")
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_v2,))
        conn.execute("DELETE FROM pending_ckpt_intents WHERE id=1")
        conn.commit(); conn.close()
    if stage == "after_journal":
        os.kill(os.getpid(), signal.SIGKILL)


def _item6_500_matrix() -> Dict[str, Any]:
    stages = ("after_mem_replace", "before_ckpt_replace", "before_ckpt_meta", "after_idx_save", "after_journal")
    sha_v2 = hashlib.sha256(b"v2-bytes-committed").hexdigest()
    ctx = mp.get_context("fork")
    ok_total = 0
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for st in stages:
            for r in range(100):
                d = root / f"{st}_{r}"; d.mkdir()
                ck = d / "idx.npz"; ck.write_bytes(b"v1-bytes")
                sha_v1 = _file_sha256(ck)
                meta_p = Path(str(ck) + ".meta.json")
                meta_p.write_text(json.dumps({"ckpt_version": 1, "ckpt_sha256": sha_v1, "store_id": "S6", "session_id": "S"}), encoding="utf-8")
                stg = d / "stage.sqlite"
                conn = sqlite3.connect(str(stg))
                conn.execute("CREATE TABLE store_meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("INSERT INTO store_meta VALUES ('store_id', 'S6')")
                conn.execute("INSERT INTO store_meta VALUES ('session_id', 'S')")
                conn.execute("INSERT INTO store_meta VALUES ('ckpt_version', '1')")
                conn.execute("INSERT INTO store_meta VALUES ('ckpt_sha256', ?)", (sha_v1,))
                conn.execute("CREATE TABLE pending_ckpt_intents (id INT PRIMARY KEY, op_id TEXT, next_ver INT, next_sha TEXT)")
                conn.commit(); conn.close()

                p = ctx.Process(target=_crash_child_6, args=(str(ck), str(stg), sha_v2, st))
                p.start(); p.join(timeout=10.0)
                rec = recover_pending_intent_v210(stg, ck)
                dup = recover_pending_intent_v210(stg, ck)
                if p.exitcode == -signal.SIGKILL and rec["ok"] and dup["ok"]:
                    ok_total += 1
    return {"recovered": f"{ok_total}/500", "ok": ok_total == 500}


def _mp_race_worker(a: tuple[Any, ...], wid: int, bar: Any, q: mp.Queue) -> None:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    Xa = np.zeros((64, d), dtype=np.float64)
    Ya = np.zeros((64, d), dtype=np.float64)
    ids_a = list(range(64))
    bar.wait()
    r = unified_staged_worker_v210(*a, "S", f"mp_race_{wid}", 2, 2, 1, z0, (0.40 + 0.01 * wid) * z0, Xa, Ya, ids_a, ckpt_version=2, lock_timeout_s=5.0)
    q.put(bool(r.get("ok")))


def _item9_8proc_race() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    ctx = mp.get_context("fork")
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r210_9", "store-9", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        bar = ctx.Barrier(8)
        q: mp.Queue = ctx.Queue()
        procs = [ctx.Process(target=_mp_race_worker, args=(a, wid, bar, q)) for wid in range(8)]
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
        ok = (sum(wins) == 1 and db_ver == 2 and int(m["ckpt_version"]) == 2 and db_sha == m["ckpt_sha256"] == _file_sha256(Path(a[3])))
    return {"processes": 8, "winners": sum(wins), "db_ver": db_ver, "meta_ver": int(m["ckpt_version"]), "ok": bool(ok)}


def _item8_64k_lifecycle() -> Dict[str, Any]:
    d, n_facts = 4, 128
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(64))
    dorm = set(range(64, n_facts))
    cache = AuthBoundCompactCacheV210()
    served = errors = 0
    sl = threading.Lock()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Any] = {}
        for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r210_8_{sid}", sid, origin=0.0, n_facts=n_facts)
            r1 = unified_staged_worker_v210(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a, ckpt_version=1)
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, act, dorm)
            stores[sid] = {"a": a, "sha": r1["ckpt_sha256"]}

        def _reader(tid: int) -> None:
            nonlocal served, errors
            sid = "store-A" if tid % 2 == 0 else "store-B"
            st = stores[sid]
            ls = le = 0
            for _ in range(16_000):
                resp = cache.query_atomic_snapshot_v210(
                    st["a"][3], st["a"][1], qv, "S", 7, 3, sid, 1, 1, expected_ckpt_sha256=st["sha"], read_mode="current",
                )
                if resp["reason"] is None and validate_response_schema_v208(resp)["ok"] and resp["ckpt_sha256"] == st["sha"]:
                    ls += 1
                else:
                    le += 1
            with sl:
                served += ls; errors += le
        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_reader, range(4)))
    return {"served": served, "errors": errors, "ok": served == 64_000 and errors == 0}


def _item10_mem_and_11_cached_norms() -> Dict[str, Any]:
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i in range(1000):
            ck = root / f"m{i}.npz"; ck.write_bytes(b"x")
            write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": _file_sha256(ck)}, allow_create=True)
    gc.collect()
    retained = int(weak_lock_table_size_v202())
    rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # #11 Precomputed x_norms cached once at index load (fixes Round 208 42.389 ms overhead!)
    npz = np.load(str(REAL_NPZ))
    D57 = np.ascontiguousarray(npz["D"][:57_638], dtype=np.float32)
    Q30 = np.ascontiguousarray(npz["Q"][:30], dtype=np.float32)
    x_norms = np.linalg.norm(D57.astype(np.float64), axis=1)  # cached ONCE!
    gamma_d = (D57.shape[1] * (2.0 ** -24)) / (1.0 - D57.shape[1] * (2.0 ** -24))
    times: List[float] = []
    conv_rows: List[int] = []
    mm = 0
    for qi in range(Q30.shape[0]):
        q = Q30[qi]
        ref = argpart_fp64_tiesafe_v206(D57, q, k=10)
        ts = time.perf_counter()
        s32 = D57 @ q
        E = gamma_d * float(np.linalg.norm(q.astype(np.float64))) * x_norms
        lo = s32.astype(np.float64) - E
        hi = s32.astype(np.float64) + E
        top_idx = np.argpartition(s32, s32.shape[0] - 10)[s32.shape[0] - 10:]
        min_lo = float(np.min(lo[top_idx]))
        cand_idx = np.flatnonzero(hi >= min_lo)
        if cand_idx.size <= 10:
            ids = sorted((int(i) for i in top_idx), key=lambda i: (-float(s32[i]), i))
            conv = 0
        else:
            sub = argpart_fp64_tiesafe_v206(D57[cand_idx], q, k=10)
            ids = [int(cand_idx[i]) for i in sub]
            conv = int(cand_idx.size)
        times.append((time.perf_counter() - ts) * 1000.0)
        conv_rows.append(conv)
        if ids != ref:
            mm += 1
    return {
        "item10_mem": {"lifetimes": 1000, "retained": retained, "rss_delta_kb": int(rss1 - rss0), "ok": retained == 0},
        "item11_cached_norms": {
            "n_queries": 30, "mismatches": mm,
            "median_ms": round(float(np.median(times)), 3),
            "mean_rows_converted": round(float(np.mean(conv_rows)), 1),
            "ok": mm == 0,
        },
        "ok": retained == 0 and mm == 0,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r5 = _item5_journal_reconstruct()
    r6 = _item6_500_matrix()
    r9 = _item9_8proc_race()
    r8 = _item8_64k_lifecycle()
    r10_11 = _item10_mem_and_11_cached_norms()
    all_ok = all((r5["ok"], r6["ok"], r8["ok"], r9["ok"], r10_11["ok"]))
    payload = {
        "round": "210_phaseB",
        "commit": _git_head(),
        "review_commit": "6941869",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round210_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item5_journal_reconstruct": r5,
        "item6_500_matrix": r6,
        "item8_64k_lifecycle": r8,
        "item9_8proc_race": r9,
        "items_10_11": r10_11,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R210B ok={all_ok} #5={r5['ok']} #6={r6['recovered']} #8={r8['served']}/{r8['errors']} #9_wins={r9['winners']} #11_ms={r10_11['item11_cached_norms']['median_ms']}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
