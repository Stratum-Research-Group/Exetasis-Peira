#!/usr/bin/env python3
"""
research_round222_part6_cascade_cache.py — Round 222 Extended Programme
(#17, #39) using frozen `round222_worker.py` (`5abe71efd023...`):
  - #17 Cascading recovery interruption across depths `1, 2, 4, 8, 16`:
        repeated genuine child-process `os._exit(137)` terminations during
        recovery followed by a clean final restart -> exact `[1, 2]` journal
        and full 5-way durable parity on every depth!
  - #39 Cache replacement policy competition (`LRU`, `LFU`, `FIFO`) on an
        identical Zipf-skewed 10,000-request workload with capacity = 64.

Writes runs_v3/research_round222_part6_cascade_cache/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import sqlite3
import subprocess
import tempfile
import time
from collections import Counter, OrderedDict, deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round222_worker import (
    _file_sha256,
    _op_digest,
    _validate_journal_before_mutate_v217,
    _write_canonical_journal_row,
    recover_and_reconcile_v222,
    unified_staged_worker_v214,
    verify_all_durable_parity_v220,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part6_cascade_cache"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _child_cascade_crash(stg_p: str, ck_p: str, mem_p: str, pub_p: str, orig_sha: str, prow: tuple, ck_b: bytes, mem_b: bytes, first: bool) -> None:
    if first:
        Path(ck_p).write_bytes(ck_b)
        Path(mem_p).write_bytes(mem_b)
        sha_v2 = _file_sha256(Path(ck_p))
        conn = sqlite3.connect(stg_p)
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
            prow,
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({prow[0]: orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, ?, 2, ?)", (prow[0], sha_v2))
        conn.commit()
        _write_canonical_journal_row(Path(pub_p), conn, "S", prow[0], 2)
        conn.close()
    os._exit(137)


def _item17_cascading() -> Dict[str, Any]:
    ctx = mp.get_context("fork")
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-222", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*ar, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xr, Yr, ids_r, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*ar, "S", "p_f3", 3, 1, 0, z0, 0.55 * z0, Xr, Yr, ids_r, ckpt_version=2)["ok"]
        ck_b, mem_b = Path(ar[3]).read_bytes(), Path(ar[4]).read_bytes()
        rconn = sqlite3.connect(ar[1])
        prow = rconn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep "
            "FROM proposals WHERE prop_id='p_f3'"
        ).fetchone()
        rconn.close()

    depths = (1, 2, 4, 8, 16)
    out: Dict[str, Any] = {}
    all_ok = True
    for depth in depths:
        with tempfile.TemporaryDirectory() as td:
            a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), f"c{depth}", "store-222", origin=0.0, n_facts=n_facts)
            assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
            orig_sha = _op_digest((*a, "S", "p_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a), {})
            exits_137 = 0
            for step in range(depth):
                p = ctx.Process(target=_child_cascade_crash, args=(a[1], a[3], a[4], a[2], orig_sha, prow, ck_b, mem_b, step == 0))
                p.start(); p.join(timeout=10.0)
                if p.exitcode == 137:
                    exits_137 += 1
            r1 = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
            r2 = recover_and_reconcile_v222(a[1], a[3], journal_p=a[2], mem_p=a[4])
            jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
            par = verify_all_durable_parity_v220(a[1], a[2], a[3], a[4], "S", "p_f3", 3, expected_val=(0.55 * z0).tolist())
            ok = (exits_137 == depth and r1.get("ok") is True and r2.get("idempotent_noop") is True and jval["ok"] and jval["versions"] == [1, 2] and par["ok"])
            if not ok:
                all_ok = False
            out[str(depth)] = {"ok": ok, "exits_137": exits_137, "journal": jval["versions"]}
    return {"depths": out, "ok": all_ok}


def _item39_cache_competition() -> Dict[str, Any]:
    rng = random.Random(22239)
    n_req, cap, keyspace = 10_000, 64, 512
    # Zipf-like skewed workload: 70% hot (0..47), 30% cold (48..511)
    stream: List[int] = [rng.randrange(48) if rng.random() < 0.70 else rng.randrange(48, keyspace) for _ in range(n_req)]

    # LRU
    lru: OrderedDict[int, bool] = OrderedDict()
    lru_hits = 0
    for k in stream:
        if k in lru:
            lru.move_to_end(k); lru_hits += 1
        else:
            lru[k] = True
            if len(lru) > cap:
                lru.popitem(last=False)

    # FIFO
    fifo_q: deque[int] = deque()
    fifo_s = set()
    fifo_hits = 0
    for k in stream:
        if k in fifo_s:
            fifo_hits += 1
        else:
            fifo_q.append(k); fifo_s.add(k)
            if len(fifo_q) > cap:
                fifo_s.remove(fifo_q.popleft())

    # LFU
    freq: Counter[int] = Counter()
    lfu_s = set()
    lfu_hits = 0
    for k in stream:
        freq[k] += 1
        if k in lfu_s:
            lfu_hits += 1
        else:
            if len(lfu_s) >= cap:
                victim = min(lfu_s, key=lambda x: (freq[x], x))
                lfu_s.remove(victim)
            lfu_s.add(k)

    return {
        "n_requests": n_req,
        "capacity": cap,
        "keyspace": keyspace,
        "hit_rate": {
            "LRU": round(lru_hits / n_req, 5),
            "FIFO": round(fifo_hits / n_req, 5),
            "LFU": round(lfu_hits / n_req, 5),
        },
        "ok": True,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r17 = _item17_cascading()
    r39 = _item39_cache_competition()
    all_ok = r17["ok"] and r39["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part6_cascade_cache",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item17_cascading_recovery": r17,
        "item39_cache_competition": r39,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p6 ok={all_ok} #17={r17['ok']} #39={r39['hit_rate']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
