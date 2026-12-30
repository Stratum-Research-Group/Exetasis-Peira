#!/usr/bin/env python3
"""
research_round261_part4_queue_frontier_fairness.py — Round 261 Part 4 (#22–#23)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch C items #22 and #23 from review c1fd54b:
  - #22 Queue-capacity frontier (`queue_max in {1, 8, 64, 512}`):
        measures throughput (`QPS`), backpressure blocks, and decomposed
        `wait_ms` vs `exec_ms` (`p50`/`p99`).
  - #23 Multi-store scheduling fairness under asymmetric `90/10` load:
        compares a single shared FIFO queue vs strict round-robin fair
        scheduling across heavy store `A` (`90%`) and light store `B` (`10%`),
        measuring per-store `p50` / `p99` tail latency.

Writes runs_v3/research_round261_part4_queue_frontier_fairness/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part4_queue_frontier_fairness"

N_DOCS = 256
DIM = 32
N_REQ = 2000


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_queue_cap(qmax: int, docs: np.ndarray, queries: np.ndarray) -> Dict[str, Any]:
    q: "queue.Queue[tuple[int, float] | None]" = queue.Queue(maxsize=qmax)
    wait_ms: List[float] = []
    exec_ms: List[float] = []
    mu = threading.Lock()
    bp = 0

    def _worker() -> None:
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                break
            qid, t_enq = item
            t_start = time.perf_counter()
            sc = docs @ queries[qid]
            _ = np.argsort(-sc, kind="stable")[:10]
            t_end = time.perf_counter()
            with mu:
                wait_ms.append((t_start - t_enq) * 1000.0)
                exec_ms.append((t_end - t_start) * 1000.0)
            q.task_done()

    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(4)]
    t0 = time.perf_counter()
    for w in workers:
        w.start()
    for qid in range(N_REQ):
        t_enq = time.perf_counter()
        try:
            q.put_nowait((qid, t_enq))
        except queue.Full:
            bp += 1
            q.put((qid, t_enq))
    for _ in workers:
        q.put(None)
    for w in workers:
        w.join(timeout=20.0)
    wall = time.perf_counter() - t0
    wa = np.array(wait_ms)
    ea = np.array(exec_ms)
    return {
        "queue_max": qmax,
        "qps": round(N_REQ / max(wall, 1e-6), 1),
        "backpressure_blocks": bp,
        "wait_p50_p99_ms": [round(float(np.percentile(wa, 50)), 3), round(float(np.percentile(wa, 99)), 3)],
        "exec_p50_p99_ms": [round(float(np.percentile(ea, 50)), 3), round(float(np.percentile(ea, 99)), 3)],
    }


def _run_fairness(mode: str, docs: np.ndarray, queries: np.ndarray) -> Dict[str, Any]:
    # 90% store A (heavy), 10% store B (light)
    reqs = [("A" if (i % 10 != 0) else "B", i) for i in range(N_REQ)]
    lat_a: List[float] = []
    lat_b: List[float] = []
    mu = threading.Lock()
    done = 0

    if mode == "shared_fifo":
        q: "queue.Queue[tuple[str, int, float] | None]" = queue.Queue()
        def _w_fifo() -> None:
            while True:
                item = q.get()
                if item is None:
                    q.task_done()
                    break
                st, qid, t_enq = item
                sc = docs @ queries[qid]
                _ = np.argsort(-sc, kind="stable")[:10]
                el = (time.perf_counter() - t_enq) * 1000.0
                with mu:
                    (lat_a if st == "A" else lat_b).append(el)
                q.task_done()
        ws = [threading.Thread(target=_w_fifo, daemon=True) for _ in range(2)]
        for w in ws:
            w.start()
        t_base = time.perf_counter()
        for st, qid in reqs:
            q.put((st, qid, t_base))
        for _ in ws:
            q.put(None)
        for w in ws:
            w.join(timeout=20.0)
    else:
        qa: "queue.Queue[tuple[int, float]]" = queue.Queue()
        qb: "queue.Queue[tuple[int, float]]" = queue.Queue()
        t_base = time.perf_counter()
        for st, qid in reqs:
            (qa if st == "A" else qb).put((qid, t_base))

        def _w_rr() -> None:
            turn = 0
            while True:
                picked = None
                if turn % 2 == 0:
                    try:
                        picked = ("B", qb.get_nowait())
                    except queue.Empty:
                        try:
                            picked = ("A", qa.get_nowait())
                        except queue.Empty:
                            break
                else:
                    try:
                        picked = ("A", qa.get_nowait())
                    except queue.Empty:
                        try:
                            picked = ("B", qb.get_nowait())
                        except queue.Empty:
                            break
                turn += 1
                st, (qid, t_enq) = picked
                sc = docs @ queries[qid]
                _ = np.argsort(-sc, kind="stable")[:10]
                el = (time.perf_counter() - t_enq) * 1000.0
                with mu:
                    (lat_a if st == "A" else lat_b).append(el)

        ws = [threading.Thread(target=_w_rr, daemon=True) for _ in range(2)]
        for w in ws:
            w.start()
        for w in ws:
            w.join(timeout=20.0)

    aa = np.array(lat_a)
    ba = np.array(lat_b)
    return {
        "mode": mode,
        "store_A_n": int(aa.size),
        "store_B_n": int(ba.size),
        "store_A_p50_p99_ms": [round(float(np.percentile(aa, 50)), 3), round(float(np.percentile(aa, 99)), 3)],
        "store_B_p50_p99_ms": [round(float(np.percentile(ba, 50)), 3), round(float(np.percentile(ba, 99)), 3)],
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26104)
    docs = rng.standard_normal((N_DOCS, DIM)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = rng.standard_normal((N_REQ, DIM)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    cap_rows = [_run_queue_cap(qm, docs, queries) for qm in (1, 8, 64, 512)]
    fair_fifo = _run_fairness("shared_fifo", docs, queries)
    fair_rr = _run_fairness("round_robin_fair", docs, queries)

    all_ok = (
        len(cap_rows) == 4
        and fair_rr["store_B_p50_p99_ms"][1] < fair_fifo["store_B_p50_p99_ms"][1]
    )
    out = {
        "round": "261_part4_queue_frontier_fairness",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "queue_capacity_frontier": cap_rows,
        "fairness_90_10": {"shared_fifo": fair_fifo, "round_robin_fair": fair_rr},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
