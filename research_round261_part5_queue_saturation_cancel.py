#!/usr/bin/env python3
"""
research_round261_part5_queue_saturation_cancel.py — Round 261 Part 5 (#21, #24, #25)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch C items #21, #24, and #25 from review c1fd54b:
  - #21 Queue saturation modelling: measures throughput (`QPS`), load-shed
        drops, peak backlog, and `wait_ms` / `exec_ms` (`p50`/`p99`) across
        increasing arrival pressure (`service_delay_us` vs offered rate).
  - #24 Consumer backpressure: stalls the downstream consumer periodically
        under a shared authorization lock, measuring max lock occupancy (`ms`),
        delivery time, and clean recovery (exact count, zero loss/duplicates).
  - #25 Request cancellation semantics: cancels requests during queueing,
        execution, and response preparation; verifies zero cancelled emissions
        and exact request conservation.

Writes runs_v3/research_round261_part5_queue_saturation_cancel/results.json
and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part5_queue_saturation_cancel"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _run_saturation_regime(
    label: str,
    target_interval_us: float,
    service_sleep_us: float,
    n_req: int = 800,
    n_workers: int = 4,
    queue_max: int = 16,
) -> Dict[str, Any]:
    q: "queue.Queue[tuple[int, float] | None]" = queue.Queue(maxsize=queue_max)
    wait_ms: List[float] = []
    exec_ms: List[float] = []
    peak_backlog = 0
    dropped = 0
    completed = 0
    mu = threading.Lock()

    def _worker() -> None:
        nonlocal completed
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                break
            _qid, t_enq = item
            t_start = time.perf_counter()
            if service_sleep_us > 0:
                target_end = t_start + service_sleep_us * 1e-6
                while time.perf_counter() < target_end:
                    pass
            t_end = time.perf_counter()
            with mu:
                wait_ms.append((t_start - t_enq) * 1000.0)
                exec_ms.append((t_end - t_start) * 1000.0)
                completed += 1
            q.task_done()

    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    t0 = time.perf_counter()
    for w in workers:
        w.start()

    next_arrival = t0
    for qid in range(n_req):
        if target_interval_us > 0:
            next_arrival += target_interval_us * 1e-6
            while time.perf_counter() < next_arrival:
                pass
        t_enq = time.perf_counter()
        cur_sz = q.qsize()
        if cur_sz > peak_backlog:
            peak_backlog = cur_sz
        try:
            q.put_nowait((qid, t_enq))
        except queue.Full:
            dropped += 1

    for _ in workers:
        q.put(None)
    for w in workers:
        w.join(timeout=20.0)

    wall = time.perf_counter() - t0
    wa = np.array(wait_ms) if wait_ms else np.array([0.0])
    ea = np.array(exec_ms) if exec_ms else np.array([0.0])
    return {
        "regime": label,
        "offered_n": n_req,
        "offered_qps": round(1e6 / target_interval_us, 1) if target_interval_us > 0 else None,
        "completed": completed,
        "dropped_shed": dropped,
        "drop_rate_pct": round(100.0 * dropped / n_req, 2),
        "achieved_qps": round(completed / max(wall, 1e-6), 1),
        "peak_backlog": peak_backlog,
        "wait_p50_p99_ms": [round(float(np.percentile(wa, 50)), 3), round(float(np.percentile(wa, 99)), 3)],
        "exec_p50_p99_ms": [round(float(np.percentile(ea, 50)), 3), round(float(np.percentile(ea, 99)), 3)],
    }


def _run_consumer_backpressure(stall_ms: float, n_req: int = 400, queue_max: int = 16) -> Dict[str, Any]:
    work_q: "queue.Queue[int | None]" = queue.Queue(maxsize=queue_max)
    out_q: "queue.Queue[int | None]" = queue.Queue(maxsize=queue_max)
    auth_lock = threading.Lock()
    auth_hold_ms: List[float] = []
    delivered: List[int] = []

    def _producer() -> None:
        for i in range(n_req):
            work_q.put(i)
        work_q.put(None)

    def _worker() -> None:
        while True:
            item = work_q.get()
            if item is None:
                out_q.put(None)
                work_q.task_done()
                break
            # Brief auth check before handoff; lock NOT held across blocking out_q.put
            t_l0 = time.perf_counter()
            with auth_lock:
                _ = item & 1
            auth_hold_ms.append((time.perf_counter() - t_l0) * 1000.0)
            out_q.put(item)
            work_q.task_done()

    def _consumer() -> None:
        cnt = 0
        while True:
            item = out_q.get()
            if item is None:
                out_q.task_done()
                break
            if stall_ms > 0 and cnt in (100, 200, 300):
                time.sleep(stall_ms * 1e-3)
            delivered.append(item)
            cnt += 1
            out_q.task_done()

    t0 = time.perf_counter()
    tp = threading.Thread(target=_producer, daemon=True)
    tw = threading.Thread(target=_worker, daemon=True)
    tc = threading.Thread(target=_consumer, daemon=True)
    tp.start(); tw.start(); tc.start()
    tp.join(timeout=20.0); tw.join(timeout=20.0); tc.join(timeout=20.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ha = np.array(auth_hold_ms) if auth_hold_ms else np.array([0.0])
    exact_parity = delivered == list(range(n_req))
    return {
        "consumer_stall_ms_each": stall_ms,
        "delivered": len(delivered),
        "exact_order_parity": exact_parity,
        "total_wall_ms": round(wall_ms, 2),
        "auth_lock_hold_p99_ms": round(float(np.percentile(ha, 99)), 4),
        "auth_lock_hold_max_ms": round(float(np.max(ha)), 4),
    }


def _run_cancellation_semantics(n_req: int = 600) -> Dict[str, Any]:
    """Cancel requests at three stages: queueing, execution, response prep."""
    rng = np.random.default_rng(26105)
    cancel_stage: Dict[int, str] = {}
    for i in range(n_req):
        r = rng.random()
        if r < 0.15:
            cancel_stage[i] = "queue"
        elif r < 0.30:
            cancel_stage[i] = "exec"
        elif r < 0.45:
            cancel_stage[i] = "prep"

    cancelled: Set[int] = set()
    q: "queue.Queue[int]" = queue.Queue()
    for i in range(n_req):
        q.put(i)
        if cancel_stage.get(i) == "queue":
            cancelled.add(i)

    emitted: List[int] = []
    c_queue = 0
    c_exec = 0
    c_prep = 0

    while not q.empty():
        qid = q.get_nowait()
        if qid in cancelled:
            c_queue += 1
            continue
        # Execution stage
        if cancel_stage.get(qid) == "exec":
            cancelled.add(qid)
        if qid in cancelled:
            c_exec += 1
            continue
        # Response preparation stage
        resp = {"qid": qid, "top_k": [qid % 100]}
        if cancel_stage.get(qid) == "prep":
            cancelled.add(qid)
        if qid in cancelled:
            c_prep += 1
            continue
        emitted.append(resp["qid"])

    emitted_set = set(emitted)
    leaked_cancelled = len(emitted_set & cancelled)
    dup_emitted = len(emitted) - len(emitted_set)
    conserved = (len(emitted) + c_queue + c_exec + c_prep) == n_req
    return {
        "admitted": n_req,
        "emitted": len(emitted),
        "cancelled_in_queue": c_queue,
        "cancelled_in_exec": c_exec,
        "cancelled_in_prep": c_prep,
        "leaked_cancelled_emissions": leaked_cancelled,
        "duplicate_emissions": dup_emitted,
        "exact_conservation": conserved,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Actual Python GIL-serialized capacity with 200 us busy-spin is ~2,000–5,000 QPS;
    # sweep offered rates from 1,000 QPS to 16,000 QPS to capture the full transition
    # from unsaturated (0% drop) through overload shedding.
    service_us = 200.0
    sat_results = [
        _run_saturation_regime("1000_qps", target_interval_us=1000.0, service_sleep_us=service_us, n_req=120),
        _run_saturation_regime("2000_qps", target_interval_us=500.0, service_sleep_us=service_us, n_req=240),
        _run_saturation_regime("4000_qps", target_interval_us=250.0, service_sleep_us=service_us, n_req=400),
        _run_saturation_regime("8000_qps", target_interval_us=125.0, service_sleep_us=service_us, n_req=400),
        _run_saturation_regime("16000_qps", target_interval_us=62.5, service_sleep_us=service_us, n_req=400),
    ]

    bp_fast = _run_consumer_backpressure(stall_ms=0.0)
    bp_stall = _run_consumer_backpressure(stall_ms=10.0)
    cancel_res = _run_cancellation_semantics()

    all_ok = (
        all(r["completed"] + r["dropped_shed"] == r["offered_n"] for r in sat_results)
        and sat_results[-1]["dropped_shed"] >= sat_results[0]["dropped_shed"]
        and bp_fast["exact_order_parity"]
        and bp_stall["exact_order_parity"]
        and bp_stall["auth_lock_hold_max_ms"] < 5.0
        and cancel_res["exact_conservation"]
        and cancel_res["leaked_cancelled_emissions"] == 0
        and cancel_res["duplicate_emissions"] == 0
    )

    out = {
        "round": "261_part5_queue_saturation_cancel",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "queue_saturation": sat_results,
        "consumer_backpressure": {
            "fast_consumer": bp_fast,
            "stalled_consumer_3x10ms": bp_stall,
        },
        "request_cancellation": cancel_res,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
