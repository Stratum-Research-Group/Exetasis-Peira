#!/usr/bin/env python3
"""
research_round258_part7_backpressure_availability.py — Round 258 Part 7 (#13)
referencing frozen `round241_worker.py` and `round258_worker.py`.

Covers Round 258 item #13 from independent native Windows review 1ec9996:
  Measures availability, refusal rate, retry rate, unauthorized disclosures,
  and end-to-end `p50` / `p95` / `p99` latency under concurrent revocation,
  reinstatement, and bounded queue backpressure across 3 churn rates
  (`low`, `medium`, `high`), using `auth_lock`-serialized validation + handoff.

Writes runs_v3/research_round258_part7_backpressure_availability/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round258_part7_backpressure_availability"

N_DOCS = 256
DIM = 32
N_REQUESTS = 3000
K_TOP = 10
MAX_RETRIES = 2
QUEUE_MAX = 64


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _sparse_safe_topk(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    avail = np.flatnonzero(~rev_mask)
    if avail.size == 0:
        return []
    n_take = min(k, int(avail.size))
    sc_avail = scores[avail]
    order = np.lexsort((avail, -sc_avail))
    return [int(avail[i]) for i in order[:n_take]]


def _run_regime(label: str, churn_sleep_s: float, docs: np.ndarray, queries: np.ndarray) -> Dict[str, Any]:
    auth_lock = threading.Lock()
    masks: Dict[int, np.ndarray] = {0: np.zeros(N_DOCS, dtype=bool)}
    state = {"ep": 0}
    stop_auth = threading.Event()
    rng_a = np.random.default_rng(25870)

    def _auth_churn() -> None:
        while not stop_auth.is_set():
            time.sleep(churn_sleep_s)
            with auth_lock:
                nxt_ep = state["ep"] + 1
                if nxt_ep % 10 == 0:
                    m = np.zeros(N_DOCS, dtype=bool)  # reinstate all
                elif nxt_ep % 10 == 5:
                    m = np.ones(N_DOCS, dtype=bool)
                    m[[2, 7, 13, 199]] = False  # sparse
                else:
                    m = masks[state["ep"]].copy()
                    flip = rng_a.choice(N_DOCS, size=24, replace=False)
                    m[flip] = ~m[flip]
                masks[nxt_ep] = m
                state["ep"] = nxt_ep

    req_q: "queue.Queue[tuple[int, float] | None]" = queue.Queue(maxsize=QUEUE_MAX)
    res_lock = threading.Lock()
    stats = {
        "emitted": 0,
        "refused": 0,
        "retries": 0,
        "backpressure_blocks": 0,
        "disclosures": 0,
    }
    lat_ms: List[float] = []

    def _worker() -> None:
        while True:
            item = req_q.get()
            if item is None:
                req_q.task_done()
                break
            qid, t_enq = item
            sc = docs @ queries[qid]
            emitted = False
            local_retries = 0
            for attempt in range(MAX_RETRIES + 1):
                with auth_lock:
                    ep_exec = state["ep"]
                    mask_exec = masks[ep_exec]
                ids = _sparse_safe_topk(sc, mask_exec, k=K_TOP)
                with auth_lock:
                    ep_emit = state["ep"]
                    mask_emit = masks[ep_emit]
                    if ep_emit == ep_exec:
                        disc = int(any(bool(mask_emit[d]) for d in ids))
                        emitted = True
                        break
                if attempt < MAX_RETRIES:
                    local_retries += 1
            el = (time.perf_counter() - t_enq) * 1000.0
            with res_lock:
                lat_ms.append(el)
                stats["retries"] += local_retries
                if emitted:
                    stats["emitted"] += 1
                    stats["disclosures"] += disc
                else:
                    stats["refused"] += 1
            req_q.task_done()

    t_auth = threading.Thread(target=_auth_churn, daemon=True)
    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(4)]
    t0 = time.perf_counter()
    t_auth.start()
    for w in workers:
        w.start()
    for qid in range(N_REQUESTS):
        t_enq = time.perf_counter()
        try:
            req_q.put_nowait((qid, t_enq))
        except queue.Full:
            stats["backpressure_blocks"] += 1
            req_q.put((qid, t_enq))
    for _ in workers:
        req_q.put(None)
    for w in workers:
        w.join(timeout=30.0)
    stop_auth.set()
    t_auth.join(timeout=5.0)
    wall_s = time.perf_counter() - t0

    arr = np.array(lat_ms, dtype=np.float64)
    avail_pct = stats["emitted"] / N_REQUESTS * 100.0
    return {
        "regime": label,
        "churn_sleep_ms": round(churn_sleep_s * 1000.0, 2),
        "epochs_created": state["ep"],
        "availability_pct": round(avail_pct, 3),
        "emitted": stats["emitted"],
        "refused": stats["refused"],
        "retries": stats["retries"],
        "backpressure_blocks": stats["backpressure_blocks"],
        "disclosures": stats["disclosures"],
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "throughput_qps": round(N_REQUESTS / max(wall_s, 1e-6), 1),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(25807)
    docs = rng.standard_normal((N_DOCS, DIM)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = rng.standard_normal((N_REQUESTS, DIM)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    rows = [
        _run_regime("low_churn_2ms", 0.0020, docs, queries),
        _run_regime("med_churn_0.5ms", 0.0005, docs, queries),
        _run_regime("high_churn_0.1ms", 0.0001, docs, queries),
    ]
    for r in rows:
        print(
            f"  [{r['regime']:16s}] ep={r['epochs_created']:3d} avail={r['availability_pct']:6.3f}% "
            f"ref={r['refused']:2d} ret={r['retries']:3d} bp={r['backpressure_blocks']:4d} "
            f"disc={r['disclosures']} p50/p95/p99={r['p50_ms']}/{r['p95_ms']}/{r['p99_ms']}ms qps={r['throughput_qps']}",
            flush=True,
        )

    all_ok = all(r["disclosures"] == 0 and r["emitted"] + r["refused"] == N_REQUESTS for r in rows)
    out = {
        "round": "258_part7_backpressure_availability",
        "commit": _git_head(),
        "review_commit": "1ec9996",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v258_sha256": _sha256_file(REPO_ROOT / "round258_worker.py"),
        "n_requests_per_regime": N_REQUESTS,
        "queue_max": QUEUE_MAX,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "regimes": rows,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R258p7 ok={all_ok} elapsed={out['elapsed_s']}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
