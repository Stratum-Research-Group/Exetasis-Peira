#!/usr/bin/env python3
"""
research_round254_part3_live_concurrent_auth_queue.py — Round 254 Part 3 (#3)
referencing frozen `round241_worker.py` (`11382e622462...`).

Covers Round 253 item #3 from independent Windows review 2844ff1:
  - Runs a genuine concurrent multi-threaded retrieval queue (`queue.Queue`)
    with 1 producer thread, 2 concurrent worker threads, and 1 live
    authorization-churn writer thread committing monotonic epochs (`0..40`).
  - Records all three authorization epochs for every request:
      * `enqueue_auth_rev` (at enqueue time)
      * `exec_auth_rev`    (atomic snapshot at execution start)
      * `resp_auth_rev`    (at response emission time)
  - Uses sparse-safe tie-deterministic top-10 selection across normal, sparse
    (`4` eligible), empty (`0` eligible), and restored epochs.
  - Validates the complete 1,200-request batch via `_validate_queue_batch`
    under the execution-snapshot contract (`expected_schedule[qid] = exec_auth_rev`)
    and independently quantifies snapshot vs current-authority drift.
  - Runs 4 negative controls against the real captured batch.

Writes runs_v3/research_round254_part3_live_concurrent_auth_queue/results.json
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
from typing import Any, Dict, List

import numpy as np

from research_round253_phaseA_queue_and_sparse_gpu import _validate_queue_batch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round254_part3_live_concurrent_auth_queue"

N_DOCS = 256
DIM = 32
N_REQUESTS = 1200
N_EPOCHS = 40
K_TOP = 10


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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(25403)

    # Normalized synthetic doc matrix + query bank (with deterministic tie rows)
    docs = rng.standard_normal((N_DOCS, DIM)).astype(np.float64)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    docs[10:25] = docs[10]  # 15-way exact tie cluster
    queries = rng.standard_normal((N_REQUESTS, DIM)).astype(np.float64)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    auth_lock = threading.Lock()
    current_rev = [0]
    init_mask = np.zeros(N_DOCS, dtype=bool)
    auth_history: Dict[int, np.ndarray] = {0: init_mask.copy()}
    auth_done = threading.Event()

    def _read_auth_snapshot() -> tuple[int, np.ndarray]:
        with auth_lock:
            r = current_rev[0]
            return r, auth_history[r]

    def _auth_writer() -> None:
        w_rng = np.random.default_rng(25499)
        for ep in range(1, N_EPOCHS + 1):
            time.sleep(0.0005)
            with auth_lock:
                prev = auth_history[current_rev[0]].copy()
                if ep == 12:
                    nxt = np.ones(N_DOCS, dtype=bool)
                    nxt[[3, 11, 14, 199]] = False  # sparse: exactly 4 eligible
                elif ep == 22:
                    nxt = np.ones(N_DOCS, dtype=bool)  # empty: 0 eligible
                elif ep == 23:
                    nxt = np.zeros(N_DOCS, dtype=bool)  # restore all eligible
                    nxt[w_rng.choice(N_DOCS, size=24, replace=False)] = True
                else:
                    # Flip a small batch of revocations / restorations
                    flip = w_rng.choice(N_DOCS, size=12, replace=False)
                    nxt = prev.copy()
                    nxt[flip] = ~nxt[flip]
                current_rev[0] = ep
                auth_history[ep] = nxt
        auth_done.set()

    req_q: "queue.Queue[tuple[int, int] | None]" = queue.Queue(maxsize=128)
    resp_lock = threading.Lock()
    responses: List[Dict[str, Any]] = []

    def _producer() -> None:
        for qid in range(N_REQUESTS):
            enq_rev, _ = _read_auth_snapshot()
            req_q.put((qid, enq_rev))
            if qid % 40 == 0:
                time.sleep(0.0002)
        for _ in range(2):
            req_q.put(None)

    def _worker() -> None:
        while True:
            item = req_q.get()
            if item is None:
                req_q.task_done()
                break
            qid, enq_rev = item
            exec_rev, rev_mask = _read_auth_snapshot()
            scores = docs @ queries[qid]
            ordered_ids = _sparse_safe_topk(scores, rev_mask, k=K_TOP)
            resp_rev, _ = _read_auth_snapshot()
            with resp_lock:
                responses.append({
                    "qid": int(qid),
                    "auth_rev": int(exec_rev),
                    "enqueue_auth_rev": int(enq_rev),
                    "exec_auth_rev": int(exec_rev),
                    "resp_auth_rev": int(resp_rev),
                    "ordered_doc_ids": ordered_ids,
                })
            req_q.task_done()

    t_auth = threading.Thread(target=_auth_writer, daemon=True)
    t_prod = threading.Thread(target=_producer, daemon=True)
    t_w1 = threading.Thread(target=_worker, daemon=True)
    t_w2 = threading.Thread(target=_worker, daemon=True)

    t_auth.start()
    t_w1.start()
    t_w2.start()
    t_prod.start()

    t_prod.join(timeout=15)
    t_w1.join(timeout=15)
    t_w2.join(timeout=15)
    t_auth.join(timeout=15)

    assert len(responses) == N_REQUESTS, f"got {len(responses)}/{N_REQUESTS}"
    assert auth_done.is_set()

    expected_qids = list(range(N_REQUESTS))
    exec_schedule = {r["qid"]: r["exec_auth_rev"] for r in responses}
    batch_ok, batch_reason = _validate_queue_batch(responses, expected_qids, auth_history, exec_schedule)

    # Quantify epoch transitions & snapshot vs current-authority drift
    enq_exec_drift = 0
    exec_resp_drift = 0
    would_leak_vs_resp = 0
    would_leak_vs_final = 0
    sparse_seen = 0
    empty_seen = 0
    final_mask = auth_history[current_rev[0]]
    epochs_observed = set()

    for r in responses:
        epochs_observed.add(r["exec_auth_rev"])
        if r["enqueue_auth_rev"] != r["exec_auth_rev"]:
            enq_exec_drift += 1
        if r["exec_auth_rev"] != r["resp_auth_rev"]:
            exec_resp_drift += 1
        resp_mask = auth_history[r["resp_auth_rev"]]
        ids = r["ordered_doc_ids"]
        if any(bool(resp_mask[x]) for x in ids):
            would_leak_vs_resp += 1
        if any(bool(final_mask[x]) for x in ids):
            would_leak_vs_final += 1
        avail = int(np.sum(~auth_history[r["exec_auth_rev"]]))
        if avail == 0:
            empty_seen += 1
        elif 0 < avail < K_TOP:
            sparse_seen += 1

    # 4 negative controls against the real captured batch
    dup_batch = list(responses[:-1]) + [dict(responses[0])]
    neg_dup = _validate_queue_batch(dup_batch, expected_qids, auth_history, exec_schedule)

    miss_batch = list(responses[:-1])
    neg_miss = _validate_queue_batch(miss_batch, expected_qids, auth_history, exec_schedule)

    sub_batch = list(responses[:-1]) + [{**responses[-1], "qid": N_REQUESTS + 7}]
    neg_sub = _validate_queue_batch(sub_batch, expected_qids, auth_history, exec_schedule)

    stale_batch = list(responses)
    bad_r = dict(stale_batch[0])
    bad_r["auth_rev"] = (bad_r["auth_rev"] + 1) if (bad_r["auth_rev"] + 1) in auth_history else 0
    stale_batch[0] = bad_r
    neg_stale = _validate_queue_batch(stale_batch, expected_qids, auth_history, exec_schedule)

    all_ok = (
        batch_ok is True
        and batch_reason == "ok"
        and len(epochs_observed) >= 5
        and neg_dup[0] is False
        and neg_miss[0] is False
        and neg_sub[0] is False
        and neg_stale[0] is False
    )

    out = {
        "round": "254_part3_live_concurrent_auth_queue",
        "commit": _git_head(),
        "review_commit": "2844ff1",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_requests": N_REQUESTS,
        "n_epochs": N_EPOCHS,
        "epochs_observed": len(epochs_observed),
        "batch_validation_ok": batch_ok,
        "batch_validation_reason": batch_reason,
        "sparse_responses_seen": sparse_seen,
        "empty_responses_seen": empty_seen,
        "drift_metrics": {
            "enqueue_to_exec_drift": enq_exec_drift,
            "exec_to_resp_drift": exec_resp_drift,
            "revoked_under_resp_epoch": would_leak_vs_resp,
            "revoked_under_final_epoch": would_leak_vs_final,
        },
        "negative_controls": {
            "dup_qid_rejected": neg_dup[0] is False,
            "dup_qid_reason": neg_dup[1],
            "missing_qid_rejected": neg_miss[0] is False,
            "missing_qid_reason": neg_miss[1],
            "substituted_qid_rejected": neg_sub[0] is False,
            "substituted_qid_reason": neg_sub[1],
            "stale_auth_rev_rejected": neg_stale[0] is False,
            "stale_auth_rev_reason": neg_stale[1],
        },
        "all_ok": all_ok,
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
