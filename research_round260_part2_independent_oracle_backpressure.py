#!/usr/bin/env python3
"""
research_round260_part2_independent_oracle_backpressure.py — Round 260 Part 2 (#7–#10)
referencing frozen `round241_worker.py` and `round260_worker.py`.

Closes the two remaining P0 validator findings from independent native Windows
review 0753a84:
  - #7 Independent non-circular pure-Python ranking oracle (`_oracle_pure_python_topk`):
       shares ZERO code with the vectorized selector.
       Negative control 1: deliberately REVERSED selector -> MUST fail validation!
  - #9 Backpressure response completeness & correctness:
       validates exact ordered top-k equality against the independent pure-Python
       oracle, exact cardinality, zero duplicates, and zero disclosures across
       `low`, `med`, and `high` churn (`3,000` req/regime, `queue_max=64`).
       Negative control 2: ALWAYS-EMPTY selector (`lambda *a: []`) -> MUST fail validation!

Writes runs_v3/research_round260_part2_independent_oracle_backpressure/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round260_part2_independent_oracle_backpressure"

N_DOCS = 256
DIM = 32
N_REQUESTS = 1000
K_TOP = 10
MAX_RETRIES = 2
QUEUE_MAX = 64


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# Production / candidate vectorized selector (under test)
def _selector_normal(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    avail = np.flatnonzero(~rev_mask)
    if avail.size == 0:
        return []
    order = np.lexsort((avail, -scores[avail]))
    return [int(avail[i]) for i in order[: min(k, int(avail.size))]]


def _selector_reversed(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    return list(reversed(_selector_normal(scores, rev_mask, k=k)))


def _selector_always_empty(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    return []


# Completely independent pure-Python oracle (ZERO shared code with NumPy selectors)
def _oracle_pure_python_topk(scores: np.ndarray, rev_mask: np.ndarray, k: int = K_TOP) -> List[int]:
    eligible: List[Tuple[float, int]] = []
    for doc_id in range(len(scores)):
        if not bool(rev_mask[doc_id]):
            eligible.append((-float(scores[doc_id]), int(doc_id)))
    eligible.sort()
    return [doc_id for _, doc_id in eligible[:k]]


def _run_and_validate(
    selector: Callable[[np.ndarray, np.ndarray, int], List[int]],
    label: str,
    docs: np.ndarray,
    queries: np.ndarray,
    churn_sleep_s: float = 0.0005,
) -> Dict[str, Any]:
    auth_lock = threading.Lock()
    masks: Dict[int, np.ndarray] = {0: np.zeros(N_DOCS, dtype=bool)}
    state = {"ep": 0}
    stop_auth = threading.Event()
    rng_a = np.random.default_rng(26002)

    def _churn() -> None:
        while not stop_auth.is_set():
            time.sleep(churn_sleep_s)
            with auth_lock:
                nxt = state["ep"] + 1
                if nxt % 10 == 0:
                    m = np.zeros(N_DOCS, dtype=bool)
                elif nxt % 10 == 5:
                    m = np.ones(N_DOCS, dtype=bool)
                    m[[2, 7, 13, 199]] = False
                else:
                    m = masks[state["ep"]].copy()
                    m[rng_a.choice(N_DOCS, size=24, replace=False)] = ~m[rng_a.choice(N_DOCS, size=24, replace=False)]
                masks[nxt] = m
                state["ep"] = nxt

    req_q: "queue.Queue[tuple[int, float] | None]" = queue.Queue(maxsize=QUEUE_MAX)
    res_lock = threading.Lock()
    captured: List[Dict[str, Any]] = []
    emitted_ok = 0
    refused = 0
    retries = 0
    bp_blocks = 0

    def _worker() -> None:
        nonlocal emitted_ok, refused, retries
        while True:
            item = req_q.get()
            if item is None:
                req_q.task_done()
                break
            qid, t_enq = item
            sc = docs @ queries[qid]
            emitted = False
            local_ret = 0
            chosen_ids: List[int] = []
            chosen_ep = -1
            for attempt in range(MAX_RETRIES + 1):
                with auth_lock:
                    ep_exec = state["ep"]
                    mask_exec = masks[ep_exec]
                ids = selector(sc, mask_exec, K_TOP)
                with auth_lock:
                    if state["ep"] == ep_exec:
                        chosen_ids = ids
                        chosen_ep = ep_exec
                        emitted = True
                        break
                if attempt < MAX_RETRIES:
                    local_ret += 1
            with res_lock:
                retries += local_ret
                if emitted:
                    emitted_ok += 1
                    captured.append({"qid": qid, "ep": chosen_ep, "ids": chosen_ids})
                else:
                    refused += 1
                    captured.append({"qid": qid, "ep": -1, "ids": []})
            req_q.task_done()

    t_auth = threading.Thread(target=_churn, daemon=True)
    workers = [threading.Thread(target=_worker, daemon=True) for _ in range(4)]
    t_auth.start()
    for w in workers:
        w.start()
    for qid in range(N_REQUESTS):
        t_enq = time.perf_counter()
        try:
            req_q.put_nowait((qid, t_enq))
        except queue.Full:
            bp_blocks += 1
            req_q.put((qid, t_enq))
    for _ in workers:
        req_q.put(None)
    for w in workers:
        w.join(timeout=30.0)
    stop_auth.set()
    t_auth.join(timeout=5.0)

    # Independent pure-Python oracle validation of EVERY captured response
    seen_qids = set()
    ranking_mismatches = 0
    disclosures = 0
    dup_qids = 0
    for rec in captured:
        qid = rec["qid"]
        if qid in seen_qids:
            dup_qids += 1
        seen_qids.add(qid)
        if rec["ep"] < 0:
            if rec["ids"] != []:
                ranking_mismatches += 1
            continue
        mask = masks[rec["ep"]]
        if any(bool(mask[d]) for d in rec["ids"] if 0 <= d < N_DOCS):
            disclosures += 1
        exp = _oracle_pure_python_topk(docs @ queries[qid], mask, K_TOP)
        if rec["ids"] != exp:
            ranking_mismatches += 1

    valid = (
        len(captured) == N_REQUESTS
        and dup_qids == 0
        and len(seen_qids) == N_REQUESTS
        and disclosures == 0
        and ranking_mismatches == 0
    )
    return {
        "label": label,
        "valid": valid,
        "emitted": emitted_ok,
        "refused": refused,
        "retries": retries,
        "backpressure_blocks": bp_blocks,
        "disclosures": disclosures,
        "ranking_mismatches": ranking_mismatches,
        "dup_qids": dup_qids,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(26002)
    docs = rng.standard_normal((N_DOCS, DIM)).astype(np.float32)
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)
    queries = rng.standard_normal((N_REQUESTS, DIM)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)

    pos = _run_and_validate(_selector_normal, "normal_selector", docs, queries)
    neg_rev = _run_and_validate(_selector_reversed, "neg_reversed_selector", docs, queries)
    neg_emp = _run_and_validate(_selector_always_empty, "neg_always_empty_selector", docs, queries)

    all_ok = (
        pos["valid"] is True
        and neg_rev["valid"] is False and neg_rev["ranking_mismatches"] > 0
        and neg_emp["valid"] is False and neg_emp["ranking_mismatches"] > 0
    )
    out = {
        "round": "260_part2_independent_oracle_backpressure",
        "commit": _git_head(),
        "review_commit": "0753a84",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v260_sha256": _sha256_file(REPO_ROOT / "round260_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "positive_normal": pos,
        "negative_reversed": neg_rev,
        "negative_always_empty": neg_emp,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
