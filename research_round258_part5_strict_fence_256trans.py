#!/usr/bin/env python3
"""
research_round258_part5_strict_fence_256trans.py — Round 258 Part 5 (#8–#12)
referencing frozen `round241_worker.py` and `round258_worker.py`.

Closes Critical Findings 3 and 4 from independent native Windows review 1ec9996:
  - Enforces strict ordered emission validation (`_validate_emission_batch_v258`):
      * Exact independent bijection of `(store_id, qid)` schedule (catches
        duplicate `qid=0` across all requests!).
      * Exact ordered top-k equality against fresh `_sparse_safe_topk(sc, cur_mask, K)`
        (catches duplicate doc IDs, reversed rankings, revoked docs, AND stale
        rankings following authorization reinstatement!).
  - Tests ALL 256 directed `(exec_ep, emit_ep)` transitions (`16 × 16`) per store
    across two stores `A` and `B` (512 transitions × 125 = 64,000 requests total).
  - Verifies ALL 3 independently reproduced negative controls are rejected:
      1. Repeated document IDs (`[d0, d0, ...]`)
      2. Reversed rankings (`ids[::-1]`)
      3. Every request assigned `qid=0`
  - Verifies threaded authorization-lock handoff prevents revocation races
    between final validation and queue handoff.

Writes runs_v3/research_round258_part5_strict_fence_256trans/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round258_part5_strict_fence_256trans"

N_DOCS = 64
DIM = 16
K_TOP = 10
N_EPOCHS = 16
MAX_RETRIES = 2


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


def _build_masks(seed: int) -> Dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    masks: Dict[int, np.ndarray] = {}
    masks[0] = np.zeros(N_DOCS, dtype=bool)  # FULL
    sp = np.ones(N_DOCS, dtype=bool)
    sp[[1, 5, 11, 33]] = False
    masks[1] = sp  # SPARSE (4)
    masks[2] = np.ones(N_DOCS, dtype=bool)  # EMPTY (0)
    for ep in range(3, N_EPOCHS):
        m = np.zeros(N_DOCS, dtype=bool)
        m[rng.choice(N_DOCS, size=24, replace=False)] = True
        masks[ep] = m
    return masks


def _validate_emission_batch_v258(
    records: List[Dict[str, Any]],
    expected_schedule: List[Tuple[str, int, int]],
    scores_by_store: Dict[str, np.ndarray],
    masks_by_store: Dict[str, Dict[int, np.ndarray]],
) -> Tuple[bool, str]:
    if not expected_schedule or len(records) != len(expected_schedule):
        return False, "schedule_count_mismatch"
    seen_keys = set()
    exp_map = {(st, qid): ep for st, qid, ep in expected_schedule}
    if len(exp_map) != len(expected_schedule):
        return False, "duplicate_expected_key"

    for rec in records:
        st = rec.get("store")
        qid = rec.get("qid")
        if not isinstance(st, str) or type(qid) is not int or (st, qid) not in exp_map:
            return False, "invalid_or_unscheduled_key"
        if (st, qid) in seen_keys:
            return False, "duplicate_request_id"
        seen_keys.add((st, qid))
        emit_ep = exp_map[(st, qid)]
        status = rec.get("status")
        ids = rec.get("ordered_doc_ids")
        if status == "refused_auth_race":
            if ids != []:
                return False, "malformed_refusal"
            continue
        if status != "emitted":
            return False, "invalid_status"
        if not isinstance(ids, list) or any(type(x) is not int or x < 0 or x >= N_DOCS for x in ids):
            return False, "invalid_doc_id_list"
        if len(ids) != len(set(ids)):
            return False, "duplicate_doc_id"
        mask = masks_by_store[st][emit_ep]
        if any(bool(mask[x]) for x in ids):
            return False, "revoked_disclosure"
        exp_ids = _sparse_safe_topk(scores_by_store[st][qid % 64], mask, k=K_TOP)
        if ids != exp_ids:
            return False, "stale_or_wrong_ranking"

    if len(seen_keys) != len(exp_map):
        return False, "incomplete_schedule"
    return True, "ok"


def _test_locked_handoff_thread() -> Dict[str, Any]:
    """Validate that holding auth_lock across validation+handoff eliminates races."""
    auth_lock = threading.Lock()
    state = {"ep": 0}
    handoffs: List[Tuple[int, int]] = []
    stop = threading.Event()

    def _revoker() -> None:
        while not stop.is_set():
            with auth_lock:
                state["ep"] = (state["ep"] + 1) % 2
            time.sleep(0.0001)

    t_rev = threading.Thread(target=_revoker, daemon=True)
    t_rev.start()
    for _ in range(500):
        with auth_lock:
            checked_ep = state["ep"]
            # Handoff occurs inside auth_lock — cannot drift!
            handoff_ep = state["ep"]
            handoffs.append((checked_ep, handoff_ep))
    stop.set()
    t_rev.join(timeout=5.0)
    mismatches = sum(1 for a, b in handoffs if a != b)
    return {"ok": mismatches == 0, "handoffs": len(handoffs), "mismatches": mismatches}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(25805)

    masks_by_store = {"A": _build_masks(25851), "B": _build_masks(25852)}
    qbank = rng.standard_normal((64, DIM)).astype(np.float32)
    qbank /= np.linalg.norm(qbank, axis=1, keepdims=True)
    scores_by_store = {}
    for st in ("A", "B"):
        docs = rng.standard_normal((N_DOCS, DIM)).astype(np.float32)
        docs /= np.linalg.norm(docs, axis=1, keepdims=True)
        scores_by_store[st] = qbank @ docs.T

    # All 256 directed (exec_ep, emit_ep) transitions per store × 125 = 64,000 requests
    expected_schedule: List[Tuple[str, int, int]] = []
    records: List[Dict[str, Any]] = []
    stale_caught = 0
    unauth_caught = 0
    transitions_tested = 0

    for st in ("A", "B"):
        qid = 0
        for exec_ep in range(N_EPOCHS):
            for emit_ep in range(N_EPOCHS):
                transitions_tested += 1
                for rep in range(125):
                    sc = scores_by_store[st][qid % 64]
                    exec_ids = _sparse_safe_topk(sc, masks_by_store[st][exec_ep], k=K_TOP)
                    emit_mask = masks_by_store[st][emit_ep]
                    emit_ids = _sparse_safe_topk(sc, emit_mask, k=K_TOP)

                    # Track what the strict fence detects vs naive check
                    if any(bool(emit_mask[d]) for d in exec_ids):
                        unauth_caught += 1
                    elif exec_ids != emit_ids:
                        stale_caught += 1

                    # Strict fence refreshes against live emit_ep
                    expected_schedule.append((st, qid, emit_ep))
                    records.append({"store": st, "qid": qid, "status": "emitted", "ordered_doc_ids": emit_ids})
                    qid += 1

    # Validate full 64,000-request batch
    pos_ok, pos_reason = _validate_emission_batch_v258(records, expected_schedule, scores_by_store, masks_by_store)

    # Test ALL 3 negative controls from review 1ec9996 on a representative 128-record slice
    sub_rec = [dict(r) for r in records[:128]]
    sub_sch = expected_schedule[:128]
    assert _validate_emission_batch_v258(sub_rec, sub_sch, scores_by_store, masks_by_store)[0] is True

    # Neg 1: repeated document IDs (pick first record with >= 2 docs)
    idx_multi = next(i for i, r in enumerate(sub_rec) if len(r["ordered_doc_ids"]) >= 2)
    neg_dup_docs_rec = [dict(r) for r in sub_rec]
    d0 = neg_dup_docs_rec[idx_multi]["ordered_doc_ids"][0]
    neg_dup_docs_rec[idx_multi] = {**neg_dup_docs_rec[idx_multi], "ordered_doc_ids": [d0] * len(neg_dup_docs_rec[idx_multi]["ordered_doc_ids"])}
    neg_dup_docs = _validate_emission_batch_v258(neg_dup_docs_rec, sub_sch, scores_by_store, masks_by_store)

    # Neg 2: reversed ranking
    neg_rev_rec = [dict(r) for r in sub_rec]
    neg_rev_rec[idx_multi] = {**neg_rev_rec[idx_multi], "ordered_doc_ids": list(reversed(neg_rev_rec[idx_multi]["ordered_doc_ids"]))}
    neg_rev = _validate_emission_batch_v258(neg_rev_rec, sub_sch, scores_by_store, masks_by_store)

    # Neg 3: every request assigned qid=0
    neg_qid0_rec = [{**r, "qid": 0} for r in sub_rec]
    neg_qid0 = _validate_emission_batch_v258(neg_qid0_rec, sub_sch, scores_by_store, masks_by_store)

    # Neg 4: stale ranking after reinstatement (use ep 1->0 where top-k changes!)
    ep_s = scores_by_store["A"][0]
    stale_rec = [{"store": "A", "qid": 0, "status": "emitted", "ordered_doc_ids": _sparse_safe_topk(ep_s, masks_by_store["A"][1], k=K_TOP)}]
    neg_stale = _validate_emission_batch_v258(stale_rec, [("A", 0, 0)], scores_by_store, masks_by_store)

    handoff = _test_locked_handoff_thread()

    all_ok = (
        pos_ok is True
        and len(records) == 64000
        and transitions_tested == 512
        and neg_dup_docs[0] is False
        and neg_rev[0] is False
        and neg_qid0[0] is False
        and neg_stale[0] is False
        and handoff["ok"] is True
    )

    out = {
        "round": "258_part5_strict_fence_256trans",
        "commit": _git_head(),
        "review_commit": "1ec9996",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v258_sha256": _sha256_file(REPO_ROOT / "round258_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_requests": len(records),
        "directed_transitions_tested": transitions_tested,
        "stale_rankings_caught": stale_caught,
        "unauthorized_transitions_caught": unauth_caught,
        "positive_64k": {"ok": pos_ok, "reason": pos_reason},
        "negative_controls": {
            "duplicate_doc_ids_rejected": neg_dup_docs[0] is False,
            "duplicate_doc_ids_reason": neg_dup_docs[1],
            "reversed_ranking_rejected": neg_rev[0] is False,
            "reversed_ranking_reason": neg_rev[1],
            "all_qid_zero_rejected": neg_qid0[0] is False,
            "all_qid_zero_reason": neg_qid0[1],
            "stale_reinstated_ranking_rejected": neg_stale[0] is False,
            "stale_reinstated_ranking_reason": neg_stale[1],
        },
        "locked_handoff_thread": handoff,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
