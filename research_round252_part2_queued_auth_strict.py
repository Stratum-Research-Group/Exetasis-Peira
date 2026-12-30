#!/usr/bin/env python3
"""
research_round252_part2_queued_auth_strict.py — Round 252 Part 2 (#4–#6)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Strict queued authorization validator closing ALL 4 newly reproduced
  review e295e82 controls:
    1. Known revoked document -> `revoked_disclosure`
    2. Empty response with 12 eligible docs -> `cardinality_mismatch`
    3. 1 result with 4 eligible docs -> `cardinality_mismatch`
    4. Incorrect historical authorization epoch -> `auth_rev_schedule_mismatch`
    5. Out-of-range document ID -> structured `doc_id_out_of_range` (NO IndexError!)
  Also binds every response to an independently scheduled `expected_auth_rev[qid]`
  and validates sparse exact authorized subsets on the 4-doc epoch.

Writes runs_v3/research_round252_part2_queued_auth_strict/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round252_part2_queued_auth_strict"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _validate_queued_resp_v252(
    resp: Dict[str, Any],
    auth_history: Dict[int, np.ndarray],
    expected_schedule: Dict[int, int],
) -> Tuple[bool, str]:
    qid = resp.get("qid")
    if type(qid) is not int or qid not in expected_schedule:
        return False, "invalid_or_unscheduled_qid"
    arev = resp.get("auth_rev")
    if type(arev) is not int or arev not in auth_history:
        return False, "missing_or_invalid_auth_rev"
    if arev != expected_schedule[qid]:
        return False, "auth_rev_schedule_mismatch"
    ids = resp.get("ordered_doc_ids")
    if not isinstance(ids, list) or any(type(x) is not int or x < 0 for x in ids):
        return False, "invalid_doc_id_list"
    if len(ids) != len(set(ids)):
        return False, "duplicate_doc_id"
    rev_mask = auth_history[arev]
    n_docs = int(rev_mask.shape[0])
    # Structured bounds check BEFORE indexing (prevents IndexError!)
    if any(x >= n_docs for x in ids):
        return False, "doc_id_out_of_range"
    if any(bool(rev_mask[x]) for x in ids):
        return False, "revoked_disclosure"
    n_avail = int(np.sum(~rev_mask))
    exp_len = min(10, n_avail)
    if len(ids) != exp_len:
        return False, "cardinality_mismatch"
    if n_avail <= 10:
        exp_set = {int(i) for i in np.flatnonzero(~rev_mask).tolist()}
        if set(ids) != exp_set:
            return False, "sparse_authorized_subset_mismatch"
    return True, "ok"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n = 16
    m12 = np.ones(n, dtype=bool); m12[:12] = False  # 12 eligible docs
    m4 = np.ones(n, dtype=bool); m4[:4] = False    #  4 eligible docs
    m0 = np.ones(n, dtype=bool)                    #  0 eligible docs
    auth_history = {0: m12, 1: m4, 2: m0}
    schedule = {0: 0, 1: 1, 2: 2}

    pos_cases = {
        "pos_12_eligible_returns_10": _validate_queued_resp_v252({"qid": 0, "auth_rev": 0, "ordered_doc_ids": list(range(10))}, auth_history, schedule),
        "pos_4_eligible_returns_exact_4": _validate_queued_resp_v252({"qid": 1, "auth_rev": 1, "ordered_doc_ids": [3, 1, 0, 2]}, auth_history, schedule),
        "pos_0_eligible_returns_empty": _validate_queued_resp_v252({"qid": 2, "auth_rev": 2, "ordered_doc_ids": []}, auth_history, schedule),
    }
    neg_cases = {
        "neg_revoked_doc": _validate_queued_resp_v252({"qid": 0, "auth_rev": 0, "ordered_doc_ids": [15] + list(range(9))}, auth_history, schedule),
        "neg_empty_with_12_eligible": _validate_queued_resp_v252({"qid": 0, "auth_rev": 0, "ordered_doc_ids": []}, auth_history, schedule),
        "neg_one_with_4_eligible": _validate_queued_resp_v252({"qid": 1, "auth_rev": 1, "ordered_doc_ids": [0]}, auth_history, schedule),
        "neg_wrong_historical_epoch": _validate_queued_resp_v252({"qid": 0, "auth_rev": 1, "ordered_doc_ids": [0, 1, 2, 3]}, auth_history, schedule),
        "neg_out_of_range_doc_id": _validate_queued_resp_v252({"qid": 0, "auth_rev": 0, "ordered_doc_ids": [999] + list(range(9))}, auth_history, schedule),
    }

    p_ok = sum(1 for ok, _ in pos_cases.values() if ok)
    n_rej = sum(1 for ok, _ in neg_cases.values() if not ok)
    all_ok = bool(p_ok == len(pos_cases) and n_rej == len(neg_cases))

    payload: Dict[str, Any] = {
        "round": "252_part2_queued_auth_strict",
        "commit": _git_head(),
        "review_commit": "e295e82",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "positives_accepted": f"{p_ok}/{len(pos_cases)}",
        "negatives_rejected": f"{n_rej}/{len(neg_cases)}",
        "positives": {k: {"ok": ok, "reason": r} for k, (ok, r) in pos_cases.items()},
        "negatives": {k: {"ok": ok, "reason": r} for k, (ok, r) in neg_cases.items()},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R252p2 ok={all_ok} pos={p_ok}/{len(pos_cases)} neg_rej={n_rej}/{len(neg_cases)}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
