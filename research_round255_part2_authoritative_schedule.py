#!/usr/bin/env python3
"""
research_round255_part2_authoritative_schedule.py — Round 255 Part 2 (#9)
referencing frozen `round241_worker.py` (`11382e622462...`).

Closes Round 255 item #9 from independent Windows review 00f3849:
  - Enforces authoritative schedule completeness (`_validate_queue_batch_v255`):
      * `expected_qids` must be a nonempty list of unique non-negative ints.
      * `expected_schedule` must be a nonempty dict whose key set EQUALS
        `set(expected_qids)` with valid non-negative int epochs in `auth_history`.
      * Returned responses must form an exact 1-to-1 bijection with
        `expected_qids` and match each request's scheduled `auth_rev`.
      * Zero duplicate/out-of-range/revoked doc IDs and exact `min(10, elig)`.
  - Verifies 1 positive control + 12 negative controls.

Writes runs_v3/research_round255_part2_authoritative_schedule/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round255_part2_authoritative_schedule"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _validate_queue_batch_v255(
    resps: List[Dict[str, Any]],
    expected_qids: List[int],
    auth_history: Dict[int, np.ndarray],
    expected_schedule: Dict[int, int],
) -> Tuple[bool, str]:
    if not isinstance(expected_qids, list) or len(expected_qids) == 0:
        return False, "empty_or_invalid_expected_qids"
    if any(type(q) is not int or q < 0 for q in expected_qids):
        return False, "invalid_expected_qid_element"
    if len(expected_qids) != len(set(expected_qids)):
        return False, "duplicate_expected_qid"
    if not isinstance(expected_schedule, dict) or len(expected_schedule) == 0:
        return False, "empty_or_invalid_expected_schedule"
    if any(type(k) is not int or k < 0 or type(v) is not int or v < 0 for k, v in expected_schedule.items()):
        return False, "invalid_schedule_entry_type"
    if set(expected_schedule.keys()) != set(expected_qids):
        return False, "schedule_qid_set_mismatch"
    if any(v not in auth_history for v in expected_schedule.values()):
        return False, "unknown_scheduled_auth_rev"
    if not isinstance(resps, list) or len(resps) != len(expected_qids):
        return False, "response_count_mismatch"

    seen: List[int] = []
    for resp in resps:
        if not isinstance(resp, dict):
            return False, "invalid_response_entry"
        qid = resp.get("qid")
        if type(qid) is not int or qid not in expected_schedule:
            return False, "invalid_or_unscheduled_qid"
        arev = resp.get("auth_rev")
        if type(arev) is not int or arev not in auth_history or arev != expected_schedule[qid]:
            return False, "auth_rev_schedule_mismatch"
        ids = resp.get("ordered_doc_ids")
        if not isinstance(ids, list) or any(type(x) is not int or x < 0 for x in ids):
            return False, "invalid_doc_id_list"
        if len(ids) != len(set(ids)):
            return False, "duplicate_doc_id"
        rev_mask = auth_history[arev]
        if any(x >= int(rev_mask.shape[0]) for x in ids):
            return False, "doc_id_out_of_range"
        if any(bool(rev_mask[x]) for x in ids):
            return False, "revoked_disclosure"
        n_avail = int(np.sum(~rev_mask))
        if len(ids) != min(10, n_avail):
            return False, "cardinality_mismatch"
        seen.append(qid)

    if len(seen) != len(set(seen)):
        return False, "duplicate_qid_in_batch"
    if sorted(seen) != sorted(expected_qids):
        return False, "batch_schedule_mismatch"
    return True, "ok"


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    m0 = np.ones(16, dtype=bool)
    m0[:12] = False
    m1 = np.ones(16, dtype=bool)
    m1[:4] = False
    auth_h = {0: m0, 1: m1}

    exp_qids = [0, 1, 2]
    exp_sched = {0: 0, 1: 1, 2: 0}
    resps_ok = [
        {"qid": 0, "auth_rev": 0, "ordered_doc_ids": list(range(10))},
        {"qid": 1, "auth_rev": 1, "ordered_doc_ids": [0, 1, 2, 3]},
        {"qid": 2, "auth_rev": 0, "ordered_doc_ids": list(range(10))},
    ]

    pos = _validate_queue_batch_v255(resps_ok, exp_qids, auth_h, exp_sched)
    negs: Dict[str, Tuple[bool, str]] = {
        "empty_expected_qids": _validate_queue_batch_v255([], [], auth_h, {}),
        "empty_expected_schedule": _validate_queue_batch_v255(resps_ok, exp_qids, auth_h, {}),
        "dup_expected_qid": _validate_queue_batch_v255(resps_ok, [0, 0, 2], auth_h, exp_sched),
        "extra_schedule_key": _validate_queue_batch_v255(resps_ok, exp_qids, auth_h, {0: 0, 1: 1, 2: 0, 3: 0}),
        "missing_schedule_key": _validate_queue_batch_v255(resps_ok, exp_qids, auth_h, {0: 0, 1: 1}),
        "bool_schedule_epoch": _validate_queue_batch_v255(resps_ok, exp_qids, auth_h, {0: True, 1: 1, 2: 0}),  # type: ignore[dict-item]
        "unknown_schedule_epoch": _validate_queue_batch_v255(resps_ok, exp_qids, auth_h, {0: 0, 1: 9, 2: 0}),
        "dup_returned_qid": _validate_queue_batch_v255([resps_ok[0], resps_ok[0], resps_ok[2]], exp_qids, auth_h, exp_sched),
        "missing_returned_qid": _validate_queue_batch_v255(resps_ok[:2], exp_qids, auth_h, exp_sched),
        "substituted_qid": _validate_queue_batch_v255([resps_ok[0], {**resps_ok[1], "qid": 9}, resps_ok[2]], exp_qids, auth_h, exp_sched),
        "wrong_auth_rev": _validate_queue_batch_v255([resps_ok[0], {**resps_ok[1], "auth_rev": 0, "ordered_doc_ids": list(range(10))}, resps_ok[2]], exp_qids, auth_h, exp_sched),
        "revoked_doc_returned": _validate_queue_batch_v255([resps_ok[0], {**resps_ok[1], "ordered_doc_ids": [0, 1, 2, 15]}, resps_ok[2]], exp_qids, auth_h, exp_sched),
    }

    n_rejected = sum(1 for ok, _ in negs.values() if ok is False)
    all_ok = (pos[0] is True) and (n_rejected == len(negs))

    out = {
        "round": "255_part2_authoritative_schedule",
        "commit": _git_head(),
        "review_commit": "00f3849",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v241_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "positive_control": {"ok": pos[0], "reason": pos[1]},
        "negative_controls_total": len(negs),
        "negative_controls_rejected": n_rejected,
        "negative_controls": {k: {"ok": v[0], "reason": v[1]} for k, v in negs.items()},
        "all_ok": all_ok,
    }

    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
