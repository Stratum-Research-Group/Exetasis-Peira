#!/usr/bin/env python3
"""
research_round232_phaseA.py — Round 232 Phase A (#1 strict expected scalar metadata)
referencing frozen `round232_worker.py`.
Verifies:
  - Positive control (`gen=1, mv=1, auth_rev=1`) accepted.
  - All malformed expected scalar metadata (`True`, `1.5`, `"1"`, `-1`, `None`)
    rejected cleanly with structured `{"ok": False, "reason": ...}` and NO
    uncaught exceptions for EACH of `expected_gen`, `expected_mv`, `expected_auth_rev`.
  - All 8 prior Round 231 channel/list/type controls rejected.
  - Malformed `expected_store_id`, `expected_ckpt_sha256`, and `revoked_ids` rejected.
  - Runs 60/60 unit tests? Checked separately in shell command.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import round232_worker as w

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round232_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    good_sha = "a" * 64
    base_resp: Dict[str, Any] = {
        "actual_store_id": "s1",
        "inner_store_id": "s1",
        "ckpt_sha256": good_sha,
        "act": [0, 1],
        "dor": [2, 3],
        "comb": [0, 2, 1],
        "gen": 1,
        "auth_rev": 1,
        "mv": 1,
        "revs": [0, 0, 0],
        "reason": None,
    }
    base_args: Dict[str, Any] = dict(
        expected_store_id="s1",
        expected_gen=1,
        expected_mv=1,
        expected_auth_rev=1,
        expected_ckpt_sha256=good_sha,
        expected_act=[0, 1],
        expected_dor=[2, 3],
        expected_comb=[0, 2, 1],
        expected_revs=[0, 0, 0],
        revoked_ids=[],
    )

    pos = w.validate_response_oracle_v232(base_resp, **base_args)
    assert pos == {"ok": True}, f"positive failed: {pos}"

    scalar_results: Dict[str, Dict[str, Any]] = {}
    bad_scalars = [("bool_true", True), ("float_1_5", 1.5), ("str_1", "1"), ("neg_1", -1), ("none", None)]
    for field in ("expected_gen", "expected_mv", "expected_auth_rev"):
        scalar_results[field] = {}
        for label, val in bad_scalars:
            kw = dict(base_args)
            kw[field] = val
            res = w.validate_response_oracle_v232(base_resp, **kw)
            scalar_results[field][label] = res

    prior_controls: Dict[str, Any] = {
        "missing_exp_act": w.validate_response_oracle_v232(base_resp, **{**base_args, "expected_act": None}),  # type: ignore
        "missing_exp_dor": w.validate_response_oracle_v232(base_resp, **{**base_args, "expected_dor": None}),  # type: ignore
        "swapped_channels": w.validate_response_oracle_v232({**base_resp, "act": [2, 3], "dor": [0, 1]}, **base_args),
        "overlap_channels": w.validate_response_oracle_v232({**base_resp, "act": [0, 2], "dor": [2, 3]}, **base_args),
        "float_ids": w.validate_response_oracle_v232({**base_resp, "act": [0.0, 1]}, **base_args),
        "bool_revs": w.validate_response_oracle_v232({**base_resp, "revs": [False, 0, 0]}, **base_args),
        "bad_auth_rev": w.validate_response_oracle_v232({**base_resp, "auth_rev": 999}, **base_args),
        "bad_sha": w.validate_response_oracle_v232({**base_resp, "ckpt_sha256": "b" * 64}, **base_args),
        "empty_exp_store": w.validate_response_oracle_v232(base_resp, **{**base_args, "expected_store_id": ""}),
        "bad_exp_sha": w.validate_response_oracle_v232(base_resp, **{**base_args, "expected_ckpt_sha256": "bad"}),  # type: ignore
        "bad_revoked_ids": w.validate_response_oracle_v232(base_resp, **{**base_args, "revoked_ids": [True]}),  # type: ignore
    }

    scalar_ok = all(
        r.get("ok") is False and isinstance(r.get("reason"), str)
        for fd in scalar_results.values()
        for r in fd.values()
    )
    prior_ok = all(
        r.get("ok") is False and isinstance(r.get("reason"), str)
        for r in prior_controls.values()
    )
    all_ok = bool(pos.get("ok") is True and scalar_ok and prior_ok)
    n_neg = sum(len(fd) for fd in scalar_results.values()) + len(prior_controls)
    n_rej = sum(1 for fd in scalar_results.values() for r in fd.values() if r.get("ok") is False) + sum(
        1 for r in prior_controls.values() if r.get("ok") is False
    )

    payload: Dict[str, Any] = {
        "round": "232_phaseA",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round232_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "positive_control": pos,
        "scalar_expected_controls": scalar_results,
        "prior_and_extra_controls": prior_controls,
        "negative_controls_rejected": f"{n_rej}/{n_neg}",
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R232 PhaseA ok={all_ok} rejected={n_rej}/{n_neg} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
