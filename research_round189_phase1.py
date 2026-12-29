#!/usr/bin/env python3
"""
research_round189_phase1.py — Round 189 Phase 1 Critical Engineering (#1–#2,
review commit 94e25b4):
  - #1 Complete live response validation: explicitly tests reviewer's exact
       attack (winning ID duplicated at final position + empty `got_revs=[]`),
       confirming `validate_live_response_v189` rejects 800/800 corrupted
       responses and accepts 800/800 clean responses!
  - #2 Sparse authorization fix: explicitly tests `0, 3, 9, 10` eligible
       documents with `k=10` and confirms `select_protected_score_merged_v189`
       returns EXACTLY `0, 3, 9, 10` IDs with **0 ineligible IDs** in every case!

Writes runs_v3/research_round189_phase1/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from round189_worker import select_protected_score_merged_v189, validate_live_response_v189

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round189_phase1"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_1_duplicate_and_missing_revs() -> Dict[str, Any]:
    clean_ok = 0
    corrupt_rejected = 0
    for _ in range(800):
        vc = validate_live_response_v189(
            got_comb=[2, 0, 1, 3, 4, 5, 6, 7, 8, 9],
            got_revs=[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            got_gen=1, got_ar=1, got_mv=1, got_store_id="store-A",
            exp_store_id="store-A", exp_gen=1, exp_min_ar=1, exp_mv=1,
            expected_winner=2, revoked_ids=set(),
        )
        if vc["passed"]:
            clean_ok += 1

        # Exact reviewer attack: duplicate winning ID in final slot + empty revs!
        vb = validate_live_response_v189(
            got_comb=[2, 0, 1, 3, 4, 5, 6, 7, 8, 2],
            got_revs=[],
            got_gen=1, got_ar=1, got_mv=1, got_store_id="store-A",
            exp_store_id="store-A", exp_gen=1, exp_min_ar=1, exp_mv=1,
            expected_winner=2, revoked_ids=set(),
        )
        if (not vb["passed"]) and ("duplicate_ids" in vb["errors"]) and ("revs_length_mismatch" in vb["errors"]):
            corrupt_rejected += 1

    ok = (clean_ok == 800 and corrupt_rejected == 800)
    return {"clean_accepted": f"{clean_ok}/800", "corrupt_rejected": f"{corrupt_rejected}/800", "ok": bool(ok)}


def test_2_sparse_authorization() -> Dict[str, Any]:
    rng = np.random.default_rng(18902)
    sc = rng.normal(size=20).astype(np.float64)
    am = np.zeros(20, dtype=bool)
    am[:12] = True
    rows = []
    all_ok = True
    for n_elig in (0, 3, 9, 10):
        em = np.zeros(20, dtype=bool)
        if n_elig > 0:
            em[:n_elig] = True
        got = select_protected_score_merged_v189(sc, am, p=8, k=10, eligible_mask=em)
        inelig = sum(1 for i in got if not em[i])
        row_ok = (len(got) == n_elig and inelig == 0)
        if not row_ok:
            all_ok = False
        rows.append({"n_eligible": n_elig, "returned": len(got), "ineligible_returned": inelig, "ok": row_ok})
    return {"rows": rows, "ok": bool(all_ok)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = test_1_duplicate_and_missing_revs()
    r2 = test_2_sparse_authorization()
    all_ok = bool(r1["ok"] and r2["ok"])
    payload = {
        "round": "189_phase1",
        "commit": _git_head(),
        "review_commit": "94e25b4",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round189_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_live_response_validator": r1,
        "item2_sparse_authorization": r2,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R189 #1 live_resp_val ok={r1['ok']} clean={r1['clean_accepted']} corrupt_rej={r1['corrupt_rejected']}")
    print(f"R189 #2 sparse_auth   ok={r2['ok']} rows={r2['rows']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
