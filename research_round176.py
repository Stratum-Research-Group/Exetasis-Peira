#!/usr/bin/env python3
"""
research_round176.py — Round 176 Critical investigations #1-#3 from review commit 4faf456:
  - #1 Single-snapshot atomic `7+3` retrieval across the exact `auth_rev 2->3->4`
       split-read fixture (never returns both 0 and 10 together!)
  - #2 Accurate disclosure failure detection backed by independent permission history
       keyed by `(store_id, session_id, auth_rev)`, plus a forced 77-violation injection
       control proving the validator reports exact count 77 and fails!
  - #3 Independent eligible FP32 ranking oracle with all 4 forced fault controls:
       swapped winners, wrong channel ID, duplicate ID, and wrong length (9 and 11).

Writes runs_v3/research_round176/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round176_worker import (
    AuthBoundCompactCacheV176,
    ImmutableIndexStoreV2,
    unified_staged_worker_v176,
    update_eligibility_atomic_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round176"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _indep_oracle_7_3(
    Y_raw: np.ndarray,
    blocked: set[int],
    active_pool: set[int],
    dormant_pool: set[int],
    qv: np.ndarray,
    k_act: int = 7,
    k_dor: int = 3,
) -> Tuple[List[int], List[int], List[int]]:
    def _topk(pool: set[int], k: int) -> List[int]:
        ids = np.array(sorted(i for i in pool if i not in blocked), dtype=np.int64)
        if ids.size == 0:
            return []
        sc = (Y_raw[ids] @ qv).astype(np.float64)
        ord_i = np.lexsort((ids, -sc))[: min(k, int(ids.size))]
        return [int(x) for x in ids[ord_i].tolist()]

    a = _topk(active_pool, k_act)
    d = _topk(dormant_pool, k_dor)
    return a, d, a + d


def _validate_oracle_response(
    act_ids: List[int],
    dor_ids: List[int],
    comb_ids: List[int],
    ref_act: List[int],
    ref_dor: List[int],
    active_pool: set[int],
    dormant_pool: set[int],
) -> List[str]:
    errs: List[str] = []
    if len(comb_ids) != len(ref_act) + len(ref_dor):
        errs.append(f"wrong_length:{len(comb_ids)}!={len(ref_act)+len(ref_dor)}")
    if len(set(comb_ids)) != len(comb_ids):
        errs.append("duplicate_id")
    if any(x not in active_pool for x in act_ids):
        errs.append("wrong_channel_active")
    if any(x not in dormant_pool for x in dor_ids):
        errs.append("wrong_channel_dormant")
    if act_ids != ref_act:
        errs.append("active_order_mismatch")
    if dor_ids != ref_dor:
        errs.append("dormant_order_mismatch")
    if comb_ids != act_ids + dor_ids:
        errs.append("combined_mismatch")
    return errs


def _count_disclosures(
    responses: List[Tuple[str, str, int, List[int]]],
    perm_history: Dict[Tuple[str, str, int], set[int]],
) -> int:
    violations = 0
    for store_id, session_id, auth_rev, ids in responses:
        blocked = perm_history.get((store_id, session_id, auth_rev))
        if blocked is None:
            violations += 1
            continue
        if any(i in blocked for i in ids):
            violations += 1
    return violations


def test_item1_single_snapshot_7_3(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids, X, Y, *_ = _setup_store(root, "s73", "s73-store", origin=0.0, n_facts=16)
    unified_staged_worker_v176(*a, "S", "p1", 0, 1, 0, z0, 0.5 * z0, X, Y, ids)
    cache = AuthBoundCompactCacheV176(max_entries=16)
    act_pool = set(range(0, 10))
    dor_pool = set(range(10, 16))

    # Reproduce exact auth_rev 2 -> 3 -> 4 sequence from round175_split.py
    ar1 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "allow_0")
    ar2 = update_eligibility_atomic_v166(a[1], "S", 10, 0, "revoked", "block_10")
    a2, d2, c2, g2, r2, _, ref2 = cache.query_dual_channel_atomic(
        a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3, min_auth_rev=ar2, expected_store_id="s73-store"
    )
    ar3 = update_eligibility_atomic_v166(a[1], "S", 0, 0, "revoked", "revoke_0")
    a3, d3, c3, g3, r3, _, ref3 = cache.query_dual_channel_atomic(
        a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3, min_auth_rev=ar3, expected_store_id="s73-store"
    )
    ar4 = update_eligibility_atomic_v166(a[1], "S", 10, 1, "eligible", "allow_10")
    a4, d4, c4, g4, r4, _, ref4 = cache.query_dual_channel_atomic(
        a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3, min_auth_rev=ar4, expected_store_id="s73-store"
    )

    never_both = all(
        not (0 in c.tolist() and 10 in c.tolist()) for c in (c2, c3, c4)
    )
    ok = (
        ref2 is None and 0 in c2.tolist() and 10 not in c2.tolist()
        and ref3 is None and 0 not in c3.tolist() and 10 not in c3.tolist()
        and ref4 is None and 0 not in c4.tolist() and 10 in c4.tolist()
        and never_both
    )
    return {
        "rev2_has_0_10": [bool(0 in c2.tolist()), bool(10 in c2.tolist())],
        "rev3_has_0_10": [bool(0 in c3.tolist()), bool(10 in c3.tolist())],
        "rev4_has_0_10": [bool(0 in c4.tolist()), bool(10 in c4.tolist())],
        "never_both_0_and_10": bool(never_both),
        "ok": bool(ok),
    }


def test_item2_disclosure_counter() -> Dict[str, Any]:
    perm_history = {
        ("store-A", "S", 2): {10},
        ("store-A", "S", 3): {0, 10},
        ("store-A", "S", 4): {0},
    }
    clean_resps = [("store-A", "S", 3, [1, 2, 3]) for _ in range(100)]
    clean_count = _count_disclosures(clean_resps, perm_history)

    # Inject EXACTLY 77 prohibited disclosures with plausible revisions
    injected = list(clean_resps) + [("store-A", "S", 3, [0, 1, 2]) for _ in range(77)]
    injected_count = _count_disclosures(injected, perm_history)

    return {
        "clean_violations": clean_count,
        "injected_expected": 77,
        "injected_detected": injected_count,
        "ok": bool(clean_count == 0 and injected_count == 77),
    }


def test_item3_independent_oracle(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    a, ids, X, Y, *_ = _setup_store(root, "orc", "orc-store", origin=0.0, n_facts=16)
    unified_staged_worker_v176(*a, "S", "o1", 0, 1, 0, z0, 0.5 * z0, X, Y, ids)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "allow")
    act_pool = set(range(0, 10))
    dor_pool = set(range(10, 16))

    st = ImmutableIndexStoreV2.load_checkpoint(a[3])
    Y_raw = np.asarray(st._Y, dtype=np.float32)
    ref_a, ref_d, ref_c = _indep_oracle_7_3(Y_raw, set(), act_pool, dor_pool, qv, 7, 3)

    cache = AuthBoundCompactCacheV176(max_entries=8)
    got_a, got_d, got_c, _, _, _, reason = cache.query_dual_channel_atomic(
        a[3], a[1], a[2], "S", qv, act_pool, dor_pool, 7, 3, min_auth_rev=ar, expected_store_id="orc-store"
    )
    ga, gd, gc = got_a.tolist(), got_d.tolist(), got_c.tolist()
    clean_errs = _validate_oracle_response(ga, gd, gc, ref_a, ref_d, act_pool, dor_pool)

    # All 4 forced faults must be rejected!
    swapped_a = [ga[1], ga[0]] + ga[2:]
    fault_swap = len(_validate_oracle_response(swapped_a, gd, swapped_a + gd, ref_a, ref_d, act_pool, dor_pool)) > 0
    wrong_ch_a = [10] + ga[1:]
    fault_channel = len(_validate_oracle_response(wrong_ch_a, gd, wrong_ch_a + gd, ref_a, ref_d, act_pool, dor_pool)) > 0
    dup_a = [ga[0], ga[0]] + ga[2:]
    fault_dup = len(_validate_oracle_response(dup_a, gd, dup_a + gd, ref_a, ref_d, act_pool, dor_pool)) > 0
    fault_len9 = len(_validate_oracle_response(ga[:6], gd, ga[:6] + gd, ref_a, ref_d, act_pool, dor_pool)) > 0
    fault_len11 = len(_validate_oracle_response(ga, gd, gc + [9], ref_a, ref_d, act_pool, dor_pool)) > 0

    return {
        "clean_ok": bool(reason is None and len(clean_errs) == 0),
        "fault_swap_caught": fault_swap,
        "fault_wrong_channel_caught": fault_channel,
        "fault_duplicate_caught": fault_dup,
        "fault_len9_caught": fault_len9,
        "fault_len11_caught": fault_len11,
        "ok": bool(reason is None and len(clean_errs) == 0 and fault_swap and fault_channel and fault_dup and fault_len9 and fault_len11),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        res1 = test_item1_single_snapshot_7_3(root)
        res2 = test_item2_disclosure_counter()
        res3 = test_item3_independent_oracle(root)

    all_ok = bool(res1["ok"] and res2["ok"] and res3["ok"])
    payload = {
        "round": "176",
        "commit": _git_head(),
        "review_commit": "4faf456",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round176_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_single_snapshot_7_3": res1,
        "item2_disclosure_counter": res2,
        "item3_independent_oracle": res3,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R176 #1 atomic_7_3 ok={res1['ok']} never_both={res1['never_both_0_and_10']}")
    print(f"R176 #2 disclosure_counter ok={res2['ok']} clean={res2['clean_violations']} injected={res2['injected_detected']}/77")
    print(f"R176 #3 indep_oracle ok={res3['ok']} swap={res3['fault_swap_caught']} ch={res3['fault_wrong_channel_caught']} dup={res3['fault_duplicate_caught']} len9={res3['fault_len9_caught']} len11={res3['fault_len11_caught']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
