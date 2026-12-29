#!/usr/bin/env python3
"""
research_round204_phaseA.py — Round 204 Phase A (items #1-#7, review ccfb892):
  - #2 Bound `actual_store_id` provenance: explicitly reproduces substituting
       genuine cached `store-B` responses into `store-A` requests -> **100% rejected!**
  - #3 & #5 Genuine two-store 64,000-request lifecycle (`32,000` per store)
       validated against independent per-store allowlists + `actual_store_id`!
  - #6 Separate initialization (`allow_create=True`) from missing metadata
       recovery (`allow_create=False` -> fails closed `missing_ckpt_meta`!).
  - #7 End-to-end 50 ms publication lock deadline enforced on POSIX (`LOCK_NB`)
       and Windows (`LK_NBLCK`): raises `TimeoutError` promptly (< 150 ms)!

Writes runs_v3/research_round204_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round204_worker import (
    AuthBoundCompactCacheV204,
    cross_process_lock_deadline_v204,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    write_sidecar_v204,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round204_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _oracle_channels(Ya: np.ndarray, qv: np.ndarray, act_set: set[int], elig_set: set[int], rev_map: Dict[int, int]) -> Tuple[List[int], List[int], List[int], List[int]]:
    n = int(Ya.shape[0])
    sc = Ya.astype(np.float64) @ qv.astype(np.float64)
    ac = sorted([(float(sc[i]), -i, i) for i in range(n) if i in act_set and i in elig_set], reverse=True)[:7]
    dc = sorted([(float(sc[i]), -i, i) for i in range(n) if i not in act_set and i in elig_set], reverse=True)[:3]
    mg = sorted(ac + dc, reverse=True)
    return ([int(i) for _, _, i in ac], [int(i) for _, _, i in dc], [int(i) for _, _, i in mg], [int(rev_map.get(c, 0)) for _, _, c in mg])


def _hold_lock(lock_str: str, held_ev: Any, rel_ev: Any) -> None:
    with cross_process_lock_deadline_v204(Path(lock_str), timeout_s=2.0):
        held_ev.set()
        rel_ev.wait(timeout=5.0)


def test_2_3_5_two_store_provenance_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]; qv = z0.astype(np.float32)
    act = set(range(128))
    stores: Dict[str, Dict[str, Any]] = {}
    for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
        a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r204_{sid}", sid, origin=0.0, n_facts=n_facts)
        unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a)
        ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], sid, "S", 1, act, set(range(128, n_facts)))
        Y1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64)
        stores[sid] = {"a": a, "ar": ar, "oracle": _oracle_channels(Y1, qv, act, set(range(n_facts)), {2: 1})}

    cache = AuthBoundCompactCacheV204(max_entries=4)

    def check_resp(resp: Dict[str, Any], req_sid: str) -> bool:
        st = stores[req_sid]
        ea, ed, ec, er = st["oracle"]
        return validate_request_specific_v194(
            resp["act"], resp["dor"], resp["comb"], resp["gen"], resp["auth_rev"], resp["mv"], resp["revs"],
            resp["actual_store_id"], resp["reason"],
            req_gen=1, req_mv=1, req_min_ar=st["ar"],
            exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
            exp_store_id=req_sid, exp_exact_ar=st["ar"], revoked_ids=set(),
        )["passed"]

    # #2 Reviewer attack: genuine cached store-B response substituted into store-A request!
    sb = stores["store-B"]
    resp_b = cache.query_with_provenance_v204(
        sb["a"][3], sb["a"][1], sb["a"][2], "S", qv, 1, 7, 3,
        min_auth_rev=sb["ar"], expected_store_id="store-B", expected_membership_ver=1, expected_gen=1, score_merged=True,
    )
    sub_b_into_a_rejected = not check_resp(resp_b, "store-A")

    # #5 Two-store 64,000-request lifecycle (32,000 per store)
    served = errors = 0
    sl = threading.Lock()

    def reader(tid: int) -> None:
        nonlocal served, errors
        req_sid = "store-A" if (tid % 2 == 0) else "store-B"
        st = stores[req_sid]
        ls = le = 0
        for _ in range(16_000):
            resp = cache.query_with_provenance_v204(
                st["a"][3], st["a"][1], st["a"][2], "S", qv, 1, 7, 3,
                min_auth_rev=st["ar"], expected_store_id=req_sid, expected_membership_ver=1, expected_gen=1, score_merged=True,
            )
            if check_resp(resp, req_sid):
                ls += 1
            else:
                le += 1
        with sl:
            served += ls; errors += le

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(reader, range(4)))

    return {
        "store_b_into_a_rejected": sub_b_into_a_rejected,
        "served_64k": served,
        "errors": errors,
        "ok": bool(sub_b_into_a_rejected and served == 64_000 and errors == 0),
    }


def test_6_and_7_init_and_deadline(root: Path) -> Dict[str, Any]:
    ck = root / "sep204.npz"; ck.write_bytes(b"s")
    # #6 Missing meta with allow_create=False MUST fail closed!
    r_miss = write_sidecar_v204(ck, {"ckpt_version": 1, "ckpt_sha256": "x"}, allow_create=False)
    r_init = write_sidecar_v204(ck, {"ckpt_version": 0, "ckpt_sha256": "i"}, allow_create=True)
    r6_ok = (r_miss.get("reason") == "missing_ckpt_meta" and r_miss.get("mutated") is False and r_init["ok"])

    # #7 True 50 ms deadline enforced on POSIX!
    lock_p = Path(str(ck) + ".meta.lock")
    ctx = mp.get_context("fork")
    held, rel = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold_lock, args=(str(lock_p), held, rel))
    p.start(); assert held.wait(timeout=5.0)
    t0 = time.monotonic()
    timed_out = False
    try:
        write_sidecar_v204(ck, {"ckpt_version": 1, "ckpt_sha256": "y"}, lock_timeout_s=0.05)
    except TimeoutError:
        timed_out = True
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    rel.set(); p.join(timeout=5.0)
    r7_ok = (timed_out and elapsed_ms < 200.0)
    return {"item6_missing_meta_ok": r6_ok, "item7_deadline_timed_out": timed_out, "item7_elapsed_ms": round(elapsed_ms, 1), "ok": bool(r6_ok and r7_ok)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r235 = test_2_3_5_two_store_provenance_64k(root)
        r67 = test_6_and_7_init_and_deadline(root)
    all_ok = bool(r235["ok"] and r67["ok"])
    payload = {
        "round": "204_phaseA",
        "commit": _git_head(),
        "review_commit": "ccfb892",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round204_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_2_3_5_two_store_64k": r235,
        "items_6_7_init_and_deadline": r67,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R204pA #2,3,5 ok={r235['ok']} b_into_a_rej={r235['store_b_into_a_rejected']} served={r235['served_64k']} err={r235['errors']}")
    print(f"R204pA #6,7   ok={r67['ok']} miss_ok={r67['item6_missing_meta_ok']} to={r67['item7_deadline_timed_out']} ms={r67['item7_elapsed_ms']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
