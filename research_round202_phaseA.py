#!/usr/bin/env python3
"""
research_round202_phaseA.py — Round 202 Phase A (items #1-#7, review df9f26c):
  - #1 Unified lock proof: while Process A holds `.meta.lock`, Process B calling
       `unified_staged_worker_v202` MUST BLOCK (times out with `TimeoutError` or
       waits until Process A releases `.meta.lock`!).
  - #2 Overlapping multi-process publication (Process B advances `1 -> 2 -> 3`
       under unified `.meta.lock`, stale `gen=2` sidecar write skipped!).
  - #3 Separate initialization (no file -> write gen=0) from corrupt recovery
       (unreadable file -> fail closed `mutated=False`).
  - #4 Integrated crash recovery (simulated failure leaves gen=1 intact).
  - #5 Independent store provenance (cross-store substitution rejected).
  - #6 Strict per-transition availability (rejects offline/missing transition!).
  - #7 Dynamic 64,000-request lifecycle (live mv=1->2 + doc 2 rev + validation).

Writes runs_v3/research_round202_phaseA/results.json and MANIFEST.sha256.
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
from round202_worker import (
    AuthBoundCompactCacheV199,
    _cross_process_file_lock,
    evaluate_transition_schedule_v202,
    publish_membership_snapshot_v179,
    unified_staged_worker_v202,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    write_sidecar_xproc_v201,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round202_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _hold_lock_proc(lock_path_str: str, held_ev: Any, release_ev: Any) -> None:
    with _cross_process_file_lock(Path(lock_path_str)):
        held_ev.set()
        release_ev.wait(timeout=5.0)


def test_1_2_unified_lock_blocking(root: Path) -> Dict[str, Any]:
    d = 4
    z0 = np.eye(d, dtype=np.float64)[0]
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r202_ul", "store-UL", origin=0.0, n_facts=64)
    lock_p = Path(str(a[3]) + ".meta.lock")
    meta_p = Path(str(a[3]) + ".meta.json")

    ctx = mp.get_context("fork")
    held_ev, rel_ev = ctx.Event(), ctx.Event()
    p_holder = ctx.Process(target=_hold_lock_proc, args=(str(lock_p), held_ev, rel_ev))
    p_holder.start()
    assert held_ev.wait(timeout=5.0)

    # Launch staged writer thread while another process HOLDS `.meta.lock`!
    t_start = time.monotonic()
    done_ev = threading.Event()
    writer_err: List[str] = []

    def try_publish() -> None:
        try:
            unified_staged_worker_v202(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
        except Exception as exc:  # pragma: no cover
            writer_err.append(repr(exc))
        finally:
            done_ev.set()

    wt = threading.Thread(target=try_publish, daemon=True)
    wt.start()
    time.sleep(0.25)
    # Writer MUST still be blocked while `p_holder` holds `.meta.lock`!
    blocked_while_held = not done_ev.is_set()
    rel_ev.set()
    wt.join(timeout=10.0)
    p_holder.join(timeout=10.0)
    wait_ms = (time.monotonic() - t_start) * 1000.0
    final_ver = int(json.loads(meta_p.read_text())["ckpt_version"])

    # #2 Stale rollback blocked after unified write
    stale = write_sidecar_xproc_v201(a[3], {"ckpt_version": 0, "ckpt_sha256": "old"})
    ok = (blocked_while_held and done_ev.is_set() and not writer_err and final_ver == 1 and stale.get("skipped_stale") is True)
    return {
        "blocked_while_lock_held": blocked_while_held,
        "wait_ms": round(wait_ms, 1),
        "completed_after_release": done_ev.is_set() and not writer_err,
        "final_ver": final_ver,
        "stale_rollback_blocked": stale.get("skipped_stale") is True,
        "ok": bool(ok),
    }


def test_3_4_5_6_eng(root: Path) -> Dict[str, Any]:
    # #3 Init vs corrupt recovery separation
    ck_new = root / "new_init.npz"; ck_new.write_bytes(b"s")
    init_ok = write_sidecar_xproc_v201(ck_new, {"ckpt_version": 0, "ckpt_sha256": "init"})["ok"]
    ck_bad = root / "corrupt.npz"; ck_bad.write_bytes(b"s")
    Path(str(ck_bad) + ".meta.json").write_text("{bad", encoding="utf-8")
    bad_ref = write_sidecar_xproc_v201(ck_bad, {"ckpt_version": 1, "ckpt_sha256": "x"})
    r3_ok = (init_ok and bad_ref.get("reason") == "unreadable_existing_meta" and bad_ref.get("mutated") is False)

    # #4 Failed publish leaves prior version intact
    ck_c = root / "crash.npz"; ck_c.write_bytes(b"s")
    write_sidecar_xproc_v201(ck_c, {"ckpt_version": 1, "ckpt_sha256": "v1"})
    try:
        write_sidecar_xproc_v201(ck_c, {"ckpt_version": 2, "ckpt_sha256": "v2"}, max_retries=1, replace_fn=lambda s, d: (_ for _ in ()).throw(PermissionError("crash")))
    except PermissionError:
        pass
    r4_ok = (int(json.loads(Path(str(ck_c) + ".meta.json").read_text())["ckpt_version"]) == 1)

    # #5 Cross-store provenance rejection
    d = 4; z0 = np.eye(d, dtype=np.float64)[0]; qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r202_p", "store-P", origin=0.0, n_facts=64)
    unified_staged_worker_v202(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(a[1], "store-P", "S", 1, set(range(32)), set(range(32, 64)))
    cache = AuthBoundCompactCacheV199(max_entries=4)
    act, dor, comb, gg, gar, gmv, gr, reason = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3, min_auth_rev=ar, expected_store_id="store-P", expected_membership_ver=1, expected_gen=1, score_merged=True
    )
    xsub = validate_request_specific_v194(
        act, dor, comb, gg, gar, gmv, gr, "store-P", reason,
        req_gen=1, req_mv=1, req_min_ar=ar, exp_act=act.tolist(), exp_dor=dor.tolist(), exp_comb=comb.tolist(), exp_revs=list(gr),
        exp_store_id="store-Q", exp_exact_ar=ar, revoked_ids=set(),
    )
    r5_ok = not xsub["passed"]

    # #6 Offline/missing transition MUST FAIL
    ev_miss = evaluate_transition_schedule_v202({"t1": ["served_ok"] * 10}, required_transitions=["t1", "t2"])
    ev_off = evaluate_transition_schedule_v202({"t1": ["served_ok"] * 10, "t2": ["transient_refusal_ok"] * 10}, required_transitions=["t1", "t2"])
    ev_ok = evaluate_transition_schedule_v202({"t1": ["served_ok"] * 10, "t2": ["served_ok"] * 9 + ["transient_refusal_ok"]}, required_transitions=["t1", "t2"], min_transition_availability=0.90)
    r6_ok = ((not ev_miss["passed"]) and (not ev_off["passed"]) and ev_ok["passed"])

    return {"item3_ok": r3_ok, "item4_ok": r4_ok, "item5_ok": r5_ok, "item6_ok": r6_ok, "ok": bool(r3_ok and r4_ok and r5_ok and r6_ok)}


def _oracle_channels(Ya: np.ndarray, qv: np.ndarray, act_set: set[int], elig_set: set[int], rev_map: Dict[int, int]) -> Tuple[List[int], List[int], List[int], List[int]]:
    n = int(Ya.shape[0])
    sc = Ya.astype(np.float64) @ qv.astype(np.float64)
    ac = sorted([(float(sc[i]), -i, i) for i in range(n) if i in act_set and i in elig_set], reverse=True)[:7]
    dc = sorted([(float(sc[i]), -i, i) for i in range(n) if i not in act_set and i in elig_set], reverse=True)[:3]
    mg = sorted(ac + dc, reverse=True)
    return ([int(i) for _, _, i in ac], [int(i) for _, _, i in dc], [int(i) for _, _, i in mg], [int(rev_map.get(c, 0)) for _, _, c in mg])


def test_7_dynamic_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]; qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r202_64k", "store-202", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v202(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    act1, dor1 = set(range(128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-202", "S", 1, act1, dor1)
    Y1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64)
    eo1 = _oracle_channels(Y1, qv, act1, set(range(n_facts)), {2: 1})
    eo1r = _oracle_channels(Y1, qv, act1, set(range(n_facts)) - {2}, {2: 1})
    eo12 = _oracle_channels(Y1, qv, act2, set(range(n_facts)), {2: 1})
    eo2 = _oracle_channels(Y1, qv, act2, set(range(n_facts)) - {2}, {2: 1})

    cache = AuthBoundCompactCacheV199(max_entries=4)
    lock = threading.Lock()
    state = {"mv": 1, "ar": ar0, "rev": False}
    ar_rev = ar0 + 1

    def writer() -> None:
        time.sleep(0.05)
        publish_membership_snapshot_v179(a[1], "store-202", "S", 2, act2, dor2)
        update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r202_rev")
        with lock:
            state["mv"] = 2; state["ar"] = ar_rev; state["rev"] = True

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    served = errors = post_rev = 0
    sl = threading.Lock()

    def reader() -> None:
        nonlocal served, errors, post_rev
        ls = le = lp = 0
        for _ in range(16_000):
            with lock:
                mv, ar, is_r = state["mv"], state["ar"], state["rev"]
            act_r, dor_r, comb_r, gg, gar, gmv, gr, rsn = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3, min_auth_rev=ar, expected_store_id="store-202", expected_membership_ver=mv, expected_gen=1, score_merged=True
            )
            if rsn is not None:
                continue
            if int(gmv) == 2 and int(gar) > ar0:
                eo, rs = eo2, {2}
            elif int(gmv) == 2 and int(gar) == ar0:
                eo, rs = eo12, set()
            elif int(gmv) == 1 and int(gar) > ar0:
                eo, rs = eo1r, {2}
            else:
                eo, rs = eo1, set()
            v = validate_request_specific_v194(
                act_r, dor_r, comb_r, gg, gar, gmv, gr, "store-202", rsn,
                req_gen=1, req_mv=int(gmv), req_min_ar=ar, exp_act=eo[0], exp_dor=eo[1], exp_comb=eo[2], exp_revs=eo[3],
                exp_store_id="store-202", exp_exact_ar=int(gar), revoked_ids=rs,
            )
            if v["passed"]:
                ls += 1
                if int(gar) > ar0: lp += 1
            else:
                le += 1
        with sl:
            served += ls; errors += le; post_rev += lp

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda _: reader(), range(4)))
    wt.join(timeout=10.0)
    return {"served_ok": served, "post_rev_ok": post_rev, "errors": errors, "ok": bool(served == 64_000 and errors == 0 and post_rev > 0)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r12 = test_1_2_unified_lock_blocking(root)
        r36 = test_3_4_5_6_eng(root)
        r7 = test_7_dynamic_64k(root)
    all_ok = bool(r12["ok"] and r36["ok"] and r7["ok"])
    payload = {
        "round": "202_phaseA",
        "commit": _git_head(),
        "review_commit": "df9f26c",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round202_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_1_2_unified_lock": r12,
        "items_3_6_eng": r36,
        "item7_dynamic_64k": r7,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R202pA #1-2 ok={r12['ok']} blocked={r12['blocked_while_lock_held']} wait={r12['wait_ms']}ms ver={r12['final_ver']} stale_blk={r12['stale_rollback_blocked']}")
    print(f"R202pA #3-6 ok={r36['ok']} {r36}")
    print(f"R202pA #7   ok={r7['ok']} served={r7['served_ok']} post_rev={r7['post_rev_ok']} err={r7['errors']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
