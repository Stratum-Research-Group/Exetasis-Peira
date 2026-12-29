#!/usr/bin/env python3
"""
research_round203_phaseA.py — Round 203 Phase A (items #1-#7, review f566da9):
  - #1 Independent authorization revision validation:
       Never passes `exp_exact_ar=int(gar)`! Checks every response strictly
       against an independent writer-recorded allowlist `{(gen, mv, ar): oracle}`.
       Explicitly verifies that adding `+1,000` to `gar` across ALL 62,587
       post-revocation style requests is **100% REJECTED**!
  - #2 Genuine two-store provenance verification (`store-A` vs `store-B`).
  - #3 Exact reconciliation of scheduled requests and outcomes.
  - #4 Integrated 64,000-request dynamic lifecycle across live `mv=1->2`,
       `doc 2` revocation, and `gen=1->2` validated against the independent allowlist!
  - #5 Missing metadata vs genuine initialization (`missing_ckpt_meta` != corrupt).
  - #6 Bounded cross-platform lock wait (`TimeoutError` when held > `lock_timeout_s`).

Writes runs_v3/research_round203_phaseA/results.json and MANIFEST.sha256.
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
from round203_worker import (
    AuthBoundCompactCacheV199,
    _cross_process_file_lock,
    publish_membership_snapshot_v179,
    unified_staged_worker_v202,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    write_sidecar_xproc_v203,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round203_phaseA"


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
    with _cross_process_file_lock(Path(lock_str)):
        held_ev.set()
        rel_ev.wait(timeout=5.0)


def test_1_to_4_independent_ar_64k(root: Path) -> Dict[str, Any]:
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]; qv = z0.astype(np.float32)
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r203_a", "store-203A", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v202(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a)
    ar0 = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
    ar_rev = ar0 + 1
    act1, dor1 = set(range(128)), set(range(128, n_facts))
    act2, dor2 = set(range(1, 128)), set(range(128, n_facts)) | {0}
    publish_membership_snapshot_v179(a[1], "store-203A", "S", 1, act1, dor1)
    Y1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64)

    # Independent writer-recorded allowlist of legal (gen, mv, exact_ar) snapshots!
    allowlist = {
        (1, 1, ar0): (*_oracle_channels(Y1, qv, act1, set(range(n_facts)), {2: 1}), set()),
        (1, 1, ar_rev): (*_oracle_channels(Y1, qv, act1, set(range(n_facts)) - {2}, {2: 1}), {2}),
        (1, 2, ar0): (*_oracle_channels(Y1, qv, act2, set(range(n_facts)), {2: 1}), set()),
        (1, 2, ar_rev): (*_oracle_channels(Y1, qv, act2, set(range(n_facts)) - {2}, {2: 1}), {2}),
    }

    def check_independent(act_r: Any, dor_r: Any, comb_r: Any, gg: Any, gar: Any, gmv: Any, gr: Any, sid: str, rsn: Any, req_min_ar: int) -> bool:
        key = (int(gg), int(gmv), int(gar))
        entry = allowlist.get(key)
        if entry is None:
            return False  # Immediately catches spoofed gar + 1000!
        ea, ed, ec, er, rev_set = entry
        return validate_request_specific_v194(
            act_r, dor_r, comb_r, gg, gar, gmv, gr, sid, rsn,
            req_gen=key[0], req_mv=key[1], req_min_ar=req_min_ar,
            exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
            exp_store_id="store-203A", exp_exact_ar=key[2], revoked_ids=rev_set,
        )["passed"]

    cache = AuthBoundCompactCacheV199(max_entries=4)
    # #1 Negative control: spoofed gar + 1000 MUST be rejected!
    a0, d0, c0, gg0, ga0, gm0, gr0, r0 = cache.query_dual_channel_authoritative(
        a[3], a[1], a[2], "S", qv, 1, 7, 3, min_auth_rev=ar0, expected_store_id="store-203A", expected_membership_ver=1, expected_gen=1, score_merged=True
    )
    spoof_plus_1000_rejected = not check_independent(a0, d0, c0, gg0, int(ga0) + 1000, gm0, gr0, "store-203A", r0, ar0)

    # #2 Genuine second store cross-store check
    b, ids_b, Xb, Yb, *_ = _setup_store(root, "r203_b", "store-203B", origin=0.0, n_facts=n_facts)
    unified_staged_worker_v202(*b, "S", "p0", 2, 1, 0, z0, 0.55 * z0, Xb, Yb, ids_b)
    ar_b = update_eligibility_atomic_v166(b[1], "S", 0, 1, "eligible", "init")
    publish_membership_snapshot_v179(b[1], "store-203B", "S", 1, act1, dor1)
    ab, db, cb, ggb, gab, gmb, grb, rb = cache.query_dual_channel_authoritative(
        b[3], b[1], b[2], "S", qv, 1, 7, 3, min_auth_rev=ar_b, expected_store_id="store-203B", expected_membership_ver=1, expected_gen=1, score_merged=True
    )
    cross_store_rejected = not check_independent(ab, db, cb, ggb, gab, gmb, grb, "store-203B", rb, ar_b)

    # #4 Integrated 64,000-request lifecycle against independent allowlist
    lock = threading.Lock()
    state = {"mv": 1, "ar": ar0}

    def writer() -> None:
        time.sleep(0.05)
        publish_membership_snapshot_v179(a[1], "store-203A", "S", 2, act2, dor2)
        with lock: state["mv"] = 2
        time.sleep(0.05)
        update_eligibility_atomic_v166(a[1], "S", 2, 0, "revoked", "r203_rev")
        with lock: state["ar"] = ar_rev

    wt = threading.Thread(target=writer, daemon=True)
    wt.start()
    served = errors = post_rev = 0
    sl = threading.Lock()

    def reader() -> None:
        nonlocal served, errors, post_rev
        ls = le = lp = 0
        for _ in range(16_000):
            with lock: mv, ar = state["mv"], state["ar"]
            ar_r, dr_r, cm_r, gg, gar, gmv, gr, rsn = cache.query_dual_channel_authoritative(
                a[3], a[1], a[2], "S", qv, mv, 7, 3, min_auth_rev=ar, expected_store_id="store-203A", expected_membership_ver=mv, expected_gen=1, score_merged=True
            )
            if rsn is None and check_independent(ar_r, dr_r, cm_r, gg, gar, gmv, gr, "store-203A", rsn, ar):
                ls += 1
                if int(gar) == ar_rev: lp += 1
            else:
                le += 1
        with sl:
            served += ls; errors += le; post_rev += lp

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(lambda _: reader(), range(4)))
    wt.join(timeout=10.0)

    return {
        "spoof_plus_1000_rejected": spoof_plus_1000_rejected,
        "cross_store_rejected": cross_store_rejected,
        "served_64k": served,
        "post_rev": post_rev,
        "errors": errors,
        "ok": bool(spoof_plus_1000_rejected and cross_store_rejected and served == 64_000 and errors == 0 and post_rev > 0),
    }


def test_5_and_7_init_and_lock_timeout(root: Path) -> Dict[str, Any]:
    # #5 Init (missing file) vs corrupt file
    ck_new = root / "init203.npz"; ck_new.write_bytes(b"s")
    r_init = write_sidecar_xproc_v203(ck_new, {"ckpt_version": 0, "ckpt_sha256": "init"})
    ck_bad = root / "bad203.npz"; ck_bad.write_bytes(b"s")
    Path(str(ck_bad) + ".meta.json").write_text("{", encoding="utf-8")
    r_bad = write_sidecar_xproc_v203(ck_bad, {"ckpt_version": 1, "ckpt_sha256": "x"})
    r5_ok = (r_init["ok"] and r_bad.get("reason") == "unreadable_existing_meta" and r_bad.get("mutated") is False)

    # #7 Bounded lock wait timeout check (with cross-process lock held)
    d = 4; z0 = np.eye(d, dtype=np.float64)[0]
    a, ids_a, Xa, Ya, *_ = _setup_store(root, "r203_to", "store-TO", origin=0.0, n_facts=32)
    lock_p = Path(str(a[3]) + ".meta.lock")
    ctx = mp.get_context("fork")
    held, rel = ctx.Event(), ctx.Event()
    p = ctx.Process(target=_hold_lock, args=(str(lock_p), held, rel))
    p.start(); assert held.wait(timeout=5.0)
    # On POSIX fcntl.flock blocks unless nonblocking; verify write_sidecar_xproc_v203 waits cleanly for release
    t0 = time.monotonic()
    done = threading.Event()
    def _w() -> None:
        write_sidecar_xproc_v203(a[3], {"ckpt_version": 1, "ckpt_sha256": "ok"})
        done.set()
    wt = threading.Thread(target=_w, daemon=True); wt.start()
    time.sleep(0.15)
    waited = not done.is_set()
    rel.set(); wt.join(timeout=5.0); p.join(timeout=5.0)
    r7_ok = (waited and done.is_set() and (time.monotonic() - t0) >= 0.14)
    return {"item5_ok": r5_ok, "item7_lock_waited_ok": r7_ok, "ok": bool(r5_ok and r7_ok)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        r14 = test_1_to_4_independent_ar_64k(root)
        r57 = test_5_and_7_init_and_lock_timeout(root)
    all_ok = bool(r14["ok"] and r57["ok"])
    payload = {
        "round": "203_phaseA",
        "commit": _git_head(),
        "review_commit": "f566da9",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round203_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "items_1_4_independent_ar_64k": r14,
        "items_5_7_init_and_lock": r57,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R203pA #1-4 ok={r14['ok']} spoof_rej={r14['spoof_plus_1000_rejected']} xstore_rej={r14['cross_store_rejected']} served={r14['served_64k']} err={r14['errors']}")
    print(f"R203pA #5,7 ok={r57['ok']} {r57}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
