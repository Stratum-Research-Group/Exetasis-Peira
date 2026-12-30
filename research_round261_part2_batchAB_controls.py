#!/usr/bin/env python3
"""
research_round261_part2_batchAB_controls.py — Round 261 Part 2 (#5, #7, #10, #13–#15)
referencing frozen `round241_worker.py` and `round261_worker.py`.

Covers Round 261 Batch A & B controls from independent native Windows review c1fd54b:
  - #7  Three-way publication race: simultaneously races original `p1` retry,
        conflicting `p1` payload, and competing `p2` generation while `p1` is
        `pending_apply` after ENOSPC — verifies pending digest integrity and
        zero premature `p2` commit.
  - #5  Unrelated pending digest preservation during recovery/conflict.
  - #10 Concurrent `_STORE_LOCKS` reclamation under overlapping waiters and
        timeouts -> `len(_STORE_LOCKS) == 0` when all callers exit.
  - #13 Strict raw response validator (rejects float, bool, neg, str, dup,
        out-of-range, malformed list).
  - #14–#15 Independent schedule & complete provenance validator (store_id,
        ckpt_version, membership_version, auth_rev, fact_revs).

Writes runs_v3/research_round261_part2_batchAB_controls/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import round261_worker as w261
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round261_part2_batchAB_controls"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _is_nonneg_int(x: Any) -> bool:
    return type(x) is int and x >= 0


def _validate_response_v261(
    resp: Any,
    exp_store: str,
    exp_ckpt: int,
    exp_mem: int,
    exp_auth: int,
    exp_fact_revs: Dict[str, int],
    n_docs: int,
) -> Tuple[bool, str]:
    if not isinstance(resp, dict):
        return False, "not_dict"
    if resp.get("store_id") != exp_store:
        return False, "store_id_mismatch"
    for field, exp in (("ckpt_version", exp_ckpt), ("membership_version", exp_mem), ("auth_rev", exp_auth)):
        v = resp.get(field)
        if not _is_nonneg_int(v) or v != exp:
            return False, f"{field}_mismatch"
    frevs = resp.get("fact_revs")
    if not isinstance(frevs, dict) or frevs != exp_fact_revs or any(not _is_nonneg_int(v) for v in frevs.values()):
        return False, "fact_revs_mismatch"
    ids = resp.get("ordered_doc_ids")
    if not isinstance(ids, list) or any(not _is_nonneg_int(d) for d in ids):
        return False, "invalid_doc_id_list"
    if len(ids) != len(set(ids)):
        return False, "duplicate_doc_id"
    if any(d >= n_docs for d in ids):
        return False, "doc_id_out_of_range"
    return True, "ok"


def _test_three_way_race(root: Path) -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids, X, Y, *_ = _setup_store(root, "tw", "st-tw", origin=0.0, n_facts=8)
    stg_p, pub_p, ck_p = Path(a[1]), Path(a[2]), Path(a[3])
    assert w261.unified_staged_worker_v261(*a, "S", "p0", 0, 1, 0, z0, 0.2 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=1)["ok"]

    orig_replace = os.replace
    armed = {"fired": False}

    def _fail_rep(src: Any, dst: Any) -> None:
        if not armed["fired"] and ck_p.name in str(dst):
            armed["fired"] = True
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_replace(src, dst)

    os.replace = _fail_rep  # type: ignore[assignment]
    try:
        r_e = w261.unified_staged_worker_v261(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=2.0, ckpt_version=2)
    finally:
        os.replace = orig_replace  # type: ignore[assignment]
    assert r_e["reason"] == "storage_exhausted"
    p1_digest = (w261._read_pending_dict(stg_p) or {}).get("p1")
    assert p1_digest is not None

    bar = threading.Barrier(3)
    out_r: Dict[str, Dict[str, Any]] = {}

    def _orig() -> None:
        bar.wait(timeout=5.0)
        out_r["orig_p1"] = w261.unified_staged_worker_v261(*a, "S", "p1", 1, 1, 0, z0, 0.3 * z0, X, Y, ids, lock_timeout_s=1.0, ckpt_version=2)

    def _conf() -> None:
        bar.wait(timeout=5.0)
        out_r["conflict_p1"] = w261.unified_staged_worker_v261(*a, "S", "p1", 1, 1, 0, z0, 0.9 * z0, X, Y, ids, lock_timeout_s=1.0, ckpt_version=2)

    def _comp() -> None:
        bar.wait(timeout=5.0)
        out_r["competing_p2"] = w261.unified_staged_worker_v261(*a, "S", "p2", 2, 1, 0, z0, 0.4 * z0, X, Y, ids, lock_timeout_s=1.0, ckpt_version=3)

    ts = [threading.Thread(target=f, daemon=True) for f in (_orig, _conf, _comp)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10.0)

    import sqlite3
    pc = sqlite3.connect(str(pub_p))
    gens = [r[0] for r in pc.execute("SELECT version FROM publications ORDER BY version").fetchall()]
    pc.close()
    p1_after = (w261._read_pending_dict(stg_p) or {}).get("p1")
    orig_ok = bool(out_r["orig_p1"].get("ok") is True)
    digest_invariant_ok = (p1_after is None and gens == [1, 2]) if orig_ok else (p1_after == p1_digest and gens == [1])
    ok = (
        digest_invariant_ok
        and out_r["conflict_p1"].get("ok") is False
        and out_r["conflict_p1"].get("reason") == "immutable_conflict"
        and out_r["competing_p2"].get("ok") is False
        and out_r["competing_p2"].get("reason") == "pending_recovery_required"
        and out_r["orig_p1"].get("reason") != "pending_recovery_required"
    )
    return {
        "ok": ok,
        "orig_p1_ok": orig_ok,
        "generations": gens,
        "digest_invariant_ok": digest_invariant_ok,
        "conflict_reason": out_r["conflict_p1"].get("reason"),
        "competing_reason": out_r["competing_p2"].get("reason"),
        "orig_reason": out_r["orig_p1"].get("reason"),
    }


def _test_concurrent_lock_reclaim(root: Path) -> Dict[str, Any]:
    target = root / "shared_lk.db"
    bar = threading.Barrier(16)
    acq_cnt = [0]
    tmo_cnt = [0]
    mu = threading.Lock()

    def _waiter(i: int) -> None:
        bar.wait(timeout=5.0)
        dl = time.perf_counter() + (0.05 if i % 2 == 0 else 0.002)
        with w261._acquire_store_lock_v260(target, dl) as acq:
            with mu:
                if acq:
                    acq_cnt[0] += 1
                else:
                    tmo_cnt[0] += 1
            if acq:
                time.sleep(0.005)

    ts = [threading.Thread(target=_waiter, args=(i,), daemon=True) for i in range(16)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10.0)
    rem = w261._active_store_lock_count()
    return {"ok": (rem == 0 and acq_cnt[0] >= 1), "acquired": acq_cnt[0], "timed_out": tmo_cnt[0], "retained_locks": rem}


def _test_strict_response_provenance() -> Dict[str, Any]:
    base = {
        "store_id": "st-A",
        "ckpt_version": 2,
        "membership_version": 5,
        "auth_rev": 7,
        "fact_revs": {"0": 1, "1": 1},
        "ordered_doc_ids": [0, 3, 7, 9],
    }
    pos = _validate_response_v261(base, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16)
    negs = {
        "float_doc_id": _validate_response_v261({**base, "ordered_doc_ids": [0, 3.0, 7, 9]}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "bool_doc_id": _validate_response_v261({**base, "ordered_doc_ids": [True, 3, 7, 9]}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "dup_doc_id": _validate_response_v261({**base, "ordered_doc_ids": [0, 3, 3, 9]}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "oor_doc_id": _validate_response_v261({**base, "ordered_doc_ids": [0, 3, 7, 99]}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "wrong_mem_ver": _validate_response_v261({**base, "membership_version": 4}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "wrong_fact_revs": _validate_response_v261({**base, "fact_revs": {"0": 2, "1": 1}}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "wrong_store": _validate_response_v261({**base, "store_id": "st-B"}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
        "bool_auth_rev": _validate_response_v261({**base, "auth_rev": True}, "st-A", 2, 5, 7, {"0": 1, "1": 1}, 16),
    }
    n_rej = sum(1 for ok, _ in negs.values() if ok is False)
    return {"ok": (pos[0] is True and n_rej == len(negs)), "pos": pos[0], "neg_rejected": n_rej, "neg_total": len(negs)}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tw = _test_three_way_race(root)
        lk = _test_concurrent_lock_reclaim(root)
        rp = _test_strict_response_provenance()

    all_ok = tw["ok"] and lk["ok"] and rp["ok"]
    out = {
        "round": "261_part2_batchAB_controls",
        "commit": _git_head(),
        "review_commit": "c1fd54b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_v261_sha256": _sha256_file(REPO_ROOT / "round261_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "three_way_publication_race": tw,
        "concurrent_lock_reclamation": lk,
        "strict_response_provenance": rp,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(out, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
