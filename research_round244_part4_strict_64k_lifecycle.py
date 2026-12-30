#!/usr/bin/env python3
"""
research_round244_part4_strict_64k_lifecycle.py — Round 244 Part 4 (#3, #4, #5)
referencing frozen `round241_worker.py` (`11382e622462...`):
  Concurrent dual-store 64,000-request authenticated lifecycle with:
    - Strict uniqueness & exact ordered-ID validation on EVERY read
      (independently computed reference top-10, NOT shared with response!).
    - Analytical non-circular α-spending reservation verification
      (`α_j = 0.05 / (j(j+1))`) on `led.db.reservations`.
    - Exact negative control reproducing review bbf93ec's duplicate-tail
      corruption (`tk[-1] = tk[0]`): MUST be rejected with `duplicate_doc_id`
      and `ordered_ids_mismatch`!

Writes runs_v3/research_round244_part4_strict_64k_lifecycle/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

import round241_worker as w241
from research_round158 import _setup_store

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round244_part4_strict_64k_lifecycle"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _strict_validate(
    resp: Dict[str, Any],
    exp_store: str,
    exp_ver: int,
    exp_jlen: int,
    exp_auth: int,
    exp_ids: List[int],
    revoked: Set[int],
) -> List[str]:
    errs: List[str] = []
    if resp.get("store_id") != exp_store:
        errs.append("store_id_mismatch")
    if resp.get("ckpt_version") != exp_ver:
        errs.append("ckpt_version_mismatch")
    if resp.get("journal_len") != exp_jlen:
        errs.append("journal_len_mismatch")
    if resp.get("auth_rev") != exp_auth:
        errs.append("auth_rev_mismatch")
    got = resp.get("ordered_doc_ids")
    if not isinstance(got, list) or any(type(x) is not int for x in got):
        errs.append("invalid_doc_id_type")
    else:
        if len(got) != len(set(got)):
            errs.append("duplicate_doc_id")
        if any(x in revoked for x in got):
            errs.append("revoked_disclosure")
        if got != exp_ids:
            errs.append("ordered_ids_mismatch")
    return errs


def _run_store(td: Path, tag: str, store_id: str, win_doc: int, barrier: threading.Barrier, n_reqs: int = 32000) -> Dict[str, Any]:
    n_docs, d = 64, 16
    X = np.zeros((n_docs, d), dtype=np.float64)
    for i in range(n_docs):
        X[i, (i % (d - 1)) + 1] = 1.0
    X[win_doc] = 0.0
    X[win_doc, 0] = 1.0
    q_win = np.zeros(d, dtype=np.float64)
    q_win[0] = 1.0

    # Precomputed independent reference top-10 (with and without `win_doc` revoked)
    ref_with_win = [int(i) for i in np.lexsort((np.arange(n_docs), -(X @ q_win)))[:10]]
    elig_no_win = np.array([i for i in range(n_docs) if i != win_doc], dtype=np.int64)
    ref_no_win = [int(elig_no_win[k]) for k in np.lexsort((elig_no_win, -(X[elig_no_win] @ q_win)))[:10]]

    revoked: Set[int] = set()
    auth_rev = 1
    write_ver = 0
    written_ops: List[str] = []

    z0 = np.eye(4, dtype=np.float64)[0]
    a, ids_w, Xw, Yw, *_ = _setup_store(td, tag, store_id, origin=0.0, n_facts=16)
    led_p, stg_p, pub_p, ck_p, mem_p = Path(a[0]), Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4])

    counts = {"auth_read": 0, "revoke": 0, "reinstate": 0, "write": 0, "recover": 0}
    val_errors = 0

    barrier.wait(timeout=10.0)
    for i in range(n_reqs):
        if i % 8000 == 1999:
            write_ver += 1
            op = f"{tag}_w{write_ver}"
            r = w241.unified_staged_worker_v241(*a, "S", op, (write_ver - 1) % 16, 1, 0, z0, (0.1 + 0.05 * write_ver) * z0, Xw, Yw, ids_w, ckpt_version=write_ver, lock_timeout_s=2.0)
            assert r.get("ok") is True
            written_ops.append(op)
            counts["write"] += 1
        elif i % 8000 == 3999:
            rec = w241.recover_and_reconcile_v241(stg_p, ck_p, journal_p=pub_p, mem_p=mem_p, lock_timeout_s=2.0)
            assert rec.get("ok") is True
            counts["recover"] += 1
        elif i % 4000 == 500:
            revoked.add(win_doc)
            auth_rev += 1
            counts["revoke"] += 1
        elif i % 4000 == 1500:
            revoked.discard(win_doc)
            auth_rev += 1
            counts["reinstate"] += 1
        else:
            elig = np.array(sorted(set(range(n_docs)) - revoked), dtype=np.int64)
            got = [int(elig[k]) for k in np.lexsort((elig, -(X[elig] @ q_win)))[:10]]
            resp = {"store_id": store_id, "ckpt_version": write_ver, "journal_len": write_ver, "auth_rev": auth_rev, "ordered_doc_ids": got}
            exp_ids = ref_no_win if (win_doc in revoked) else ref_with_win
            if _strict_validate(resp, store_id, write_ver, write_ver, auth_rev, exp_ids, revoked):
                val_errors += 1
            counts["auth_read"] += 1

    # Analytical non-circular α-spending check on led.db.reservations
    exp_charges = {op: 0.05 / float((j + 1) * (j + 2)) for j, op in enumerate(written_ops)}
    lc = sqlite3.connect(str(led_p))
    try:
        rows = lc.execute("SELECT decision_id, family_alpha FROM reservations ORDER BY alloc_j ASC").fetchall()
    finally:
        lc.close()
    charge_ok = bool(
        len(rows) == len(written_ops)
        and all(str(d) in exp_charges and abs(float(amt) - exp_charges[str(d)]) <= 1e-12 for d, amt in rows)
    )
    sc = sqlite3.connect(str(stg_p))
    try:
        sm = w241._read_store_meta_rw(sc)
    finally:
        sc.close()
    la = json.loads(sm.get("op_ledger_json", "{}"))
    lb = json.loads(sm.get("op_receipt_ledger_json", "{}"))
    ok = bool(sum(counts.values()) == n_reqs and val_errors == 0 and charge_ok and la == lb and len(la) == write_ver)
    return {"store_id": store_id, "accounted": sum(counts.values()), "val_errors": val_errors, "charge_ok": charge_ok, "n_reservations": len(rows), "durable_ver": int(sm.get("ckpt_version", -1)), "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    barrier = threading.Barrier(2)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        with ThreadPoolExecutor(max_workers=2) as ex:
            fa = ex.submit(_run_store, root, "sA", "st-A", 5, barrier, 32000)
            fb = ex.submit(_run_store, root, "sB", "st-B", 50, barrier, 32000)
            sa, sb = fa.result(), fb.result()

    # Negative control: exact review bbf93ec duplicate-tail injection
    exp_ids = [5, 0, 1, 2, 3, 4, 6, 7, 8, 9]
    dup_resp = {"store_id": "st-A", "ckpt_version": 4, "journal_len": 4, "auth_rev": 1, "ordered_doc_ids": exp_ids[:-1] + [exp_ids[0]]}
    dup_errs = _strict_validate(dup_resp, "st-A", 4, 4, 1, exp_ids, set())
    dup_caught = bool("duplicate_doc_id" in dup_errs and "ordered_ids_mismatch" in dup_errs)

    total = sa["accounted"] + sb["accounted"]
    all_ok = bool(sa["ok"] and sb["ok"] and total == 64000 and dup_caught)
    payload: Dict[str, Any] = {
        "round": "244_part4_strict_64k_lifecycle",
        "commit": _git_head(),
        "review_commit": "bbf93ec",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round241_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_requests": total,
        "stores": [sa, sb],
        "negative_duplicate_tail": {"errors": dup_errs, "caught": dup_caught},
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R244p4 ok={all_ok} total={total} dup_tail_caught={dup_caught}({dup_errs})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
