#!/usr/bin/env python3
"""
research_round207_phaseA.py — Round 207 Phase A (review commit e653920):
  Verifies both critical findings fixed in frozen round207_worker.py:
    1. Critical finding 1 — Legitimate DEFAULT cache reads work (4/4 served!):
       Builds 4 genuine populated SQLite stores (`store-0..3`) using
       `_setup_store` + `unified_staged_worker_v186` + `update_eligibility_atomic_v166`
       + `publish_membership_snapshot_v179`. Calls
       `AuthBoundCompactCacheV207.query_with_provenance_v207` with NO `inner_fn`
       override (default path!). Verifies ALL 4 return explicit 9-tuple
       provenance AND serve `reason="ok"` matching their exact independent
       oracle, while cross-store substitution and legacy 8-tuple responses
       still fail closed!
    2. Critical finding 2 — Concurrent checkpoint digest race (TOCTOU):
       Writer B (carrying stale v1 digest, version 3) blocks waiting for the
       lock while Writer A replaces `ck.npz` with v2 content and writes v2
       metadata under lock. When Writer B acquires the lock, it verifies the
       authoritative digest INSIDE the lock and MUST reject with
       `ckpt_digest_mismatch` (`mutated=False`), leaving v2 intact!
    3. Re-verifies real retry deadline (~50 ms).

Writes runs_v3/research_round207_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round207_worker import (
    AuthBoundCompactCacheV207,
    _file_sha256,
    cross_process_and_local_lock_deadline_v206,
    publish_membership_snapshot_v179,
    unified_staged_worker_v186,
    update_eligibility_atomic_v166,
    validate_request_specific_v194,
    write_sidecar_v207,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round207_phaseA"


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


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Default 9-tuple reads across 4 genuine populated stores (NO inner_fn override!)
    d, n_facts = 4, 256
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    act = set(range(128))
    dorm = set(range(128, n_facts))
    cache = AuthBoundCompactCacheV207(max_entries=8)
    served_ok = 0
    store_results: Dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Dict[str, Any]] = {}
        for idx, sc in enumerate((0.35, 0.45, 0.55, 0.65)):
            sid = f"store-{idx}"
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r207_{sid}", sid, origin=0.0, n_facts=n_facts)
            unified_staged_worker_v186(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a)
            ar = update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, act, dorm)
            Y1 = np.asarray(np.load(a[3])["Y"], dtype=np.float64)
            stores[sid] = {"a": a, "ar": ar, "oracle": _oracle_channels(Y1, qv, act, set(range(n_facts)), {2: 1})}

        for sid, st in stores.items():
            ea, ed, ec, er = st["oracle"]
            resp = cache.query_with_provenance_v207(
                st["a"][3], st["a"][1], st["a"][2], "S", qv, 1, 7, 3,
                min_auth_rev=st["ar"], expected_store_id=sid, expected_membership_ver=1, expected_gen=1,
                score_merged=True,
            )
            val = validate_request_specific_v194(
                resp["act"], resp["dor"], resp["comb"], resp["gen"], resp["auth_rev"], resp["mv"], resp["revs"],
                resp["actual_store_id"], resp["reason"],
                req_gen=1, req_mv=1, req_min_ar=st["ar"],
                exp_act=ea, exp_dor=ed, exp_comb=ec, exp_revs=er,
                exp_store_id=sid, exp_exact_ar=st["ar"], revoked_ids=set(),
            )
            ok_s = (resp["reason"] is None and resp["inner_store_id"] == sid and val["passed"] is True)
            store_results[sid] = {"reason": resp["reason"], "inner_store_id": resp["inner_store_id"], "oracle_passed": bool(val["passed"]), "ok": bool(ok_s)}
            if ok_s:
                served_ok += 1

        # Cross-store spoof (store-1 into store-0) & legacy 8-tuple still fail closed
        s0 = stores["store-0"]
        r_spoof = cache.query_with_provenance_v207(
            s0["a"][3], s0["a"][1], s0["a"][2], "S", qv, 1, 7, 3,
            min_auth_rev=s0["ar"], expected_store_id="store-0", expected_membership_ver=1, expected_gen=1,
            inner_fn=lambda *a, **k: ([2], [], [2], 1, s0["ar"], 1, [1], "ok", "store-1"),
        )
        r_8 = cache.query_with_provenance_v207(
            s0["a"][3], s0["a"][1], s0["a"][2], "S", qv, 1, 7, 3,
            min_auth_rev=s0["ar"], expected_store_id="store-0", expected_membership_ver=1, expected_gen=1,
            inner_fn=lambda *a, **k: ([2], [], [2], 1, s0["ar"], 1, [1], "ok"),
        )
        prov_ok = (
            served_ok == 4
            and r_spoof["reason"] == "inner_store_provenance_mismatch"
            and r_spoof["comb"] == []
            and r_8["reason"] == "missing_inner_store_provenance"
            and r_8["comb"] == []
        )

    # 2. Critical finding 2 — Concurrent checkpoint digest race (TOCTOU)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "toctou.npz"
        meta_p = Path(str(ck) + ".meta.json")
        ck.write_bytes(b"checkpoint-v1")
        sha_v1 = _file_sha256(ck)
        assert write_sidecar_v207(ck, {"ckpt_version": 1, "ckpt_sha256": sha_v1}, allow_create=True)["ok"]

        locked_by_a = threading.Event()
        b_res: Dict[str, Any] = {}

        def _writer_b() -> None:
            locked_by_a.wait(timeout=2.0)
            b_res["out"] = write_sidecar_v207(
                ck, {"ckpt_version": 3, "ckpt_sha256": sha_v1},
                allow_create=False, lock_timeout_s=2.0, verify_file_digest=True,
            )

        tb = threading.Thread(target=_writer_b)
        tb.start()
        with cross_process_and_local_lock_deadline_v206(ck, deadline=time.monotonic() + 2.0, budget_ms=2000.0):
            locked_by_a.set()
            time.sleep(0.05)
            ck.write_bytes(b"checkpoint-v2-new-content")
            sha_v2 = _file_sha256(ck)
            meta_p.write_text(json.dumps({"ckpt_version": 2, "ckpt_sha256": sha_v2}, sort_keys=True) + "\n", encoding="utf-8")
        tb.join(timeout=5.0)
        final_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        toctou_ok = (
            b_res["out"]["ok"] is False
            and b_res["out"]["reason"] == "ckpt_digest_mismatch"
            and b_res["out"]["mutated"] is False
            and final_meta["ckpt_version"] == 2
            and final_meta["ckpt_sha256"] == sha_v2
        )

    # 3. Retry deadline (~50 ms)
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "retry.npz"
        ck.write_bytes(b"retry-v1")
        real_sha = _file_sha256(ck)
        td0 = time.perf_counter()
        timed_out = False
        try:
            write_sidecar_v207(
                ck, {"ckpt_version": 1, "ckpt_sha256": real_sha},
                allow_create=True, lock_timeout_s=0.05, max_retries=500,
                replace_fn=lambda s, d: (_ for _ in ()).throw(PermissionError("busy")),
            )
        except TimeoutError:
            timed_out = True
        retry_ms = round((time.perf_counter() - td0) * 1000.0, 2)
        retry_ok = timed_out and retry_ms < 100.0

    all_ok = prov_ok and toctou_ok and retry_ok
    payload = {
        "round": "207_phaseA",
        "commit": _git_head(),
        "review_commit": "e653920",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round207_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "default_9tuple_stores": {"served_ok": f"{served_ok}/4", "stores": store_results, "spoof_reason": r_spoof["reason"], "eight_tuple_reason": r_8["reason"], "ok": bool(prov_ok)},
        "toctou_digest_race": {"writer_b_result": b_res["out"], "final_version": final_meta["ckpt_version"], "ok": bool(toctou_ok)},
        "retry_deadline": {"timed_out": timed_out, "elapsed_ms": retry_ms, "timeout_ms": 50.0, "ok": bool(retry_ok)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R207A ok={all_ok} default9={served_ok}/4 toctou={toctou_ok} retry={retry_ms:.1f}ms worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
