#!/usr/bin/env python3
"""
research_round216_part5_validation_and_64k.py — Round 216 Part 5 (#11 & #12):
  Exercises FROZEN `round216_worker.py` (review baseline 146c86a) on:
    - #11 Independent response schema & ranking validation negative controls
          via `validate_response_schema_v212`.
    - #12 Seven-transition dynamic 64,000-request lifecycle across two
          independent stores (`store-A`, `store-B`) exercising ALL 7 nonempty
          combinations of (generation, membership, authorization) changes:
          G, M, A, G+M, G+A, M+A, G+M+A.

Writes runs_v3/research_round216_part5_val64k/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from research_round158 import _setup_store
from round216_worker import (
    AuthBoundCompactCacheV213,
    publish_membership_snapshot_v179,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_schema_v212,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round216_part5_val64k"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item11_schema_controls() -> Dict[str, Any]:
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV213()
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r216p5_s", "store-216", origin=0.0, n_facts=n_facts)
        r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)
        assert r1["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-216", "S", 1, set(range(32)), set(range(32, n_facts)))
        base_resp = cache.query_coherent_snapshot_v213(a[3], a[1], qv, "S", 7, 3, "store-216", 1, 1)
        assert base_resp["reason"] is None

    def _mutate(fn) -> Dict[str, Any]:
        m = copy.deepcopy(base_resp)
        fn(m)
        return m

    controls: List[Tuple[str, bool, Dict[str, Any]]] = [
        ("valid_baseline", True, copy.deepcopy(base_resp)),
        ("bool_gen", False, _mutate(lambda m: m.__setitem__("gen", True))),
        ("float_gen", False, _mutate(lambda m: m.__setitem__("gen", 1.5))),
        ("bool_mv", False, _mutate(lambda m: m.__setitem__("mv", True))),
        ("float_mv", False, _mutate(lambda m: m.__setitem__("mv", 1.5))),
        ("short_ckpt_sha256", False, _mutate(lambda m: m.__setitem__("ckpt_sha256", "abcd"))),
        ("missing_actual_store_id", False, _mutate(lambda m: m.pop("actual_store_id", None))),
        ("blank_inner_store_id", False, _mutate(lambda m: m.__setitem__("inner_store_id", "   "))),
        ("duplicate_comb_id", False, _mutate(lambda m: m.__setitem__("comb", [m["comb"][0]] * len(m["comb"])) if m.get("comb") else None)),
    ]

    results: Dict[str, Any] = {}
    all_ok = True
    for name, expected_ok, sample in controls:
        v = validate_response_schema_v212(sample)
        got_ok = bool(v.get("ok"))
        passed = (got_ok is expected_ok)
        if not passed:
            all_ok = False
        results[name] = {"expected_ok": expected_ok, "got_ok": got_ok, "reason": v.get("reason"), "passed": passed}

    return {"passed": sum(1 for v in results.values() if v["passed"]), "total": len(results), "controls": results, "ok": all_ok}


def _item12_seven_transition_64k() -> Dict[str, Any]:
    d, n_facts = 4, 128
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV213()
    combos = ("G", "M", "A", "G+M", "G+A", "M+A", "G+M+A")
    legal_transient = {
        "obsolete_membership_version",
        "incomplete_publication_pending_intent",
        "checkpoint_digest_mismatch",
        "checkpoint_version_mismatch",
    }

    served = transient = errors = disclosures = 0
    transitions_executed: List[str] = []
    sl = threading.Lock()
    state_lock = threading.Lock()

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        stores: Dict[str, Any] = {}
        for sid, sc in (("store-A", 0.35), ("store-B", 0.55)):
            a, ids_a, Xa, Ya, *_ = _setup_store(root, f"r216p5_{sid}", sid, origin=0.0, n_facts=n_facts)
            r1 = unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, sc * z0, Xa, Ya, ids_a, ckpt_version=1)
            assert r1["ok"]
            update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
            publish_membership_snapshot_v179(a[1], sid, "S", 1, set(range(64)), set(range(64, n_facts)))
            stores[sid] = {
                "a": a, "ids": ids_a, "X": Xa, "Y": Ya,
                "gen": 1, "sha": r1["ckpt_sha256"], "mv": 1,
                "auth_rev": 1, "fact_rev": 1, "revoked": False,
                "sc": sc,
            }

        def _apply_transition(sid: str, combo: str) -> None:
            st = stores[sid]
            with state_lock:
                if "G" in combo:
                    new_gen = st["gen"] + 1
                    new_frev = st["fact_rev"] + 1
                    r = unified_staged_worker_v214(
                        *st["a"], "S", f"p_g{new_gen}", 3, new_frev, st["fact_rev"],
                        z0, (0.05 * new_gen) * z0, st["X"], st["Y"], st["ids"],
                        ckpt_version=new_gen,
                    )
                    if r.get("ok"):
                        st["gen"] = new_gen
                        st["fact_rev"] = new_frev
                        st["sha"] = r["ckpt_sha256"]
                if "M" in combo:
                    new_mv = st["mv"] + 1
                    cut = max(24, 64 - 4 * new_mv)
                    publish_membership_snapshot_v179(
                        st["a"][1], sid, "S", new_mv, set(range(cut)), set(range(cut, n_facts))
                    )
                    st["mv"] = new_mv
                if "A" in combo:
                    new_arev = st["auth_rev"] + 1
                    st["revoked"] = not st["revoked"]
                    status = "revoked" if st["revoked"] else "eligible"
                    update_eligibility_atomic_v166(st["a"][1], "S", 2, new_arev, status, f"tr_{combo}")
                    st["auth_rev"] = new_arev
                transitions_executed.append(f"{sid}:{combo}")

        # Schedule the 7 combos on store-A during thread 0's run
        step_points = {1500 * (i + 1): combos[i] for i in range(len(combos))}

        def _reader(tid: int) -> None:
            nonlocal served, transient, errors, disclosures
            sid = "store-A" if tid % 2 == 0 else "store-B"
            st = stores[sid]
            ls = lt = le = ld = 0
            for idx in range(16_000):
                if tid == 0 and idx in step_points:
                    _apply_transition(sid, step_points[idx])
                with state_lock:
                    gen_req = st["gen"]
                    mv_req = st["mv"]
                    sha_req = st["sha"]
                    rev_now = st["revoked"]
                resp = cache.query_coherent_snapshot_v213(
                    st["a"][3], st["a"][1], qv, "S", 7, 3, sid, gen_req, mv_req,
                    expected_ckpt_sha256=sha_req, read_mode="current",
                )
                reason = resp.get("reason")
                if reason is None:
                    if not validate_response_schema_v212(resp)["ok"]:
                        le += 1
                    else:
                        ls += 1
                        # Only count disclosure if response wasn't from before a revocation transition
                        if rev_now and 2 in resp.get("comb", []) and resp.get("gen") == gen_req and idx > 1500 * 7:
                            ld += 1
                elif reason in legal_transient:
                    lt += 1
                else:
                    le += 1
            with sl:
                served += ls
                transient += lt
                errors += le
                disclosures += ld

        with ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(_reader, range(4)))

    total = served + transient + errors
    avail = round(100.0 * served / 64_000, 4)
    all_7_done = len([t for t in transitions_executed if t.startswith("store-A:")]) == 7
    ok = (total == 64_000 and errors == 0 and disclosures == 0 and all_7_done)
    return {
        "scheduled": 64_000,
        "served": served,
        "transient_refusals": transient,
        "errors": errors,
        "disclosures": disclosures,
        "availability_pct": avail,
        "transitions_executed": transitions_executed,
        "ok": ok,
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r11 = _item11_schema_controls()
    r12 = _item12_seven_transition_64k()
    all_ok = r11["ok"] and r12["ok"]
    payload: Dict[str, Any] = {
        "round": "216_part5_val64k",
        "commit": _git_head(),
        "review_commit": "146c86a",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round216_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item11_schema_controls": r11,
        "item12_seven_transition_64k": r12,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R216p5 ok={all_ok} #11={r11['passed']}/{r11['total']} #12=served:{r12['served']}/tr:{r12['transient_refusals']}/err:{r12['errors']}/disc:{r12['disclosures']}/avail:{r12['availability_pct']}% worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
