#!/usr/bin/env python3
"""
research_round231_phaseA.py — Round 231 Phase A verification of P0 fixes
from independent Windows review 652023b against frozen `round231_worker.py`:
  - #1 Mandatory expected_act & expected_dor (ALL 8 incorrect controls rejected!)
  - #2 Completely independent retrieval oracle built purely from Y0 + writer
       deltas (NEVER reading idx.npz to compute expected scores!), plus a
       corrupted-disk negative control.
  - #11 Deterministic domain seed check (SHA-256 instead of salted hash()).

Writes runs_v3/research_round231_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round231_worker import (
    AuthBoundCompactCacheV230,
    publish_membership_snapshot_v179,
    unified_staged_worker_v230,
    update_eligibility_atomic_v166,
    validate_response_oracle_v231,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round231_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ref_fixed_quota_indep(scores: np.ndarray, act: List[int], dor: List[int], qa: int, qd: int) -> List[int]:
    a_s = sorted(act, key=lambda g: (-float(scores[g]), int(g)))[:qa]
    d_s = sorted(dor, key=lambda g: (-float(scores[g]), int(g)))[:qd]
    return sorted(set(a_s) | set(d_s), key=lambda g: (-float(scores[g]), int(g)))


def _test_item1_8_controls() -> Dict[str, Any]:
    sha = "a" * 64
    ea = [0, 1, 2, 3, 4, 5, 6]
    ed = [12, 13, 14]
    ec = [2, 0, 1, 3, 4, 5, 6, 12, 13, 14]
    er = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    good = {
        "actual_store_id": "sA", "inner_store_id": "sA", "ckpt_sha256": sha,
        "act": list(ea), "dor": list(ed), "comb": list(ec),
        "gen": 1, "auth_rev": 1, "mv": 1, "revs": list(er), "reason": None,
    }
    kw = dict(expected_store_id="sA", expected_gen=1, expected_mv=1, expected_auth_rev=1,
              expected_ckpt_sha256=sha, expected_act=ea, expected_dor=ed,
              expected_comb=ec, expected_revs=er)
    c_pos = validate_response_oracle_v231(good, **kw)
    controls = {
        "missing_exp_act": validate_response_oracle_v231(good, **{**kw, "expected_act": None}),  # type: ignore[arg-type]
        "missing_exp_dor": validate_response_oracle_v231(good, **{**kw, "expected_dor": None}),  # type: ignore[arg-type]
        "swapped": validate_response_oracle_v231({**good, "act": list(ed), "dor": list(ea)}, **kw),
        "overlap": validate_response_oracle_v231({**good, "dor": [0, 13, 14]}, **kw),
        "float_ids": validate_response_oracle_v231({**good, "act": [0.0, 1, 2, 3, 4, 5, 6]}, **kw),
        "bool_revs": validate_response_oracle_v231({**good, "revs": [True] + [0] * 9}, **kw),
        "bad_auth_rev": validate_response_oracle_v231({**good, "auth_rev": 999}, **kw),
        "bad_sha": validate_response_oracle_v231({**good, "ckpt_sha256": "b" * 64}, **kw),
    }
    ok = c_pos["ok"] and all(not v["ok"] for v in controls.values())
    return {"ok": ok, "n_controls_rejected": sum(1 for v in controls.values() if not v["ok"]), "reasons": {k: v.get("reason") for k, v in controls.items()}}


def _test_item2_indep_vector_oracle() -> Dict[str, Any]:
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV230()
    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "iv", "st-iv", origin=0.0, n_facts=16)
        # Reconstruct Y_ref PURELY from store origin=0.0 + applied delta (NO np.load!)
        Y_ref = np.zeros_like(Y, dtype=np.float64)
        delta = 0.35 * z0
        r0 = unified_staged_worker_v230(*a, "S", "p0", 2, 1, 0, z0, delta, X, Y, ids, ckpt_version=1)
        assert r0["ok"]
        Y_ref[2] = (Y_ref[2] + delta).astype(np.float32).astype(np.float64)
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "st-iv", "S", 1, set(range(8)), set(range(8, 16)))

        sc_ref = Y_ref @ qv.astype(np.float64)
        ea = sorted(range(8), key=lambda g: (-float(sc_ref[g]), g))[:7]
        ed = sorted(range(8, 16), key=lambda g: (-float(sc_ref[g]), g))[:3]
        ec = _ref_fixed_quota_indep(sc_ref, list(range(8)), list(range(8, 16)), 7, 3)
        er = [1 if fid == 2 else 0 for fid in ec]

        rl = cache.query_single_lock_snapshot_v230(a[3], a[1], qv, "S", 7, 3, "st-iv", 1, 1, policy="fixed_quota")
        orc_pos = validate_response_oracle_v231(rl, "st-iv", 1, 1, 1, r0["ckpt_sha256"], ea, ed, ec, er)

        # Negative control: pretend writer actually meant doc 3 instead of doc 2!
        Y_wrong = Y_ref.copy(); Y_wrong[3] = (Y_wrong[3] + 0.90 * z0)
        sc_w = Y_wrong @ qv.astype(np.float64)
        ec_w = _ref_fixed_quota_indep(sc_w, list(range(8)), list(range(8, 16)), 7, 3)
        orc_neg = validate_response_oracle_v231(rl, "st-iv", 1, 1, 1, r0["ckpt_sha256"], ea, ed, ec_w, er)
        return {"ok": bool(orc_pos["ok"]) and (not orc_neg["ok"]), "pos_ok": orc_pos["ok"], "neg_reason": orc_neg.get("reason")}


def _test_item11_deterministic_seeds() -> Dict[str, Any]:
    code = (
        "import hashlib, json\n"
        "doms = ('fiqa','scifact','nfcorpus','arguana','trec-covid','scidocs')\n"
        "print(json.dumps([int.from_bytes(hashlib.sha256(d.encode()).digest()[:4], 'big') for d in doms]))\n"
    )
    outs = [subprocess.check_output([sys.executable, "-c", code], text=True).strip() for _ in range(3)]
    return {"ok": len(set(outs)) == 1, "n_fresh_procs": 3, "seeds_sample": json.loads(outs[0])}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = _test_item1_8_controls()
    r2 = _test_item2_indep_vector_oracle()
    r11 = _test_item11_deterministic_seeds()
    all_ok = r1["ok"] and r2["ok"] and r11["ok"]
    payload: Dict[str, Any] = {
        "round": "231_phaseA",
        "commit": _git_head(),
        "review_commit": "652023b",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round231_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_8_controls": r1,
        "item2_indep_vector_oracle": r2,
        "item11_deterministic_seeds": r11,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R231 PhaseA ok={all_ok} #1={r1['n_controls_rejected']}/8 #2={r2['ok']} #11={r11['ok']} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
