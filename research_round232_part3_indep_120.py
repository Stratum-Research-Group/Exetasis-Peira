#!/usr/bin/env python3
"""
research_round232_part3_indep_120.py — Round 232 Part 3 (#2)
referencing frozen `round232_worker.py` (`009c4ec1f26c...`):
  Extends the independent writer-delta oracle (zero checkpoint `np.load`!)
  across the FULL 120-response six-policy lifecycle (`active_only_p10`,
  `fixed_7_3`, `protected_p7`, `protected_p8`, `protected_p9`,
  `unrestricted_p0` x 20 steps with generation advances, membership
  rotations, and doc-2 revocation/reinstatement).
    - Reconstructs `Y_ref` purely from store origin `0.0` + writer deltas.
    - Uses an INDEPENDENT `_ref_fixed_quota` AND `_ref_protected` ranker
      (does NOT call worker's selector!).
    - Validates ALL 120 responses via `validate_response_oracle_v232`.
    - Verifies a wrong-vector negative control is caught.

Writes runs_v3/research_round232_part3_indep_120/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from research_round158 import _setup_store
from round232_worker import (
    AuthBoundCompactCacheV230,
    publish_membership_snapshot_v179,
    unified_staged_worker_v230,
    update_eligibility_atomic_v166,
    validate_response_oracle_v232,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round232_part3_indep_120"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _ref_fixed_quota(sc: np.ndarray, act: List[int], dor: List[int], k_act: int, k_dor: int) -> List[int]:
    """Independent fixed-quota selector (does not call worker code)."""
    a_top = sorted(act, key=lambda g: (-float(sc[g]), int(g)))[:k_act]
    d_top = sorted(dor, key=lambda g: (-float(sc[g]), int(g)))[:k_dor]
    comb = a_top + d_top
    comb.sort(key=lambda g: (-float(sc[g]), int(g)))
    return comb


def _ref_protected(sc: np.ndarray, act: List[int], dor: List[int], p: int, k: int = 10) -> List[int]:
    """Independent protected global-fill selector (does not call worker code)."""
    a_s = sorted(act, key=lambda g: (-float(sc[g]), int(g)))
    a_p = a_s[: min(len(a_s), max(0, p), k)]
    a_p_set = set(a_p)
    rem = sorted((set(act) | set(dor)) - a_p_set, key=lambda g: (-float(sc[g]), int(g)))
    out = a_p + rem[: max(0, k - len(a_p))]
    out.sort(key=lambda g: (-float(sc[g]), int(g)))
    return out


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z0 = np.eye(4, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV230()
    policies = [
        ("active_only_p10", "protected", 10),
        ("fixed_7_3", "fixed_quota", 7),
        ("protected_p7", "protected", 7),
        ("protected_p8", "protected", 8),
        ("protected_p9", "protected", 9),
        ("unrestricted_p0", "protected", 0),
    ]
    total = 0
    mismatches = 0
    disclosures = 0
    wrong_vec_caught = False

    with tempfile.TemporaryDirectory() as td:
        a, ids, X, Y, *_ = _setup_store(Path(td), "lo232", "st-lo232", origin=0.0, n_facts=24)
        # Pure writer-delta reconstruction starting from known origin=0.0 (NO np.load!)
        Y_ref = np.zeros_like(Y, dtype=np.float64)
        cur_gen = 0
        fact_revs: Dict[int, int] = {}
        auth_rev = 0
        mv = 0
        revoked = False

        for step in range(1, 21):
            if step in (1, 5, 10, 15):
                fid = 2 if step < 15 else 15
                pr = fact_revs.get(fid, 0)
                nr = pr + 1
                delta = 0.2 * z0
                cur_gen += 1
                rw = unified_staged_worker_v230(*a, "S", f"pw_{cur_gen}", fid, nr, pr, z0, delta, X, Y, ids, ckpt_version=cur_gen)
                assert rw["ok"]
                cur_sha = rw["ckpt_sha256"]
                fact_revs[fid] = nr
                # Apply delta strictly from writer input — never read checkpoint NPZ
                Y_ref[fid] = Y_ref[fid] + delta

            if step == 1:
                auth_rev += 1
                update_eligibility_atomic_v166(a[1], "S", 0, auth_rev, "eligible", "init")
            elif step in (7, 13):
                auth_rev += 1
                revoked = not revoked
                update_eligibility_atomic_v166(a[1], "S", 2, auth_rev, "revoked" if revoked else "eligible", f"s{step}")

            if step in (1, 8, 16):
                mv += 1
                act_all = list(range(12)) if mv != 2 else list(range(10))
                dor_all = list(range(12, 24)) if mv != 2 else list(range(10, 24))
                publish_membership_snapshot_v179(a[1], "st-lo232", "S", mv, set(act_all), set(dor_all))

            sc = Y_ref @ qv.astype(np.float64)
            act_e = sorted([i for i in act_all if not (revoked and i == 2)], key=lambda g: (-float(sc[g]), int(g)))
            dor_e = sorted([i for i in dor_all if not (revoked and i == 2)], key=lambda g: (-float(sc[g]), int(g)))

            for pname, pol, pval in policies:
                total += 1
                rl = cache.query_single_lock_snapshot_v230(
                    a[3], a[1], qv, "S", 7, 3, "st-lo232", cur_gen, mv,
                    expected_ckpt_sha256=cur_sha, policy=pol, p_protect=pval,
                )
                if revoked and (2 in rl.get("comb", [])):
                    disclosures += 1
                if pol == "fixed_quota":
                    exp_act = act_e[:7]
                    exp_dor = dor_e[:3]
                    exp_comb = _ref_fixed_quota(sc, exp_act, exp_dor, 7, 3)
                else:
                    exp_act = act_e[:10]
                    exp_dor = dor_e[:10]
                    exp_comb = _ref_protected(sc, exp_act, exp_dor, pval, 10)
                exp_revs = [int(fact_revs.get(fid, 0)) for fid in exp_comb]
                orc = validate_response_oracle_v232(
                    rl, "st-lo232", cur_gen, mv, auth_rev, cur_sha,
                    exp_act, exp_dor, exp_comb, exp_revs,
                    revoked_ids=[2] if revoked else [],
                )
                if not orc["ok"]:
                    mismatches += 1

                # Negative wrong-vector control once at final step on protected_p9
                if step == 20 and pname == "protected_p9":
                    Y_bad = Y_ref.copy()
                    Y_bad[20] = Y_bad[20] + 0.9 * z0
                    sc_bad = Y_bad @ qv.astype(np.float64)
                    act_b = sorted([i for i in act_all], key=lambda g: (-float(sc_bad[g]), int(g)))[:10]
                    dor_b = sorted([i for i in dor_all], key=lambda g: (-float(sc_bad[g]), int(g)))[:10]
                    comb_b = _ref_protected(sc_bad, act_b, dor_b, 9, 10)
                    revs_b = [int(fact_revs.get(fid, 0)) for fid in comb_b]
                    bad_orc = validate_response_oracle_v232(
                        rl, "st-lo232", cur_gen, mv, auth_rev, cur_sha,
                        act_b, dor_b, comb_b, revs_b, revoked_ids=[],
                    )
                    wrong_vec_caught = (bad_orc.get("ok") is False)

    all_ok = (mismatches == 0) and (disclosures == 0) and wrong_vec_caught
    payload: Dict[str, Any] = {
        "round": "232_part3_indep_120",
        "commit": _git_head(),
        "review_commit": "c23b277",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round232_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "total_checks": total,
        "mismatches": mismatches,
        "disclosures": disclosures,
        "wrong_vector_control_caught": wrong_vec_caught,
        "checkpoint_npz_read_in_oracle": False,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R232p3 ok={all_ok} checks={total} mm={mismatches} disc={disclosures} neg_caught={wrong_vec_caught} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
