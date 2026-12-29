#!/usr/bin/env python3
"""
research_round218_phaseA.py — Round 218 Phase A (review commit bb07f14):
  Verifies all critical fixes in FROZEN `round218_worker.py`:
    1. #1 Different-fact recovery regression: publish fact 2 at gen 1,
       publish fact 3 at gen 2 (fact_rev 0->1!), interrupt at after_idx_save,
       recover twice & retry twice -> exact journal [1, 2], valid value, ok=True.
    2. #2 Independent fact revisions & checkpoint generations (gen=2, 5, 20
       with untouched and repeatedly updated facts -> 0 false errors).
    3. #3 Atomic pending-publication read validation under checkpoint lock.
    4. #4 Correct predecessor checkpoint classification (distinguishing intact
       predecessor, installed checkpoint, and unrelated corruption).
    5. #5 Independent checkpoint-value verification (0.35 vs 0.90 caught!).
    6. #9 Frozen transition schedule enforcement (all 5 malformed controls caught).
    7. #11 Complete independent response oracle (all corrupted controls caught).

Writes runs_v3/research_round218_phaseA/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from research_round158 import _setup_store
from round218_worker import (
    AuthBoundCompactCacheV218,
    _file_sha256,
    _op_digest,
    _validate_journal_before_mutate_v217,
    publish_membership_snapshot_v179,
    recover_and_reconcile_v218,
    unified_staged_worker_v214,
    update_eligibility_atomic_v166,
    validate_response_oracle_v218,
    validate_transition_schedule_v218,
    verify_proposal_journal_value_v218,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round218_phaseA"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, n_facts = 4, 64
    z0 = np.eye(d, dtype=np.float64)[0]
    qv = z0.astype(np.float32)
    cache = AuthBoundCompactCacheV218()

    # #1 Different-fact recovery regression: fact 2 at gen 1, fact 3 at gen 2 (rev 0->1!), after_idx_save
    with tempfile.TemporaryDirectory() as td_ref:
        ar, ids_r, Xr, Yr, *_ = _setup_store(Path(td_ref), "ref", "store-218", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*ar, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xr, Yr, ids_r, ckpt_version=1)["ok"]
        assert unified_staged_worker_v214(*ar, "S", "p1_f3", 3, 1, 0, z0, 0.55 * z0, Xr, Yr, ids_r, ckpt_version=2)["ok"]
        rconn = sqlite3.connect(ar[1])
        prow_f3 = rconn.execute(
            "SELECT prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep "
            "FROM proposals WHERE prop_id='p1_f3'"
        ).fetchone()
        rconn.close()

    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r218_df", "store-218", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        update_eligibility_atomic_v166(a[1], "S", 0, 1, "eligible", "init")
        publish_membership_snapshot_v179(a[1], "store-218", "S", 1, set(range(32)), set(range(32, n_facts)))
        sha_v1 = _file_sha256(Path(a[3]))
        op_args = (*a, "S", "p1_f3", 3, 1, 0, z0, 0.55 * z0, Xa, Ya, ids_a)
        orig_sha = _op_digest(op_args, {})
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending_apply')",
            prow_f3,
        )
        conn.execute("INSERT OR REPLACE INTO store_meta VALUES ('pending_op_digests_json', ?)", (json.dumps({"p1_f3": orig_sha}),))
        conn.execute("INSERT INTO pending_ckpt_intents VALUES (1, 'p1_f3', 2, ?)", (sha_v1,))
        conn.commit(); conn.close()

        # #3 Atomic pre-recovery read check under lock -> blocked!
        r_pre = cache.query_atomic_coherent_snapshot_v218(a[3], a[1], qv, "S", 7, 3, "store-218", 2, 1)
        rec1 = recover_and_reconcile_v218(a[1], a[3], journal_p=a[2])
        rec2 = recover_and_reconcile_v218(a[1], a[3], journal_p=a[2])
        rep1 = unified_staged_worker_v214(*op_args, ckpt_version=2)
        rep2 = unified_staged_worker_v214(*op_args, ckpt_version=2)
        jval = _validate_journal_before_mutate_v217(Path(a[2]), "S", None, None)
        val_ok = verify_proposal_journal_value_v218(a[1], a[2], "S", "p1_f3", expected_val=(0.55 * z0).tolist())
        # #5 Negative control: 0.35 vs 0.90 discrepancy MUST fail!
        val_bad = verify_proposal_journal_value_v218(a[1], a[2], "S", "p1_f3", expected_val=(0.90 * z0).tolist())
        r_post = cache.query_atomic_coherent_snapshot_v218(a[3], a[1], qv, "S", 7, 3, "store-218", 2, 1)

        item1_ok = (
            rec1.get("ok") is True and rec2.get("ok") is True and rec2.get("idempotent_noop") is True
            and rep1.get("ok") is True and rep2.get("ok") is True
            and jval["ok"] is True and jval["versions"] == [1, 2]
            and val_ok["ok"] is True and r_post.get("reason") is None
        )
        item3_ok = (r_pre.get("reason") == "incomplete_publication_pending_intent" and r_post.get("reason") is None)
        item5_ok = (val_ok["ok"] is True and val_bad["ok"] is False and val_bad["reason"] == "checkpoint_value_mismatch")

    # #2 Independent fact revisions vs checkpoint generations (up to gen=20)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r218_rg", "store-218", origin=0.0, n_facts=n_facts)
        f_revs: Dict[int, int] = {}
        ok_rg = True
        for gen in range(1, 21):
            fid = 2 if gen % 3 == 0 else (3 + (gen % 5))
            prev_r = f_revs.get(fid, 0)
            r = unified_staged_worker_v214(*a, "S", f"p{gen}", fid, prev_r + 1, prev_r, z0, 0.02 * z0, Xa, Ya, ids_a, ckpt_version=gen)
            if not r.get("ok"):
                ok_rg = False
            f_revs[fid] = prev_r + 1
        rec_rg = recover_and_reconcile_v218(a[1], a[3], journal_p=a[2])
        item2_ok = ok_rg and rec_rg.get("ok") is True and rec_rg.get("ckpt_version") == 20 and rec_rg.get("journal") == list(range(1, 21))

    # #4 Predecessor classification (intact v1 + pending p_v2, unrelated corruption)
    with tempfile.TemporaryDirectory() as td:
        a, ids_a, Xa, Ya, *_ = _setup_store(Path(td), "r218_pc", "store-218", origin=0.0, n_facts=n_facts)
        assert unified_staged_worker_v214(*a, "S", "p0", 2, 1, 0, z0, 0.35 * z0, Xa, Ya, ids_a, ckpt_version=1)["ok"]
        conn = sqlite3.connect(a[1])
        conn.execute(
            "INSERT INTO proposals (prop_id, session_id, policy_hash, fact_id, expected_base_rev, target_rev, "
            "x_q_json, m_base_json, target_json, alpha_j, stage_sizes_json, stage_weights_json, rep, status) "
            "VALUES ('p_f3', 'S', 'h', 3, 0, 1, '[1,0,0,0]', '[0,0,0,0]', '[0.55,0,0,0]', 0.01, '[]', '[]', 1, 'pending_apply')"
        )
        conn.commit(); conn.close()
        r_intact = recover_and_reconcile_v218(a[1], a[3], journal_p=a[2])
        Path(a[3]).write_bytes(b"CORRUPT")
        r_corrupt = recover_and_reconcile_v218(a[1], a[3], journal_p=a[2])
        item4_ok = (
            r_intact.get("ok") is True and r_intact.get("predecessor_intact") is True and r_intact.get("requires_retry") is True
            and r_corrupt.get("ok") is False and r_corrupt.get("reason") == "unrelated_checkpoint_corruption"
        )

    # #9 Frozen transition schedule enforcement (5 malformed controls + 1 valid)
    decl = ("G", "M", "A")
    good_obs = {k: {"attempted": 2, "succeeded": 2} for k in decl}
    t_checks = {
        "valid": (True, validate_transition_schedule_v218(decl, good_obs, 64_000, 63_996, 4, 0, 0)["ok"]),
        "missing": (False, validate_transition_schedule_v218(decl, {"G": {"attempted": 1, "succeeded": 1}}, 64_000, 64_000, 0, 0, 0)["ok"]),
        "negative": (False, validate_transition_schedule_v218(decl, {**good_obs, "G": {"attempted": 1, "succeeded": -1}}, 64_000, 64_000, 0, 0, 0)["ok"]),
        "suc_gt_att": (False, validate_transition_schedule_v218(decl, {**good_obs, "G": {"attempted": 1, "succeeded": 2}}, 64_000, 64_000, 0, 0, 0)["ok"]),
        "zero_att": (False, validate_transition_schedule_v218(decl, {**good_obs, "G": {"attempted": 0, "succeeded": 0}}, 64_000, 64_000, 0, 0, 0)["ok"]),
        "partial_fail": (False, validate_transition_schedule_v218(decl, {**good_obs, "G": {"attempted": 2, "succeeded": 1}}, 64_000, 63_999, 1, 0, 0)["ok"]),
    }
    item9_ok = all(e is g for e, g in t_checks.values())

    # #11 Complete independent response oracle
    base_ok = r_post
    def _mut(k: str, v: Any) -> Dict[str, Any]:
        m = copy.deepcopy(base_ok)
        m[k] = v
        return m
    o_checks = {
        "valid": (True, validate_response_oracle_v218(base_ok, "store-218", 2, 1, expected_comb=base_ok["comb"])["ok"]),
        "wrong_store": (False, validate_response_oracle_v218(base_ok, "store-OTHER", 2, 1)["ok"]),
        "reordered": (False, validate_response_oracle_v218(base_ok, "store-218", 2, 1, expected_comb=list(reversed(base_ok["comb"])))["ok"]),
        "wrong_gen": (False, validate_response_oracle_v218(base_ok, "store-218", 99, 1)["ok"]),
        "wrong_mv": (False, validate_response_oracle_v218(base_ok, "store-218", 2, 99)["ok"]),
        "revoked_leaked": (False, validate_response_oracle_v218(base_ok, "store-218", 2, 1, revoked_ids=[base_ok["comb"][0]])["ok"]),
        "nonempty_refusal": (False, validate_response_oracle_v218(_mut("reason", "stale"), "store-218", 2, 1, allow_error=True)["ok"]),
    }
    item11_ok = all(e is g for e, g in o_checks.values())

    all_ok = item1_ok and item2_ok and item3_ok and item4_ok and item5_ok and item9_ok and item11_ok
    payload: Dict[str, Any] = {
        "round": "218_phaseA",
        "commit": _git_head(),
        "review_commit": "bb07f14",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round218_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item1_diff_fact_recovery": {"ok": item1_ok, "journal": jval["versions"], "rec2_noop": bool(rec2.get("idempotent_noop"))},
        "item2_independent_rev_gen": {"ok": item2_ok, "max_gen": 20},
        "item3_atomic_pending_read": {"ok": item3_ok, "pre_reason": r_pre.get("reason")},
        "item4_predecessor_classification": {"ok": item4_ok, "intact_requires_retry": bool(r_intact.get("requires_retry")), "corrupt_reason": r_corrupt.get("reason")},
        "item5_value_verification": {"ok": item5_ok, "mismatch_reason": val_bad.get("reason")},
        "item9_transition_schedule": {"ok": item9_ok, "passed": sum(1 for e, g in t_checks.values() if e is g), "total": len(t_checks)},
        "item11_response_oracle": {"ok": item11_ok, "passed": sum(1 for e, g in o_checks.values() if e is g), "total": len(o_checks)},
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R218A ok={all_ok} #1={item1_ok} #2={item2_ok} #3={item3_ok} #4={item4_ok} #5={item5_ok} #9={item9_ok} #11={item11_ok} worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
