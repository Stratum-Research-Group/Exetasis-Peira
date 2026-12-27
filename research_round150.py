#!/usr/bin/env python3
"""
research_round150.py — Round 150 (Part 1) addressing Critical items #1-#2 and
High item #3 from review commit 57a4077:
  - #1 Critical: Independent checkpoint identity verification before replay.
        Substituted same-version foreign checkpoint (0.875 vs 0.425), older
        checkpoint, and newer-version checkpoint MUST all be rejected on replay
        (never blessed!). All 3 legitimate interrupted replacement boundaries
        (`after_stage_saved`, `after_idx_save`, `after_journal`) still recover
        cleanly across double retry with matching digest and no duplicate spend.
  - #2 Critical: Immutable predecessor bound to request identity. Changed
        (`unrelated`), omitted (`None`), and newly added predecessors are all
        rejected explicitly with zero mutation and zero extra ledger charge.
        Exact legitimate retries stay idempotent.
  - #3 High: Production unified bounded sparse-mask top-k selector
        (`unified_bounded_eligible_topk_v150`) across k in {1, 4, 5, 16} and
        eligible counts in {0, 1, 2, 3, 4, 5, 10, 50} with ties and rescaled
        queries vs exact FP64 reference.

Exits non-zero if ANY check fails!
Writes runs_v3/research_round150/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, RiskBudgetLedger, VersionedProvisionalMemoryV2
from research_round124 import RollingIndexMigrator
from round134_worker import unified_staged_worker_v134
from round135_worker import unified_staged_worker_v135
from round150_worker import (
    bind_store_identity,
    reconstruct_origin_verified_v150,
    retrieve_eligible_top_k,
    unified_bounded_eligible_topk_v150,
    unified_staged_worker_v150,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round150"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _setup_store(td: Path, name: str, store_id: str, origin: float = 0.125):
    root = td / name
    root.mkdir(parents=True, exist_ok=True)
    paths = [str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")]
    mig = RollingIndexMigrator()
    mig.mu_nat, mig.sd_nat, mig.mu_mig, mig.sd_mig = 0.0, 1.0, 0.0, 1.0
    Z = np.zeros((4, 4), dtype=np.float64)
    Z[0, 0] = origin
    Y = Z.astype(np.float32)
    ImmutableIndexStoreV2(mig, Y, Y.copy(), np.zeros(4, dtype=bool)).save_checkpoint(paths[3])
    Path(paths[4]).write_text(json.dumps(VersionedProvisionalMemoryV2(Z.copy()).save_state()))
    bind_store_identity(paths[3], paths[1], "S", store_id)
    ids = np.repeat(np.arange(32), 2)
    X = np.eye(4, dtype=np.float64)[ids % 4]
    Y_good = 2.0 * X
    x0 = np.eye(4, dtype=np.float64)[0]
    x1 = np.eye(4, dtype=np.float64)[1]
    return paths, ids, X, Y_good, x0, x1


def run_1_checkpoint_replay_integrity() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r150_0.125").hexdigest()
    q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    cuts = ("after_stage_saved", "after_idx_save", "after_journal")
    legit_passed = 0
    subst_results: Dict[str, bool] = {}

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # (a) Legitimate recovery across all 3 boundaries + double retry
        for cut in cuts:
            a, ids, X, Y_good, x0, x1 = _setup_store(tdir, f"legit_{cut}", f"legit-{cut}")
            try:
                unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            except ValueError:
                pass
            unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
            unified_staged_worker_v150(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
            reconstruct_origin_verified_v150(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)

            pid = os.fork()
            if pid == 0:
                def _hook(stage: str):
                    if stage == cut:
                        os._exit(73)
                try:
                    unified_staged_worker_v150(
                        *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                        hook=_hook, replaces_prop_id="succ",
                    )
                except Exception:
                    os._exit(99)
                os._exit(0)
            _, st_w = os.waitpid(pid, 0)
            ec = os.waitstatus_to_exitcode(st_w)

            r1 = unified_staged_worker_v150(
                *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                replaces_prop_id="succ",
            )
            t1 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            r2 = unified_staged_worker_v150(
                *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
                replaces_prop_id="succ",
            )
            t2 = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
            conn = sqlite3.connect(a[1])
            meta = dict(conn.execute("SELECT key, value FROM store_meta").fetchall())
            conn.close()
            if (
                ec == 73
                and r1["decision"] == "accept"
                and r2["decision"] == "accept"
                and r2["replayed"] is True
                and abs(r1["spent"] - r2["spent"]) < 1e-12
                and meta.get("ckpt_sha256") == _sha256_file(Path(a[3]))
                and t1[0]["fact_id"] == 0 and abs(t1[0]["score"] - 0.425) < 1e-6
                and t2[0]["fact_id"] == 0 and abs(t2[0]["score"] - 0.425) < 1e-6
            ):
                legit_passed += 1

        # (b) Same-version foreign checkpoint substitution (0.875 instead of 0.425)
        a, ids, X, Y_good, x0, x1 = _setup_store(tdir, "subst_same", "subst-same")
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v150(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        reconstruct_origin_verified_v150(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        unified_staged_worker_v150(
            *a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids,
            replaces_prop_id="succ",
        )
        orig_bytes = Path(a[3]).read_bytes()
        st_orig = ImmutableIndexStoreV2.load_checkpoint(a[3])
        # Build a forged same-version checkpoint serving 0.875
        Y_bad = st_orig._Y.copy()
        Y_bad[0, 0] = np.float32(0.875)
        mig_f = RollingIndexMigrator()
        mig_f.mu_nat, mig_f.sd_nat, mig_f.mu_mig, mig_f.sd_mig = 0.0, 1.0, 0.0, 1.0
        st_bad = ImmutableIndexStoreV2(mig_f, Y_bad, Y_bad.copy(), np.zeros(4, dtype=bool))
        st_bad._version = int(st_orig._version)
        st_bad._committed_keys = dict(st_orig._committed_keys)
        bad_tmp = tdir / "foreign_same.npz"
        st_bad.save_checkpoint(str(bad_tmp))
        shutil.copy2(bad_tmp, a[3])

        # Verify reader rejects, replay rejects, reader STILL rejects!
        def _raises(fn) -> bool:
            try:
                fn()
                return False
            except ValueError:
                return True

        subst_results["same_ver_reader_pre_rejected"] = _raises(lambda: retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1))
        subst_results["same_ver_replay_rejected"] = _raises(
            lambda: unified_staged_worker_v150(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
        )
        subst_results["same_ver_reader_post_rejected"] = _raises(lambda: retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1))

        # Restore genuine older checkpoint (version - 1) and test rejection
        st_old = ImmutableIndexStoreV2(mig_f, st_orig._Y.copy(), st_orig._Y.copy(), np.zeros(4, dtype=bool))
        st_old._version = max(0, int(st_orig._version) - 1)
        old_tmp = tdir / "foreign_old.npz"
        st_old.save_checkpoint(str(old_tmp))
        shutil.copy2(old_tmp, a[3])
        subst_results["older_ver_replay_rejected"] = _raises(
            lambda: unified_staged_worker_v150(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
        )

        # Newer version checkpoint (version + 1)
        st_new = ImmutableIndexStoreV2(mig_f, Y_bad.copy(), Y_bad.copy(), np.zeros(4, dtype=bool))
        st_new._version = int(st_orig._version) + 1
        new_tmp = tdir / "foreign_new.npz"
        st_new.save_checkpoint(str(new_tmp))
        shutil.copy2(new_tmp, a[3])
        subst_results["newer_ver_replay_rejected"] = _raises(
            lambda: unified_staged_worker_v150(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
        )

        # Restore genuine checkpoint and verify idempotent replay + readable 0.425
        Path(a[3]).write_bytes(orig_bytes)
        r_ok = unified_staged_worker_v150(*a, "S", "r_help", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
        t_ok = retrieve_eligible_top_k(a[3], a[1], "S", q0, k=1)
        subst_results["restored_genuine_ok"] = bool(r_ok["decision"] == "accept" and r_ok["replayed"] and abs(t_ok[0]["score"] - 0.425) < 1e-6)

    ok = (legit_passed == len(cuts)) and all(subst_results.values())
    print(f"  #1 checkpoint replay integrity | ok={ok} legit={legit_passed}/{len(cuts)} subst={subst_results}", flush=True)
    return {"legit_passed": legit_passed, "legit_total": len(cuts), "substitution_checks": subst_results, "ok": ok}


def run_2_predecessor_identity() -> Dict[str, Any]:
    proof = hashlib.sha256(b"proof_r150_pred").hexdigest()
    checks: Dict[str, bool] = {}

    def _raises(fn) -> bool:
        try:
            fn()
            return False
        except ValueError:
            return True

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        # Accept case: originally replaces_prop_id="succ"
        a, ids, X, Y_good, x0, x1 = _setup_store(tdir, "pred_acc", "pred-acc")
        try:
            unified_staged_worker_v134(*a, "S", "", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        except ValueError:
            pass
        unified_staged_worker_v135(*a, "S", "succ", 0, 1, 0, x0, 0.3 * x0, X, Y_good, ids)
        unified_staged_worker_v150(*a, "S", "other", 1, 1, 0, x1, 0.3 * x1, X, Y_good, ids)
        reconstruct_origin_verified_v150(a[1], a[2], a[3], a[4], "S", 0, 0.125 * x0, proof)
        r0 = unified_staged_worker_v150(*a, "S", "r_acc", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")
        spent_before = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
        checks["acc_changed_rejected"] = _raises(
            lambda: unified_staged_worker_v150(*a, "S", "r_acc", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="unrelated")
        )
        checks["acc_omitted_rejected"] = _raises(
            lambda: unified_staged_worker_v150(*a, "S", "r_acc", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id=None)
        )
        checks["acc_exact_idempotent"] = (
            unified_staged_worker_v150(*a, "S", "r_acc", 0, 2, 1, x0, 0.3 * x0, X, Y_good, ids, replaces_prop_id="succ")["replayed"] is True
        )
        spent_after = float(RiskBudgetLedger(a[0], session_id="S", total_budget=0.05).total_spent)
        checks["acc_no_extra_charge"] = (abs(spent_after - spent_before) < 1e-12 and r0["decision"] == "accept")

        # Reject case: originally replaces_prop_id=None, bad evidence Y_bad=-2*X
        b, ids2, X2, _, x02, _ = _setup_store(tdir, "pred_rej", "pred-rej", origin=0.0)
        Y_bad = -2.0 * X2
        r_rej = unified_staged_worker_v150(*b, "S", "r_rej", 0, 1, 0, x02, 0.3 * x02, X2, Y_bad, ids2, replaces_prop_id=None)
        spent_rej0 = float(RiskBudgetLedger(b[0], session_id="S", total_budget=0.05).total_spent)
        checks["rej_added_pred_rejected"] = _raises(
            lambda: unified_staged_worker_v150(*b, "S", "r_rej", 0, 1, 0, x02, 0.3 * x02, X2, Y_bad, ids2, replaces_prop_id="succ")
        )
        spent_rej1 = float(RiskBudgetLedger(b[0], session_id="S", total_budget=0.05).total_spent)
        checks["rej_no_extra_charge"] = (r_rej["decision"] == "reject" and abs(spent_rej1 - spent_rej0) < 1e-12)

    ok = all(checks.values())
    print(f"  #2 predecessor identity binding | ok={ok} checks={checks}", flush=True)
    return {"checks": checks, "ok": ok}


def run_3_sparse_bounded_selector() -> Dict[str, Any]:
    rng = np.random.default_rng(150300)
    N, d = 50, 32
    D = _norm_rows(rng.normal(size=(N, d))).astype(np.float32)
    # Create intentional exact ties on rows 0, 1, 2
    D[1] = D[0]
    D[2] = D[0]
    # Synthetic approximate scores with exact valid error radii
    noise = rng.normal(scale=0.01, size=(N, d)).astype(np.float32)
    D_hat = D + noise
    radii = np.linalg.norm(D.astype(np.float64) - D_hat.astype(np.float64), axis=1) + 1e-5
    scales = (0.1, 1.0, 3.5, 100.0)
    ks = (1, 4, 5, 16)
    elig_counts = (0, 1, 2, 3, 4, 5, 10, 50)
    total = 0
    matched = 0
    path_counts: Dict[str, int] = {}

    for sc in scales:
        q = (D[0].astype(np.float64) * sc)
        approx = D_hat.astype(np.float64) @ q
        exact_all = np.array([float(np.dot(D[i].astype(np.float64), q)) for i in range(N)], dtype=np.float64)
        for k in ks:
            for ne in elig_counts:
                mask = np.zeros(N, dtype=bool)
                if ne > 0:
                    mask[:ne] = True
                got_ids, n_scored, label = unified_bounded_eligible_topk_v150(
                    approx, radii, q, lambda idxs: D[idxs], mask, k=k, seed_k=16
                )
                path_counts[label] = path_counts.get(label, 0) + 1
                elig_idx = np.flatnonzero(mask)
                if len(elig_idx) == 0:
                    exp_ids = np.empty(0, dtype=np.int64)
                else:
                    ord_e = np.lexsort((elig_idx, -exact_all[elig_idx]))[:k]
                    exp_ids = elig_idx[ord_e]
                total += 1
                if np.array_equal(got_ids, exp_ids):
                    matched += 1

    ok = (matched == total)
    print(f"  #3 unified sparse bounded selector | ok={ok} matched={matched}/{total} paths={path_counts}", flush=True)
    return {"matched": matched, "total": total, "path_counts": path_counts, "ok": ok}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r1 = run_1_checkpoint_replay_integrity()
    r2 = run_2_predecessor_identity()
    r3 = run_3_sparse_bounded_selector()
    all_ok = bool(r1["ok"] and r2["ok"] and r3["ok"])
    res = {
        "protocol": "research_round150_part1_review_57a4077",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round150_worker.py"),
        "item_1_checkpoint_replay_integrity": r1,
        "item_2_predecessor_identity": r2,
        "item_3_sparse_bounded_selector": r3,
        "all_ok": all_ok,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(res, indent=2))
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"\nDone in {res['elapsed_seconds']:.2f}s. all_ok={all_ok}. Artifact: {res_p} (SHA-256: {_sha256_file(res_p)})")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
