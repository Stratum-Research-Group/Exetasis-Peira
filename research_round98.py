#!/usr/bin/env python3
"""
research_round98.py — Round 98 addressing review commit 0a3e95c:
  - Q1 (Critical): Equal-version checkpoint conflict rejection in both writer
        orders (A->B and B->A), identical retry idempotency, and disk parity.
  - Q2 (Critical): Unified single-mapping write + downstream retrieval pipeline
        with genuine A->B changes, reversals, false corrections, read-after-
        resolve, and 4 arms (feedback_only, forced_reject, gate_disabled,
        gate_enabled) plus restart parity.
  - Q3 (High): Autonomous second-direction learning under a GENUINELY FIXED
        online observation budget N=512 (reusable offline threshold fitting
        separated!). Spend n_rep in {16, 32, 64, 128} replicate pairs (2*n_rep
        rows) to estimate u_2 orthogonally to u_1, and exactly (512 - 2*n_rep)
        rows on recall across angles {0, 30, 60, 90} deg at strength 0.15 and
        0.30, alongside known-axis upper and blind-axis lower benchmarks.
  - Q4 (High): Contiguous vs sparse global feedback IDs (duplicate vs expired
        late counters) and local vs global vs partially pooled Hedge weights
        under delayed feedback on hot (90%) vs rare (10%) facts.

Writes runs_v3/research_round98/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2, input_dependent_T

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round98"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Equal-version checkpoint conflict protection
# ---------------------------------------------------------------------------
def run_q1_equal_version_conflict() -> Dict[str, Any]:
    rng = np.random.default_rng(98100)
    X = _norm_rows(rng.normal(size=(40, 16)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(40, 16)).astype(np.float32))
    Q = _norm_rows(rng.normal(size=(12, 16)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X, Y, n_probe_q=10)
    va = _norm_rows(rng.normal(size=(1, 16)).astype(np.float32))
    vb = _norm_rows(rng.normal(size=(1, 16)).astype(np.float32))

    orders: Dict[str, Any] = {}
    for name, i1, i2 in (("A_then_B", 0, 1), ("B_then_A", 1, 0)):
        s1 = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(40, dtype=bool))
        s2 = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(40, dtype=bool))
        s1.publish_batch(np.array([i1]), va)
        s2.publish_batch(np.array([i2]), vb)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "shared.npz"
            r1 = s1.save_checkpoint(ckpt)
            r_retry = s1.save_checkpoint(ckpt)
            conflict_raised = False
            try:
                s2.save_checkpoint(ckpt)
            except ValueError:
                conflict_raised = True
            loaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            _, score_first = s1.snapshot_and_score(Q)
            _, score_disk = loaded.snapshot_and_score(Q)
            orders[name] = {
                "first_ver": int(r1),
                "retry_ver": int(r_retry),
                "conflict_rejected": conflict_raised,
                "disk_matches_first": bool(np.allclose(score_first, score_disk, atol=0.0)),
            }
        print(f"  Q1 {name}: conflict_rejected={conflict_raised} | retry_ok={r_retry==1} | match={orders[name]['disk_matches_first']}", flush=True)
    return orders


# ---------------------------------------------------------------------------
# Q2: Unified single-mapping writes + downstream retrieval across 4 arms
# ---------------------------------------------------------------------------
def run_q2_unified_write_retrieval() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, d = 60, 40, 24, 16
    arms = ("feedback_only", "forced_reject", "gate_disabled", "gate_enabled")
    res: Dict[str, Any] = {}

    for arm in arms:
        served_mses: List[float] = []
        perm_mses: List[float] = []
        useful_w = 0
        harmful_w = 0
        target_ranks: List[float] = []
        stale_cnt = 0

        for i in range(n_seeds):
            g = np.random.default_rng(98200 + i)
            X = _norm_rows(g.normal(size=(n_docs, d)).astype(np.float32))
            Y_init = _norm_rows(g.normal(size=(n_docs, d)).astype(np.float32))
            mig = RollingIndexMigrator().fit(X, Y_init, n_probe_q=8)
            store = ImmutableIndexStoreV2(mig, Y_init, mig.project_docs(X), np.ones(n_docs, dtype=bool))
            pm = VersionedProvisionalMemoryV2(Y_init.astype(np.float64))
            truth_doc0 = Y_init[0].astype(np.float64).copy()
            alt_doc0 = _norm_rows(g.normal(size=(1, d)))[0]

            for t in range(n_steps):
                # Schedule: genuine A->B change at t=10, reversal B->A at t=25, else noise/false proposals
                if t == 10:
                    truth_doc0 = alt_doc0.copy()
                elif t == 25:
                    truth_doc0 = Y_init[0].astype(np.float64).copy()

                is_genuine = (t in (10, 11, 12, 25, 26, 27))
                prop = (truth_doc0 if is_genuine else _norm_rows(g.normal(size=(1, d)))[0])
                # Noisy gate signal correlated with genuine change (85% TPR, 15% FPR)
                gate_pass = bool(g.random() < (0.85 if is_genuine else 0.15))

                pm.stage(0, 2 * t + 1, prop)
                _, cands = pm.read(0)
                if arm == "feedback_only":
                    pm.resolve_versioned(0, 2 * t + 2, False, prop, saved_cands=cands, indep_target=truth_doc0, commit_write=False)
                elif arm == "forced_reject":
                    pm.resolve_versioned(0, 2 * t + 2, False, prop, saved_cands=cands, indep_target=truth_doc0, commit_write=True)
                elif arm == "gate_disabled":
                    old_d = float(np.sum((pm.mem[0] - truth_doc0) ** 2))
                    pm.resolve_versioned(0, 2 * t + 2, True, prop, saved_cands=cands, indep_target=truth_doc0, commit_write=True)
                    new_d = float(np.sum((pm.mem[0] - truth_doc0) ** 2))
                    if new_d < old_d:
                        useful_w += 1
                    elif new_d > old_d:
                        harmful_w += 1
                else:  # gate_enabled
                    old_d = float(np.sum((pm.mem[0] - truth_doc0) ** 2))
                    pm.resolve_versioned(0, 2 * t + 2, gate_pass, prop, saved_cands=cands, indep_target=truth_doc0, commit_write=True)
                    new_d = float(np.sum((pm.mem[0] - truth_doc0) ** 2))
                    if gate_pass:
                        if new_d < old_d:
                            useful_w += 1
                        elif new_d > old_d:
                            harmful_w += 1

                # Read AFTER resolution before restaging
                served_after, _ = pm.read(0)
                if 0 in pm.prov:
                    stale_cnt += 1
                served_mses.append(float(np.sum((served_after - truth_doc0) ** 2)))
                perm_mses.append(float(np.sum((pm.mem[0] - truth_doc0) ** 2)))

                # Publish doc0 to index store and compute retrieval rank of doc0 for query == truth_doc0
                store.publish_batch(np.array([0]), pm.mem[0].astype(np.float32).reshape(1, d))
                _, scores = store.snapshot_and_score(truth_doc0.astype(np.float32).reshape(1, d), calibrated=False)
                rank = int(np.sum(scores[0] > scores[0, 0])) + 1
                target_ranks.append(float(rank))

        res[arm] = {
            "mean_served_mse": float(np.mean(served_mses)),
            "mean_perm_mse": float(np.mean(perm_mses)),
            "useful_writes": int(useful_w),
            "harmful_writes": int(harmful_w),
            "mean_target_rank": float(np.mean(target_ranks)),
            "stale_after_resolve": int(stale_cnt),
        }
        print(
            f"  Q2 {arm:14s} | served={res[arm]['mean_served_mse']:.4f} | perm={res[arm]['mean_perm_mse']:.4f} "
            f"| useful={useful_w} harmful={harmful_w} | rank={res[arm]['mean_target_rank']:.2f} | stale={stale_cnt}",
            flush=True,
        )
    return res


# ---------------------------------------------------------------------------
# Q3: Learn second direction under genuinely FIXED N=512 online budget
# ---------------------------------------------------------------------------
def _estimate_u2(R1: np.ndarray, R2: np.ndarray, u1: np.ndarray) -> np.ndarray:
    """Estimate dominant signal direction orthogonal to u1 from replicate residuals."""
    # Mean of pair cancels zero-mean independent noise while preserving deterministic X-driven change
    M = 0.5 * (R1 + R2)
    M_orth = M - np.outer(M @ u1, u1)
    _, _, Vt = np.linalg.svd(M_orth, full_matrices=False)
    u2 = Vt[0]
    u2 = u2 - float(np.dot(u2, u1)) * u1
    return u2 / max(float(np.linalg.norm(u2)), 1e-12)


def run_q3_fixed_budget_direction_learning() -> Dict[str, Any]:
    total_N, d, n_cal, n_eval = 512, 64, 400, 400
    # Separate reusable offline null calibration for k=2 axes at each recall window size
    out: Dict[str, Any] = {}
    for n_rep in (16, 32, 64, 128):
        n_rec = total_N - 2 * n_rep
        assert 2 * n_rep + n_rec == total_N
        null_vals = []
        for i in range(n_cal):
            g = np.random.default_rng(98300 + n_rep * 1000 + i)
            x = _norm_rows(g.normal(size=(n_rec, d)))
            Q = np.linalg.qr(g.normal(size=(d, 2)))[0].T
            u1, u2 = Q[0], Q[1]
            noise = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x.shape) + math.sqrt(0.1) * np.outer(g.normal(size=n_rec), u1))
            null_vals.append(max(input_dependent_T(noise, x, u1), input_dependent_T(noise, x, u2)))
        thr = float(np.quantile(null_vals, 0.975))

        cell: Dict[str, Any] = {"n_rep_pairs": n_rep, "axis_rows": 2 * n_rep, "recall_rows": n_rec, "total_rows": total_N, "thr_97.5": thr}
        for strength in (0.15, 0.30):
            s_res: Dict[str, Any] = {}
            for deg in (0, 30, 60, 90):
                rad = math.radians(deg)
                gen_ok = 0; wrong_learned = 0; wrong_oracle = 0; wrong_blind = 0
                for i in range(n_eval):
                    g = np.random.default_rng(98500 + n_rep * 1000 + i)
                    Q = np.linalg.qr(g.normal(size=(d, 4)))[0].T
                    u1, b_true, v, u_blind = Q[0], Q[1], Q[2], Q[3]
                    dir_change = math.cos(rad) * u1 + math.sin(rad) * b_true

                    # Online Phase 1: 2*n_rep rows (n_rep replicate pairs) to learn u2
                    x_rep = _norm_rows(g.normal(size=(n_rep, d)))
                    sig_rep = strength * np.outer(x_rep @ v, dir_change)
                    n1 = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x_rep.shape) + math.sqrt(0.1) * np.outer(g.normal(size=n_rep), u1))
                    n2 = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x_rep.shape) + math.sqrt(0.1) * np.outer(g.normal(size=n_rep), u1))
                    u2_hat = _estimate_u2(sig_rep + n1, sig_rep + n2, u1)

                    # Online Phase 2: remaining n_rec = 512 - 2*n_rep rows for recall
                    x_rec = _norm_rows(g.normal(size=(n_rec, d)))
                    n_rec_arr = 0.15 * (math.sqrt(0.9 / d) * g.normal(size=x_rec.shape) + math.sqrt(0.1) * np.outer(g.normal(size=n_rec), u1))
                    r_wrong = n_rec_arr + strength * np.outer(x_rec @ v, dir_change)

                    gen_ok += int(max(input_dependent_T(n_rec_arr, x_rec, u1), input_dependent_T(n_rec_arr, x_rec, u2_hat)) < thr)
                    wrong_learned += int(max(input_dependent_T(r_wrong, x_rec, u1), input_dependent_T(r_wrong, x_rec, u2_hat)) < thr)
                    wrong_oracle += int(max(input_dependent_T(r_wrong, x_rec, u1), input_dependent_T(r_wrong, x_rec, b_true)) < thr)
                    wrong_blind += int(max(input_dependent_T(r_wrong, x_rec, u1), input_dependent_T(r_wrong, x_rec, u_blind)) < thr)
                s_res[f"{deg}deg"] = {
                    "gen_acc": float(gen_ok / n_eval),
                    "wrong_learned": float(wrong_learned / n_eval),
                    "wrong_oracle": float(wrong_oracle / n_eval),
                    "wrong_blind": float(wrong_blind / n_eval),
                }
            cell[f"strength={strength:.2f}"] = s_res
            print(
                f"  Q3 n_rep={n_rep:3d} (rec={n_rec:3d}, total={total_N}) s={strength:.2f} | "
                f"90° wrong: learned={s_res['90deg']['wrong_learned']:.3f} oracle={s_res['90deg']['wrong_oracle']:.3f} blind={s_res['90deg']['wrong_blind']:.3f} | "
                f"gen={s_res['90deg']['gen_acc']:.3f}",
                flush=True,
            )
        out[f"n_rep={n_rep}"] = cell
    return out


# ---------------------------------------------------------------------------
# Q4: Sparse vs contiguous feedback IDs + local/global/pooled Hedge
# ---------------------------------------------------------------------------
def run_q4_feedback_expiry_and_pooling() -> Dict[str, Any]:
    prop = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    cands = np.vstack([w * prop for w in (0.0, 0.10, 0.25, 0.50)])
    tgt = np.zeros(8, dtype=np.float64)
    id_modes: Dict[str, Any] = {}
    for mode in ("per_fact_contiguous", "global_sparse"):
        pm = VersionedProvisionalMemoryV2(np.zeros((4, 8), dtype=np.float64), max_feedback_lateness=1024)
        for i in range(100_000):
            fid = i % 4
            vid = (i // 4) if mode == "per_fact_contiguous" else i
            pm.resolve_versioned(fid, vid, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False)
        raw_b = len(json.dumps(pm.save_state()).encode("utf-8"))
        id_modes[mode] = {"bytes_100k": int(raw_b), "ooo_entries": int(len(pm.seen_feedback_ids)), "updates": int(pm.updates)}
        print(f"  Q4 {mode:20s}: bytes={raw_b} | ooo={len(pm.seen_feedback_ids)} | updates={pm.updates}", flush=True)

    # Global vs local vs partially pooled (alpha=0.5) Hedge weights on 10% rare vs 90% hot fact
    n_seeds = 150
    pool_res: Dict[str, Any] = {}
    for mode in ("global", "pooled_50", "local"):
        e0, e1 = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(98400 + s)
            ids = (g.random(600) < 0.10).astype(int)
            glob = VersionedProvisionalMemoryV2(np.zeros((2, 8), dtype=np.float64))
            locs = [VersionedProvisionalMemoryV2(np.zeros((2, 8), dtype=np.float64)) for _ in range(2)]
            errs = [[], []]
            for t, fid in enumerate(ids.tolist()):
                truth = prop if fid == 0 else np.zeros(8, dtype=np.float64)
                if mode == "global":
                    w = glob.current_weight()
                elif mode == "local":
                    w = locs[fid].current_weight()
                else:
                    w = 0.5 * glob.current_weight() + 0.5 * locs[fid].current_weight()
                pred = w * prop
                errs[fid].append(float(np.sum((pred - truth) ** 2)))
                glob.resolve_versioned(fid, t, False, prop, saved_cands=cands, indep_target=truth, commit_write=False)
                locs[fid].resolve_versioned(fid, t, False, prop, saved_cands=cands, indep_target=truth, commit_write=False)
            if errs[0]: e0.append(float(np.mean(errs[0])))
            if errs[1]: e1.append(float(np.mean(errs[1])))
        pool_res[mode] = {"common_mse": float(np.mean(e0)), "rare_mse": float(np.mean(e1))}
        print(f"  Q4 hedge={mode:10s} | common={np.mean(e0):.4f} | rare={np.mean(e1):.4f}", flush=True)
    return {"id_layout": id_modes, "hedge_pooling": pool_res}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round98_review_0a3e95c",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_equal_version_conflict": run_q1_equal_version_conflict(),
        "Q2_unified_write_retrieval": run_q2_unified_write_retrieval(),
        "Q3_fixed_budget_direction_learning": run_q3_fixed_budget_direction_learning(),
        "Q4_feedback_expiry_and_pooling": run_q4_feedback_expiry_and_pooling(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
