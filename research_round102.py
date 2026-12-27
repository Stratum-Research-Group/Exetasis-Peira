#!/usr/bin/env python3
"""
research_round102.py — Round 102 addressing review commit 2a682aa:
  - Q1 (Critical): Verify estimate_update_gain (G = 2*delta^T(y-m) - ||delta||^2)
        using ESTIMATED noise scale sigma_hat from independent verification
        residuals (no oracle sigma!) on equal 64-observation budget:
        uncond_64, uncond_32, gain_no_margin, gain_margin_oracle_sigma, and
        gain_margin_est_sigma (40 fresh seeds, A -> B -> A).
  - Q2 (Critical): Actual ImmutableIndexStoreV2 publication & retrieval across
        ALL 20 documents (5 changing / 15 unrelated) using streaming previous-
        window proposals, independent held-out queries, and checkpoint restart
        parity.
  - Q3 (High): Row-order invariance of grouped_T (exact 0/8/16 urad all-6
        permutations rejected + 50 random permutations of valid groups match to
        < 1e-12).
  - Q4 (High): Prediction-time delayed feedback scoring for adaptive_loss_blend
        vs global, pooled_50, count_weighted, and local across delay in
        {0, 100, 500} steps (50 hot=90%, 50 rare=10%, balanced reliability).

Writes runs_v3/research_round102/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    estimate_update_gain,
    grouped_T,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round102"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Write-benefit gate G with ESTIMATED noise scale sigma_hat (no oracle!)
# ---------------------------------------------------------------------------
def run_q1_update_gain_est_sigma() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, n_chg, d, sigma = 40, 32, 20, 5, 16, 0.05
    arms = ("uncond_64", "uncond_32", "gain_no_margin", "gain_oracle_sigma", "gain_est_sigma")
    agg: Dict[str, Dict[str, List[float]]] = {
        a: {"served": [], "rank": [], "u": [], "h": [], "skip_u": []} for a in arms
    }
    tie_tol = 1e-12

    for i in range(n_seeds):
        g = np.random.default_rng(102100 + i)
        QA, _ = np.linalg.qr(g.normal(size=(d, d)))
        QB, _ = np.linalg.qr(g.normal(size=(d, d)))
        doc_X = _norm_rows(g.normal(size=(n_docs, d)))
        init_Y = (doc_X @ QA.T).astype(np.float64)

        steps = []
        for t in range(n_steps):
            D_true = QB if (8 <= t < 20) else QA
            X_all = _norm_rows(g.normal(size=(64, d)))
            Y_all = X_all @ D_true.T + sigma * g.normal(size=(64, d)) / math.sqrt(d)
            # Separate 32-fit / 32-verify split (equal 64 total budget!)
            Xf, Yf = X_all[:32], Y_all[:32]
            Xv, Yv = X_all[32:], Y_all[32:]
            # Least-squares fit (general non-orthogonal compatible)
            D_64 = np.linalg.lstsq(X_all, Y_all, rcond=None)[0].T
            D_32 = np.linalg.lstsq(Xf, Yf, rcond=None)[0].T
            # Estimate target y_hat and noise sigma_hat STRICTLY from held-out (Xv, Yv)!
            Xv_pinv = np.linalg.pinv(Xv)
            M_v = (Xv_pinv @ Yv).T  # shape (d, d)
            res_v = Yv - Xv @ M_v.T
            dof = max(Xv.shape[0] - d, 1)
            sigma_hat = float(np.linalg.norm(res_v) / math.sqrt(dof))

            truths = doc_X[:n_chg] @ D_true.T
            q_indep = _norm_rows(truths + 0.25 * g.normal(size=truths.shape) / math.sqrt(d))
            steps.append((D_64, D_32, Xv_pinv, Yv, sigma_hat, truths, q_indep))

        for arm in arms:
            mem = init_Y.copy()
            u_c = h_c = skip_u = 0
            se_l, rk_l = [], []
            for D_64, D_32, Xv_pinv, Yv, sigma_hat, truths, q_indep in steps:
                D_use = D_64 if arm == "uncond_64" else D_32
                for fid in range(n_chg):
                    m = mem[fid]
                    prop = doc_X[fid] @ D_use.T
                    delta = 0.3 * (prop - m)
                    old_d = float(np.sum((m - truths[fid]) ** 2))
                    new_d = float(np.sum((m + delta - truths[fid]) ** 2))
                    would_help = (new_d < old_d - tie_tol)

                    if arm in ("uncond_64", "uncond_32"):
                        acc = True
                    else:
                        h_vec = doc_X[fid] @ Xv_pinv
                        y_hat = h_vec @ Yv
                        h_norm = float(np.linalg.norm(h_vec))
                        if arm == "gain_no_margin":
                            _, _, acc = estimate_update_gain(m, delta, y_hat, se_y=0.0, z_margin=0.0)
                        elif arm == "gain_oracle_sigma":
                            se_y = sigma * h_norm / math.sqrt(d)
                            _, _, acc = estimate_update_gain(m, delta, y_hat, se_y=se_y, z_margin=1.645)
                        else:  # gain_est_sigma (NO oracle sigma!)
                            se_y = sigma_hat * h_norm / math.sqrt(d)
                            _, _, acc = estimate_update_gain(m, delta, y_hat, se_y=se_y, z_margin=1.645)

                    if acc:
                        mem[fid] = m + delta
                        if would_help: u_c += 1
                        elif new_d > old_d + tie_tol: h_c += 1
                    elif would_help:
                        skip_u += 1

                    se_l.append(float(np.sum((mem[fid] - truths[fid]) ** 2)))
                    sc = mem @ q_indep[fid]
                    rk_l.append(float(int(np.sum(sc > sc[fid])) + 1))

            agg[arm]["served"].append(float(np.mean(se_l)))
            agg[arm]["rank"].append(float(np.mean(rk_l)))
            agg[arm]["u"].append(float(u_c)); agg[arm]["h"].append(float(h_c)); agg[arm]["skip_u"].append(float(skip_u))

    out: Dict[str, Any] = {}
    for arm in arms:
        out[arm] = {
            "mean_served_mse": float(np.mean(agg[arm]["served"])),
            "mean_rank": float(np.mean(agg[arm]["rank"])),
            "useful": int(np.sum(agg[arm]["u"])),
            "harmful": int(np.sum(agg[arm]["h"])),
            "skipped_useful": int(np.sum(agg[arm]["skip_u"])),
        }
        print(
            f"  Q1 {arm:18s} | served={out[arm]['mean_served_mse']:.4f} | rank={out[arm]['mean_rank']:.2f} "
            f"| u/h={out[arm]['useful']}/{out[arm]['harmful']} | skip_u={out[arm]['skipped_useful']}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Actual ImmutableIndexStoreV2 publication & ALL-20-doc retrieval + restart
# ---------------------------------------------------------------------------
def run_q2_actual_index_retrieval() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, n_chg, d, sigma = 20, 24, 20, 5, 16, 0.05
    arms = ("uncond_prev", "gain_est_sigma_prev")
    out: Dict[str, Any] = {}
    for arm in arms:
        ranks, mses, max_restart_diff = [], [], 0.0
        useful = harmful = 0
        for i in range(n_seeds):
            g = np.random.default_rng(102200 + i)
            QA, _ = np.linalg.qr(g.normal(size=(d, d)))
            QB, _ = np.linalg.qr(g.normal(size=(d, d)))
            doc_X = _norm_rows(g.normal(size=(n_docs, d)))
            Y0 = (doc_X @ QA.T).astype(np.float32)
            mig = RollingIndexMigrator().fit(doc_X.astype(np.float32), Y0, n_probe_q=8)
            store = ImmutableIndexStoreV2(mig, Y0, mig.project_docs(doc_X.astype(np.float32)), np.ones(n_docs, dtype=bool))
            D_prev = QA.copy()

            for t in range(n_steps):
                D_true = QB if (6 <= t < 16) else QA
                Xv = _norm_rows(g.normal(size=(40, d)))
                Yv = Xv @ D_true.T + sigma * g.normal(size=(40, d)) / math.sqrt(d)
                Xv_pinv = np.linalg.pinv(Xv)
                M_v = (Xv_pinv @ Yv).T
                sigma_hat = float(np.linalg.norm(Yv - Xv @ M_v.T) / math.sqrt(max(40 - d, 1)))

                upd_idx, upd_vecs = [], []
                for fid in range(n_chg):
                    m = store._Y[fid].astype(np.float64)
                    prop = doc_X[fid] @ D_prev.T
                    delta = 0.3 * (prop - m)
                    truth = doc_X[fid] @ D_true.T
                    if arm == "uncond_prev":
                        acc = True
                    else:
                        h_vec = doc_X[fid] @ Xv_pinv
                        y_hat = h_vec @ Yv
                        se_y = sigma_hat * float(np.linalg.norm(h_vec)) / math.sqrt(d)
                        _, _, acc = estimate_update_gain(m, delta, y_hat, se_y=se_y, z_margin=1.645)
                    if acc:
                        old_d = float(np.sum((m - truth) ** 2))
                        new_d = float(np.sum((m + delta - truth) ** 2))
                        if new_d < old_d: useful += 1
                        elif new_d > old_d: harmful += 1
                        upd_idx.append(fid)
                        upd_vecs.append((m + delta).astype(np.float32))
                if upd_idx:
                    store.publish_batch(np.asarray(upd_idx), np.vstack(upd_vecs))

                # Score ALL 20 documents via actual ImmutableIndexStoreV2
                truths = (doc_X[:n_chg] @ D_true.T).astype(np.float32)
                q_all = _norm_rows(truths + 0.25 * g.normal(size=truths.shape).astype(np.float32) / math.sqrt(d))
                _, scores = store.snapshot_and_score(q_all, calibrated=False)
                for fid in range(n_chg):
                    ranks.append(float(int(np.sum(scores[fid] > scores[fid, fid])) + 1))
                    mses.append(float(np.sum((store._Y[fid] - truths[fid]) ** 2)))
                D_prev = M_v  # strictly causal: next step uses previous window's fit

            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / "idx.npz"
                store.save_checkpoint(ckpt)
                reloaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                q_chk = _norm_rows(g.normal(size=(5, d)).astype(np.float32))
                _, s_l = store.snapshot_and_score(q_chk, calibrated=False)
                _, s_d = reloaded.snapshot_and_score(q_chk, calibrated=False)
                max_restart_diff = max(max_restart_diff, float(np.max(np.abs(s_l - s_d))))

        out[arm] = {
            "mean_mse": float(np.mean(mses)),
            "mean_rank_20docs": float(np.mean(ranks)),
            "useful": useful,
            "harmful": harmful,
            "max_restart_diff": max_restart_diff,
        }
        print(
            f"  Q2 {arm:20s} | mse={out[arm]['mean_mse']:.4f} | rank20={out[arm]['mean_rank_20docs']:.2f} "
            f"| u/h={useful}/{harmful} | restart_diff={max_restart_diff:.6f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Row-order invariance of grouped_T
# ---------------------------------------------------------------------------
def run_q3_row_order_invariance() -> Dict[str, Any]:
    angs = (0.0, 8e-6, 16e-6)
    vecs = np.array([[math.cos(a), math.sin(a), 0.0] for a in angs], dtype=np.float64)
    R = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=np.float64)
    gids = np.zeros(3, dtype=np.int64)
    rejected = 0
    for perm in itertools.permutations((0, 1, 2)):
        try:
            grouped_T(R[list(perm)], vecs[list(perm)], gids, input_tol=1e-5)
        except ValueError:
            rejected += 1

    # 50 random permutations of valid grouped data
    rng = np.random.default_rng(102300)
    Xp = _norm_rows(rng.normal(size=(32, 16)))
    X = np.vstack([Xp, Xp])
    Rm = rng.normal(size=(64, 16))
    gid_v = np.concatenate([np.arange(32), np.arange(32)])
    ref = grouped_T(Rm, X, gid_v)
    max_diff = 0.0
    for _ in range(50):
        p = rng.permutation(64)
        max_diff = max(max_diff, abs(grouped_T(Rm[p], X[p], gid_v[p]) - ref))
    print(f"  Q3 diam_rejected={rejected}/6 | valid_perm_max_diff={max_diff:.3e}", flush=True)
    return {"diam_rejected_all_6": rejected, "valid_perm_max_diff": max_diff}


# ---------------------------------------------------------------------------
# Q4: Prediction-time delayed feedback scoring across delay in {0, 100, 500}
# ---------------------------------------------------------------------------
def run_q4_prediction_time_delayed_hedge() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare = 20, 1500, 50, 50
    n_facts = n_hot + n_rare
    p_vec = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    c8 = np.vstack([w * p_vec for w in (0.0, 0.10, 0.25, 0.50)])
    reliable = np.zeros(n_facts, dtype=bool)
    reliable[: n_hot // 2] = True
    reliable[n_hot : n_hot + n_rare // 2] = True

    out: Dict[str, Any] = {}
    for delay in (0, 100, 500):
        d_res: Dict[str, Any] = {}
        for mode in ("global", "pooled_50", "count_weighted", "local", "adaptive_pred_time"):
            eh, er = [], []
            for s in range(n_seeds):
                g = np.random.default_rng(102400 + s)
                glob = VersionedProvisionalMemoryV2(np.zeros((n_facts, 8), dtype=np.float64))
                locs = [VersionedProvisionalMemoryV2(np.zeros((1, 8), dtype=np.float64)) for _ in range(n_facts)]
                arrived = np.zeros(n_facts, dtype=np.int64)
                alphas = np.array([0.0, 0.5, 1.0], dtype=np.float64)
                log_a = np.zeros((n_facts, 3), dtype=np.float64)
                # Queue saves (due_t, fid, vid, tgt, wg_at_pred, wl_at_pred)
                pending: deque[Tuple[int, int, int, np.ndarray, float, float]] = deque()
                hot_e, rare_e = [], []

                for t in range(n_steps):
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_vid, p_tgt, wg_p, wl_p = pending.popleft()
                        losses_a = np.array(
                            [float(np.sum((((1.0 - a) * wg_p + a * wl_p) * p_vec - p_tgt) ** 2)) for a in alphas]
                        )
                        log_a[p_fid] = 0.95 * log_a[p_fid] - 2.0 * losses_a
                        log_a[p_fid] -= np.max(log_a[p_fid])
                        glob.resolve_versioned(p_fid, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                        locs[p_fid].resolve_versioned(0, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                        arrived[p_fid] += 1

                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = p_vec if reliable[fid] else np.zeros(8, dtype=np.float64)
                    wg = glob.current_weight(); wl = locs[fid].current_weight()
                    if mode == "global": w = wg
                    elif mode == "local": w = wl
                    elif mode == "pooled_50": w = 0.5 * wg + 0.5 * wl
                    elif mode == "count_weighted":
                        a = arrived[fid] / (arrived[fid] + 5.0)
                        w = (1.0 - a) * wg + a * wl
                    else:
                        pa = np.exp(log_a[fid]); pa /= np.sum(pa)
                        a = float(np.dot(pa, alphas))
                        w = (1.0 - a) * wg + a * wl
                    (rare_e if is_rare else hot_e).append(float(np.sum((w * p_vec - truth) ** 2)))
                    if g.random() < 0.25:
                        pending.append((t + delay, fid, t, truth, wg, wl))
                eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
            d_res[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
            print(f"  Q4 delay={delay:3d} {mode:18s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
        out[f"delay={delay}"] = d_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round102_review_2a682aa",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_update_gain_est_sigma": run_q1_update_gain_est_sigma(),
        "Q2_actual_index_retrieval": run_q2_actual_index_retrieval(),
        "Q3_row_order_invariance": run_q3_row_order_invariance(),
        "Q4_prediction_time_delayed_hedge": run_q4_prediction_time_delayed_hedge(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
