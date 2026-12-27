#!/usr/bin/env python3
"""
research_round103.py — Round 103 addressing review commit 288e3f1:
  - Q1 (Critical): Coverage-checked identifiability across rank-deficient
        designs in d in {16, 32, 64, 128}: unidentifiable targets must abstain
        ("insufficient_coverage") while estimable targets in the SAME design
        still evaluate cleanly (exact 288e3f1 repro + random subspace sweep).
  - Q2 (Critical): Directional vs scalar gain uncertainty across anisotropic
        (80% variance in one coordinate, both axis-aligned and randomly rotated)
        and isotropic noise on 40 fresh paired streams (32 fit / 32 verify).
  - Q3 (High): Fresh-candidate equal-cost retrieval on ImmutableIndexStoreV2
        (40 obs/tick: current_40_uncond, current_20_uncond, current_20_plus_20_dir)
        including midstream checkpoint restart parity.
  - Q4 (High): Prediction-time delayed feedback sharing when reliability
        reverses midstream (while audits remain queued at delay=100!).

Writes runs_v3/research_round103/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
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
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2, verify_write_with_coverage

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round103"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Coverage-checked identifiability across d in {16, 32, 64, 128}
# ---------------------------------------------------------------------------
def run_q1_coverage_check() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for d in (16, 32, 64, 128):
        g = np.random.default_rng(103100 + d)
        Id = np.eye(d, dtype=np.float64)
        # Design omits last coordinate e_d, repeated twice so nu > 0
        Xv = np.vstack([Id[: d - 1], Id[: d - 1]])
        Yv = Xv.copy()
        n_miss_abstain = 0
        n_est_allow = 0
        for _ in range(100):
            x_miss = Id[d - 1]
            ok_m, r_m, _, _ = verify_write_with_coverage(x_miss, x_miss, -0.3 * x_miss, Xv, Yv)
            if not ok_m and r_m == "insufficient_coverage":
                n_miss_abstain += 1
            x_est = _norm_rows(np.concatenate([g.normal(size=d - 1), [0.0]]).reshape(1, d))[0]
            ok_e, r_e, _, _ = verify_write_with_coverage(x_est, np.zeros(d), 0.3 * x_est, Xv, Yv)
            if ok_e and r_e == "ok":
                n_est_allow += 1
        out[f"d={d}"] = {
            "missing_abstained": n_miss_abstain,
            "estimable_allowed": n_est_allow,
            "trials": 100,
        }
        print(f"  Q1 d={d:3d} | missing_abstained={n_miss_abstain}/100 | estimable_allowed={n_est_allow}/100", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q2: Directional vs scalar gain uncertainty across noise structures
# ---------------------------------------------------------------------------
def run_q2_directional_uncertainty() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, n_chg, d, total_sig = 40, 32, 20, 5, 16, 0.05
    t_mult = 1.745884
    out: Dict[str, Any] = {}

    for noise_kind in ("isotropic", "aniso_axis_80pct", "aniso_rotated_80pct"):
        res_k: Dict[str, Any] = {}
        for mode in ("unconditional", "scalar_1645", "scalar_1746", "directional_1746"):
            harm = useful = skip_u = 0
            dmg_sum = 0.0
            for i in range(n_seeds):
                g = np.random.default_rng(103200 + i)
                QA, _ = np.linalg.qr(g.normal(size=(d, d)))
                QB, _ = np.linalg.qr(g.normal(size=(d, d)))
                R_rot, _ = np.linalg.qr(g.normal(size=(d, d)))
                doc_X = _norm_rows(g.normal(size=(n_docs, d)))
                mem = (doc_X @ QA.T).astype(np.float64)

                # Coordinate stds keeping total E[||noise||^2] = total_sig^2 identical
                if noise_kind == "isotropic":
                    stds = np.full(d, total_sig / math.sqrt(d))
                else:
                    v_big = 0.80 * (total_sig ** 2)
                    v_rest = 0.20 * (total_sig ** 2) / (d - 1)
                    stds = np.full(d, math.sqrt(v_rest))
                    stds[0] = math.sqrt(v_big)

                for t in range(n_steps):
                    D_true = QB if (8 <= t < 20) else QA
                    X_all = _norm_rows(g.normal(size=(64, d)))
                    raw_n = g.normal(size=(64, d)) * stds[None, :]
                    if noise_kind == "aniso_rotated_80pct":
                        raw_n = raw_n @ R_rot.T
                    Y_all = X_all @ D_true.T + raw_n
                    Xf, Yf = X_all[:32], Y_all[:32]
                    Xv, Yv = X_all[32:], Y_all[32:]
                    D_fit = np.linalg.lstsq(Xf, Yf, rcond=None)[0].T
                    truths = doc_X[:n_chg] @ D_true.T

                    for fid in range(n_chg):
                        m = mem[fid]
                        prop = doc_X[fid] @ D_fit.T
                        delta = 0.3 * (prop - m)
                        old_d = float(np.sum((m - truths[fid]) ** 2))
                        new_d = float(np.sum((m + delta - truths[fid]) ** 2))
                        if mode == "unconditional":
                            acc = True
                        elif mode == "scalar_1645":
                            acc, _, _, _ = verify_write_with_coverage(doc_X[fid], m, delta, Xv, Yv, t_margin=1.645, mode="scalar")
                        elif mode == "scalar_1746":
                            acc, _, _, _ = verify_write_with_coverage(doc_X[fid], m, delta, Xv, Yv, t_margin=t_mult, mode="scalar")
                        else:
                            acc, _, _, _ = verify_write_with_coverage(doc_X[fid], m, delta, Xv, Yv, t_margin=t_mult, mode="directional")
                        if acc:
                            mem[fid] = m + delta
                            if new_d > old_d + 1e-12:
                                harm += 1
                                dmg_sum += (new_d - old_d)
                            elif new_d < old_d - 1e-12:
                                useful += 1
                        elif new_d < old_d - 1e-12:
                            skip_u += 1

            res_k[mode] = {
                "harmful": harm,
                "useful": useful,
                "damage_sum": float(dmg_sum),
                "skipped_useful": skip_u,
            }
            print(
                f"  Q2 {noise_kind:20s} {mode:17s} | harm={harm:4d} dmg={dmg_sum:.5f} | useful={useful:4d} skip={skip_u:4d}",
                flush=True,
            )
        out[noise_kind] = res_k
    return out


# ---------------------------------------------------------------------------
# Q3: Fresh-candidate equal-cost retrieval on ImmutableIndexStoreV2 + restart
# ---------------------------------------------------------------------------
def run_q3_fresh_equal_cost_index() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, n_chg, d, sigma = 20, 24, 20, 5, 16, 0.05
    arms = ("cur40_uncond", "cur20_uncond", "cur20_ver20_dir")
    out: Dict[str, Any] = {}
    for arm in arms:
        mses, ranks, max_restart = [], [], 0.0
        useful = harmful = 0
        for i in range(n_seeds):
            g = np.random.default_rng(103300 + i)
            QA, _ = np.linalg.qr(g.normal(size=(d, d)))
            QB, _ = np.linalg.qr(g.normal(size=(d, d)))
            doc_X = _norm_rows(g.normal(size=(n_docs, d)))
            Y0 = (doc_X @ QA.T).astype(np.float32)
            mig = RollingIndexMigrator().fit(doc_X.astype(np.float32), Y0, n_probe_q=8)
            store = ImmutableIndexStoreV2(mig, Y0, mig.project_docs(doc_X.astype(np.float32)), np.ones(n_docs, dtype=bool))
            for t in range(n_steps):
                D_true = QB if (6 <= t < 16) else QA
                X_all = _norm_rows(g.normal(size=(40, d)))
                Y_all = X_all @ D_true.T + sigma * g.normal(size=(40, d)) / math.sqrt(d)
                D_fit = np.linalg.lstsq(X_all if arm == "cur40_uncond" else X_all[:20],
                                        Y_all if arm == "cur40_uncond" else Y_all[:20], rcond=None)[0].T
                Xv, Yv = X_all[20:], Y_all[20:]
                upd_i, upd_v = [], []
                for fid in range(n_chg):
                    m = store._Y[fid].astype(np.float64)
                    prop = doc_X[fid] @ D_fit.T
                    delta = 0.3 * (prop - m)
                    truth = doc_X[fid] @ D_true.T
                    if arm == "cur20_ver20_dir":
                        acc, _, _, _ = verify_write_with_coverage(doc_X[fid], m, delta, Xv, Yv, mode="directional")
                    else:
                        acc = True
                    if acc:
                        old_d = float(np.sum((m - truth) ** 2))
                        new_d = float(np.sum((m + delta - truth) ** 2))
                        if new_d < old_d - 1e-12: useful += 1
                        elif new_d > old_d + 1e-12: harmful += 1
                        upd_i.append(fid); upd_v.append((m + delta).astype(np.float32))
                if upd_i:
                    store.publish_batch(np.asarray(upd_i), np.vstack(upd_v))
                if t == 12:
                    with tempfile.TemporaryDirectory() as td:
                        ckpt = Path(td) / "mid.npz"
                        store.save_checkpoint(ckpt)
                        store = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                truths = (doc_X[:n_chg] @ D_true.T).astype(np.float32)
                q_all = _norm_rows(truths + 0.25 * g.normal(size=truths.shape).astype(np.float32) / math.sqrt(d))
                _, scores = store.snapshot_and_score(q_all, calibrated=False)
                for fid in range(n_chg):
                    ranks.append(float(int(np.sum(scores[fid] > scores[fid, fid])) + 1))
                    mses.append(float(np.sum((store._Y[fid] - truths[fid]) ** 2)))
            with tempfile.TemporaryDirectory() as td:
                ckpt = Path(td) / "end.npz"
                store.save_checkpoint(ckpt)
                rel = ImmutableIndexStoreV2.load_checkpoint(ckpt)
                qt = _norm_rows(g.normal(size=(5, d)).astype(np.float32))
                _, sl = store.snapshot_and_score(qt, calibrated=False)
                _, sd = rel.snapshot_and_score(qt, calibrated=False)
                max_restart = max(max_restart, float(np.max(np.abs(sl - sd))))
        out[arm] = {"mean_mse": float(np.mean(mses)), "mean_rank": float(np.mean(ranks)), "useful": useful, "harmful": harmful, "max_restart_diff": max_restart}
        print(f"  Q3 {arm:18s} | mse={np.mean(mses):.4f} | rank={np.mean(ranks):.2f} | u/h={useful}/{harmful}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Prediction-time delayed feedback with midstream reliability reversal
# ---------------------------------------------------------------------------
def run_q4_reliability_reversal_delay() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare, delay = 20, 1500, 50, 50, 100
    n_facts = n_hot + n_rare
    p_vec = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    c8 = np.vstack([w * p_vec for w in (0.0, 0.10, 0.25, 0.50)])
    rel0 = np.zeros(n_facts, dtype=bool)
    rel0[: n_hot // 2] = True
    rel0[n_hot : n_hot + n_rare // 2] = True

    out: Dict[str, Any] = {}
    for mode in ("global", "pooled_50", "count_weighted", "local", "adaptive_pred_time"):
        eh, er = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(103400 + s)
            glob = VersionedProvisionalMemoryV2(np.zeros((n_facts, 8), dtype=np.float64))
            locs = [VersionedProvisionalMemoryV2(np.zeros((1, 8), dtype=np.float64)) for _ in range(n_facts)]
            arrived = np.zeros(n_facts, dtype=np.int64)
            alphas = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            log_a = np.zeros((n_facts, 3), dtype=np.float64)
            pending: deque[Tuple[int, int, int, np.ndarray, float, float]] = deque()
            hot_e, rare_e = [], []

            for t in range(n_steps):
                # Reverse reliability midstream at t=750 while audits from t=650..749 are still queued!
                rel_now = ~rel0 if t >= 750 else rel0
                while pending and pending[0][0] <= t:
                    _, p_fid, p_vid, p_tgt, wg_p, wl_p = pending.popleft()
                    losses_a = np.array([float(np.sum((((1.0 - a) * wg_p + a * wl_p) * p_vec - p_tgt) ** 2)) for a in alphas])
                    log_a[p_fid] = 0.95 * log_a[p_fid] - 2.0 * losses_a
                    log_a[p_fid] -= np.max(log_a[p_fid])
                    glob.resolve_versioned(p_fid, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                    locs[p_fid].resolve_versioned(0, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                    arrived[p_fid] += 1
                is_rare = bool(g.random() < 0.10)
                fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                truth = p_vec if rel_now[fid] else np.zeros(8, dtype=np.float64)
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
        out[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
        print(f"  Q4 {mode:18s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round103_review_288e3f1",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_coverage_check": run_q1_coverage_check(),
        "Q2_directional_uncertainty": run_q2_directional_uncertainty(),
        "Q3_fresh_equal_cost_index": run_q3_fresh_equal_cost_index(),
        "Q4_reliability_reversal_delay": run_q4_reliability_reversal_delay(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
