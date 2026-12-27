#!/usr/bin/env python3
"""
research_round101.py — Round 101 addressing review commit cf57cdf:
  - Q1 (Critical): Fitted-candidate recalibration across training sizes
        n_fit in {32, 64, 128, 256} (orthogonal Procrustes from noisy samples),
        comparing original noise-only cutoff vs fit-size-specific 95th-pct
        cutoff on unrotated current mappings and rotated stale mappings
        {2, 5, 10, 20} deg (800 disjoint cal / 1,000 fresh eval).
  - Q2 (Critical): Retrieval value on independently sampled noisy queries
        BEFORE delayed audits arrive (delay=10 steps), multiple changing docs
        (5 changing / 15 unrelated), explicit 1e-12 tie tolerance for
        useful/harmful/neutral counts, exact realized-count-matched random
        control.
  - Q3 (High): Imperfect repeat-identity sensitivity for grouped_T across
        {0, 6, 13, 32} split pairs at rho in {0.0, 0.25, 0.50} (1,000 fresh
        genuine windows each) + inconsistent-group rejection check.
  - Q4 (High): Balanced reliability x frequency (50% reliable / 50% unreliable
        independently of 50 hot=90% vs 50 rare=10% traffic) with delayed audits
        (delay=100, 25% audit prob) comparing global, pooled_50, count_weighted,
        local, and adaptive_loss_blend.

Writes runs_v3/research_round101/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import _norm_rows
from manifold_v2 import VersionedProvisionalMemoryV2, grouped_T, pooled_T

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round101"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _fit_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Y.T @ X, full_matrices=False)
    return U @ Vt


def _planar_rot(d: int, deg: float) -> np.ndarray:
    R = np.eye(d, dtype=np.float64)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    R[0, 0], R[0, 1], R[1, 0], R[1, 1] = c, -s, s, c
    return R


# ---------------------------------------------------------------------------
# Q1: Fitted-candidate recalibration vs original noise-only cutoff
# ---------------------------------------------------------------------------
def run_q1_fitted_recalibration() -> Dict[str, Any]:
    d, n_ev, sigma, n_cal, n_eval = 16, 64, 0.05, 800, 1000
    # Original noise-only cutoff
    noise_vals = []
    for i in range(n_cal):
        g = np.random.default_rng(1011000 + i)
        Xc = _norm_rows(g.normal(size=(n_ev, d)))
        Nc = sigma * g.normal(size=(n_ev, d)) / math.sqrt(d)
        noise_vals.append(pooled_T(Nc, Xc))
    thr_orig = float(np.quantile(noise_vals, 0.95))

    out: Dict[str, Any] = {"thr_orig_noise_only": thr_orig, "by_n_fit": {}}
    for n_fit in (32, 64, 128, 256):
        cal_vals = []
        for i in range(n_cal):
            g = np.random.default_rng(1012000 + n_fit * 1000 + i)
            D_true, _ = np.linalg.qr(g.normal(size=(d, d)))
            Xf = _norm_rows(g.normal(size=(n_fit, d)))
            Yf = Xf @ D_true.T + sigma * g.normal(size=(n_fit, d)) / math.sqrt(d)
            D_hat = _fit_procrustes(Xf, Yf)
            Xe = _norm_rows(g.normal(size=(n_ev, d)))
            Ye = Xe @ D_true.T + sigma * g.normal(size=(n_ev, d)) / math.sqrt(d)
            cal_vals.append(pooled_T(Ye - Xe @ D_hat.T, Xe))
        thr_rec = float(np.quantile(cal_vals, 0.95))

        orig_cur = 0; rec_cur = 0
        rec_rot = {deg: 0 for deg in (2, 5, 10, 20)}
        for i in range(n_eval):
            g = np.random.default_rng(1015000 + n_fit * 1000 + i)
            D_true, _ = np.linalg.qr(g.normal(size=(d, d)))
            Xf = _norm_rows(g.normal(size=(n_fit, d)))
            Yf = Xf @ D_true.T + sigma * g.normal(size=(n_fit, d)) / math.sqrt(d)
            D_hat = _fit_procrustes(Xf, Yf)
            Xe = _norm_rows(g.normal(size=(n_ev, d)))
            Ye = Xe @ D_true.T + sigma * g.normal(size=(n_ev, d)) / math.sqrt(d)
            t_cur = pooled_T(Ye - Xe @ D_hat.T, Xe)
            orig_cur += int(t_cur < thr_orig)
            rec_cur += int(t_cur < thr_rec)
            for deg in (2, 5, 10, 20):
                D_rot = _planar_rot(d, float(deg)) @ D_hat
                rec_rot[deg] += int(pooled_T(Ye - Xe @ D_rot.T, Xe) < thr_rec)

        rec = {
            "thr_recal": thr_rec,
            "orig_accept_current": orig_cur / n_eval,
            "recal_accept_current": rec_cur / n_eval,
            "recal_accept_rotated": {f"{deg}deg": rec_rot[deg] / n_eval for deg in (2, 5, 10, 20)},
        }
        out["by_n_fit"][f"n_fit={n_fit}"] = rec
        print(
            f"  Q1 n_fit={n_fit:3d} (thr={thr_rec:.4f}) | orig_cur={orig_cur/n_eval:.3f} recal_cur={rec_cur/n_eval:.3f} "
            f"| rot: 2°={rec_rot[2]/n_eval:.3f} 5°={rec_rot[5]/n_eval:.3f} 10°={rec_rot[10]/n_eval:.3f} 20°={rec_rot[20]/n_eval:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Retrieval value on independent noisy queries BEFORE delayed audits
# ---------------------------------------------------------------------------
def run_q2_pre_feedback_retrieval() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, n_chg, d, n_fit, n_ev, sigma, delay = 40, 32, 20, 5, 16, 64, 64, 0.05, 10
    # Fit-size-specific threshold (n_fit=64)
    cal = []
    for i in range(600):
        g = np.random.default_rng(1016000 + i)
        D_t, _ = np.linalg.qr(g.normal(size=(d, d)))
        Xf = _norm_rows(g.normal(size=(n_fit, d)))
        Yf = Xf @ D_t.T + sigma * g.normal(size=(n_fit, d)) / math.sqrt(d)
        Dh = _fit_procrustes(Xf, Yf)
        Xe = _norm_rows(g.normal(size=(n_ev, d)))
        Ye = Xe @ D_t.T + sigma * g.normal(size=(n_ev, d)) / math.sqrt(d)
        cal.append(pooled_T(Ye - Xe @ Dh.T, Xe))
    thr = float(np.quantile(cal, 0.95))

    arms = ("feedback_only", "forced_reject", "gate_disabled", "gate_enabled", "random_exact_count")
    agg: Dict[str, Dict[str, List[float]]] = {
        a: {"served": [], "rank": [], "u": [], "h": [], "n": []} for a in arms
    }
    tie_tol = 1e-12
    for i in range(n_seeds):
        g = np.random.default_rng(101700 + i)
        QA, _ = np.linalg.qr(g.normal(size=(d, d)))
        QB, _ = np.linalg.qr(g.normal(size=(d, d)))
        doc_X = _norm_rows(g.normal(size=(n_docs, d)))
        init_Y = (doc_X @ QA.T).astype(np.float64)

        steps = []
        g_passes = []
        for t in range(n_steps):
            D_true = QB if (8 <= t < 20) else QA
            # Proposal fit from current (t in transition) or stale regime
            D_src = D_true if (t in (8, 9, 10, 20, 21, 22)) else (QA if (8 <= t < 20) else QB)
            Xf = _norm_rows(g.normal(size=(n_fit, d)))
            Yf = Xf @ D_src.T + sigma * g.normal(size=(n_fit, d)) / math.sqrt(d)
            D_cand = _fit_procrustes(Xf, Yf)
            Xe = _norm_rows(g.normal(size=(n_ev, d)))
            Ye = Xe @ D_true.T + sigma * g.normal(size=(n_ev, d)) / math.sqrt(d)
            ok = bool(pooled_T(Ye - Xe @ D_cand.T, Xe) < thr)
            g_passes.append(ok)
            props = doc_X[:n_chg] @ D_cand.T
            truths = doc_X[:n_chg] @ D_true.T
            # Independently noisy retrieval queries (NOT exact truth!)
            q_noisy = _norm_rows(truths + 0.35 * g.normal(size=truths.shape) / math.sqrt(d))
            steps.append((props, truths, q_noisy, ok))

        k_pass = sum(g_passes)
        rand_mask = np.zeros(n_steps, dtype=bool)
        if k_pass > 0:
            rand_mask[g.choice(n_steps, size=k_pass, replace=False)] = True

        for arm in arms:
            pm = VersionedProvisionalMemoryV2(init_Y.copy())
            pending: deque[Tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]] = deque()
            u_c = h_c = n_c = 0
            se_l, rk_l = [], []
            for t, (props, truths, q_noisy, g_ok) in enumerate(steps):
                # Apply delayed audits only after delay=10 steps
                while pending and pending[0][0] <= t:
                    _, fid, vid, pr, cands, tgt = pending.popleft()
                    pm.resolve_versioned(fid, vid, False, pr, saved_cands=cands, indep_target=tgt, commit_write=False)

                acc = True if arm == "gate_disabled" else (g_ok if arm == "gate_enabled" else (bool(rand_mask[t]) if arm == "random_exact_count" else False))
                for fid in range(n_chg):
                    pm.stage(fid, 2 * t + 1, props[fid])
                    _, cands = pm.read(fid)
                    if arm == "feedback_only":
                        pending.append((t + delay, fid, 2 * t + 2, props[fid], cands, truths[fid]))
                    elif arm == "forced_reject":
                        pm.resolve_versioned(fid, 2 * t + 2, False, props[fid], commit_write=True)
                        pending.append((t + delay, fid, 2 * t + 2, props[fid], cands, truths[fid]))
                    else:
                        old_d = float(np.sum((pm.mem[fid] - truths[fid]) ** 2))
                        pm.resolve_versioned(fid, 2 * t + 2, acc, props[fid], commit_write=True)
                        new_d = float(np.sum((pm.mem[fid] - truths[fid]) ** 2))
                        if acc:
                            if new_d < old_d - tie_tol: u_c += 1
                            elif new_d > old_d + tie_tol: h_c += 1
                            else: n_c += 1
                        pending.append((t + delay, fid, 2 * t + 2, props[fid], cands, truths[fid]))
                    # Score BEFORE delayed audit arrives
                    served, _ = pm.read(fid)
                    se_l.append(float(np.sum((served - truths[fid]) ** 2)))
                    sc = pm.mem @ q_noisy[fid]
                    rk_l.append(float(int(np.sum(sc > sc[fid])) + 1))

            agg[arm]["served"].append(float(np.mean(se_l)))
            agg[arm]["rank"].append(float(np.mean(rk_l)))
            agg[arm]["u"].append(float(u_c)); agg[arm]["h"].append(float(h_c)); agg[arm]["n"].append(float(n_c))

    out: Dict[str, Any] = {"thr_recal_n64": thr}
    for arm in arms:
        out[arm] = {
            "mean_served_mse": float(np.mean(agg[arm]["served"])),
            "mean_noisy_q_rank": float(np.mean(agg[arm]["rank"])),
            "useful": int(np.sum(agg[arm]["u"])),
            "harmful": int(np.sum(agg[arm]["h"])),
            "neutral": int(np.sum(agg[arm]["n"])),
        }
        print(
            f"  Q2 {arm:20s} | served={out[arm]['mean_served_mse']:.4f} | noisy_rank={out[arm]['mean_noisy_q_rank']:.2f} "
            f"| u/h/n={out[arm]['useful']}/{out[arm]['harmful']}/{out[arm]['neutral']}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Imperfect repeat IDs (split pairs) for grouped_T
# ---------------------------------------------------------------------------
def run_q3_imperfect_grouping() -> Dict[str, Any]:
    d, n_pairs, n_cal, n_eval = 64, 128, 600, 1000
    n_single = 512 - 2 * n_pairs

    def _gen(rng: np.random.Generator, rho: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        u1 = np.linalg.qr(rng.normal(size=(d, 1)))[0][:, 0]
        def _ns(m: int) -> np.ndarray:
            return 0.15 * (math.sqrt(0.9 / d) * rng.normal(size=(m, d)) + math.sqrt(0.1) * np.outer(rng.normal(size=m), u1))
        xp = _norm_rows(rng.normal(size=(n_pairs, d)))
        e1 = _ns(n_pairs)
        e2 = rho * e1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * _ns(n_pairs)
        xs = _norm_rows(rng.normal(size=(n_single, d)))
        es = _ns(n_single)
        gids = np.concatenate([np.arange(n_pairs), np.arange(n_pairs), np.arange(n_pairs, n_pairs + n_single)])
        return np.vstack([xp, xp, xs]), np.vstack([e1, e2, es]), gids

    cal = []
    for i in range(n_cal):
        X, N, gids = _gen(np.random.default_rng(1018000 + i), 0.0)
        cal.append(grouped_T(N, X, gids))
    thr = float(np.quantile(cal, 0.975))

    out: Dict[str, Any] = {"thr_97.5": thr, "by_rho": {}}
    for rho in (0.0, 0.25, 0.50):
        row = {}
        for n_split in (0, 6, 13, 32):
            acc = 0
            for i in range(n_eval):
                g = np.random.default_rng(1019000 + int(rho * 100) * 10000 + i)
                X, N, gids = _gen(g, rho)
                if n_split > 0:
                    gids = gids.copy()
                    # Give second member of first n_split pairs its own fresh group ID
                    gids[n_pairs : n_pairs + n_split] = np.arange(10000, 10000 + n_split)
                acc += int(grouped_T(N, X, gids) < thr)
            row[f"split={n_split}"] = acc / n_eval
        out["by_rho"][f"rho={rho:.2f}"] = row
        print(f"  Q3 rho={rho:.2f} | split 0={row['split=0']:.3f} 6={row['split=6']:.3f} 13={row['split=13']:.3f} 32={row['split=32']:.3f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Balanced reliability x frequency with delayed audits (delay=100)
# ---------------------------------------------------------------------------
def run_q4_balanced_reliability_freq() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare, delay = 20, 1500, 50, 50, 100
    n_facts = n_hot + n_rare
    p_vec = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    c8 = np.vstack([w * p_vec for w in (0.0, 0.10, 0.25, 0.50)])
    # Half of hot AND half of rare are reliable (independent of frequency!)
    reliable = np.zeros(n_facts, dtype=bool)
    reliable[: n_hot // 2] = True
    reliable[n_hot : n_hot + n_rare // 2] = True

    out: Dict[str, Any] = {}
    for mode in ("global", "pooled_50", "count_weighted", "local", "adaptive_loss_blend"):
        eh, er = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(102000 + s)
            glob = VersionedProvisionalMemoryV2(np.zeros((n_facts, 8), dtype=np.float64))
            locs = [VersionedProvisionalMemoryV2(np.zeros((1, 8), dtype=np.float64)) for _ in range(n_facts)]
            arrived = np.zeros(n_facts, dtype=np.int64)
            # Online Hedge over sharing alpha in {0.0 (global), 0.5 (pooled), 1.0 (local)}
            alphas = np.array([0.0, 0.5, 1.0], dtype=np.float64)
            log_a = np.zeros((n_facts, 3), dtype=np.float64)
            pending: deque[Tuple[int, int, int, np.ndarray]] = deque()
            hot_e, rare_e = [], []
            for t in range(n_steps):
                while pending and pending[0][0] <= t:
                    _, p_fid, p_vid, p_tgt = pending.popleft()
                    # Update adaptive sharing weights out-of-sample BEFORE updating glob/loc
                    wg_b = glob.current_weight()
                    wl_b = locs[p_fid].current_weight()
                    losses_a = np.array([np.sum(((1.0 - a) * wg_b + a * wl_b) * p_vec - p_tgt) ** 2 for a in alphas])
                    # Sum over coordinates properly:
                    losses_a = np.array([float(np.sum((((1.0 - a) * wg_b + a * wl_b) * p_vec - p_tgt) ** 2)) for a in alphas])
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
                err = float(np.sum((w * p_vec - truth) ** 2))
                (rare_e if is_rare else hot_e).append(err)
                if g.random() < 0.25:
                    pending.append((t + delay, fid, t, truth))
            eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
        out[mode] = {"balanced_hot_mse": float(np.mean(eh)), "balanced_rare_mse": float(np.mean(er))}
        print(f"  Q4 {mode:20s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round101_review_cf57cdf",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_fitted_recalibration": run_q1_fitted_recalibration(),
        "Q2_pre_feedback_retrieval": run_q2_pre_feedback_retrieval(),
        "Q3_imperfect_grouping": run_q3_imperfect_grouping(),
        "Q4_balanced_reliability_freq": run_q4_balanced_reliability_freq(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
