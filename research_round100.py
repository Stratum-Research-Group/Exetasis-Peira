#!/usr/bin/env python3
"""
research_round100.py — Round 100 addressing review commit 87ad1f2:
  - Q1 (Critical): Single frozen zero-correlation threshold transfer test for
        grouped_T vs pooled_T across unknown repeat correlations rho in
        {0.00, 0.25, 0.50}, angles {0, 15, 30, 45, 60, 75, 90} deg, strengths
        {0.10, 0.15, 0.20, 0.30} (128 pairs + 256 singles = 512 exact rows,
        1,000 disjoint calibration & 1,000 fresh evaluation episodes/cell).
  - Q2 (Critical): Candidate-derived verification residuals (NO label-injected
        noise!). Observed (X, Y) come from a changing mapping D_t; residuals
        R = Y_obs - X_obs @ D_cand.T are computed identically for every
        candidate. Compares gate_enabled, gate_disabled, forced_reject,
        feedback_only, and exact realized-count-matched random admission.
  - Q3 (High): Uninitialized fresh-store checkpoint overwrite guard in both
        orders (A->B and B->A), fresh creation, and identical retry.
  - Q4 (High): Truly infrequent facts (50 hot = 90% traffic vs 50 rare = 10%
        traffic, 9x exposure ratio) with delayed audits (delay in {0, 10, 100}
        steps, 25% audit probability) comparing global, pooled_50, count_weighted,
        and local Hedge weights.

Writes runs_v3/research_round100/results.json and MANIFEST.sha256.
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
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2, grouped_T, pooled_T

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round100"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson95(k: int, n: int) -> Tuple[float, float]:
    z = 1.959963984540054
    p = k / max(n, 1)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _gen_512_grouped(
    rng: np.random.Generator,
    d: int,
    n_pairs: int,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_single = 512 - 2 * n_pairs
    Q = np.linalg.qr(rng.normal(size=(d, 3)))[0].T
    u1, b, v = Q[0], Q[1], Q[2]

    def _one_noise(m: int) -> np.ndarray:
        return 0.15 * (math.sqrt(0.9 / d) * rng.normal(size=(m, d)) + math.sqrt(0.1) * np.outer(rng.normal(size=m), u1))

    xp = _norm_rows(rng.normal(size=(n_pairs, d)))
    e1 = _one_noise(n_pairs)
    e2_ind = _one_noise(n_pairs)
    e2 = rho * e1 + math.sqrt(max(0.0, 1.0 - rho * rho)) * e2_ind
    xs = _norm_rows(rng.normal(size=(n_single, d)))
    es = _one_noise(n_single)
    X = np.vstack([xp, xp, xs])
    N = np.vstack([e1, e2, es])
    gids = np.concatenate([
        np.arange(n_pairs, dtype=np.int64),
        np.arange(n_pairs, dtype=np.int64),
        np.arange(n_pairs, n_pairs + n_single, dtype=np.int64),
    ])
    return X, N, gids, u1, b, v


# ---------------------------------------------------------------------------
# Q1: Single frozen rho=0 threshold transfer: grouped_T vs pooled_T
# ---------------------------------------------------------------------------
def run_q1_grouped_T_transfer() -> Dict[str, Any]:
    d, n_pairs, n_cal, n_eval = 64, 128, 1000, 1000
    angles = (0, 15, 30, 45, 60, 75, 90)
    cal_pool, cal_grp = [], []
    for i in range(n_cal):
        g = np.random.default_rng(1001000 + i)
        X, N, gids, _, _, _ = _gen_512_grouped(g, d, n_pairs, rho=0.0)
        cal_pool.append(pooled_T(N, X))
        cal_grp.append(grouped_T(N, X, gids))
    thr_pool = float(np.quantile(cal_pool, 0.975))
    thr_grp = float(np.quantile(cal_grp, 0.975))
    print(f"  Q1 frozen rho=0 cutoffs: pooled={thr_pool:+.5f} | grouped={thr_grp:+.5f}", flush=True)

    out: Dict[str, Any] = {"thr_pooled_rho0": thr_pool, "thr_grouped_rho0": thr_grp, "by_rho": {}}
    for rho in (0.0, 0.25, 0.50):
        gen_p = 0; gen_g = 0
        wrong_g: Dict[str, Dict[str, int]] = {f"{s:.2f}": {f"{a}deg": 0 for a in angles} for s in (0.10, 0.15, 0.20, 0.30)}
        for i in range(n_eval):
            g = np.random.default_rng(1005000 + int(rho * 100) * 10000 + i)
            X, N, gids, u1, b, v = _gen_512_grouped(g, d, n_pairs, rho=rho)
            gen_p += int(pooled_T(N, X) < thr_pool)
            gen_g += int(grouped_T(N, X, gids) < thr_grp)
            xv = X @ v
            for s in (0.10, 0.15, 0.20, 0.30):
                sk = f"{s:.2f}"
                for a in angles:
                    rad = math.radians(a)
                    R = N + s * np.outer(xv, math.cos(rad) * u1 + math.sin(rad) * b)
                    wrong_g[sk][f"{a}deg"] += int(grouped_T(R, X, gids) < thr_grp)
        g_lo, _ = _wilson95(gen_g, n_eval)
        rec: Dict[str, Any] = {
            "gen_pooled": gen_p / n_eval,
            "gen_grouped": gen_g / n_eval,
            "gen_grouped_lo95": g_lo,
            "wrong_grouped_worst": {},
        }
        for s in (0.10, 0.15, 0.20, 0.30):
            sk = f"{s:.2f}"
            worst_cnt = max(wrong_g[sk].values())
            _, w_hi = _wilson95(worst_cnt, n_eval)
            rec["wrong_grouped_worst"][sk] = {"rate": worst_cnt / n_eval, "wilson_hi95": w_hi}
        out["by_rho"][f"rho={rho:.2f}"] = rec
        print(
            f"  Q1 rho={rho:.2f} | gen_orig={gen_p/n_eval:.3f} gen_grp={gen_g/n_eval:.3f} (lo={g_lo:.3f}) "
            f"| grp worst wrong: s0.15={rec['wrong_grouped_worst']['0.15']['rate']:.3f} "
            f"s0.20={rec['wrong_grouped_worst']['0.20']['rate']:.3f} "
            f"s0.30={rec['wrong_grouped_worst']['0.30']['rate']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q2: Candidate-derived residuals (R = Y_obs - X_obs @ D_cand.T)
# ---------------------------------------------------------------------------
def run_q2_candidate_derived_gate() -> Dict[str, Any]:
    n_seeds, n_steps, d = 60, 40, 16
    # Offline threshold for pooled_T on 64-row held-out residual window
    cal = []
    for i in range(400):
        g = np.random.default_rng(1002000 + i)
        Xc = _norm_rows(g.normal(size=(64, d)))
        Nc = 0.05 * g.normal(size=(64, d)) / math.sqrt(d)
        cal.append(pooled_T(Nc, Xc))
    thr = float(np.quantile(cal, 0.95))

    arms = ("feedback_only", "forced_reject", "gate_disabled", "gate_enabled", "random_exact_count")
    agg: Dict[str, Dict[str, List[float]]] = {
        a: {"served": [], "perm": [], "rank": [], "useful": [], "harmful": []} for a in arms
    }
    for i in range(n_seeds):
        g = np.random.default_rng(100300 + i)
        # True changing mapping: A -> B at t=10 -> A at t=25
        QA, _ = np.linalg.qr(g.normal(size=(d, d)))
        QB, _ = np.linalg.qr(g.normal(size=(d, d)))
        D_A, D_B = QA, QB
        n_docs = 20
        doc_X = _norm_rows(g.normal(size=(n_docs, d)))
        # Generate proposals & held-out verification residuals ONCE per seed (shared across arms)
        steps_data = []
        gate_passes = []
        for t in range(n_steps):
            D_true = D_B if (10 <= t < 25) else D_A
            # Proposal mapping: genuine current D_true on transition/mixed steps, else stale/corrupted
            if t in (10, 11, 12, 25, 26, 27):
                D_cand = D_true
            else:
                # Candidate is stale wrong mapping (real error -> real residuals!)
                D_cand = D_A if (10 <= t < 25) else D_B
            # Observed held-out window from true world D_true
            X_ev = _norm_rows(g.normal(size=(64, d)))
            Y_obs = X_ev @ D_true.T + 0.05 * g.normal(size=(64, d)) / math.sqrt(d)
            # Candidate-derived residual: IDENTICAL formula for EVERY proposal (no label injection!)
            R_cand = Y_obs - X_ev @ D_cand.T
            ok = bool(pooled_T(R_cand, X_ev) < thr)
            gate_passes.append(ok)
            # Candidate row for doc 0 & independent query/output target
            prop0 = doc_X[0] @ D_cand.T
            truth0 = doc_X[0] @ D_true.T
            q_indep = _norm_rows(g.normal(size=(1, d)))[0]
            steps_data.append((prop0, truth0, ok, q_indep))

        # Exact realized-count-matched random admission indices
        k_pass = sum(gate_passes)
        rand_mask = np.zeros(n_steps, dtype=bool)
        if k_pass > 0:
            rand_mask[g.choice(n_steps, size=k_pass, replace=False)] = True

        init_Y = (doc_X @ D_A.T).astype(np.float64)
        for arm in arms:
            pm = VersionedProvisionalMemoryV2(init_Y.copy())
            u_w, h_w = 0, 0
            s_e, p_e, r_l = [], [], []
            for t, (prop0, truth0, g_ok, _) in enumerate(steps_data):
                pm.stage(0, 2 * t + 1, prop0)
                _, cands = pm.read(0)
                if arm == "feedback_only":
                    pm.resolve_versioned(0, 2 * t + 2, False, prop0, saved_cands=cands, indep_target=truth0, commit_write=False)
                elif arm == "forced_reject":
                    pm.resolve_versioned(0, 2 * t + 2, False, prop0, saved_cands=cands, indep_target=truth0, commit_write=True)
                else:
                    acc = True if arm == "gate_disabled" else (g_ok if arm == "gate_enabled" else bool(rand_mask[t]))
                    old_d = float(np.sum((pm.mem[0] - truth0) ** 2))
                    pm.resolve_versioned(0, 2 * t + 2, acc, prop0, saved_cands=cands, indep_target=truth0, commit_write=True)
                    new_d = float(np.sum((pm.mem[0] - truth0) ** 2))
                    if acc:
                        if new_d < old_d: u_w += 1
                        elif new_d > old_d: h_w += 1
                served, _ = pm.read(0)
                s_e.append(float(np.sum((served - truth0) ** 2)))
                p_e.append(float(np.sum((pm.mem[0] - truth0) ** 2)))
                # Retrieval rank of doc 0 against true current doc0 vector among all docs
                scores = pm.mem @ truth0
                r_l.append(float(int(np.sum(scores > scores[0])) + 1))
            agg[arm]["served"].append(float(np.mean(s_e)))
            agg[arm]["perm"].append(float(np.mean(p_e)))
            agg[arm]["rank"].append(float(np.mean(r_l)))
            agg[arm]["useful"].append(float(u_w))
            agg[arm]["harmful"].append(float(h_w))

    out: Dict[str, Any] = {"thr_95": thr}
    for arm in arms:
        out[arm] = {
            "mean_served_mse": float(np.mean(agg[arm]["served"])),
            "mean_perm_mse": float(np.mean(agg[arm]["perm"])),
            "mean_target_rank": float(np.mean(agg[arm]["rank"])),
            "total_useful": int(np.sum(agg[arm]["useful"])),
            "total_harmful": int(np.sum(agg[arm]["harmful"])),
        }
        print(
            f"  Q2 {arm:20s} | served={out[arm]['mean_served_mse']:.4f} | perm={out[arm]['mean_perm_mse']:.4f} "
            f"| u/h={out[arm]['total_useful']}/{out[arm]['total_harmful']} | rank={out[arm]['mean_target_rank']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Uninitialized fresh-store overwrite guard
# ---------------------------------------------------------------------------
def run_q3_uninitialized_guard() -> Dict[str, Any]:
    rng = np.random.default_rng(100400)
    X = _norm_rows(rng.normal(size=(20, 12)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(20, 12)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X, Y, n_probe_q=8)
    va = _norm_rows(rng.normal(size=(1, 12)).astype(np.float32))
    vb = _norm_rows(rng.normal(size=(1, 12)).astype(np.float32))
    res: Dict[str, Any] = {}
    for name, ra, rb in (("A_then_B", 0, 1), ("B_then_A", 1, 0)):
        sa = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(20, dtype=bool))
        sb = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(20, dtype=bool))
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "fresh.npz"
            sa.publish_batch(np.array([ra]), va)
            v1 = sa.save_checkpoint(ckpt)
            retry = sa.save_checkpoint(ckpt)
            sb.publish_batch(np.array([rb]), vb)
            sb.publish_batch(np.array([rb + 2]), vb)
            blocked = False
            try:
                sb.save_checkpoint(ckpt)
            except ValueError:
                blocked = True
            reloaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
            intact = bool(np.array_equal(reloaded._Y[ra], va[0]))
            res[name] = {"v1": int(v1), "retry": int(retry), "blocked": blocked, "intact": intact}
        print(f"  Q3 {name}: blocked={blocked} | retry_ok={retry==1} | intact={intact}", flush=True)
    return res


# ---------------------------------------------------------------------------
# Q4: Genuinely infrequent facts (50 hot=90%, 50 rare=10%) with delayed audits
# ---------------------------------------------------------------------------
def run_q4_delayed_infrequent_facts() -> Dict[str, Any]:
    n_seeds, n_steps, n_hot, n_rare = 20, 1500, 50, 50
    n_facts = n_hot + n_rare
    p_vec = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    c8 = np.vstack([w * p_vec for w in (0.0, 0.10, 0.25, 0.50)])
    out: Dict[str, Any] = {}
    for delay in (0, 10, 100):
        d_res: Dict[str, Any] = {}
        for mode in ("global", "pooled_50", "count_weighted", "local"):
            eh, er = [], []
            for s in range(n_seeds):
                g = np.random.default_rng(100600 + s)
                glob = VersionedProvisionalMemoryV2(np.zeros((n_facts, 8), dtype=np.float64))
                locs = [VersionedProvisionalMemoryV2(np.zeros((1, 8), dtype=np.float64)) for _ in range(n_facts)]
                arrived = np.zeros(n_facts, dtype=np.int64)
                pending: deque[Tuple[int, int, int, np.ndarray]] = deque()
                hot_e, rare_e = [], []

                for t in range(n_steps):
                    # Deliver genuinely delayed audits
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_vid, p_tgt = pending.popleft()
                        glob.resolve_versioned(p_fid, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                        locs[p_fid].resolve_versioned(0, p_vid, False, p_vec, saved_cands=c8, indep_target=p_tgt, commit_write=False)
                        arrived[p_fid] += 1

                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = np.zeros(8, dtype=np.float64) if is_rare else p_vec
                    wg = glob.current_weight()
                    wl = locs[fid].current_weight()
                    if mode == "global":
                        w = wg
                    elif mode == "local":
                        w = wl
                    elif mode == "pooled_50":
                        w = 0.5 * wg + 0.5 * wl
                    else:  # count_weighted shrinkage using ONLY arrived audit counts
                        alpha = arrived[fid] / (arrived[fid] + 5.0)
                        w = (1.0 - alpha) * wg + alpha * wl
                    err = float(np.sum((w * p_vec - truth) ** 2))
                    (rare_e if is_rare else hot_e).append(err)
                    if g.random() < 0.25:
                        if delay == 0:
                            glob.resolve_versioned(fid, t, False, p_vec, saved_cands=c8, indep_target=truth, commit_write=False)
                            locs[fid].resolve_versioned(0, t, False, p_vec, saved_cands=c8, indep_target=truth, commit_write=False)
                            arrived[fid] += 1
                        else:
                            pending.append((t + delay, fid, t, truth))
                eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
            d_res[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
            print(f"  Q4 delay={delay:3d} {mode:14s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
        out[f"delay={delay}"] = d_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round100_review_87ad1f2",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_grouped_T_transfer": run_q1_grouped_T_transfer(),
        "Q2_candidate_derived_gate": run_q2_candidate_derived_gate(),
        "Q3_uninitialized_guard": run_q3_uninitialized_guard(),
        "Q4_delayed_infrequent_facts": run_q4_delayed_infrequent_facts(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
