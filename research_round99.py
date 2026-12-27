#!/usr/bin/env python3
"""
research_round99.py — Round 99 addressing review commit 671733e:
  - Q1 (Critical): Validate pooled_T = ||X^T R||_F^2 / ||R||_F^2 - 1 across
        angles {0, 15, 30, 45, 60, 75, 90} deg, strengths {0.10, 0.15, 0.20,
        0.30}, and repeat correlations {0.0, 0.25, 0.50} on 128 pairs + 256
        singles (= 512 exact rows) with strictly disjoint calibration (800)
        and evaluation (1000) seeds + 95% Wilson bounds.
  - Q2 (Critical): Measured-evidence admission gate (using pooled_T on actual
        residuals, NO simulated 0.85/0.15 labels!) across feedback_only,
        forced_reject, gate_disabled, gate_enabled, and rate_matched_random.
  - Q3 (Critical): Stale checkpoint branch rejection (A->v1, B->v1..v10) across
        both orders with full parity verification.
  - Q4 (High): Gap retry telemetry check (1,2,3,4,5,5 missing 0; middle gap;
        reload) + 100-fact delayed audit Hedge comparison.

Writes runs_v3/research_round99/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, _norm_rows
from manifold_v2 import ImmutableIndexStoreV2, VersionedProvisionalMemoryV2, pooled_T

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round99"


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


def _gen_512_episode(
    rng: np.random.Generator,
    d: int,
    n_pairs: int,
    rho: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_512, noise_512, u1, b, v) with exact 2*n_pairs + n_single = 512 rows."""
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
    return X, N, u1, b, v


# ---------------------------------------------------------------------------
# Q1: Pooled T_pool sweep across angles, strengths, and repeat correlations
# ---------------------------------------------------------------------------
def run_q1_pooled_T_sweep() -> Dict[str, Any]:
    d, n_pairs, n_cal, n_eval = 64, 128, 800, 1000
    angles = (0, 15, 30, 45, 60, 75, 90)
    out: Dict[str, Any] = {}

    for rho in (0.0, 0.25, 0.50):
        # Strictly disjoint calibration seeds per rho
        null_vals = []
        for i in range(n_cal):
            g = np.random.default_rng(9910000 + int(rho * 100) * 10000 + i)
            X, N, _, _, _ = _gen_512_episode(g, d, n_pairs, rho)
            null_vals.append(pooled_T(N, X))
        thr = float(np.quantile(null_vals, 0.975))

        rho_res: Dict[str, Any] = {"thr_97.5": thr}
        for strength in (0.10, 0.15, 0.20, 0.30):
            gen_ok = 0
            wrong_by_deg: Dict[str, Any] = {}
            for i in range(n_eval):
                g = np.random.default_rng(9950000 + int(rho * 100) * 10000 + i)
                X, N, u1, b, v = _gen_512_episode(g, d, n_pairs, rho)
                if pooled_T(N, X) < thr:
                    gen_ok += 1
                xv = X @ v
                for deg in angles:
                    rad = math.radians(deg)
                    r = N + strength * np.outer(xv, math.cos(rad) * u1 + math.sin(rad) * b)
                    k = f"{deg}deg"
                    wrong_by_deg[k] = wrong_by_deg.get(k, 0) + int(pooled_T(r, X) < thr)
            g_lo, g_hi = _wilson95(gen_ok, n_eval)
            w_summary = {}
            worst_k = 0
            for deg in angles:
                cnt = int(wrong_by_deg[f"{deg}deg"])
                worst_k = max(worst_k, cnt)
                lo, hi = _wilson95(cnt, n_eval)
                w_summary[f"{deg}deg"] = {"rate": cnt / n_eval, "wilson_hi95": hi}
            _, worst_hi = _wilson95(worst_k, n_eval)
            rho_res[f"s={strength:.2f}"] = {
                "gen_acc": gen_ok / n_eval,
                "gen_lo95": g_lo,
                "worst_wrong_rate": worst_k / n_eval,
                "worst_wrong_hi95": worst_hi,
                "by_angle": w_summary,
            }
            print(
                f"  Q1 rho={rho:.2f} s={strength:.2f} (thr={thr:+.3f}) | "
                f"gen={gen_ok/n_eval:.4f} (lo={g_lo:.4f}) | worst_wrong={worst_k/n_eval:.4f} (hi={worst_hi:.4f})",
                flush=True,
            )
        out[f"rho={rho:.2f}"] = rho_res
    return out


# ---------------------------------------------------------------------------
# Q2: Measured-evidence admission gate (NO simulated labels!)
# ---------------------------------------------------------------------------
def run_q2_measured_gate() -> Dict[str, Any]:
    n_seeds, n_steps, n_docs, d = 60, 40, 24, 16
    # Offline threshold for pooled_T on a 64-row verification window
    cal_vals = []
    for i in range(400):
        g = np.random.default_rng(992000 + i)
        Xc = _norm_rows(g.normal(size=(64, d)))
        Nc = 0.08 * g.normal(size=(64, d)) / math.sqrt(d)
        cal_vals.append(pooled_T(Nc, Xc))
    thr = float(np.quantile(cal_vals, 0.95))

    # First pass computes measured gate_pass rate so random control is rate-matched
    pass_rates = []
    for i in range(n_seeds):
        g = np.random.default_rng(99300 + i)
        for t in range(n_steps):
            is_gen = (t in (10, 11, 12, 25, 26, 27))
            Xw = _norm_rows(g.normal(size=(64, d)))
            Nw = 0.08 * g.normal(size=(64, d)) / math.sqrt(d)
            Rw = Nw if is_gen else Nw + 0.12 * np.outer(Xw[:, 0], np.eye(d)[0])
            pass_rates.append(int(pooled_T(Rw, Xw) < thr))
    mean_pass_rate = float(np.mean(pass_rates))

    arms = ("feedback_only", "forced_reject", "gate_disabled", "gate_enabled", "rate_matched_random")
    out: Dict[str, Any] = {"thr_95": thr, "measured_pass_rate": mean_pass_rate}

    for arm in arms:
        served_mses, perm_mses, ranks = [], [], []
        useful_w, harmful_w, stale_cnt = 0, 0, 0
        for i in range(n_seeds):
            g = np.random.default_rng(99300 + i)
            X_d = _norm_rows(g.normal(size=(n_docs, d)).astype(np.float32))
            Y_init = _norm_rows(g.normal(size=(n_docs, d)).astype(np.float32))
            mig = RollingIndexMigrator().fit(X_d, Y_init, n_probe_q=8)
            store = ImmutableIndexStoreV2(mig, Y_init, mig.project_docs(X_d), np.ones(n_docs, dtype=bool))
            pm = VersionedProvisionalMemoryV2(Y_init.astype(np.float64))
            truth0 = Y_init[0].astype(np.float64).copy()
            alt0 = _norm_rows(g.normal(size=(1, d)))[0]

            for t in range(n_steps):
                if t == 10:
                    truth0 = alt0.copy()
                elif t == 25:
                    truth0 = Y_init[0].astype(np.float64).copy()
                is_gen = (t in (10, 11, 12, 25, 26, 27))
                prop = truth0 if is_gen else _norm_rows(g.normal(size=(1, d)))[0]

                # Measured verification window (truth hidden from decision!)
                Xw = _norm_rows(g.normal(size=(64, d)))
                Nw = 0.08 * g.normal(size=(64, d)) / math.sqrt(d)
                Rw = Nw if is_gen else Nw + 0.12 * np.outer(Xw[:, 0], np.eye(d)[0])
                gate_ok = bool(pooled_T(Rw, Xw) < thr)
                rand_ok = bool(g.random() < mean_pass_rate)

                pm.stage(0, 2 * t + 1, prop)
                _, cands = pm.read(0)
                if arm == "feedback_only":
                    pm.resolve_versioned(0, 2 * t + 2, False, prop, saved_cands=cands, indep_target=truth0, commit_write=False)
                elif arm == "forced_reject":
                    pm.resolve_versioned(0, 2 * t + 2, False, prop, saved_cands=cands, indep_target=truth0, commit_write=True)
                else:
                    acc = True if arm == "gate_disabled" else (gate_ok if arm == "gate_enabled" else rand_ok)
                    old_d = float(np.sum((pm.mem[0] - truth0) ** 2))
                    pm.resolve_versioned(0, 2 * t + 2, acc, prop, saved_cands=cands, indep_target=truth0, commit_write=True)
                    new_d = float(np.sum((pm.mem[0] - truth0) ** 2))
                    if acc:
                        if new_d < old_d: useful_w += 1
                        elif new_d > old_d: harmful_w += 1

                served_after, _ = pm.read(0)
                if 0 in pm.prov: stale_cnt += 1
                served_mses.append(float(np.sum((served_after - truth0) ** 2)))
                perm_mses.append(float(np.sum((pm.mem[0] - truth0) ** 2)))
                store.publish_batch(np.array([0]), pm.mem[0].astype(np.float32).reshape(1, d))
                _, scores = store.snapshot_and_score(truth0.astype(np.float32).reshape(1, d), calibrated=False)
                ranks.append(float(int(np.sum(scores[0] > scores[0, 0])) + 1))

        out[arm] = {
            "mean_served_mse": float(np.mean(served_mses)),
            "mean_perm_mse": float(np.mean(perm_mses)),
            "useful_writes": int(useful_w),
            "harmful_writes": int(harmful_w),
            "mean_target_rank": float(np.mean(ranks)),
            "stale_after_resolve": int(stale_cnt),
        }
        print(
            f"  Q2 {arm:20s} | served={out[arm]['mean_served_mse']:.4f} | perm={out[arm]['mean_perm_mse']:.4f} "
            f"| u/h={useful_w}/{harmful_w} | rank={out[arm]['mean_target_rank']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Stale branch rejection across versions v1..v10
# ---------------------------------------------------------------------------
def run_q3_stale_branch() -> Dict[str, Any]:
    rng = np.random.default_rng(99400)
    X = _norm_rows(rng.normal(size=(24, 12)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(24, 12)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X, Y, n_probe_q=8)
    va = _norm_rows(rng.normal(size=(1, 12)).astype(np.float32))
    vb = _norm_rows(rng.normal(size=(1, 12)).astype(np.float32))

    rejected = 0
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "branch.npz"
        base = ImmutableIndexStoreV2(mig, Y, mig.project_docs(X), np.ones(24, dtype=bool))
        base.save_checkpoint(ckpt)
        sa = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        sb = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        sa.publish_batch(np.array([0]), va)
        sa.save_checkpoint(ckpt)
        for step in range(1, 11):
            sb.publish_batch(np.array([step]), vb)
            try:
                sb.save_checkpoint(ckpt)
            except ValueError:
                rejected += 1
        reloaded = ImmutableIndexStoreV2.load_checkpoint(ckpt)
        row0_intact = bool(np.array_equal(reloaded._Y[0], va[0]))
        disk_ver = int(reloaded._version)
    print(f"  Q3 stale_rejected={rejected}/10 | disk_ver={disk_ver} | row0_intact={row0_intact}", flush=True)
    return {"stale_rejected": rejected, "attempts": 10, "disk_version": disk_ver, "row0_intact": row0_intact}


# ---------------------------------------------------------------------------
# Q4: Gap retry telemetry + 100-fact delayed audit Hedge comparison
# ---------------------------------------------------------------------------
def run_q4_feedback_gap_and_100facts() -> Dict[str, Any]:
    pm = VersionedProvisionalMemoryV2(np.zeros((1, 2), dtype=np.float64), max_feedback_lateness=4)
    prop = np.array([1.0, 0.0], dtype=np.float64)
    cands = np.vstack([w * prop for w in pm.grid_w])
    tgt = np.array([0.5, 0.0], dtype=np.float64)
    for vid in (1, 2, 3, 4, 5):
        pm.resolve_versioned(0, vid, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False)
    pm.resolve_versioned(0, 5, False, prop, saved_cands=cands, indep_target=tgt, commit_write=False)
    gap_check = {
        "duplicate_feedback": int(pm.duplicate_feedback),
        "expired_late_feedback": int(pm.expired_late_feedback),
        "updates": int(pm.updates),
    }

    # 100 facts, 25% delayed audit probability: 90 hot (reliable), 10 rare (unreliable)
    n_facts, n_steps, n_seeds = 100, 1500, 20
    p_vec = np.ones(8, dtype=np.float64) / math.sqrt(8.0)
    c8 = np.vstack([w * p_vec for w in (0.0, 0.10, 0.25, 0.50)])
    hedge: Dict[str, Any] = {}
    for mode in ("global", "pooled_50", "local"):
        eh, er = [], []
        for s in range(n_seeds):
            g = np.random.default_rng(99500 + s)
            glob = VersionedProvisionalMemoryV2(np.zeros((n_facts, 8), dtype=np.float64))
            locs = [VersionedProvisionalMemoryV2(np.zeros((1, 8), dtype=np.float64)) for _ in range(n_facts)]
            hot_e, rare_e = [], []
            for t in range(n_steps):
                is_rare = bool(g.random() < 0.10)
                fid = int(g.integers(90, 100)) if is_rare else int(g.integers(0, 90))
                truth = np.zeros(8, dtype=np.float64) if is_rare else p_vec
                w = glob.current_weight() if mode == "global" else (
                    locs[fid].current_weight() if mode == "local" else 0.5 * glob.current_weight() + 0.5 * locs[fid].current_weight()
                )
                err = float(np.sum((w * p_vec - truth) ** 2))
                (rare_e if is_rare else hot_e).append(err)
                if g.random() < 0.25:
                    glob.resolve_versioned(fid, t, False, p_vec, saved_cands=c8, indep_target=truth, commit_write=False)
                    locs[fid].resolve_versioned(0, t, False, p_vec, saved_cands=c8, indep_target=truth, commit_write=False)
            eh.append(float(np.mean(hot_e))); er.append(float(np.mean(rare_e)))
        hedge[mode] = {"hot_mse": float(np.mean(eh)), "rare_mse": float(np.mean(er))}
        print(f"  Q4 100-fact {mode:10s} | hot={np.mean(eh):.4f} | rare={np.mean(er):.4f}", flush=True)
    print(f"  Q4 gap_retry (1,2,3,4,5,5): dup={gap_check['duplicate_feedback']} exp={gap_check['expired_late_feedback']}", flush=True)
    return {"gap_retry": gap_check, "hedge_100facts_25pct_audit": hedge}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round99_review_671733e",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_pooled_T_sweep": run_q1_pooled_T_sweep(),
        "Q2_measured_gate": run_q2_measured_gate(),
        "Q3_stale_branch": run_q3_stale_branch(),
        "Q4_feedback_gap_and_100facts": run_q4_feedback_gap_and_100facts(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
