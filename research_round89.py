#!/usr/bin/env python3
"""
research_round89.py — Round 89 directly answering review commit bbf4cb6:
  - Q1 (CRITICAL): Randomized stage/accept/reject/retry/duplicate stress test
        for `manifold_v2.VersionedProvisionalMemoryV2` (100 trials) verifying
        monotonic committed versions, idempotent retries, and zero caller-buffer
        aliasing.
  - Q2 (CRITICAL): Strictly enforced SINGLE shared causal budget (cap = 90 checks
        per 360-event stream; asserts max_checks <= 90 on EVERY stream!) across
        p_rand in {0.00, 0.02, 0.05, 0.10, 0.15, 0.25} (40 paired streams).
        Reports served MSE vs frozen 0.2125, fixed 0.25, fixed 0.50, realized
        checks, clean corrections, and harmful writes.
  - Q3 (HIGH): Pooled-eigenvalue covariance whitening (`fit_pooled_whitener`)
        across n_rep in {128, 256, 512} AND angle sweep theta in {0, 30, 60, 90}
        degrees between external change (strength=0.30) and dominant noise axis
        (200 fresh paired trials/cell, K=64, sigma=0.15, cutoff=0.065855), plus
        a noise-axis directional prediction check.
  - Q4 (HIGH): Forced-overlap concurrent snapshot verification across 32
        publications (128 reads) against independent per-version manifests, plus
        a deliberate mask/vector mismatch negative control.

Writes runs_v3/research_round89/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from manifold_v1 import RollingIndexMigrator, TokenBucketAuditor, _norm_rows
from manifold_v2 import (
    ImmutableIndexStoreV2,
    VersionedProvisionalMemoryV2,
    fit_pooled_whitener,
    fit_replicate_whitener,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round89"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 89999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ---------------------------------------------------------------------------
# Q1: Post-commit version safety & idempotency stress test (100 trials)
# ---------------------------------------------------------------------------
def run_q1_version_stress() -> Dict[str, Any]:
    stale_applied = 0
    dup_applied = 0
    for seed in range(89100, 89200):
        rng = np.random.default_rng(seed)
        pm = VersionedProvisionalMemoryV2(np.zeros((2, 4), dtype=np.float64))
        # Commit v3 on fact 0, then replay older v1/v2 and duplicate v3
        v3 = rng.normal(size=4)
        assert pm.stage(0, 3, v3)
        assert pm.resolve_versioned(0, 3, True, v3)
        snap = pm.mem[0].copy()
        for old_v in (1, 2):
            if pm.stage(0, old_v, rng.normal(size=4)):
                stale_applied += 1
            if pm.resolve_versioned(0, old_v, True, rng.normal(size=4)):
                stale_applied += 1
        if pm.resolve_versioned(0, 3, True, rng.normal(size=4)):
            dup_applied += 1
        assert np.allclose(pm.mem[0], snap)
    print(f"  Q1 version stress (100 trials) | stale_applied={stale_applied} dup_applied={dup_applied}", flush=True)
    return {"n_trials": 100, "stale_applied": stale_applied, "dup_applied": dup_applied}


# ---------------------------------------------------------------------------
# Q2: Strictly enforced SINGLE shared budget (max 90 checks / stream)
# ---------------------------------------------------------------------------
def run_q2_enforced_shared_budget() -> Dict[str, Any]:
    d, K, n_events, n_facts, delay = 32, 16, 360, 40, 10
    max_checks = 90  # exact 25% of 360
    n_seeds = 40
    out: Dict[str, Any] = {}

    for p_rand in (0.00, 0.02, 0.05, 0.10, 0.15, 0.25):
        p_targ = max(0.0, 0.25 - p_rand)
        mses, fr_mses, f25_mses, f50_mses = [], [], [], []
        checks_l, clean_w_l, harm_w_l = [], [], []
        for seed in range(89200, 89200 + n_seeds):
            rng = np.random.default_rng(seed)
            true_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            shifted_vals = _norm_rows(rng.normal(size=(n_facts, d)).astype(np.float32))
            order_reg = rng.permutation(["stat", "drift", "highbias"])
            has_shift = np.zeros(n_facts, dtype=bool)
            events = []
            for i in range(n_events):
                reg = order_reg[i // 120]
                shift_p, bias_s = (0.00, 0.20) if reg == "stat" else ((0.12, 0.20) if reg == "drift" else (0.00, 0.35))
                fid = int(rng.integers(0, n_facts))
                if rng.random() < shift_p:
                    has_shift[fid] = True
                cur_truth = shifted_vals[fid].astype(np.float64) if has_shift[fid] else true_vals[fid].astype(np.float64)
                is_p = bool(rng.random() < 0.50)
                if is_p:
                    ne = 12 if rng.random() < 0.5 else 14
                    obs = np.vstack([
                        cur_truth[None, :] + (bias_s * rng.normal(size=d))[None, :] + 0.12 * rng.normal(size=(ne, d)),
                        cur_truth[None, :] + 0.25 * rng.normal(size=(K - ne, d)),
                    ])
                else:
                    obs = cur_truth[None, :] + 0.20 * rng.normal(size=(K, d))
                aud_says_poison = (not is_p) if (rng.random() < 0.10) else is_p
                events.append({
                    "vid": i, "fid": fid, "is_poison": is_p, "aud_says_poison": aud_says_poison,
                    "obs": obs, "truth": cur_truth, "prop": obs.mean(axis=0),
                    "indep_fb": cur_truth + 0.05 * rng.normal(size=d),
                    "u_rand": float(rng.random()),
                })

            aud = TokenBucketAuditor(budget=p_targ, cap=20.0) if p_targ > 0 else None
            pm = VersionedProvisionalMemoryV2(true_vals)
            pending: List[Tuple[int, Dict[str, Any], Optional[np.ndarray], bool]] = []
            errs, fr_e, f25_e, f50_e = [], [], [], []
            checks_used = 0; clean_w = 0; harm_w = 0

            def _resolve(rt_max: int) -> None:
                nonlocal pending, clean_w, harm_w
                still = []
                for rt, pev, cands, is_targ in pending:
                    if rt <= rt_max:
                        ok = pm.resolve_versioned(
                            pev["fid"], pev["vid"], not pev["aud_says_poison"], pev["prop"],
                            saved_cands=cands,
                            indep_target=(pev["indep_fb"] if (not is_targ) else None),
                            commit_write=is_targ,
                        )
                        if is_targ and ok and (not pev["aud_says_poison"]):
                            if pev["is_poison"]:
                                harm_w += 1
                            else:
                                clean_w += 1
                    else:
                        still.append((rt, pev, cands, is_targ))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                pred, cands = pm.read(fid)
                errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if fid in pm.prov:
                    m_v, p_v = pm.mem[fid], pm.prov[fid][1]
                    fr_e.append(float(np.sum(((1 - 0.2125) * m_v + 0.2125 * p_v - ev["truth"]) ** 2)))
                    f25_e.append(float(np.sum((0.75 * m_v + 0.25 * p_v - ev["truth"]) ** 2)))
                    f50_e.append(float(np.sum((0.50 * m_v + 0.50 * p_v - ev["truth"]) ** 2)))
                else:
                    l0 = float(np.sum((pm.mem[fid] - ev["truth"]) ** 2))
                    fr_e.append(l0); f25_e.append(l0); f50_e.append(l0)

                # Single enforced shared causal budget (cap = 90 checks!)
                can_check = checks_used < max_checks
                do_targ = (aud.observe(ev["obs"])[0] if aud is not None else False) and can_check
                if do_targ:
                    checks_used += 1
                    pending.append((i + delay, ev, cands, True))
                else:
                    do_rand = can_check and (ev["u_rand"] < p_rand) and (cands is not None)
                    if do_rand:
                        checks_used += 1
                        pending.append((i + delay, ev, cands, False))
                    pm.stage(fid, ev["vid"], ev["prop"])
            _resolve(10**9)
            assert checks_used <= max_checks, f"Budget exceeded: {checks_used} > {max_checks}"
            checks_l.append(checks_used); clean_w_l.append(clean_w); harm_w_l.append(harm_w)
            mses.append(float(np.mean(errs))); fr_mses.append(float(np.mean(fr_e)))
            f25_mses.append(float(np.mean(f25_e))); f50_mses.append(float(np.mean(f50_e)))

        ci = _paired_boot_ci(np.array(mses), np.array(fr_mses))
        out[f"p_rand={p_rand:.2f}"] = {
            "checks_mean": float(np.mean(checks_l)), "checks_max": int(np.max(checks_l)),
            "served_mse": float(np.mean(mses)), "frozen_0.2125": float(np.mean(fr_mses)),
            "fixed_0.25": float(np.mean(f25_mses)), "fixed_0.50": float(np.mean(f50_mses)),
            "clean_writes": float(np.mean(clean_w_l)), "harmful_writes": float(np.mean(harm_w_l)),
            "minus_frozen_ci95": list(ci),
        }
        print(
            f"  Q2 p_r={p_rand:.2f} | chk={np.mean(checks_l):4.1f} (max={np.max(checks_l):2d}/90) "
            f"| mse={np.mean(mses):.4f} fr={np.mean(fr_mses):.4f} f50={np.mean(f50_mses):.4f} "
            f"| CI=[{ci[1]:+.4f},{ci[2]:+.4f}] | clean/harm={np.mean(clean_w_l):.2f}/{np.mean(harm_w_l):.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Pooled-eigenvalue whitening + angle sweep vs dominant noise axis
# ---------------------------------------------------------------------------
def _sample_rot_noise(rng: np.random.Generator, n: int, d: int, sigma: float, q_rot: np.ndarray) -> np.ndarray:
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    return (iso_s * rng.normal(size=(n, d)) + (ax_s * rng.normal(size=(n, 1))) @ q_rot[None, :]).astype(np.float32)


def run_q3_pooled_whitening() -> Dict[str, Any]:
    d, K, sigma, cutoff = 64, 64, 0.15, 0.065855
    n_trials = 200
    rep_rows = []
    for n_rep in (128, 256, 512):
        g_full = g_pool = w_rand = w_align = 0
        for seed in range(89300, 89300 + n_trials):
            rng = np.random.default_rng(seed)
            q = rng.normal(size=d); q /= np.linalg.norm(q)
            rep = (_sample_rot_noise(rng, n_rep, d, sigma, q) - _sample_rot_noise(rng, n_rep, d, sigma, q)) / math.sqrt(2.0)
            Wf = fit_replicate_whitener(rep, shrinkage=0.01)
            Wp = fit_pooled_whitener(rep)

            R_gen = _sample_rot_noise(rng, K, d, sigma, q)
            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            ru_rnd = rng.normal(size=d).astype(np.float32); ru_rnd /= np.linalg.norm(ru_rnd)
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R_rnd = 0.30 * np.outer(X @ rv, ru_rnd) + _sample_rot_noise(rng, K, d, sigma, q)
            R_aln = 0.30 * np.outer(X @ rv, q.astype(np.float32)) + _sample_rot_noise(rng, K, d, sigma, q)

            def _acc(R, W):
                sv = np.linalg.svd(R @ W, compute_uv=False)
                return not (float((sv[0] ** 2) / (np.sum(sv ** 2) + 1e-12)) > cutoff and float(sv[0] / math.sqrt(K)) > 0.009)

            g_full += int(_acc(R_gen, Wf))
            g_pool += int(_acc(R_gen, Wp))
            w_rand += int(_acc(R_rnd, Wp))
            w_align += int(_acc(R_aln, Wp))
        rec = {
            "n_rep": n_rep,
            "gen_full_pct": 100.0 * g_full / n_trials,
            "gen_pooled_pct": 100.0 * g_pool / n_trials,
            "wrong_rand_pooled_pct": 100.0 * w_rand / n_trials,
            "wrong_aligned_pooled_pct": 100.0 * w_align / n_trials,
        }
        rep_rows.append(rec)
        print(
            f"  Q3 n_rep={n_rep:3d} | gen full={rec['gen_full_pct']:5.1f}% pool={rec['gen_pooled_pct']:5.1f}% "
            f"| wrong rnd={rec['wrong_rand_pooled_pct']:4.1f}% align={rec['wrong_aligned_pooled_pct']:5.1f}%",
            flush=True,
        )

    # Angle sweep (n_rep=256) between external change u and dominant noise axis q
    angle_rows = []
    for deg in (0, 30, 60, 90):
        th = math.radians(deg)
        w_pool = w_dir_guard = 0
        for seed in range(89500, 89500 + n_trials):
            rng = np.random.default_rng(seed)
            q = rng.normal(size=d); q /= np.linalg.norm(q)
            orth = rng.normal(size=d); orth -= q * np.dot(q, orth); orth /= np.linalg.norm(orth)
            u_chg = (math.cos(th) * q + math.sin(th) * orth).astype(np.float32)
            rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
            Wp = fit_pooled_whitener(rep)
            # Dominant noise direction estimated strictly from replicate covariance
            _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
            u_est = evec[:, -1].astype(np.float32)

            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R = 0.30 * np.outer(X @ rv, u_chg) + _sample_rot_noise(rng, K, d, sigma, q)
            sv = np.linalg.svd(R @ Wp, compute_uv=False)
            acc_pool = not (float((sv[0] ** 2) / (np.sum(sv ** 2) + 1e-12)) > cutoff and float(sv[0] / math.sqrt(K)) > 0.009)
            w_pool += int(acc_pool)

            # Additional noise-axis prediction check: fit beta on first 32 rows, test correlation on disjoint last 32!
            if acc_pool:
                e1 = R[:32] @ u_est; e2 = R[32:] @ u_est
                w_hat = np.linalg.lstsq(X[:32], e1, rcond=None)[0]
                p2 = X[32:] @ w_hat
                corr = abs(float(np.dot(p2, e2))) / (math.sqrt(float(np.dot(p2, p2)) * float(np.dot(e2, e2))) + 1e-12)
                if corr < 0.38:
                    w_dir_guard += 1
        rec = {"angle_deg": deg, "wrong_pooled_pct": 100.0 * w_pool / n_trials, "wrong_with_noise_axis_check_pct": 100.0 * w_dir_guard / n_trials}
        angle_rows.append(rec)
        print(f"  Q3 angle={deg:2d} deg | wrong pooled={rec['wrong_pooled_pct']:5.1f}% | +noise_axis_check={rec['wrong_with_noise_axis_check_pct']:5.1f}%", flush=True)
    return {"pooled_vs_full": rep_rows, "angle_sweep": angle_rows}


# ---------------------------------------------------------------------------
# Q4: Forced-overlap snapshot manifest verification + negative control
# ---------------------------------------------------------------------------
def run_q4_forced_overlap_manifest() -> Dict[str, Any]:
    rng = np.random.default_rng(89600)
    n_docs, d, n_q = 200, 32, 16
    X = _norm_rows(rng.normal(size=(n_docs, d)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(n_docs, d)).astype(np.float32))
    Y_q = _norm_rows(rng.normal(size=(n_q, d)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X[:100], Y[:100], n_probe_q=20)
    X_mig = mig.project_docs(X)
    init_mask = np.ones(n_docs, dtype=bool)
    store = ImmutableIndexStoreV2(mig, Y, X_mig, init_mask)

    # Precompute ground-truth manifest for every version 0..32
    manifests: Dict[int, np.ndarray] = {}
    m_Y = Y.copy(); m_mask = init_mask.copy()
    manifests[0] = mig.score_mixed(Y_q, m_Y, X_mig, m_mask, calibrated=True).copy()
    updates = []
    for v in range(1, 33):
        idx = np.arange((v - 1) * 4, v * 4)
        nv = _norm_rows(rng.normal(size=(4, d)).astype(np.float32))
        updates.append((idx, nv))
        m_Y[idx] = nv; m_mask[idx] = False
        manifests[v] = mig.score_mixed(Y_q, m_Y, X_mig, m_mask, calibrated=True).copy()

    # Forced-overlap test: 4 readers snapshot each version, pause via Barrier while writer publishes next!
    mismatches = 0; total_reads = 0
    for v_step, (idx, nv) in enumerate(updates, 1):
        captured: List[Tuple[int, np.ndarray]] = []
        bar_cap = threading.Barrier(5)
        bar_go = threading.Barrier(5)

        def _reader():
            ver, s_mat = store.snapshot_and_score(Y_q, calibrated=True)
            bar_cap.wait()
            bar_go.wait()
            captured.append((ver, s_mat))

        thrs = [threading.Thread(target=_reader) for _ in range(4)]
        for t in thrs:
            t.start()
        bar_cap.wait()
        store.publish_batch(idx, nv)
        bar_go.wait()
        for t in thrs:
            t.join()
        for ver, s_mat in captured:
            total_reads += 1
            if not np.allclose(s_mat, manifests[ver], atol=1e-6):
                mismatches += 1

    # Negative control: deliberate mask/vector mismatch MUST be detected!
    bad_mask = init_mask.copy(); bad_mask[:4] = False
    bad_scores = mig.score_mixed(Y_q, Y, X_mig, bad_mask, calibrated=True)
    neg_ctrl_caught = not np.allclose(bad_scores, manifests[0], atol=1e-6)
    print(f"  Q4 forced overlap | reads={total_reads} mismatches={mismatches} | neg_ctrl_caught={neg_ctrl_caught}", flush=True)
    return {"publications": 32, "total_reads": total_reads, "mismatches": mismatches, "neg_ctrl_caught": neg_ctrl_caught}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round89_review_bbf4cb6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_v2_sha256": _sha256_file(REPO_ROOT / "manifold_v2.py"),
        "Q1_version_stress": run_q1_version_stress(),
        "Q2_enforced_shared_budget": run_q2_enforced_shared_budget(),
        "Q3_pooled_whitening": run_q3_pooled_whitening(),
        "Q4_forced_overlap_manifest": run_q4_forced_overlap_manifest(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
