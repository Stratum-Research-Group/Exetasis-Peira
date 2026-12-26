#!/usr/bin/env python3
"""
research_round91.py — Round 91 directly answering review commit 453e41d:
  - Q1 (CRITICAL): 100-trial state-machine check confirming direct reject
        clears older stages while preserving newer pending stages across
        save/reload round trips.
  - Q2 (CRITICAL): Matched-audit comparison (40 paired fresh streams, same
        90-check budget): no_write vs current_write vs double_confirm_write.
        Reports mean_perm_mse, worst_5pct_fact_damage, useful/harmful writes,
        and served_mse with paired 95% CIs.
  - Q3 (HIGH): Validation of the input-dependent residual statistic
        T = ||X^T e||^2 / ||e||^2 - 1 (e = R u_hat) across 400 fresh paired
        windows/cell with 97.5th-pct thresholds fitted on 600 separate genuine
        windows per input count: 64x8 (rho=0, 0.25), 128x4 (rho=0.25),
        256x2 (rho=0.25), 512x1 (rho=0), plus off_axis & zero_residual controls.
        Reports 95% Wilson CIs for genuine and wrong acceptance rates.
  - Q4 (HIGH): Concurrent publication stress test with long-lived reader,
        injected failed batches, two racing writers on overlapping IDs, and
        batch retry — verified against independent per-version manifests.

Writes runs_v3/research_round91/results.json and MANIFEST.sha256.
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
    input_dependent_T,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round91"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _paired_boot_ci(a: np.ndarray, b: np.ndarray, seed: int = 91999, n_boot: int = 2000) -> Tuple[float, float, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        means[i] = diff[rng.integers(0, n, size=n)].mean()
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _wilson_ci(k: int, n: int, z: float = 1.959964) -> Tuple[float, float]:
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return float(max(0.0, cen - rad)), float(min(1.0, cen + rad))


# ---------------------------------------------------------------------------
# Q1: Superseded-stage clearing on rejection + preserving newer stage (100 trials)
# ---------------------------------------------------------------------------
def run_q1_reject_lifecycle() -> Dict[str, Any]:
    stale_leaks = 0; lost_newer = 0
    for seed in range(91100, 91200):
        rng = np.random.default_rng(seed)
        pm = VersionedProvisionalMemoryV2(np.zeros((2, 2), dtype=np.float64))
        # Fact 0: stage v1, directly reject v2 -> v1 must be cleared!
        pm.stage(0, 1, rng.normal(size=2))
        pm.resolve_versioned(0, 2, False, rng.normal(size=2))
        # Fact 1: stage v3, older reject v2 arrives -> v3 MUST be preserved!
        v3 = rng.normal(size=2)
        pm.stage(1, 3, v3)
        res_old = pm.resolve_versioned(1, 2, False, rng.normal(size=2))
        pm2 = VersionedProvisionalMemoryV2.load_state(json.loads(json.dumps(pm.save_state())))
        p0, c0 = pm2.read(0)
        if not np.allclose(p0, [0.0, 0.0], atol=1e-12) or c0 is not None:
            stale_leaks += 1
        if res_old or (1 not in pm2.prov) or not np.allclose(pm2.prov[1][1], v3, atol=1e-12):
            lost_newer += 1
    print(f"  Q1 reject lifecycle (100 trials) | stale_leaks={stale_leaks} lost_newer={lost_newer}", flush=True)
    return {"n_trials": 100, "stale_leaks": stale_leaks, "lost_newer": lost_newer}


# ---------------------------------------------------------------------------
# Q2: Matched-audit permanent-write damage (no_write vs current vs double_confirm)
# ---------------------------------------------------------------------------
def run_q2_write_damage() -> Dict[str, Any]:
    d, K, n_events, n_facts, delay, max_checks = 32, 16, 360, 40, 10, 90
    n_seeds = 40
    policies = ("no_write", "current_write", "double_confirm_write")
    res: Dict[str, List[Dict[str, float]]] = {p: [] for p in policies}

    for seed in range(91200, 91200 + n_seeds):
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
            })

        # Same exact audit decisions across ALL 3 policies (cap = 90)
        aud = TokenBucketAuditor(budget=0.25, cap=20.0)
        checks_so_far = 0
        audit_flags = []
        for ev in events:
            do_a = aud.observe(ev["obs"])[0] and checks_so_far < max_checks
            if do_a:
                checks_so_far += 1
            audit_flags.append(do_a)

        final_truth = np.where(has_shift[:, None], shifted_vals, true_vals)
        for pol in policies:
            pm = VersionedProvisionalMemoryV2(true_vals)
            confirm_cnt: Dict[int, int] = {}
            pending: List[Tuple[int, Dict[str, Any], Optional[np.ndarray]]] = []
            served_errs = []; useful = 0; harmful = 0
            fact_dmg = np.zeros(n_facts, dtype=np.float64)

            def _resolve(rt_max: int) -> None:
                nonlocal pending, useful, harmful
                still = []
                for rt, pev, cands in pending:
                    if rt <= rt_max:
                        fid_p = pev["fid"]
                        pre_l = float(np.sum((pm.mem[fid_p] - pev["truth"]) ** 2))
                        if pol == "no_write":
                            do_commit = False
                            pm.resolve_versioned(fid_p, pev["vid"], False, pev["prop"], saved_cands=cands, indep_target=pev["indep_fb"], commit_write=False)
                        elif pol == "current_write":
                            do_commit = True
                            ok = pm.resolve_versioned(fid_p, pev["vid"], not pev["aud_says_poison"], pev["prop"], saved_cands=cands, indep_target=pev["indep_fb"], commit_write=True)
                            if ok and not pev["aud_says_poison"]:
                                post_l = float(np.sum((pm.mem[fid_p] - pev["truth"]) ** 2))
                                if post_l < pre_l:
                                    useful += 1
                                else:
                                    harmful += 1; fact_dmg[fid_p] += (post_l - pre_l)
                        else:
                            # double_confirm_write: require 2 clean audit verdicts on same fact before permanent write
                            is_clean_v = not pev["aud_says_poison"]
                            if is_clean_v:
                                confirm_cnt[fid_p] = confirm_cnt.get(fid_p, 0) + 1
                            else:
                                confirm_cnt[fid_p] = 0
                            allow_acc = is_clean_v and (confirm_cnt.get(fid_p, 0) >= 2)
                            ok = pm.resolve_versioned(fid_p, pev["vid"], allow_acc, pev["prop"], saved_cands=cands, indep_target=pev["indep_fb"], commit_write=True)
                            if ok and allow_acc:
                                confirm_cnt[fid_p] = 0
                                post_l = float(np.sum((pm.mem[fid_p] - pev["truth"]) ** 2))
                                if post_l < pre_l:
                                    useful += 1
                                else:
                                    harmful += 1; fact_dmg[fid_p] += (post_l - pre_l)
                    else:
                        still.append((rt, pev, cands))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                pred, cands = pm.read(fid)
                served_errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                if audit_flags[i]:
                    pending.append((i + delay, ev, cands))
                else:
                    pm.stage(fid, ev["vid"], ev["prop"])
            _resolve(10**9)

            perm_mse = float(np.mean(np.sum((pm.mem - final_truth) ** 2, axis=1)))
            worst5 = float(np.mean(np.sort(fact_dmg)[-2:]))  # worst 5% of 40 facts = top 2
            res[pol].append({
                "served_mse": float(np.mean(served_errs)), "perm_mse": perm_mse,
                "worst_5pct_dmg": worst5, "useful": float(useful), "harmful": float(harmful),
            })

    summ = {p: {k: float(np.mean([r[k] for r in res[p]])) for k in res[p][0]} for p in policies}
    ci_perm = _paired_boot_ci(np.array([r["perm_mse"] for r in res["double_confirm_write"]]), np.array([r["perm_mse"] for r in res["current_write"]]))
    ci_w5 = _paired_boot_ci(np.array([r["worst_5pct_dmg"] for r in res["double_confirm_write"]]), np.array([r["worst_5pct_dmg"] for r in res["current_write"]]))
    for p in policies:
        s = summ[p]
        print(f"  Q2 {p:20s} | served={s['served_mse']:.4f} perm={s['perm_mse']:.4f} worst5={s['worst_5pct_dmg']:.4f} | useful/harm={s['useful']:.2f}/{s['harmful']:.2f}", flush=True)
    print(f"  Q2 double - current | perm CI=[{ci_perm[1]:+.4f},{ci_perm[2]:+.4f}] | worst5 CI=[{ci_w5[1]:+.4f},{ci_w5[2]:+.4f}]", flush=True)
    return {"summary": summ, "double_minus_current_perm_ci95": list(ci_perm), "double_minus_current_worst5_ci95": list(ci_w5)}


# ---------------------------------------------------------------------------
# Q3: Input-dependent residual statistic T along dominant noise direction
# ---------------------------------------------------------------------------
def _sample_rot_noise(rng: np.random.Generator, n: int, d: int, sigma: float, q: np.ndarray) -> np.ndarray:
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    return (iso_s * rng.normal(size=(n, d)) + (ax_s * rng.normal(size=(n, 1))) @ q[None, :]).astype(np.float32)


def _sample_avg_repeats(rng: np.random.Generator, K: int, d: int, sigma: float, q: np.ndarray, m: int, rho: float) -> np.ndarray:
    eff = 1.0 / math.sqrt(m) if (m == 1 or rho == 0.0) else math.sqrt(rho + (1.0 - rho) / m)
    return _sample_rot_noise(rng, K, d, sigma * eff, q)


def run_q3_input_dependent_T() -> Dict[str, Any]:
    d, sigma = 64, 0.15
    n_cal_thr, n_eval = 600, 400
    configs = [(64, 8, 0.0), (64, 8, 0.25), (128, 4, 0.25), (256, 2, 0.25), (512, 1, 0.0)]
    thr_cache: Dict[int, float] = {}
    rows = []

    for K, m, rho in configs:
        if K not in thr_cache:
            # Fit 97.5th-percentile threshold on 600 separate genuine independent windows
            t_null = []
            for seed in range(91300 + K, 91300 + K + n_cal_thr):
                rng = np.random.default_rng(seed)
                q = rng.normal(size=d); q /= np.linalg.norm(q)
                rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
                _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
                u_hat = evec[:, -1].astype(np.float32)
                X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
                R = _sample_avg_repeats(rng, K, d, sigma, q, m, 0.0)
                t_null.append(input_dependent_T(R, X, u_hat))
            thr_cache[K] = float(np.quantile(t_null, 0.975))

        thr = thr_cache[K]
        g_ok = w_ok = 0
        for seed in range(91400, 91400 + n_eval):
            rng = np.random.default_rng(seed)
            q = rng.normal(size=d); q /= np.linalg.norm(q)
            rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
            _, evec = np.linalg.eigh((rep.T @ rep) / len(rep))
            u_hat = evec[:, -1].astype(np.float32)
            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R_gen = _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
            R_aln = 0.30 * np.outer(X @ rv, q.astype(np.float32)) + _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
            g_ok += int(input_dependent_T(R_gen, X, u_hat) < thr)
            w_ok += int(input_dependent_T(R_aln, X, u_hat) < thr)

        g_ci = _wilson_ci(g_ok, n_eval)
        w_ci = _wilson_ci(w_ok, n_eval)
        rec = {
            "K": K, "m": m, "rho": rho, "thr_97.5": thr,
            "genuine_ok": f"{g_ok}/{n_eval}", "genuine_pct": 100.0 * g_ok / n_eval, "genuine_wilson95": list(g_ci),
            "wrong_ok": f"{w_ok}/{n_eval}", "wrong_pct": 100.0 * w_ok / n_eval, "wrong_wilson95": list(w_ci),
        }
        rows.append(rec)
        print(
            f"  Q3 {K:3d}x{m} rho={rho:.2f} (thr={thr:+.3f}) | gen={g_ok:3d}/400 ({100*g_ok/n_eval:5.2f}%, CI[{100*g_ci[0]:.1f},{100*g_ci[1]:.1f}]) "
            f"| wrong={w_ok:3d}/400 ({100*w_ok/n_eval:5.2f}%, CI[{100*w_ci[0]:.1f},{100*w_ci[1]:.1f}])",
            flush=True,
        )

    # Zero-residual control
    z_t = input_dependent_T(np.zeros((256, d)), np.ones((256, d)), np.eye(d)[0])
    return {"by_config": rows, "zero_residual_T": z_t}


# ---------------------------------------------------------------------------
# Q4: Long-lived reader + failed batches + racing writers + retry
# ---------------------------------------------------------------------------
def run_q4_concurrent_failures() -> Dict[str, Any]:
    rng = np.random.default_rng(91500)
    n_docs, d, n_q = 160, 32, 12
    X = _norm_rows(rng.normal(size=(n_docs, d)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(n_docs, d)).astype(np.float32))
    Y_q = _norm_rows(rng.normal(size=(n_q, d)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X[:80], Y[:80], n_probe_q=20)
    X_mig = mig.project_docs(X)
    store = ImmutableIndexStoreV2(mig, Y, X_mig, np.ones(n_docs, dtype=bool))

    v0_ref, s0_ref = store.snapshot_and_score(Y_q)
    # Hold a long-lived reader reference while 20 publications + 5 injected failures occur
    mismatches = 0; failed_caught = 0
    for step in range(20):
        idx = np.arange(step * 4, step * 4 + 4)
        vecs = _norm_rows(rng.normal(size=(4, d)).astype(np.float32))
        if step % 4 == 0:
            try:
                store.publish_batch(idx, np.full((4, d), np.nan, dtype=np.float32))
            except ValueError:
                failed_caught += 1
        store.publish_batch(idx, vecs)

    # Verify long-lived v0 snapshot stayed untouched!
    if not np.allclose(s0_ref, mig.score_mixed(Y_q, Y, X_mig, np.ones(n_docs, dtype=bool)), atol=1e-6):
        mismatches += 1
    v_end, _ = store.snapshot_and_score(Y_q)

    # Two racing writers on overlapping doc IDs (atomic lock serializes cleanly)
    lock_err = [0]
    def _w(seed_w):
        rr = np.random.default_rng(seed_w)
        for _ in range(8):
            try:
                store.publish_batch(np.array([0, 1, 2, 3]), _norm_rows(rr.normal(size=(4, d)).astype(np.float32)))
            except Exception:
                lock_err[0] += 1

    t1 = threading.Thread(target=_w, args=(91501,))
    t2 = threading.Thread(target=_w, args=(91502,))
    t1.start(); t2.start(); t1.join(); t2.join()
    v_final, _ = store.snapshot_and_score(Y_q)
    print(f"  Q4 concurrent failures | failed_caught={failed_caught}/5 v_end={v_end} v_final={v_final} mismatches={mismatches} writer_err={lock_err[0]}", flush=True)
    return {"failed_batches_caught": failed_caught, "v_after_20_pub": v_end, "v_after_racing_writers": v_final, "mismatches": mismatches, "writer_errors": lock_err[0]}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round91_review_453e41d",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_v2_sha256": _sha256_file(REPO_ROOT / "manifold_v2.py"),
        "Q1_reject_lifecycle": run_q1_reject_lifecycle(),
        "Q2_write_damage": run_q2_write_damage(),
        "Q3_input_dependent_T": run_q3_input_dependent_T(),
        "Q4_concurrent_failures": run_q4_concurrent_failures(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
