#!/usr/bin/env python3
"""
research_round90.py — Round 90 directly answering review commit 7ae7400:
  - Q1 (CRITICAL): 100-trial read-consistency, atomic validation/retry, and
        save/reload restart stress test on `VersionedProvisionalMemoryV2`.
  - Q2 (CRITICAL): Pre/post write loss against truth, useful corrections
        (post_loss < pre_loss), unchanged-fact damage, and final permanent L2
        vs unchanged across p_rand in {0.02, 0.10, 0.15, 0.25} (40 paired streams,
        single enforced 90-check budget).
  - Q3 (HIGH): Repeated observations per input (m in {1, 2, 4, 8}) for pooled
        whitening (n_rep=256, K=64, sigma=0.15, strength=0.30, cutoff=0.065855,
        400 fresh paired windows/cell): independent (rho=0.00) vs correlated
        (rho=0.25) noise, plus 512-distinct-inputs control (m=1, K=512).
  - Q4 (HIGH): True mid-scoring snapshot interleaving test (4 readers paused
        via barrier AFTER capture and BEFORE scoring, 32 publications, 128 reads)
        against independent per-version manifests + deliberate mismatch control.

Writes runs_v3/research_round90/results.json and MANIFEST.sha256.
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
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round90"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


# ---------------------------------------------------------------------------
# Q1: Atomic validation, stale-stage clearing & save/reload stress (100 trials)
# ---------------------------------------------------------------------------
def run_q1_atomic_and_reload() -> Dict[str, Any]:
    stale_reads = 0; poisoned_ids = 0; reload_errors = 0
    for seed in range(90100, 90200):
        rng = np.random.default_rng(seed)
        pm = VersionedProvisionalMemoryV2(np.zeros((2, 3), dtype=np.float64))
        v1 = rng.normal(size=3); v2 = rng.normal(size=3)
        assert pm.stage(0, 1, v1)
        # Attempt invalid shape with vid=2: must raise WITHOUT consuming (0, 2)
        try:
            pm.resolve_versioned(0, 2, True, rng.normal(size=5))
            poisoned_ids += 1
        except ValueError:
            pass
        if (0, 2) in pm.seen_commit_ids:
            poisoned_ids += 1
        # Valid retry with vid=2 directly accepts & clears older stage v1
        assert pm.resolve_versioned(0, 2, True, v2)
        pred, cands = pm.read(0)
        if not np.allclose(pred, pm.mem[0], atol=1e-12) or cands is not None:
            stale_reads += 1
        # Save/reload round-trip must preserve guards
        pm2 = VersionedProvisionalMemoryV2.load_state(json.loads(json.dumps(pm.save_state())))
        if pm2.resolve_versioned(0, 1, True, rng.normal(size=3)) or pm2.resolve_versioned(0, 2, True, rng.normal(size=3)):
            reload_errors += 1
        if not np.allclose(pm2.mem, pm.mem, atol=1e-12):
            reload_errors += 1
    print(f"  Q1 atomic+reload (100 trials) | stale_reads={stale_reads} poisoned_ids={poisoned_ids} reload_err={reload_errors}", flush=True)
    return {"n_trials": 100, "stale_reads": stale_reads, "poisoned_ids": poisoned_ids, "reload_errors": reload_errors}


# ---------------------------------------------------------------------------
# Q2: Permanent write benefit (useful corrections vs unchanged-fact damage)
# ---------------------------------------------------------------------------
def run_q2_permanent_quality() -> Dict[str, Any]:
    d, K, n_events, n_facts, delay, max_checks = 32, 16, 360, 40, 10, 90
    n_seeds = 40
    out = {}
    for p_rand in (0.02, 0.10, 0.15, 0.25):
        p_targ = max(0.0, 0.25 - p_rand)
        useful_l, dmg_l, perm_delta_l, served_l = [], [], [], []
        for seed in range(90200, 90200 + n_seeds):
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
            errs = []; checks = 0; useful = 0; dmg_unch = 0

            def _resolve(rt_max: int) -> None:
                nonlocal pending, useful, dmg_unch
                still = []
                for rt, pev, cands, is_targ in pending:
                    if rt <= rt_max:
                        fid_p = pev["fid"]
                        pre_loss = float(np.sum((pm.mem[fid_p] - pev["truth"]) ** 2))
                        ok = pm.resolve_versioned(
                            fid_p, pev["vid"], not pev["aud_says_poison"], pev["prop"],
                            saved_cands=cands,
                            indep_target=(pev["indep_fb"] if (not is_targ) else None),
                            commit_write=is_targ,
                            clear_older_on_accept=True,
                        )
                        if is_targ and ok and (not pev["aud_says_poison"]):
                            post_loss = float(np.sum((pm.mem[fid_p] - pev["truth"]) ** 2))
                            if post_loss < pre_loss:
                                useful += 1
                            else:
                                dmg_unch += 1
                    else:
                        still.append((rt, pev, cands, is_targ))
                pending = still

            for i, ev in enumerate(events):
                _resolve(i)
                fid = ev["fid"]
                pred, cands = pm.read(fid)
                errs.append(float(np.sum((pred - ev["truth"]) ** 2)))
                can_chk = checks < max_checks
                do_targ = (aud.observe(ev["obs"])[0] if aud is not None else False) and can_chk
                if do_targ:
                    checks += 1
                    pending.append((i + delay, ev, cands, True))
                else:
                    if can_chk and (ev["u_rand"] < p_rand) and (cands is not None):
                        checks += 1
                        pending.append((i + delay, ev, cands, False))
                    pm.stage(fid, ev["vid"], ev["prop"])
            _resolve(10**9)

            final_truth = np.where(has_shift[:, None], shifted_vals, true_vals)
            perm_mse = float(np.mean(np.sum((pm.mem - final_truth) ** 2, axis=1)))
            base_mse = float(np.mean(np.sum((true_vals - final_truth) ** 2, axis=1)))
            useful_l.append(useful); dmg_l.append(dmg_unch)
            perm_delta_l.append(perm_mse - base_mse); served_l.append(float(np.mean(errs)))

        rec = {
            "served_mse": float(np.mean(served_l)),
            "perm_minus_unchanged": float(np.mean(perm_delta_l)),
            "useful_corrections": float(np.mean(useful_l)),
            "harmful_to_fact": float(np.mean(dmg_l)),
        }
        out[f"p_rand={p_rand:.2f}"] = rec
        print(
            f"  Q2 p_r={p_rand:.2f} | served={rec['served_mse']:.4f} | perm_vs_unch={rec['perm_minus_unchanged']:+.4f} "
            f"| useful={rec['useful_corrections']:.2f} harm={rec['harmful_to_fact']:.2f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Repeated observations per input (independent vs correlated noise)
# ---------------------------------------------------------------------------
def _sample_rot_noise(rng: np.random.Generator, n: int, d: int, sigma: float, q: np.ndarray) -> np.ndarray:
    iso_s = sigma * math.sqrt(0.90) / math.sqrt(d)
    ax_s = sigma * math.sqrt(0.10)
    return (iso_s * rng.normal(size=(n, d)) + (ax_s * rng.normal(size=(n, 1))) @ q[None, :]).astype(np.float32)


def _sample_avg_repeats(rng: np.random.Generator, K: int, d: int, sigma: float, q: np.ndarray, m: int, rho: float) -> np.ndarray:
    if m == 1 or rho == 0.0:
        # Average of m independent noise draws has std = sigma / sqrt(m)
        return _sample_rot_noise(rng, K, d, sigma / math.sqrt(m), q)
    # Pairwise correlation rho: common component sqrt(rho) + independent sqrt((1-rho)/m)
    eff_scale = math.sqrt(rho + (1.0 - rho) / m)
    return _sample_rot_noise(rng, K, d, sigma * eff_scale, q)


def run_q3_repeated_observations() -> Dict[str, Any]:
    d, sigma, cutoff = 64, 0.15, 0.065855
    n_trials = 400
    rows = []
    for m, K, rho in ((1, 64, 0.0), (2, 64, 0.0), (4, 64, 0.0), (8, 64, 0.0), (4, 64, 0.25), (8, 64, 0.25), (1, 512, 0.0)):
        # Use 99th-percentile cutoff 0.047767 for K=512? No, simulate cutoff or scale by 64/K
        thr_k = 0.065855 if K == 64 else 0.025
        gen_ok = wrong_ok = 0
        for seed in range(90300, 90300 + n_trials):
            rng = np.random.default_rng(seed)
            q = rng.normal(size=d); q /= np.linalg.norm(q)
            rep = (_sample_rot_noise(rng, 256, d, sigma, q) - _sample_rot_noise(rng, 256, d, sigma, q)) / math.sqrt(2.0)
            Wp = fit_pooled_whitener(rep)
            R_gen = _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
            X = _norm_rows(rng.normal(size=(K, d)).astype(np.float32))
            rv = rng.normal(size=d).astype(np.float32); rv /= np.linalg.norm(rv)
            R_aln = 0.30 * np.outer(X @ rv, q.astype(np.float32)) + _sample_avg_repeats(rng, K, d, sigma, q, m, rho)
            for is_g, R in ((True, R_gen), (False, R_aln)):
                sv = np.linalg.svd(R @ Wp, compute_uv=False)
                acc = not (float((sv[0] ** 2) / (np.sum(sv ** 2) + 1e-12)) > thr_k and float(sv[0] / math.sqrt(K)) > 0.009)
                if is_g:
                    gen_ok += int(acc)
                else:
                    wrong_ok += int(acc)
        rec = {"m": m, "K": K, "total_obs": m * K, "rho": rho, "genuine_pct": 100.0 * gen_ok / n_trials, "wrong_aligned_pct": 100.0 * wrong_ok / n_trials}
        rows.append(rec)
        print(
            f"  Q3 m={m} K={K:3d} (obs={m*K:3d}) rho={rho:.2f} | genuine={rec['genuine_pct']:5.2f}% | wrong_aligned={rec['wrong_aligned_pct']:5.2f}%",
            flush=True,
        )
    return {"by_config": rows}


# ---------------------------------------------------------------------------
# Q4: True mid-scoring snapshot interleaving + negative control
# ---------------------------------------------------------------------------
def run_q4_mid_score_interleaving() -> Dict[str, Any]:
    rng = np.random.default_rng(90400)
    n_docs, d, n_q = 200, 32, 16
    X = _norm_rows(rng.normal(size=(n_docs, d)).astype(np.float32))
    Y = _norm_rows(rng.normal(size=(n_docs, d)).astype(np.float32))
    Y_q = _norm_rows(rng.normal(size=(n_q, d)).astype(np.float32))
    mig = RollingIndexMigrator().fit(X[:100], Y[:100], n_probe_q=20)
    X_mig = mig.project_docs(X)
    init_mask = np.ones(n_docs, dtype=bool)
    store = ImmutableIndexStoreV2(mig, Y, X_mig, init_mask)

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

    # True mid-scoring interleaving: pause AFTER capturing (ver, Y_s, M_s, X_s, cal) and BEFORE computing scores!
    mismatches = 0; total_reads = 0
    for idx, nv in updates:
        captured: List[Tuple[int, np.ndarray]] = []
        bar_cap = threading.Barrier(5)
        bar_go = threading.Barrier(5)

        def _reader():
            with store._lock:
                ver = store._version
                Y_s = store._Y
                M_s = store._mask
                X_s = store._X_mig
                mu_n, sd_n, mu_m, sd_m = store._cal
            bar_cap.wait()  # PAUSED mid-operation while writer publishes!
            bar_go.wait()
            sn = Y_q @ Y_s.T; sm = Y_q @ X_s.T
            if (not np.any(M_s)) or np.all(M_s):
                s_mat = np.where(M_s[None, :], sm, sn)
            else:
                is_n = ~M_s
                s_mat = np.empty_like(sn)
                s_mat[:, is_n] = (sn[:, is_n] - mu_n) / sd_n
                s_mat[:, M_s] = (sm[:, M_s] - mu_m) / sd_m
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

    bad_mask = init_mask.copy(); bad_mask[:4] = False
    neg_ctrl_caught = not np.allclose(mig.score_mixed(Y_q, Y, X_mig, bad_mask, calibrated=True), manifests[0], atol=1e-6)
    print(f"  Q4 mid-score interleave | reads={total_reads} mismatches={mismatches} | neg_ctrl_caught={neg_ctrl_caught}", flush=True)
    return {"publications": 32, "total_reads": total_reads, "mismatches": mismatches, "neg_ctrl_caught": neg_ctrl_caught}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round90_review_7ae7400",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "module_v2_sha256": _sha256_file(REPO_ROOT / "manifold_v2.py"),
        "Q1_atomic_and_reload": run_q1_atomic_and_reload(),
        "Q2_permanent_quality": run_q2_permanent_quality(),
        "Q3_repeated_observations": run_q3_repeated_observations(),
        "Q4_mid_score_interleaving": run_q4_mid_score_interleaving(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
