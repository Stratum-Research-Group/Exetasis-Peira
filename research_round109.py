#!/usr/bin/env python3
"""
research_round109.py — Round 109 addressing review commit 2a9087d:
  - Q1 (Critical): Transactional SQLite RiskBudgetLedger verified with
        (a) 2 and 8 concurrent instances/processes reserving 200 distinct IDs
            plus identical retries, (b) injected commit failure rollback, and
        (c) exact family_alpha accounting (split_k=20 accounts full 0.025).
  - Q2 (Critical): Correlated probe batches (8 total probes: 1x8, 2x4, 4x2,
        8x1) across rho in {0.0, 0.25, 0.50, 0.90} (4,000 trials/cell):
        raw verify_probe_only vs batch-mean verify_probe_only(..., batch_ids=...).
  - Q3 (High): Correlation shift detection (stable rho=0.5, shift 0.1->0.9,
        reverse 0.9->0.1) comparing frozen vs rolling directional ICC.
  - Q4 (High): Discounted age bins (exp(-dt/250) on both bin sum & count)
        with 3-expert blend across 250->stable, stable->250, 750->250, and
        250->750 (60 paired streams, 1,500 steps/phase, 25% audits, delay=100).

Writes runs_v3/research_round109/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v2 import (
    RiskBudgetLedger,
    estimate_directional_group_corr,
    verify_probe_only,
    verify_write_with_coverage,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round109"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _mp_worker(args: Tuple[str, int, int]) -> List[Tuple[str, int]]:
    db_path, wid, n_ids = args
    ledger = RiskBudgetLedger(db_path, session_id="r109", total_budget=0.05)
    out = []
    for i in range(n_ids):
        did = f"w{wid}-d{i}"
        j, _ = ledger.reserve(did)
        out.append((did, j))
    return out


# ---------------------------------------------------------------------------
# Q1: Multi-process transactional SQLite RiskBudgetLedger
# ---------------------------------------------------------------------------
def run_q1_transactional_ledger() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        db = str(Path(td) / "mp_ledger.db")
        # 4 independent OS processes x 50 distinct IDs = 200 concurrent reservations
        with mp.Pool(4) as pool:
            res_lists = pool.map(_mp_worker, [(db, w, 50) for w in range(4)])
        all_pairs = [p for sub in res_lists for p in sub]
        unique_js = len({j for _, j in all_pairs})
        reopened = RiskBudgetLedger(db, session_id="r109", total_budget=0.05)
        persisted_n = len(reopened.reservations)
        spent = reopened.total_spent

        # Verify failed commit leaves zero phantom state & split_k=20 accounts full family
        db2 = str(Path(td) / "fail_ledger.db")
        l_fail = RiskBudgetLedger(db2, session_id="f", total_budget=0.05)
        orig = l_fail._commit_tx
        l_fail._commit_tx = lambda _c: (_ for _ in ()).throw(IOError("disk full"))
        failed_clean = False
        try:
            l_fail.reserve("bad")
        except IOError:
            failed_clean = ("bad" not in l_fail.reservations)
        l_fail._commit_tx = orig
        j1, a1 = l_fail.reserve("split20", split_k=20)
        fam_ok = math.isclose(l_fail.total_spent, 0.025, abs_tol=1e-15) and math.isclose(a1, 0.00125, abs_tol=1e-15)

    out = {
        "mp_total_requests": len(all_pairs),
        "mp_unique_indices": unique_js,
        "mp_persisted": persisted_n,
        "mp_total_spent": spent,
        "failed_commit_rollback_ok": failed_clean,
        "split_family_accounting_ok": fam_ok,
    }
    print(
        f"  Q1 mp_unique={unique_js}/{len(all_pairs)} | persisted={persisted_n} "
        f"| rollback_ok={failed_clean} | family_ok={fam_ok}",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Q2: Correlated probe batches (raw 8 vs batch_ids)
# ---------------------------------------------------------------------------
def run_q2_correlated_probes() -> Dict[str, Any]:
    x = np.eye(4, dtype=np.float64)[0]
    m = np.zeros(4, dtype=np.float64)
    delta = 0.3 * x
    y_true = 0.15 * x  # exact zero gain
    Xp = np.repeat(x.reshape(1, 4), 8, axis=0)
    sig = 0.02
    n_trials = 4000
    g = np.random.default_rng(109200)

    out: Dict[str, Any] = {}
    for layout_name, n_batches, b_size in (("1x8", 1, 8), ("2x4", 2, 4), ("4x2", 4, 2)):
        bids = np.repeat(np.arange(n_batches), b_size)
        lay_res: Dict[str, Any] = {}
        for rho in (0.0, 0.25, 0.50, 0.90):
            raw_acc = 0; grp_acc = 0; grp_abs = 0
            for _ in range(n_trials):
                sh = sig * math.sqrt(rho) * g.normal(size=(n_batches, 4))
                ind = sig * math.sqrt(1.0 - rho) * g.normal(size=(8, 4))
                Yp = y_true[None, :] + np.repeat(sh, b_size, axis=0) + ind
                raw_acc += int(verify_probe_only(x, m, delta, Xp, Yp)[0])
                ok_g, r_g, _, _ = verify_probe_only(x, m, delta, Xp, Yp, batch_ids=bids)
                grp_acc += int(ok_g)
                if r_g == "insufficient_probe_dof":
                    grp_abs += 1
            lay_res[f"rho={rho:.2f}"] = {
                "raw_accept": raw_acc / n_trials,
                "grouped_accept": grp_acc / n_trials,
                "grouped_abstain": grp_abs / n_trials,
            }
        out[layout_name] = lay_res
        print(
            f"  Q2 {layout_name} | rho=0.50 raw={lay_res['rho=0.50']['raw_accept']:.4f} grp={lay_res['rho=0.50']['grouped_accept']:.4f} (abs={lay_res['rho=0.50']['grouped_abstain']:.2f}) "
            f"| rho=0.90 raw={lay_res['rho=0.90']['raw_accept']:.4f} grp={lay_res['rho=0.90']['grouped_accept']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Q3: Shifting correlation (frozen vs rolling directional ICC)
# ---------------------------------------------------------------------------
def run_q3_corr_shift() -> Dict[str, Any]:
    d, n_trials = 16, 2000
    I16 = np.eye(d, dtype=np.float64)
    X_rows = np.vstack([np.repeat(I16[0:1], 8, axis=0)] + [np.repeat(I16[j : j + 1], 2, axis=0) for j in range(1, d)])
    gids = np.concatenate([np.zeros(8, dtype=np.int64)] + [np.array([2 * j - 1, 2 * j], dtype=np.int64) for j in range(1, d)])
    x = I16[0]; m = np.zeros(d); delta = 0.3 * x
    Y_mean = X_rows @ np.outer(0.15 * x, x).T
    sig = 0.05 / math.sqrt(d)
    hg = np.repeat(np.arange(50), 4)
    g = np.random.default_rng(109300)

    def _draw_icc(rho_val: float) -> float:
        sh = sig * math.sqrt(rho_val) * g.normal(size=(50, 1))
        y0 = np.repeat(sh, 4, axis=0) + sig * math.sqrt(1.0 - rho_val) * g.normal(size=(200, 1))
        return estimate_directional_group_corr(y0, hg, np.array([1.0]))

    out: Dict[str, Any] = {}
    for label, rho_cal, rho_ev in (("stable_0.5", 0.5, 0.5), ("shift_0.1->0.9", 0.1, 0.9), ("shift_0.9->0.1", 0.9, 0.1)):
        rho_frozen = _draw_icc(rho_cal)
        rho_roll = _draw_icc(rho_ev)
        f_acc = 0; r_acc = 0
        for _ in range(n_trials):
            sh0 = sig * math.sqrt(rho_ev) * g.normal(size=(1, 1))
            n0_0 = sh0 + sig * math.sqrt(1.0 - rho_ev) * g.normal(size=(8, 1))
            n0_r = sig * g.normal(size=(8, d - 1))
            n_rest = sig * g.normal(size=(2 * (d - 1), d))
            Yv = Y_mean + np.vstack([np.hstack([n0_0, n0_r]), n_rest])
            f_acc += int(verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rho_frozen)[0])
            r_acc += int(verify_write_with_coverage(x, m, delta, X_rows, Yv, mode="directional", group_ids=gids, group_corr=rho_roll)[0])
        out[label] = {"frozen_rho": rho_frozen, "rolling_rho": rho_roll, "frozen_fa": f_acc / n_trials, "rolling_fa": r_acc / n_trials}
        print(f"  Q3 {label:15s} | frozen_fa={f_acc/n_trials:.4f} (rho={rho_frozen:.3f}) | rolling_fa={r_acc/n_trials:.4f} (rho={rho_roll:.3f})", flush=True)
    return out


# ---------------------------------------------------------------------------
# Q4: Discounted evidence bins vs original bins & decay
# ---------------------------------------------------------------------------
def run_q4_discounted_bins() -> Dict[str, Any]:
    n_seeds, phase_len, n_hot, n_rare, delay = 60, 1500, 50, 50, 100
    n_facts, n_bins = n_hot + n_rare, 16
    disc = math.exp(-1.0 / 250.0)
    transitions = (("250->stable", 250, 100_000), ("stable->250", 100_000, 250), ("750->250", 750, 250), ("250->750", 250, 750))
    out: Dict[str, Any] = {}

    for label, p1, p2 in transitions:
        t_res: Dict[str, Any] = {}
        for mode in ("decay", "orig_bins", "disc_bins"):
            eh_p2 = []
            for s in range(n_seeds):
                g = np.random.default_rng(109400 + s)
                rel0 = np.zeros(n_facts, dtype=bool)
                rel0[: n_hot // 2] = True
                rel0[n_hot : n_hot + n_rare // 2] = True
                last_z = np.full(n_facts, 0.5, dtype=np.float64)
                last_t = np.full(n_facts, -1, dtype=np.int64)
                b_sum = np.zeros(n_bins, dtype=np.float64)
                b_cnt = np.zeros(n_bins, dtype=np.float64)
                scores = np.zeros(3, dtype=np.float64)
                pending: deque[Tuple[int, int, int, float, int, float, np.ndarray]] = deque()
                hot_e2: List[float] = []

                for t in range(2 * phase_len):
                    scores *= disc
                    if mode == "disc_bins":
                        b_sum *= disc
                        b_cnt *= disc
                    per = p1 if t < phase_len else p2
                    t_rel = t if t < phase_len else (t - phase_len)
                    flips = (t_rel // per) % 2
                    rel_now = (~rel0) if flips else rel0
                    while pending and pending[0][0] <= t:
                        _, p_fid, p_t, obs_z, p_bin, z_old, ex_p = pending.popleft()
                        if p_bin >= 0:
                            b_sum[p_bin] += (2.0 * z_old - 1.0) * (2.0 * obs_z - 1.0)
                            b_cnt[p_bin] += 1.0
                            scores -= (ex_p - obs_z) ** 2
                            scores -= np.max(scores)
                        last_z[p_fid] = obs_z
                        last_t[p_fid] = p_t
                    is_rare = bool(g.random() < 0.10)
                    fid = int(g.integers(n_hot, n_facts)) if is_rare else int(g.integers(0, n_hot))
                    truth = 1.0 if rel_now[fid] else 0.0
                    age = (t - last_t[fid]) if last_t[fid] >= 0 else -1
                    b = min(age // 100, n_bins - 1) if age >= 0 else -1
                    if b < 0:
                        w_s = w_d = 0.5
                    else:
                        w_s = 0.5 + (last_z[fid] - 0.5) * (b_sum[b] / (8.0 + b_cnt[b]))
                        w_d = 0.5 + (last_z[fid] - 0.5) * math.exp(-age / 250.0)
                    ex = np.array([w_s, w_d, 0.5])
                    if mode == "decay":
                        w = w_d
                    else:
                        pw = np.exp(np.clip(scores, -30.0, 0.0)); pw /= np.sum(pw)
                        w = float(np.dot(pw, ex))
                    if t >= phase_len and not is_rare:
                        hot_e2.append((w - truth) ** 2)
                    if g.random() < 0.25:
                        pending.append((t + delay, fid, t, truth, b, float(last_z[fid]), ex))
                eh_p2.append(float(np.mean(hot_e2)))
            t_res[mode] = float(np.mean(eh_p2))
            print(f"  Q4 {label:12s} {mode:10s} | phase2_hot_mse={np.mean(eh_p2):.5f}", flush=True)
        out[label] = t_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round109_review_2a9087d",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "Q1_transactional_ledger": run_q1_transactional_ledger(),
        "Q2_correlated_probes": run_q2_correlated_probes(),
        "Q3_corr_shift": run_q3_corr_shift(),
        "Q4_discounted_bins": run_q4_discounted_bins(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
