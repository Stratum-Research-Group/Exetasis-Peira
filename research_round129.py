#!/usr/bin/env python3
"""
research_round129.py — Round 129 (Part 1) addressing review commit af71386:
  - #1 Critical: Budget across proposals and looks — reserve 0.05/[j(j+1)] once
        per proposal, split with weights (6, 2, 1)/9 across stages B=(8,16,32),
        persist stage + evidence hash, verify crash/resume idempotence, reject
        changed evidence on reused allowance, and assert total_spent <= 0.05.
  - #2 Critical: 10,000 independent sessions with interleaved beneficial (0.80),
        boundary (m + 0.15), and harmful (m + 0.00) proposals; score each
        committed delta against its actual pre-write base m and hidden truth;
        report any non-improving publication per session (u95 <= 0.05), harm
        specifically AFTER a useful write, power by proposal, and deferrals.
  - #4 High: Minimum evidence sweep over B in 4..12, rank in 1..4, rep in
        {1, 2, 4}; verify 100% explicit deferral at nu = B - rank == 0 even at
        extreme signal beta = 10.

Writes runs_v3/research_round129/results.json and MANIFEST.sha256.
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

from manifold_v2 import (
    DecisionStore,
    RiskBudgetLedger,
    canonical_request_hash,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round129"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _wilson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    z = 1.6448536269514722
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return min(1.0, center + half)


def run_1_budget_across_proposals_and_looks() -> Dict[str, Any]:
    rng = np.random.default_rng(129100)
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    rep = 2
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        led = RiskBudgetLedger(Path(td) / "led.db", session_id="R129", total_budget=0.05)
        ds = DecisionStore(Path(td) / "dec.db", session_id="R129")

        proposals = []
        for j, beta in ((1, 0.50), (2, 0.15), (3, 0.80)):
            b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
            X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
            bids_all = np.repeat(np.arange(32), rep)
            Y_all = beta * X_all + b_n[bids_all] + w_n

            uid = f"prop_{j}"
            rh = canonical_request_hash("R129", uid, 0, j, delta, X_all, Y_all, bids_all, x_q, "staged_621")
            alloc_j, alpha_j = led.reserve(uid, payload_hash=rh)
            # Duplicate retry with identical hash MUST return same allowance without spending more
            alloc_j2, alpha_j2 = led.reserve(uid, payload_hash=rh)
            assert alloc_j == alloc_j2 and abs(alpha_j - alpha_j2) < 1e-15

            # Reusing same allowance for CHANGED evidence MUST raise ValueError
            Y_bad = Y_all.copy()
            Y_bad[0, 0] += 1.0
            rh_bad = canonical_request_hash("R129", uid, 0, j, delta, X_all, Y_bad, bids_all, x_q, "staged_621")
            mismatch_rejected = False
            try:
                led.reserve(uid, payload_hash=rh_bad)
            except ValueError:
                mismatch_rejected = True
            assert mismatch_rejected

            # Run 3-stage looks with weights (6,2,1)/9; resume twice identically
            def _eval_staged():
                final_dec = "reject"
                stage_trace = []
                for s_idx, (B, wt) in enumerate(zip(stages, weights), start=1):
                    a_s = float(alpha_j) * wt
                    dec, _, ev, _ = verify_probe_only_interval_bound(
                        x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                        alpha=a_s, max_evals=200, two_sided_bound=True,
                    )
                    stage_trace.append({"stage": s_idx, "B": B, "alpha_s": a_s, "decision": dec, "evals": int(ev)})
                    if dec == "accept":
                        final_dec = "accept"
                        break
                    if dec == "defer":
                        final_dec = "defer"
                return final_dec, stage_trace

            d1, tr1 = _eval_staged()
            d2, tr2 = _eval_staged()
            assert d1 == d2 and tr1 == tr2
            ds.put_decision(uid, rh, 0, j, d1, float(alpha_j), sum(t["evals"] for t in tr1), x_q, delta)
            if d1 == "accept":
                ds.mark_committed(uid, j)
            proposals.append({
                "j": j, "beta": beta, "alpha_j": float(alpha_j),
                "decision": d1, "resume_identical": True, "changed_evidence_rejected": mismatch_rejected,
                "stages": tr1,
            })

        total_spent = float(led.total_spent)
        ok = total_spent <= 0.05 and all(p["resume_identical"] and p["changed_evidence_rejected"] for p in proposals)
        print(f"  #1 staged budget (6,2,1)/9 | ok={ok} spent={total_spent:.6f} <= 0.05 decisions={[p['decision'] for p in proposals]}", flush=True)
        return {"weights": [6, 2, 1], "total_spent": total_spent, "proposals": proposals, "ok": bool(ok)}


def run_2_interleaved_10k_sessions() -> Dict[str, Any]:
    rng = np.random.default_rng(129200)
    n_sessions = 10000
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    bids = np.repeat(np.arange(8), 2)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)

    # Interleaved schedule: j=1 beneficial (+0.80), j=2 boundary (+0.15), j=3 harmful (+0.00)
    offsets = (0.80, 0.15, 0.00)
    alphas = tuple(0.05 / (j * (j + 1)) for j in (1, 2, 3))

    accepts_by_j = [0, 0, 0]
    defers_by_j = [0, 0, 0]
    any_harm_sessions = 0
    harm_after_useful = 0
    useful_sessions = 0

    for _ in range(n_sessions):
        m = np.zeros(4, dtype=np.float64)
        got_useful = False
        got_harm = False
        got_harm_after_useful = False
        for j_idx, (off, a_j) in enumerate(zip(offsets, alphas)):
            beta_vec = m + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
            b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(8, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
            Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
            dec, _, _, _ = verify_probe_only_interval_bound(
                x_q, m, delta, X, Y, bids,
                alpha=a_j, max_evals=200, two_sided_bound=True,
            )
            if dec == "accept":
                accepts_by_j[j_idx] += 1
                dE = float(np.sum((m + delta - beta_vec) ** 2) - np.sum((m - beta_vec) ** 2))
                if dE < -1e-12:
                    got_useful = True
                else:
                    got_harm = True
                    if got_useful:
                        got_harm_after_useful = True
                m = m + delta
            elif dec == "defer":
                defers_by_j[j_idx] += 1
        useful_sessions += int(got_useful)
        any_harm_sessions += int(got_harm)
        harm_after_useful += int(got_harm_after_useful)

    u95_harm = _wilson_upper_95(any_harm_sessions, n_sessions)
    u95_after = _wilson_upper_95(harm_after_useful, useful_sessions)
    ok = u95_harm <= 0.05
    print(
        f"  #2 interleaved 10k | harm={any_harm_sessions}/10000 (u95={u95_harm:.4f}) "
        f"harm_after_useful={harm_after_useful}/{useful_sessions} (u95={u95_after:.4f}) "
        f"acc_j={accepts_by_j} ok={ok}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "offsets_above_m": list(offsets),
        "alphas": list(alphas),
        "accepts_by_proposal": accepts_by_j,
        "defers_by_proposal": defers_by_j,
        "useful_sessions": useful_sessions,
        "any_harm_sessions": any_harm_sessions,
        "any_harm_rate": any_harm_sessions / n_sessions,
        "any_harm_u95": float(u95_harm),
        "harm_after_useful": harm_after_useful,
        "harm_after_useful_rate": harm_after_useful / useful_sessions if useful_sessions else 0.0,
        "harm_after_useful_u95": float(u95_after),
        "ok": bool(ok),
    }


def run_4_minimum_evidence_and_zero_df() -> Dict[str, Any]:
    rows = []
    zero_df_all_defer = True
    for rank in (1, 2, 3, 4):
        for B in (4, 5, 6, 8, 12):
            for rep in (1, 2, 4):
                nu = B - rank
                if nu < 0:
                    continue
                X = np.eye(rank, dtype=np.float64)[np.repeat(np.arange(B) % rank, rep)]
                bids = np.repeat(np.arange(B), rep)
                x_q = np.zeros(rank, dtype=np.float64)
                x_q[0] = 1.0
                m0 = np.zeros(1, dtype=np.float64)
                delta = np.array([0.3], dtype=np.float64)
                # Extreme signal beta = 10 to test structural identifiability at nu == 0
                Y = np.full((len(bids), 1), 10.0, dtype=np.float64) * X[:, :1]
                dec, _, ev, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X, Y, bids, alpha=0.025, max_evals=200, two_sided_bound=True,
                )
                if nu == 0 and dec != "defer":
                    zero_df_all_defer = False
                rows.append({"rank": rank, "B": B, "rep": rep, "nu": nu, "extreme_beta10_dec": dec, "evals": int(ev)})
    print(f"  #4 min-evidence grid ({len(rows)} combos) | zero_df_all_defer={zero_df_all_defer}", flush=True)
    return {"configs_tested": len(rows), "zero_df_all_defer": bool(zero_df_all_defer), "sample_rows": rows[:16], "ok": bool(zero_df_all_defer)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round129_review_af71386",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_budget_across_proposals_and_looks": run_1_budget_across_proposals_and_looks(),
        "item_2_interleaved_10k_sessions": run_2_interleaved_10k_sessions(),
        "item_4_minimum_evidence_and_zero_df": run_4_minimum_evidence_and_zero_df(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
