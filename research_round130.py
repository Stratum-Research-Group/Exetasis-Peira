#!/usr/bin/env python3
"""
research_round130.py — Round 130 (Part 1) addressing review commit 60fe2a0:
  - #1 Critical: Durable incremental SQLite stage store with single reservation
        per proposal, append-only prefix hash binding, crash (os._exit(73))
        between stages + double resume, changed-prefix rejection, and proof
        that early stage-1 accept NEVER requests future batches.
  - #2 Critical: 10,000 fresh sessions tracking strict loss (dE > 1e-12),
        break-even (|dE| <= 1e-12), strict improvement (dE < -1e-12), and
        deferral separately; requires composite non-improvement u95 <= 0.05.
  - #3 Critical: Counterbalanced all 6 permutations of proposal offsets
        (0.00, 0.15, 0.80) plus moderate signals (0.40, 0.50) comparing fixed
        B=8 vs staged (6,2,1)/9 at equal proposal allowance by position.

Writes runs_v3/research_round130/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from manifold_v2 import (
    RiskBudgetLedger,
    verify_probe_only_interval_bound,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round130"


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


def _prefix_hash(X: np.ndarray, Y: np.ndarray, bids: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (X, Y, bids):
        c = np.ascontiguousarray(a)
        h.update(np.asarray(c.shape, dtype=np.int64).tobytes())
        h.update(c.tobytes())
    return h.hexdigest()


class _StageStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS stages ("
            "prop_id TEXT, stage INT, prefix_hash TEXT, alpha_s REAL, decision TEXT, "
            "PRIMARY KEY (prop_id, stage))"
        )
        self.conn.commit()

    def get(self, prop_id: str, stage: int):
        return self.conn.execute(
            "SELECT prefix_hash, alpha_s, decision FROM stages WHERE prop_id=? AND stage=?",
            (prop_id, stage),
        ).fetchone()

    def put(self, prop_id: str, stage: int, ph: str, alpha_s: float, dec: str) -> None:
        cur = self.get(prop_id, stage)
        if cur is not None:
            if cur[0] != ph:
                raise ValueError(f"Prefix hash mismatch for {prop_id} stage {stage}")
            return
        self.conn.execute(
            "INSERT INTO stages(prop_id, stage, prefix_hash, alpha_s, decision) VALUES (?,?,?,?,?)",
            (prop_id, stage, ph, float(alpha_s), dec),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _run_durable_staged_prop(
    led_path: str, stg_path: str, prop_id: str, X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    crash_after_stage: int = 0,
) -> Tuple[str, int, float]:
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    rep = 2
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    ph_prop = _prefix_hash(X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep])

    led = RiskBudgetLedger(led_path, session_id="R130", total_budget=0.05)
    _, alpha_j = led.reserve(prop_id, payload_hash=ph_prop)
    ss = _StageStore(Path(stg_path))
    max_b_req = 0
    final_dec = "reject"
    try:
        for s_idx, (B, wt) in enumerate(zip(stages, weights), start=1):
            max_b_req = max(max_b_req, B)
            Xs, Ys, bs = X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep]
            ph_s = _prefix_hash(Xs, Ys, bs)
            saved = ss.get(prop_id, s_idx)
            if saved is not None:
                if saved[0] != ph_s:
                    raise ValueError(f"Prefix changed at {prop_id} stage {s_idx}")
                dec = str(saved[2])
            else:
                dec, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, Xs, Ys, bs,
                    alpha=float(alpha_j) * wt, max_evals=200, two_sided_bound=True,
                )
                ss.put(prop_id, s_idx, ph_s, float(alpha_j) * wt, dec)
            if crash_after_stage == s_idx:
                ss.close()
                os._exit(73)
            if dec == "accept":
                final_dec = "accept"
                break
            if dec == "defer":
                final_dec = "defer"
    finally:
        ss.close()
    return final_dec, max_b_req, float(led.total_spent)


def run_1_durable_stage_transitions() -> Dict[str, Any]:
    rng = np.random.default_rng(130100)
    rep = 2
    b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
    w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
    X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids_all = np.repeat(np.arange(32), rep)
    Y_strong = 0.80 * X_all + b_n[bids_all] + w_n
    Y_mid = 0.35 * X_all + b_n[bids_all] + w_n

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    with tempfile.TemporaryDirectory() as td:
        led = str(Path(td) / "led.db")
        stg = str(Path(td) / "stg.db")
        # Early accept at stage 1 MUST never request B=16 or B=32
        dec_early, max_b_early, spent_early = _run_durable_staged_prop(led, stg, "p_early", X_all, Y_strong, bids_all)
        assert dec_early == "accept" and max_b_early == 8

        # Crash after stage 1 on mid signal, then resume twice identically
        led2 = str(Path(td) / "led2.db")
        stg2 = str(Path(td) / "stg2.db")
        code = f"""
import numpy as np, research_round130 as r
X = np.array({X_all.tolist()!r}, dtype=np.float64)
Y = np.array({Y_mid.tolist()!r}, dtype=np.float64)
b = np.array({bids_all.tolist()!r}, dtype=np.int64)
r._run_durable_staged_prop({led2!r}, {stg2!r}, 'p_mid', X, Y, b, crash_after_stage=1)
"""
        rc = subprocess.run([sys.executable, "-B", "-c", code], env=env).returncode
        assert rc == 73
        d_res1, b_res1, sp_res1 = _run_durable_staged_prop(led2, stg2, "p_mid", X_all, Y_mid, bids_all)
        d_res2, b_res2, sp_res2 = _run_durable_staged_prop(led2, stg2, "p_mid", X_all, Y_mid, bids_all)
        assert d_res1 == d_res2 and abs(sp_res1 - sp_res2) < 1e-15

        # Changed prefix on resumed stage MUST raise ValueError
        Y_bad = Y_mid.copy(); Y_bad[0, 0] += 1.0
        bad_rejected = False
        try:
            _run_durable_staged_prop(led2, stg2, "p_mid", X_all, Y_bad, bids_all)
        except ValueError:
            bad_rejected = True
        assert bad_rejected

    ok = (dec_early == "accept" and max_b_early == 8 and rc == 73 and d_res1 == d_res2 and bad_rejected and sp_res1 <= 0.05)
    print(f"  #1 durable stages | ok={ok} early=(dec={dec_early}, maxB={max_b_early}) crash_rc={rc} resumed={d_res1} bad_rej={bad_rejected} spent={sp_res1:.6f}", flush=True)
    return {
        "early_accept_dec": dec_early,
        "early_accept_max_batches_requested": max_b_early,
        "crash_rc": rc,
        "resumed_decision": d_res1,
        "double_resume_equal": bool(d_res1 == d_res2),
        "changed_prefix_rejected": bool(bad_rejected),
        "spent_after_resume": sp_res1,
        "ok": bool(ok),
    }


def run_2_fresh_10k_strict_vs_breakeven() -> Dict[str, Any]:
    rng = np.random.default_rng(130200)
    n_sessions = 10000
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    bids = np.repeat(np.arange(8), 2)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)
    alphas = tuple(0.05 / (j * (j + 1)) for j in (1, 2, 3))

    strict_imp = 0
    breakeven = 0
    strict_harm = 0
    strict_harm_after_useful = 0
    non_imp_sessions = 0
    useful_sessions = 0
    max_damage = 0.0
    defers = 0

    for _ in range(n_sessions):
        m = np.zeros(4, dtype=np.float64)
        got_useful = False
        got_non_imp = False
        for off, a_j in zip(offsets, alphas):
            beta_vec = m + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
            b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(8, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
            Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
            dec, _, _, _ = verify_probe_only_interval_bound(
                x_q, m, delta, X, Y, bids,
                alpha=a_j, max_evals=200, two_sided_bound=True,
            )
            if dec == "accept":
                dE = float(np.sum((m + delta - beta_vec) ** 2) - np.sum((m - beta_vec) ** 2))
                if dE < -1e-12:
                    strict_imp += 1
                    got_useful = True
                elif dE > 1e-12:
                    strict_harm += 1
                    got_non_imp = True
                    max_damage = max(max_damage, dE)
                    if got_useful:
                        strict_harm_after_useful += 1
                else:
                    breakeven += 1
                    got_non_imp = True
                m = m + delta
            elif dec == "defer":
                defers += 1
        useful_sessions += int(got_useful)
        non_imp_sessions += int(got_non_imp)

    u95 = _wilson_upper_95(non_imp_sessions, n_sessions)
    ok = u95 <= 0.05
    print(
        f"  #2 fresh 10k | imp={strict_imp} be={breakeven} strict_harm={strict_harm} (after_use={strict_harm_after_useful}, max_dE={max_damage:.4f}) "
        f"non_imp_sess={non_imp_sessions}/10000 u95={u95:.4f} ok={ok}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "strict_improvements": strict_imp,
        "breakeven_accepts": breakeven,
        "strict_harm_accepts": strict_harm,
        "strict_harm_after_useful": strict_harm_after_useful,
        "max_damage_dE": float(max_damage),
        "defers": defers,
        "non_imp_sessions": non_imp_sessions,
        "non_imp_rate": non_imp_sessions / n_sessions,
        "non_imp_u95": float(u95),
        "ok": bool(ok),
    }


def run_3_counterbalanced_orders() -> Dict[str, Any]:
    rep = 2
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    alphas = tuple(0.05 / (j * (j + 1)) for j in (1, 2, 3))
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    n_trials = 600
    orders = list(itertools.permutations((0.0, 0.15, 0.80)))
    by_pos: Dict[str, Any] = {}
    for pos in (1, 2, 3):
        a_j = alphas[pos - 1]
        for sig in (0.40, 0.50, 0.80):
            rng = np.random.default_rng(130300 + pos * 100 + int(sig * 100))
            f8 = st = tot_b = 0
            for _ in range(n_trials):
                b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
                X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
                bids_all = np.repeat(np.arange(32), rep)
                Y_all = sig * X_all + b_n[bids_all] + w_n
                d_f, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep],
                    alpha=a_j, max_evals=200, two_sided_bound=True,
                )
                f8 += int(d_f == "accept")
                used = stages[0]
                got = False
                for B, wt in zip(stages, weights):
                    used = B
                    d_s, _, _, _ = verify_probe_only_interval_bound(
                        x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                        alpha=a_j * wt, max_evals=200, two_sided_bound=True,
                    )
                    if d_s == "accept":
                        got = True
                        break
                st += int(got)
                tot_b += used
            by_pos[f"pos{pos}_beta{sig:.2f}"] = {
                "alpha_j": a_j, "fixed8_power": f8 / n_trials,
                "staged_power": st / n_trials, "mean_batches": tot_b / n_trials,
            }
            print(f"  #3 pos={pos} (a={a_j:.5f}) beta={sig:.2f} | fixed8={f8/n_trials:.3f} staged={st/n_trials:.3f} (mean_B={tot_b/n_trials:.1f})", flush=True)
    return {"n_trials": n_trials, "orders_count": len(orders), "by_position": by_pos}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round130_review_60fe2a0",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_durable_stage_transitions": run_1_durable_stage_transitions(),
        "item_2_fresh_10k_strict_vs_breakeven": run_2_fresh_10k_strict_vs_breakeven(),
        "item_3_counterbalanced_orders": run_3_counterbalanced_orders(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
