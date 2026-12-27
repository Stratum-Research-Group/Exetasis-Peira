#!/usr/bin/env python3
"""
research_round131.py — Round 131 (Part 1) addressing review commit 6efeac6:
  - #1 Critical: Append-safe incremental stage storage — explicitly guard
        available batch count before every stage look, return
        'awaiting_evidence' without consuming unavailable stages, test
        7 -> 8 -> 15 -> 16 -> 31 -> 32, truncated repeats, exact 8->32
        round130_prefix.py reproducer (matching fresh store at spend 0.025),
        and reject edits to previously consumed prefixes.
  - #4 High: Power over time at equal cumulative risk — compare existing
        0.05/[j(j+1)] vs equal 0.0125 (3-proposal horizon, total=0.0375) and
        vs 0.05 * 3 / [(j+2)(j+3)] (continuing stream, total=0.05) across
        paired noise at positions 1, 2, 3, 10, 30, 100.

Writes runs_v3/research_round131/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from manifold_v2 import RiskBudgetLedger, verify_probe_only_interval_bound

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round131"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _prefix_hash(X: np.ndarray, Y: np.ndarray, bids: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (X, Y, bids):
        c = np.ascontiguousarray(a)
        h.update(np.asarray(c.shape, dtype=np.int64).tobytes())
        h.update(c.tobytes())
    return h.hexdigest()


class _AppendSafeStageStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS stages ("
            "prop_id TEXT, stage INT, n_batches INT, prefix_hash TEXT, alpha_s REAL, decision TEXT, "
            "PRIMARY KEY (prop_id, stage))"
        )
        self.conn.commit()

    def get(self, prop_id: str, stage: int):
        return self.conn.execute(
            "SELECT n_batches, prefix_hash, alpha_s, decision FROM stages WHERE prop_id=? AND stage=?",
            (prop_id, stage),
        ).fetchone()

    def count(self, prop_id: str) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM stages WHERE prop_id=?", (prop_id,)
        ).fetchone()[0])

    def put(self, prop_id: str, stage: int, n_batches: int, ph: str, alpha_s: float, dec: str) -> None:
        cur = self.get(prop_id, stage)
        if cur is not None:
            if int(cur[0]) != int(n_batches) or cur[1] != ph:
                raise ValueError(f"Consumed prefix mismatch for {prop_id} stage {stage}")
            return
        self.conn.execute(
            "INSERT INTO stages(prop_id, stage, n_batches, prefix_hash, alpha_s, decision) VALUES (?,?,?,?,?,?)",
            (prop_id, stage, int(n_batches), ph, float(alpha_s), dec),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def _run_staged_append_safe(
    led_path: str, stg_path: str, prop_id: str,
    X_all: np.ndarray, Y_all: np.ndarray, bids_all: np.ndarray,
    rep: int = 2,
) -> Tuple[str, int, float]:
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)

    uniq_b = np.unique(bids_all)
    n_avail_batches = int(uniq_b.size)
    if n_avail_batches < stages[0] or X_all.shape[0] < stages[0] * rep:
        return "awaiting_evidence", 0, 0.0

    # Reserve once using immutable first-8-batch prefix identity
    ph_prop = _prefix_hash(X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep])
    led = RiskBudgetLedger(led_path, session_id="R131", total_budget=0.05)
    _, alpha_j = led.reserve(prop_id, payload_hash=ph_prop)
    ss = _AppendSafeStageStore(Path(stg_path))
    final_dec = "reject"
    try:
        for s_idx, (B, wt) in enumerate(zip(stages, weights), start=1):
            if n_avail_batches < B or X_all.shape[0] < B * rep:
                return "awaiting_evidence", ss.count(prop_id), float(led.total_spent)
            Xs, Ys, bs = X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep]
            ph_s = _prefix_hash(Xs, Ys, bs)
            saved = ss.get(prop_id, s_idx)
            if saved is not None:
                if int(saved[0]) != B or saved[1] != ph_s:
                    raise ValueError(f"Prefix changed at {prop_id} stage {s_idx}")
                dec = str(saved[3])
            else:
                dec, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, Xs, Ys, bs,
                    alpha=float(alpha_j) * wt, max_evals=200, two_sided_bound=True,
                )
                ss.put(prop_id, s_idx, B, ph_s, float(alpha_j) * wt, dec)
            if dec == "accept":
                final_dec = "accept"
                break
            if dec == "defer":
                final_dec = "defer"
        return final_dec, ss.count(prop_id), float(led.total_spent)
    finally:
        ss.close()


def run_1_append_safe_stages() -> Dict[str, Any]:
    rng = np.random.default_rng(131100)
    rep = 2
    b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
    w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
    X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids_all = np.repeat(np.arange(32), rep)
    # Pick moderate signal so stage 1 rejects and stage 2 or 3 accepts
    Y_all = 0.42 * X_all + b_n[bids_all] + w_n
    for tries in range(50):
        d1, _, _ = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X_all[: 8 * rep], Y_all[: 8 * rep], bids_all[: 8 * rep],
            alpha=0.025 * 6 / 9, max_evals=200, two_sided_bound=True,
        )[:3]
        d3, _, _ = verify_probe_only_interval_bound(
            np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(4), np.array([0.3, 0.0, 0.0, 0.0]),
            X_all, Y_all, bids_all,
            alpha=0.025 * 1 / 9, max_evals=200, two_sided_bound=True,
        )[:3]
        if d1 == "reject" and d3 == "accept":
            break
        b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
        w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
        Y_all = 0.42 * X_all + b_n[bids_all] + w_n

    trace = []
    with tempfile.TemporaryDirectory() as td:
        led = str(Path(td) / "led.db")
        stg = str(Path(td) / "stg.db")
        for B in (7, 8, 8, 15, 16, 31, 32):
            dec, cnt, sp = _run_staged_append_safe(
                led, stg, "p_inc", X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep], rep=rep
            )
            trace.append({"B_supplied": B, "decision": dec, "stages_saved": cnt, "spent": sp})

        # Compare against fresh store with all 32 batches upfront
        led_f = str(Path(td) / "led_f.db")
        stg_f = str(Path(td) / "stg_f.db")
        dec_f, cnt_f, sp_f = _run_staged_append_safe(led_f, stg_f, "p_inc", X_all, Y_all, bids_all, rep=rep)

        # Reject edit to previously consumed prefix
        Y_edit = Y_all.copy()
        Y_edit[0, 0] += 0.5
        edit_rejected = False
        try:
            _run_staged_append_safe(led, stg, "p_inc", X_all, Y_edit, bids_all, rep=rep)
        except ValueError:
            edit_rejected = True

    matches_fresh = (
        trace[-1]["decision"] == dec_f == "accept"
        and trace[-1]["stages_saved"] == cnt_f
        and abs(trace[-1]["spent"] - sp_f) < 1e-15
        and abs(sp_f - 0.025) < 1e-15
    )
    partial_ok = (
        trace[0]["decision"] == "awaiting_evidence" and trace[0]["stages_saved"] == 0
        and trace[1]["decision"] == "awaiting_evidence" and trace[1]["stages_saved"] == 1
        and trace[2]["decision"] == "awaiting_evidence" and trace[2]["stages_saved"] == 1
        and trace[3]["decision"] == "awaiting_evidence" and trace[3]["stages_saved"] == 1
    )
    ok = matches_fresh and partial_ok and edit_rejected
    print(f"  #1 append-safe 7->8->15->16->31->32 | ok={ok} final={trace[-1]} fresh=({dec_f},{cnt_f},{sp_f}) edit_rej={edit_rejected}", flush=True)
    return {"trace": trace, "fresh": {"decision": dec_f, "stages_saved": cnt_f, "spent": sp_f}, "edit_rejected": bool(edit_rejected), "ok": bool(ok)}


def run_4_power_over_time() -> Dict[str, Any]:
    rep = 2
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    n_trials = 500

    def _eval_sched(alpha_j: float, beta: float, rng) -> Tuple[float, float]:
        acc = tot_b = 0
        for _ in range(n_trials):
            b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
            X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
            bids_all = np.repeat(np.arange(32), rep)
            Y_all = beta * X_all + b_n[bids_all] + w_n
            used = stages[0]
            got = False
            for B, wt in zip(stages, weights):
                used = B
                d, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                    alpha=alpha_j * wt, max_evals=200, two_sided_bound=True,
                )
                if d == "accept":
                    got = True
                    break
            acc += int(got)
            tot_b += used
        return acc / n_trials, tot_b / n_trials

    # Finite 3-proposal horizon (both total 0.0375)
    horiz_rows = []
    for pos in (1, 2, 3):
        a_old = 0.05 / (pos * (pos + 1))
        a_eq = 0.0125
        p_old, b_old = _eval_sched(a_old, 0.40, np.random.default_rng(131400 + pos))
        p_eq, b_eq = _eval_sched(a_eq, 0.40, np.random.default_rng(131400 + pos))
        horiz_rows.append({"pos": pos, "old_alpha": a_old, "old_power": p_old, "equal_alpha": a_eq, "equal_power": p_eq, "equal_mean_B": b_eq})
        print(f"  #4 3-horizon pos={pos} | old({a_old:.5f})={p_old:.3f} vs equal(0.0125)={p_eq:.3f}", flush=True)

    # Continuing stream: 0.05/[j(j+1)] vs 0.05*3/[(j+2)(j+3)] (both telescope to 0.05)
    stream_rows = []
    for j in (1, 2, 3, 10, 30, 100):
        a_old = 0.05 / (j * (j + 1))
        a_slow = 0.05 * 3.0 / ((j + 2) * (j + 3))
        p_old, _ = _eval_sched(a_old, 0.50, np.random.default_rng(131450 + j))
        p_slow, b_slow = _eval_sched(a_slow, 0.50, np.random.default_rng(131450 + j))
        stream_rows.append({"j": j, "old_alpha": a_old, "old_power": p_old, "slow_alpha": a_slow, "slow_power": p_slow, "slow_mean_B": b_slow})
        print(f"  #4 stream j={j:3d} (beta=0.50) | old({a_old:.6f})={p_old:.3f} vs slow({a_slow:.6f})={p_slow:.3f}", flush=True)

    return {"n_trials": n_trials, "finite_3_horizon_beta040": horiz_rows, "continuing_stream_beta050": stream_rows}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round131_review_6efeac6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_1_append_safe_stages": run_1_append_safe_stages(),
        "item_4_power_over_time": run_4_power_over_time(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
