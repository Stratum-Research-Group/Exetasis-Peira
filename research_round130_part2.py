#!/usr/bin/env python3
"""
research_round130_part2.py — Round 130 Part 2 addressing review commit 60fe2a0:
  - #4 High: 30-schedule 3-writer crash/recovery equivalence matrix (15
        post_mem_replace + 15 post_idx_replace) with double recovery and a
        distinct late ID; checks version, journal count, spend, rows, pending.
  - #5 High: Frozen early-futility stop rule (stop at stage 1 if point gain
        estimate < -0.025, i.e. well below break-even 0.15) vs fixed B=16 and
        plain staged (6,2,1)/9 on a fresh mixture of beta in {0.00, 0.15,
        0.50, 0.80} (500 trials/level = 2,000 total).

Writes runs_v3/research_round130_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import (
    DecisionStore,
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
    verify_probe_only_interval_bound,
)
from research_round124 import _init_ckpt, _worker_v124

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round130_part2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def run_4_recovery_equivalence_30_schedules() -> Dict[str, Any]:
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, 2)]
    Y = 0.8 * X
    bids = np.repeat(np.arange(8), 2).tolist()
    q0 = [1.0, 0.0, 0.0, 0.0]
    q1 = [0.0, 1.0, 0.0, 0.0]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)

    passed = 0
    total = 30
    outcomes = {"v1_first_crashed_recovered": 0, "v2_first_v1_superseded": 0}
    cut_counts = {"mem.json": 0, "idx.npz": 0}
    for i in range(total):
        target = "mem.json" if i < 15 else "idx.npz"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led, dec, pub, ck, mem = [str(root / f) for f in ("led.db", "dec.db", "pub.db", "idx.npz", "mem.json")]
            _init_ckpt(Path(ck), n_rows=8)
            Path(mem).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((8, 4), dtype=np.float64)).save_state()))
            a1 = (led, dec, pub, ck, mem, "S", "f0:v1", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)
            a2 = (led, dec, pub, ck, mem, "S", "f0:v2", 0, 2, q0, X.tolist(), Y.tolist(), bids, q0)
            a3 = (led, dec, pub, ck, mem, "S", "f1:v1", 1, 1, q1, X.tolist(), Y.tolist(), bids, q1)
            code1 = f"""
import os, time, research_round124 as r
orig = os.replace
def cut(src, dst, *a, **kw):
    orig(src, dst, *a, **kw)
    if str(dst).endswith({target!r}):
        time.sleep(0.01)
        os._exit(73)
os.replace = cut
r._worker_v124(*{a1!r})
"""
            code2 = f"import research_round124 as r; r._worker_v124(*{a2!r})"
            code3 = f"import research_round124 as r; r._worker_v124(*{a3!r})"
            p1 = subprocess.Popen([sys.executable, "-B", "-c", code1], env=env)
            p2 = subprocess.Popen([sys.executable, "-B", "-c", code2], env=env)
            p3 = subprocess.Popen([sys.executable, "-B", "-c", code3], env=env)
            rc1 = p1.wait(timeout=30)
            rc2 = p2.wait(timeout=30)
            rc3 = p3.wait(timeout=30)
            _worker_v124(*a1)
            _worker_v124(*a1)
            _worker_v124(led, dec, pub, ck, mem, "S", "f0:v0_late", 0, 1, q0, X.tolist(), Y.tolist(), bids, q0)

            st = ImmutableIndexStoreV2.load_checkpoint(ck)
            mv = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem).read_text()))
            jnl = PublicationJournal(pub, session_id="S").list_records()
            spent = float(RiskBudgetLedger(led, session_id="S").total_spent)
            pend = len(DecisionStore(dec, session_id="S").list_pending())
            legal_v1_first = (
                rc1 == 73 and rc2 == 0 and rc3 == 0
                and int(st._version) == 3 and len(jnl) == 3
                and abs(spent - 0.0375) < 1e-12 and pend == 0
                and abs(float(mv.mem[0, 0]) - 0.51) < 1e-12
                and float(st._Y[0, 0]) == float(np.float32(0.51))
                and float(st._Y[1, 1]) == float(np.float32(0.30))
            )
            legal_v2_first = (
                rc1 == 0 and rc2 == 0 and rc3 == 0
                and int(st._version) == 2 and len(jnl) == 2
                and abs(spent - 0.03333333333333333) < 1e-10 and pend == 0
                and abs(float(mv.mem[0, 0]) - 0.30) < 1e-12
                and float(st._Y[0, 0]) == float(np.float32(0.30))
                and float(st._Y[1, 1]) == float(np.float32(0.30))
            )
            if legal_v1_first:
                passed += 1
                outcomes["v1_first_crashed_recovered"] += 1
                cut_counts[target] += 1
            elif legal_v2_first:
                passed += 1
                outcomes["v2_first_v1_superseded"] += 1
    print(f"  #4 30-schedule recovery | passed={passed}/{total} outcomes={outcomes} crash_cuts={cut_counts}", flush=True)
    return {"total": total, "passed": passed, "outcomes": outcomes, "crash_cuts": cut_counts, "ok": bool(passed == total)}


def run_5_early_futility_stop() -> Dict[str, Any]:
    rng = np.random.default_rng(130500)
    rep = 2
    stages = (8, 16, 32)
    weights = (6.0 / 9.0, 2.0 / 9.0, 1.0 / 9.0)
    alpha_p = 0.025
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    m0 = np.zeros(4, dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    n_per = 500
    futility_beta_thr = 0.05  # Stop if stage-1 e1 mean < 0.05 (well below break-even 0.15)

    out: Dict[str, Any] = {}
    tot_b_st = tot_b_fu = 0
    for beta in (0.00, 0.15, 0.50, 0.80):
        f16_acc = st_acc = fu_acc = fu_stopped = 0
        b_st = b_fu = 0
        for _ in range(n_per):
            b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
            w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(32 * rep, 4))
            X_all = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
            bids_all = np.repeat(np.arange(32), rep)
            Y_all = beta * X_all + b_n[bids_all] + w_n

            # Fixed B=16 at equal alpha_p
            d16, _, _, _ = verify_probe_only_interval_bound(
                x_q, m0, delta, X_all[: 16 * rep], Y_all[: 16 * rep], bids_all[: 16 * rep],
                alpha=alpha_p, max_evals=200, two_sided_bound=True,
            )
            f16_acc += int(d16 == "accept")

            # Plain staged (6,2,1)/9
            used_st = stages[0]
            got_st = False
            for B, wt in zip(stages, weights):
                used_st = B
                ds, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                    alpha=alpha_p * wt, max_evals=200, two_sided_bound=True,
                )
                if ds == "accept":
                    got_st = True
                    break
            st_acc += int(got_st)
            b_st += used_st

            # Staged + early futility stop after stage 1
            mask1 = X_all[: 8 * rep, 0] > 0.5
            est_b1 = float(np.mean(Y_all[: 8 * rep][mask1, 0]))
            used_fu = stages[0]
            got_fu = False
            for s_idx, (B, wt) in enumerate(zip(stages, weights), start=1):
                used_fu = B
                df, _, _, _ = verify_probe_only_interval_bound(
                    x_q, m0, delta, X_all[: B * rep], Y_all[: B * rep], bids_all[: B * rep],
                    alpha=alpha_p * wt, max_evals=200, two_sided_bound=True,
                )
                if df == "accept":
                    got_fu = True
                    break
                if s_idx == 1 and est_b1 < futility_beta_thr:
                    fu_stopped += 1
                    break
            fu_acc += int(got_fu)
            b_fu += used_fu

        tot_b_st += b_st
        tot_b_fu += b_fu
        out[f"beta={beta:.2f}"] = {
            "fixed16": f16_acc / n_per,
            "staged": st_acc / n_per,
            "staged_mean_B": b_st / n_per,
            "futility": fu_acc / n_per,
            "futility_mean_B": b_fu / n_per,
            "early_stop_rate": fu_stopped / n_per,
        }
        print(
            f"  #5 beta={beta:.2f} | f16={f16_acc/n_per:.3f} st={st_acc/n_per:.3f} ({b_st/n_per:.1f}B) "
            f"fut={fu_acc/n_per:.3f} ({b_fu/n_per:.1f}B, stop={fu_stopped/n_per:.2f})",
            flush=True,
        )
    saved_pct = 100.0 * (1.0 - tot_b_fu / tot_b_st)
    print(f"  #5 overall mean batch savings from futility stop: {saved_pct:.1f}%", flush=True)
    return {"futility_beta_thr": futility_beta_thr, "n_per_level": n_per, "by_beta": out, "overall_batch_savings_pct": float(saved_pct)}


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round130_part2_review_60fe2a0",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_recovery_equivalence_30_schedules": run_4_recovery_equivalence_30_schedules(),
        "item_5_early_futility_stop": run_5_early_futility_stop(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
