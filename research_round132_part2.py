#!/usr/bin/env python3
"""
research_round132_part2.py — Round 132 Part 2 addressing Critical item #4
from review commit a3b5540:
  - #4 Critical: 10,000 unselected fresh sessions through the corrected
        `unified_staged_worker` (complete per-ID batch validation, real
        base/target binding, exact journal attribution with fixed fact_id
        and true prev_rev/next_rev). Verifies ZERO reconciliation/attribution
        mismatches after independent reload and one-sided 95% upper bound
        <= 0.05 on any non-improving publication.

Writes runs_v3/research_round132_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from manifold_v2 import (
    ImmutableIndexStoreV2,
    PublicationJournal,
    RiskBudgetLedger,
    VersionedProvisionalMemoryV2,
)
from research_round124 import _init_ckpt
from research_round132 import unified_staged_worker

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round132_part2"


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


def run_4_unified_10k_trial() -> Dict[str, Any]:
    rng = np.random.default_rng(132400)
    n_sessions = 10000
    rep = 2
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(32) % 4, rep)]
    bids = np.repeat(np.arange(32), rep)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)
    wts = (1.0 / 9.0, 2.0 / 9.0, 6.0 / 9.0)

    strict_imp = breakeven = strict_harm = harm_after_useful = defers = 0
    non_imp_sessions = 0
    recon_mismatches = 0
    jnl_attr_mismatches = 0
    stage_hist = {1: 0, 2: 0, 3: 0}
    max_damage = 0.0

    for s in range(n_sessions):
        sid = f"S{s}"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led_p, stg_p, pub_p, ck_p, mem_p = [
                str(root / f) for f in ("led.db", "stg.db", "pub.db", "idx.npz", "mem.json")
            ]
            _init_ckpt(Path(ck_p), n_rows=4)
            Path(mem_p).write_text(json.dumps(VersionedProvisionalMemoryV2(np.zeros((4, 4), dtype=np.float64)).save_state()))

            got_useful = False
            got_non_imp = False
            cur_rev = 0
            pubs = 0
            expected_revs = []

            for j_idx, off in enumerate(offsets, start=1):
                mv_before = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
                m_cur = mv_before.mem[0].copy()
                beta_vec = m_cur + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
                b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(32, 4))
                w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
                Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
                pid = f"{sid}:p{j_idx}"
                res = unified_staged_worker(
                    led_p, stg_p, pub_p, ck_p, mem_p, sid,
                    pid, 0, cur_rev + 1, cur_rev, x_q, delta, X, Y, bids,
                    rep=rep, stage_weights=wts,
                )
                st_cnt = int(res["stages"])
                if st_cnt in stage_hist:
                    stage_hist[st_cnt] += 1
                if res["decision"] == "accept":
                    expected_revs.append((pid, 0, cur_rev, cur_rev + 1))
                    cur_rev += 1
                    pubs += 1
                    dE = float(np.sum((m_cur + delta - beta_vec) ** 2) - np.sum((m_cur - beta_vec) ** 2))
                    if dE < -1e-12:
                        strict_imp += 1
                        got_useful = True
                    elif dE > 1e-12:
                        strict_harm += 1
                        got_non_imp = True
                        max_damage = max(max_damage, dE)
                        if got_useful:
                            harm_after_useful += 1
                    else:
                        breakeven += 1
                        got_non_imp = True
                elif res["decision"] == "defer":
                    defers += 1

            # Independent reload & EXACT journal attribution verification
            st_r = ImmutableIndexStoreV2.load_checkpoint(ck_p)
            mv_r = VersionedProvisionalMemoryV2.load_state(json.loads(Path(mem_p).read_text()))
            jnl_r = PublicationJournal(pub_p, session_id=sid).list_records()
            led_r = RiskBudgetLedger(led_p, session_id=sid, total_budget=0.05)

            if not (int(st_r._version) == pubs == len(jnl_r) and float(led_r.total_spent) <= 0.05):
                recon_mismatches += 1
            if not np.allclose(st_r._Y[0], mv_r.mem[0].astype(np.float32), atol=1e-7):
                recon_mismatches += 1
            for rec, (ep, ef, eprev, enext) in zip(jnl_r, expected_revs):
                if not (rec["prop_id"] == ep and int(rec["fact_id"]) == ef and int(rec["prev_rev"]) == eprev and int(rec["next_rev"]) == enext):
                    jnl_attr_mismatches += 1
            non_imp_sessions += int(got_non_imp)

    u95 = _wilson_upper_95(non_imp_sessions, n_sessions)
    ok = (u95 <= 0.05 and recon_mismatches == 0 and jnl_attr_mismatches == 0)
    print(
        f"  #4 unified 10k (1,2,6)/9 | ok={ok} imp={strict_imp} be={breakeven} strict_harm={strict_harm} "
        f"(after_use={harm_after_useful}) non_imp={non_imp_sessions}/10000 u95={u95:.4f} "
        f"recon_err={recon_mismatches} jnl_err={jnl_attr_mismatches} stages={stage_hist}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "stage_weights": [1, 2, 6],
        "strict_improvements": strict_imp,
        "breakeven_accepts": breakeven,
        "strict_harm_accepts": strict_harm,
        "strict_harm_after_useful": harm_after_useful,
        "max_damage_dE": float(max_damage),
        "defers": defers,
        "non_imp_sessions": non_imp_sessions,
        "non_imp_rate": non_imp_sessions / n_sessions,
        "non_imp_u95": float(u95),
        "stage_histogram": stage_hist,
        "reconcile_mismatches": recon_mismatches,
        "journal_attribution_mismatches": jnl_attr_mismatches,
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round132_part2_review_a3b5540",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_4_unified_10k_trial": run_4_unified_10k_trial(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
