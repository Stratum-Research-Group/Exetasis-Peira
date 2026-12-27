#!/usr/bin/env python3
"""
research_round131_part3.py — Round 131 Part 3 addressing Critical item #3
from review commit 6efeac6:
  - #3 Critical: Completely UNSELECTED 1,000-session integrated worker trial
        through the full durable path (RiskBudgetLedger + AppendSafeStageStore
        + ImmutableIndexStoreV2 + VersionedProvisionalMemoryV2 +
        PublicationJournal). Every session executes interleaved proposals
        (beneficial +0.80, boundary +0.15, harmful +0.00) relative to its
        ACTUAL persisted pre-write base m. Verifies exact journal
        reconciliation (journal_len == committed_version == persisted writes)
        and one-sided 95% upper bound <= 0.05 on non-improving publications.

Writes runs_v3/research_round131_part3/results.json and MANIFEST.sha256.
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
    verify_probe_only_interval_bound,
)
from research_round124 import _init_ckpt
from research_round131 import _AppendSafeStageStore, _prefix_hash

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round131_part3"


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


def run_3_unselected_integrated_worker_trial() -> Dict[str, Any]:
    rng = np.random.default_rng(131300)
    n_sessions = 10000
    rep = 2
    X = np.eye(4, dtype=np.float64)[np.repeat(np.arange(8) % 4, rep)]
    bids = np.repeat(np.arange(8), rep)
    x_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    delta = np.array([0.3, 0.0, 0.0, 0.0], dtype=np.float64)
    offsets = (0.80, 0.15, 0.00)

    strict_imp = breakeven = strict_harm = harm_after_useful = defers = 0
    non_imp_sessions = 0
    reconcile_mismatches = 0
    max_damage = 0.0

    for s in range(n_sessions):
        sid = f"S{s}"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            led_p = root / "led.db"
            stg_p = root / "stg.db"
            pub_p = root / "pub.db"
            ck_p = root / "idx.npz"
            mem_p = root / "mem.json"
            _init_ckpt(ck_p, n_rows=4)
            mv = VersionedProvisionalMemoryV2(np.zeros((4, 4), dtype=np.float64))
            mem_p.write_text(json.dumps(mv.save_state()))
            led = RiskBudgetLedger(led_p, session_id=sid, total_budget=0.05)
            ss = _AppendSafeStageStore(stg_p)
            jnl = PublicationJournal(pub_p, session_id=sid)
            st = ImmutableIndexStoreV2.load_checkpoint(ck_p)

            got_useful = False
            got_non_imp = False
            pubs = 0
            try:
                for j_idx, off in enumerate(offsets, start=1):
                    m_cur = mv.mem[0].copy()
                    beta_vec = m_cur + np.array([off, 0.0, 0.0, 0.0], dtype=np.float64)
                    b_n = rng.normal(0.0, 0.25 * math.sqrt(0.25), size=(8, 4))
                    w_n = rng.normal(0.0, 0.25 * math.sqrt(0.75), size=(len(bids), 4))
                    Y = X @ np.diag([beta_vec[0], 0.0, 0.0, 0.0]) + b_n[bids] + w_n
                    pid = f"{sid}:p{j_idx}"
                    ph = _prefix_hash(X, Y, bids)
                    _, alpha_j = led.reserve(pid, payload_hash=ph)
                    dec, _, _, _ = verify_probe_only_interval_bound(
                        x_q, m_cur, delta, X, Y, bids,
                        alpha=float(alpha_j), max_evals=200, two_sided_bound=True,
                    )
                    ss.put(pid, 1, 8, ph, float(alpha_j), dec)
                    if dec == "accept":
                        new_m = m_cur + delta
                        mv.mem[0] = new_m
                        mem_p.write_text(json.dumps(mv.save_state()))
                        st.publish_batch_idempotent(
                            np.array([0], dtype=np.int64),
                            new_m.astype(np.float32)[None, :],
                            idempotency_key=pid, payload_hash=ph,
                        )
                        st.save_checkpoint(ck_p)
                        jnl.record_once(pid, "f0", pubs, pubs + 1, int(st._version), ph, {"pid": pid, "ver": int(st._version)})
                        pubs += 1
                        dE = float(np.sum((new_m - beta_vec) ** 2) - np.sum((m_cur - beta_vec) ** 2))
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
                    elif dec == "defer":
                        defers += 1
            finally:
                ss.close()

            reloaded = ImmutableIndexStoreV2.load_checkpoint(ck_p)
            jnl_len = len(jnl.list_records())
            if not (int(reloaded._version) == pubs == jnl_len and float(led.total_spent) <= 0.05):
                reconcile_mismatches += 1
            if not np.allclose(reloaded._Y[0], mv.mem[0].astype(np.float32), atol=1e-7):
                reconcile_mismatches += 1
            non_imp_sessions += int(got_non_imp)

    u95 = _wilson_upper_95(non_imp_sessions, n_sessions)
    ok = (u95 <= 0.05 and reconcile_mismatches == 0)
    print(
        f"  #3 unselected 1k durable worker | ok={ok} imp={strict_imp} be={breakeven} strict_harm={strict_harm} "
        f"(after_use={harm_after_useful}) non_imp={non_imp_sessions}/{n_sessions} u95={u95:.4f} recon_err={reconcile_mismatches}",
        flush=True,
    )
    return {
        "sessions": n_sessions,
        "strict_improvements": strict_imp,
        "breakeven_accepts": breakeven,
        "strict_harm_accepts": strict_harm,
        "strict_harm_after_useful": harm_after_useful,
        "max_damage_dE": float(max_damage),
        "defers": defers,
        "non_imp_sessions": non_imp_sessions,
        "non_imp_rate": non_imp_sessions / n_sessions,
        "non_imp_u95": float(u95),
        "reconcile_mismatches": reconcile_mismatches,
        "ok": bool(ok),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "research_round131_part3_review_6efeac6",
        "commit": _git_head(),
        "script_sha256": _sha256_file(Path(__file__)),
        "item_3_unselected_integrated_worker_trial": run_3_unselected_integrated_worker_trial(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    r_sha = _sha256_file(out_path)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{r_sha}  results.json\n")
    print(f"\nDone in {payload['elapsed_seconds']:.2f}s. Artifact: {out_path} (SHA-256: {r_sha})", flush=True)


if __name__ == "__main__":
    main()
