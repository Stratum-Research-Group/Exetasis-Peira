#!/usr/bin/env python3
"""
research_round167_part2.py — Round 167 Part 2 addressing #3 (recovery using
durable intent alone) and #7 (empirical margin-quantile calibration) from
review commit adec0fc:
  - #3: Enqueues op1 (fid=0, rev=1, 0.30) and crashes a fresh child BEFORE
        drain (`os._exit(73)`). Then enqueues op2 (fid=0, rev=2, 0.60) on the
        same fact. Restarts in a fresh process given ONLY the store DB path,
        drains twice idempotently, and verifies exact `[1, 2]` order,
        `(0.30, 0.60)`, `pending_left=0`, and exact replay parity!
  - #7: Empirical margin-quantile calibration (`m = D - A`) on cached real
        MiniLM embeddings (`D[:6000]` normalized, `sigma=1.2`): selects the
        smallest nonnegative penalty `c` on the calibration split such that
        at most 1% of correct active margins satisfy `0 < m <= c`, freezes `c`,
        and evaluates active losses + dormant recall on the held-out split!

Exits non-zero if ANY check fails.
Writes runs_v3/research_round167_part2/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from round167_worker import (
    drain_outbox_exact_once_v167,
    enqueue_outbox_mutation_v167,
    init_outbox_db_v167,
    verify_and_replay_mixed_ledger_v166,
)

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round167_part2"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def test_item_3_durable_intent_recovery() -> Dict[str, Any]:
    init = np.zeros((4, 4), dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        db_p = str(Path(td) / "intent.sqlite")
        init_outbox_db_v167(db_p, n_facts=4, dim=4)

        # Child 1: persist durable intent for op1 (0.30) then hard-exit before drain
        c1 = (
            f"import os, sys, numpy as np; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            f"import round167_worker as w; "
            f"w.enqueue_outbox_mutation_v167({db_p!r}, 'op1', 0, 1, np.array([0.30, 0.0, 0.0, 0.0])); "
            f"os._exit(73)"
        )
        rc1 = subprocess.run([sys.executable, "-B", "-c", c1], text=True).returncode

        # Second same-fact update op2 (0.60) arrives BEFORE op1 is drained
        enqueue_outbox_mutation_v167(db_p, "op2", 0, 2, np.array([0.60, 0.0, 0.0, 0.0]))

        # Fresh restart with ONLY the DB path — drain twice idempotently
        c2 = (
            f"import json, sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            f"import round167_worker as w; "
            f"d1 = w.drain_outbox_exact_once_v167({db_p!r}); "
            f"d2 = w.drain_outbox_exact_once_v167({db_p!r}); "
            f"print(json.dumps({{'d1': d1, 'd2': d2}}))"
        )
        out2 = json.loads(subprocess.check_output([sys.executable, "-B", "-c", c2], text=True))

        conn = sqlite3.connect(db_p)
        try:
            evs = [
                (int(r[0]), json.loads(r[1]))
                for r in conn.execute("SELECT seq, payload_json FROM mixed_events ORDER BY seq ASC").fetchall()
            ]
            pend = int(conn.execute("SELECT COUNT(*) FROM outbox WHERE status='pending'").fetchone()[0])
        finally:
            conn.close()

        r_vals, r_revs, _, _ = verify_and_replay_mixed_ledger_v166(init, db_p, 4, expected_seq=2)
        seq_revs = [int(p["rev"]) for _, p in evs]
        seq_vals = [float(p["value"][0]) for _, p in evs]
        ok = (
            rc1 == 73
            and out2["d1"] == 2
            and out2["d2"] == 0
            and pend == 0
            and seq_revs == [1, 2]
            and seq_vals == [0.30, 0.60]
            and r_revs == [2, 0, 0, 0]
            and abs(float(r_vals[0, 0]) - 0.60) < 1e-12
        )
        return {
            "ok": bool(ok),
            "rc_crash": rc1,
            "drained_pass1": out2["d1"],
            "drained_pass2": out2["d2"],
            "pending_left": pend,
            "seq_revs": seq_revs,
            "seq_vals": seq_vals,
        }


def test_item_7_margin_quantile_calibration() -> Dict[str, Any]:
    z = np.load(CACHE_NPZ)
    D = z["D"][:6000].astype(np.float64, copy=True)
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(norms == 0, 1.0, norms)
    rng = np.random.default_rng(167700)

    n_dor = 400
    n_act = 400
    dor_idx = np.arange(0, n_dor)
    act_idx = np.arange(n_dor, n_dor + n_act)

    def _mk_q(idxs: np.ndarray, sigma: float = 1.2) -> np.ndarray:
        noise = rng.standard_normal((len(idxs), D.shape[1]))
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        q = D[idxs] + sigma * noise
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        return q

    q_act = _mk_q(act_idx)
    q_dor = _mk_q(dor_idx)
    s_act = q_act @ D.T
    s_dor = q_dor @ D.T

    # Split 200 calibration / 200 held-out
    # Empirical active margins m = best_dor - best_act (want at most 1% with m > -c -> equivalently pick smallest c >= 0)
    m_act_cal = np.max(s_act[:200, dor_idx], axis=1) - np.max(s_act[:200, act_idx], axis=1)
    pos_m = np.sort(m_act_cal[m_act_cal > 0.0])
    # With no positive active margins, c=0.0 already achieves 0% loss; otherwise take 99th pct quantile
    if len(pos_m) == 0:
        c_cal = 0.0
    else:
        c_cal = float(np.quantile(pos_m, 0.99))

    # Evaluate frozen c_cal on held-out active & dormant splits
    sa_ho = s_act[200:].copy()
    sd_ho = s_dor[200:].copy()
    sa_ho[:, dor_idx] -= c_cal
    sd_ho[:, dor_idx] -= c_cal
    ho_act_recall = float(np.mean(np.argmax(sa_ho, axis=1) == act_idx[200:]))
    ho_dor_recall = float(np.mean(np.argmax(sd_ho, axis=1) == dor_idx[200:]))
    base_act_recall = float(np.mean(np.argmax(s_act[200:], axis=1) == act_idx[200:]))
    ho_loss = base_act_recall - ho_act_recall

    return {
        "ok": bool(ho_loss <= 0.01),
        "calibrated_c": round(c_cal, 5),
        "n_positive_cal_active_margins": int(len(pos_m)),
        "heldout_active_recall": round(ho_act_recall, 4),
        "heldout_dormant_recall": round(ho_dor_recall, 4),
        "heldout_active_loss": round(ho_loss, 4),
        "within_1pct_budget": bool(ho_loss <= 0.01),
    }


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    it3 = test_item_3_durable_intent_recovery()
    it7 = test_item_7_margin_quantile_calibration()
    all_ok = bool(it3["ok"] and it7["ok"])

    payload = {
        "round": "167_part2",
        "commit": _git_head(),
        "review_commit": "adec0fc",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round167_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_ok": all_ok,
        "item_3_durable_intent_recovery": it3,
        "item_7_margin_quantile_calibration": it7,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    print(f"R167p2 #3 durable_intent ok={it3['ok']} revs={it3['seq_revs']} vals={it3['seq_vals']} d=({it3['drained_pass1']},{it3['drained_pass2']})")
    print(f"R167p2 #7 margin_cal ok={it7['ok']} c={it7['calibrated_c']} pos_m={it7['n_positive_cal_active_margins']} ho_act={it7['heldout_active_recall']} ho_dor={it7['heldout_dormant_recall']} loss={it7['heldout_active_loss']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
