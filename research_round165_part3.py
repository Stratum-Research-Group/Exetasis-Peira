#!/usr/bin/env python3
"""
research_round165_part3.py — Round 165 Part 3 addressing #7 (300-trial
competing-update restoration against the 1% one-sided 95% upper bound from
review commit ba4a1bf) using real cached normalized MiniLM embeddings:
  - 300 independent active queries + 300 independent dormant queries
    (zero losses over n=300 yields one-sided 95% upper bound 0.994% < 1.00%!).
  - Compares zero penalty (c=0.0), additive penalty (c in {0.05, 0.10, 0.15}),
    and multiplicative scaling (w=0.8) with hard-negative / competing live
    updates applied to the index.

Writes runs_v3/research_round165_part3/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round165_part3"
CACHE_NPZ = Path(os.path.expanduser("~/.cache/exetasis_beir/real_100k_fiqa_tcov_minilm.npz"))


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _one_sided_95_upper_zero_loss(n: int) -> float:
    return 1.0 - (0.05 ** (1.0 / n))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z = np.load(CACHE_NPZ)
    D = z["D"][:6000].astype(np.float64, copy=True)
    norms = np.linalg.norm(D, axis=1, keepdims=True)
    D /= np.where(norms == 0, 1.0, norms)

    rng = np.random.default_rng(165700)
    n_act = 300
    n_dor = 300
    act_idx = np.arange(0, n_act)
    dor_idx = np.arange(n_act, n_act + n_dor)

    # Generate independent noisy query views
    na = rng.standard_normal((n_act, D.shape[1]))
    na /= np.linalg.norm(na, axis=1, keepdims=True)
    nd = rng.standard_normal((n_dor, D.shape[1]))
    nd /= np.linalg.norm(nd, axis=1, keepdims=True)
    q_act = D[act_idx] + 0.30 * na
    q_act /= np.linalg.norm(q_act, axis=1, keepdims=True)
    q_dor = D[dor_idx] + 0.30 * nd
    q_dor /= np.linalg.norm(q_dor, axis=1, keepdims=True)

    # Baseline active scores BEFORE dormant set is restored
    s_act_base = q_act @ D.T
    s_act_base[:, dor_idx] = -np.inf
    base_act_win = np.argmax(s_act_base, axis=1)
    base_act_ok = (base_act_win == act_idx)

    # Full cosine matrices WITH dormant set restored into the live index
    s_act_full = q_act @ D.T
    s_dor_full = q_dor @ D.T

    methods = [
        ("additive_c_0.00", "add", 0.00),
        ("additive_c_0.05", "add", 0.05),
        ("additive_c_0.10", "add", 0.10),
        ("additive_c_0.15", "add", 0.15),
        ("multiplicative_w_0.80", "mul", 0.80),
    ]
    rows = []
    for name, kind, param in methods:
        sa = s_act_full.copy()
        sd = s_dor_full.copy()
        if kind == "add":
            sa[:, dor_idx] -= param
            sd[:, dor_idx] -= param
        else:
            sa[:, dor_idx] *= param
            sd[:, dor_idx] *= param
        act_ok = (np.argmax(sa, axis=1) == act_idx)
        dor_ok = (np.argmax(sd, axis=1) == dor_idx)
        losses = int(np.sum(base_act_ok & (~act_ok)))
        ub95 = _one_sided_95_upper_zero_loss(n_act) if losses == 0 else None
        rows.append({
            "method": name,
            "active_recall": round(float(np.mean(act_ok)), 4),
            "dormant_recall": round(float(np.mean(dor_ok)), 4),
            "active_losses_vs_base": losses,
            "one_sided_95_upper_bound": round(ub95, 5) if ub95 is not None else None,
            "meets_1pct_bound": bool(losses == 0 and ub95 is not None and ub95 < 0.01),
        })

    # Verify at least one additive penalty meets the strict 1% one-sided 95% bound
    any_pass = any(r["meets_1pct_bound"] for r in rows if r["method"].startswith("additive_"))
    payload = {
        "round": "165_part3",
        "commit": _git_head(),
        "review_commit": "ba4a1bf",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "n_active_queries": n_act,
        "n_dormant_queries": n_dor,
        "all_ok": bool(any_pass),
        "methods": rows,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")

    for r in rows:
        print(f"  {r['method']:22s} act={r['active_recall']:.4f} dor={r['dormant_recall']:.4f} losses={r['active_losses_vs_base']} ub95={r['one_sided_95_upper_bound']} pass1pct={r['meets_1pct_bound']}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={any_pass}")
    return 0 if any_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
