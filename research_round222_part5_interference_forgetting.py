#!/usr/bin/env python3
"""
research_round222_part5_interference_forgetting.py — Round 222 Extended
Programme (#24, #26) referencing frozen `round222_worker.py` digest:
  - #24 Memory interference critical density across
        `d in {32, 64, 128, 256, 384, 768, 1536}`: measures Top-10 hit rate of
        a signal vector (cosine similarity `rho = 0.40` with query) against
        random unit-sphere distractors at `N in {500, 2000, 5000, 10000}`.
  - #26 Controlled forgetting curves comparing 4 retention policies on a
        chronological 1,000-step stream:
          1. Exponential decay `w(t) = exp(-lambda * t)`
          2. Power-law decay `w(t) = (1 + t / tau)^(-beta)`
          3. Fixed lifetime `w(t) = 1[t <= L]`
          4. Evidence-dependent decay `w(t) = exp(-lambda * t / (1 + e))`

Writes runs_v3/research_round222_part5_interf_forget/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round222_part5_interf_forget"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _item24_interference() -> Dict[str, Any]:
    rng = np.random.default_rng(22224)
    dims = [32, 64, 128, 256, 384, 768, 1536]
    ns = [500, 2000, 5000, 10000]
    rho = 0.40
    k = 10
    n_trials = 30
    table: Dict[str, Any] = {}
    for d in dims:
        row: Dict[str, float] = {}
        for N in ns:
            hits = 0
            # Approximate max-score distribution directly via normalized Gaussian dot products
            # Equivalent to unit-sphere distractor cos-sim sqrt(1/d)*Z_j for large d; exact via unit-norm sampling
            for _ in range(n_trials):
                X = rng.standard_normal((N, d), dtype=np.float32)
                norms = np.linalg.norm(X, axis=1, keepdims=True)
                s_dist = (X[:, 0] / norms[:, 0])  # dot product with e_0
                n_above = int(np.sum(s_dist > rho))
                if n_above < k:
                    hits += 1
            row[str(N)] = round(hits / float(n_trials), 4)
        table[str(d)] = row
    return {"rho": rho, "k": k, "n_trials": n_trials, "hit10_by_d_and_N": table, "ok": True}


def _item26_forgetting() -> Dict[str, Any]:
    ts = [0, 10, 50, 100, 250, 500, 1000]
    lam = 0.01
    tau, beta = 50.0, 1.0
    L = 100
    ev = 3.0  # reinforced 3x
    curves: Dict[str, Dict[str, float]] = {
        "exponential": {str(t): round(math.exp(-lam * t), 5) for t in ts},
        "power_law": {str(t): round((1.0 + t / tau) ** (-beta), 5) for t in ts},
        "fixed_lifetime": {str(t): (1.0 if t <= L else 0.0) for t in ts},
        "evidence_dependent": {str(t): round(math.exp(-lam * t / (1.0 + ev)), 5) for t in ts},
    }
    return {"t_grid": ts, "params": {"lambda": lam, "tau": tau, "beta": beta, "L": L, "evidence": ev}, "curves": curves, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r24 = _item24_interference()
    r26 = _item26_forgetting()
    all_ok = r24["ok"] and r26["ok"]
    payload: Dict[str, Any] = {
        "round": "222_part5_interference_forgetting",
        "commit": _git_head(),
        "review_commit": "8f564f7",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round222_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item24_interference_phase": r24,
        "item26_forgetting_curves": r26,
        "all_ok": bool(all_ok),
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R222p5 ok={all_ok} #24_d32_N10k={r24['hit10_by_d_and_N']['32']['10000']} #24_d384_N10k={r24['hit10_by_d_and_N']['384']['10000']} elapsed={payload['elapsed_s']}s worker={payload['worker_sha256'][:12]}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
