#!/usr/bin/env python3
"""
a5_c_generalize.py — Generalization of C = med_E / (dt*sqrt(kappa))^2 across
quartic coupling lambda and oscillator count n.

Fixes dt*sqrt(kappa) = 0.25 (kappa = 1e3, gap = 1e-6, T = 10.0) with 30 seeds per point:
  - Sweep lambda in [0.0, 0.1, 1.0, 10.0] at fixed n = 6
  - Sweep n in [2, 4, 6, 8, 12] at fixed lambda = 1.0

Writes to runs_v3/A5_c_generalize/.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

import harness as v2

OUT_DIR = v2.REPO_ROOT / "runs_v3" / "A5_c_generalize"
KAPPA = 1e3
GAP = 1e-6
DSK = 0.25
DT = DSK / math.sqrt(KAPPA)
PHYSICAL_T = 10.0
STEPS = int(round(PHYSICAL_T / DT))
SEEDS = list(range(30))


def _eval_point(cls, n: int, lam: float, tag: str) -> Dict[str, Any]:
    K = v2.build_K_stiff_gap(n, kappa=KAPPA, gap=GAP)
    vals = []
    n_fail = 0
    for seed in SEEDS:
        rng = np.random.default_rng(300000 + n * 1000 + int(lam * 100) * 10 + seed)
        z0 = rng.normal(size=2 * n)
        cl = v2.build_clutch(cls, n, DT, mode="unit", seed=seed)
        p_c, q_c, c_err = v2.run_clutch(cl, z0, DT, STEPS, K, lam)
        m_c, _ = v2.compute_trajectory_metrics(p_c, q_c, K, lam, DT, clutch_norm_rel_err=c_err, include_series=False)
        e = m_c["energy_full"]["max_rel_err"]
        if not m_c["finite"] or e is None:
            n_fail += 1
        else:
            vals.append(float(e))
    arr = np.array(vals, dtype=np.float64)
    med = float(np.median(arr))
    c_val = float(med / (DSK ** 2))
    rng_b = np.random.default_rng(42)
    boots = np.array([np.median(rng_b.choice(arr, size=arr.size, replace=True)) for _ in range(1000)])
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)) / (DSK ** 2), float(np.percentile(boots, 97.5)) / (DSK ** 2)
    print(f"  {tag:20s} | n={n:2d} lam={lam:5.2f} | med_E={med:.4e} | C={c_val:.4f} [{ci_lo:.4f}, {ci_hi:.4f}] | fail={n_fail}", flush=True)
    return {
        "sweep": tag, "n": n, "lam": lam, "dt_sqrt_kappa": DSK, "dt": DT,
        "steps_N": STEPS, "actual_T": STEPS * DT, "n_seeds": len(SEEDS),
        "n_valid": int(arr.size), "n_fail": n_fail,
        "med_E": med, "C": c_val, "C_ci95_lo": ci_lo, "C_ci95_hi": ci_hi,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g8 = v2.verify_provenance()
    if g8["outcome"] != "PASS":
        raise RuntimeError("G8 failed")
    cls = v2.load_clutch()
    t0 = time.time()

    rows: List[Dict[str, Any]] = []
    print("=== Sweep lambda (fixed n=6) ===", flush=True)
    for lam in [0.0, 0.1, 1.0, 10.0]:
        rows.append(_eval_point(cls, 6, lam, "lambda_sweep"))

    print("\n=== Sweep n (fixed lam=1.0) ===", flush=True)
    for n in [2, 4, 6, 8, 12]:
        rows.append(_eval_point(cls, n, 1.0, "n_sweep"))

    csv_path = OUT_DIR / "c_generalize.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    payload = {
        "protocol": "exetasis-peira-protocol-v3-c-generalize",
        "kappa": KAPPA, "gap": GAP, "dt_sqrt_kappa": DSK, "dt": DT,
        "physical_T": PHYSICAL_T, "steps_N": STEPS, "seeds": SEEDS,
        "points": rows,
        "elapsed_seconds": time.time() - t0,
        "script_sha256": v2.sha256_file(Path(__file__).resolve()),
        "provenance_sha256": g8["provenance_sha256"],
        "commit_parent": v2.git_commit(v2.REPO_ROOT),
        "provenance_note": "hash is the parent commit; this artifact is committed in the following commit",
    }
    res_sha = v2.write_json(OUT_DIR / "results.json", payload)
    print(f"\nresults.json sha256: {res_sha}  elapsed: {payload['elapsed_seconds']:.2f}s")
    with open(OUT_DIR / "MANIFEST.sha256", "w", encoding="utf-8") as fh:
        for p in sorted(OUT_DIR.iterdir()):
            if p.is_file() and p.name != "MANIFEST.sha256":
                fh.write(f"{v2.sha256_file(p)}  {p.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
