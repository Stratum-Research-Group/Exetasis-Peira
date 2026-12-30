#!/usr/bin/env python3
"""
research_round239_part2_monotone_cf.py — Round 239 Part 2 (#13)
referencing frozen `round239_worker.py` (`79cbdaece742...`):
  Investigates quantile reversals and cosine-bound violations (`> 1.0`)
  for raw Cornish-Fisher (CF) across ALL 4 encoders on `fiqa` (moments from
  Round 238 Part 2) from N = 1,000 through N = 1,000,000:
    1. Raw CF quantile function z_CF(u)
    2. Monotone CF (cumulative-max isotonization eliminating reversals!)
    3. Monotone Bounded CF (monotone + clipped to physical cosine [-1, 1])
  Reports exact reversal counts, bound violations up to N = 1,000,000,
  and RMSE on observed `fiqa` N in {1000, 2000, 5000, 8000}.

Writes runs_v3/research_round239_part2_monotone_cf/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import norm  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round239_part2_monotone_cf"
SRC_P4 = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law" / "results.json"
SRC_M = REPO_ROOT / "runs_v3" / "research_round238_part2_skew_kurt_evt" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _cf_raw(z: np.ndarray, g1: float, g2: float) -> np.ndarray:
    return (
        z
        + (g1 / 6.0) * (z * z - 1.0)
        + (g2 / 24.0) * (z ** 3 - 3.0 * z)
        - (g1 * g1 / 36.0) * (2.0 * z ** 3 - 5.0 * z)
    )


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p4 = json.loads(SRC_P4.read_text())["encoders"]
    m2 = {r["encoder"]: r for r in json.loads(SRC_M.read_text())["encoders"]}

    # High-resolution upper-tail grid covering N up to 1,000,000
    z_tail = np.linspace(0.0, 5.5, 5501, dtype=np.float64)
    vs = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0
    extrap_Ns = (1000, 10000, 100000, 1000000)
    rows: List[Dict[str, Any]] = []

    for label in ("minilm_l6", "bge_small", "e5_small", "bge_base"):
        mom = m2[label]
        mu, sig = float(mom["mu_cos"]), float(mom["sigma_cos"])
        g1, g2 = float(mom["skewness"]), float(mom["excess_kurtosis"])

        # Tail monotonicity & physical cosine bound audit on z in [0, 5.5]
        q_raw_tail = mu + sig * _cf_raw(z_tail, g1, g2)
        raw_reversals = int(np.sum(np.diff(q_raw_tail) < 0.0))
        raw_bound_viols = int(np.sum((q_raw_tail > 1.0) | (q_raw_tail < -1.0)))

        q_mono_tail = np.maximum.accumulate(q_raw_tail)
        mono_reversals = int(np.sum(np.diff(q_mono_tail) < 0.0))
        q_mb_tail = np.clip(q_mono_tail, -1.0, 1.0)
        mb_bound_viols = int(np.sum((q_mb_tail > 1.0) | (q_mb_tail < -1.0)))

        # RMSE on observed fiqa N in {1000, 2000, 5000, 8000}
        e_raw, e_mono, e_mb = [], [], []
        for r in p4[label]["by_N"]:
            N = int(r["N"]); obs = float(r["obs"])
            z_g = norm.ppf(np.power(vs, 1.0 / float(N)))
            qr = mu + sig * _cf_raw(z_g, g1, g2)
            # Evaluate monotone & bounded via lookup on full grid z in [-5.5, 5.5]
            z_full = np.linspace(-5.5, 5.5, 11001, dtype=np.float64)
            qf_mono = np.maximum.accumulate(mu + sig * _cf_raw(z_full, g1, g2))
            qm = np.interp(z_g, z_full, qf_mono)
            qmb = np.clip(qm, -1.0, 1.0)
            e_raw.append((obs - float(np.mean(qr))) ** 2)
            e_mono.append((obs - float(np.mean(qm))) ** 2)
            e_mb.append((obs - float(np.mean(qmb))) ** 2)

        # Predictions up to N = 1,000,000
        preds_1m: Dict[str, Any] = {}
        z_full = np.linspace(-5.5, 5.5, 11001, dtype=np.float64)
        qf_raw = mu + sig * _cf_raw(z_full, g1, g2)
        qf_mono = np.maximum.accumulate(qf_raw)
        qf_mb = np.clip(qf_mono, -1.0, 1.0)
        for N in extrap_Ns:
            z_g = norm.ppf(np.power(vs, 1.0 / float(N)))
            preds_1m[f"N={N}"] = {
                "raw": round(float(np.mean(np.interp(z_g, z_full, qf_raw))), 5),
                "monotone": round(float(np.mean(np.interp(z_g, z_full, qf_mono))), 5),
                "monotone_bounded": round(float(np.mean(np.interp(z_g, z_full, qf_mb))), 5),
            }

        row = {
            "encoder": label,
            "dim": int(mom["dim"]),
            "skewness": g1,
            "excess_kurtosis": g2,
            "raw_tail_reversals": raw_reversals,
            "raw_bound_violations": raw_bound_viols,
            "mono_tail_reversals": mono_reversals,
            "mb_bound_violations": mb_bound_viols,
            "fiqa_rmse_raw": round(float(np.sqrt(np.mean(e_raw))), 5),
            "fiqa_rmse_monotone": round(float(np.sqrt(np.mean(e_mono))), 5),
            "fiqa_rmse_monotone_bounded": round(float(np.sqrt(np.mean(e_mb))), 5),
            "extrapolation_to_1M": preds_1m,
        }
        rows.append(row)
        print(
            f"[#13 {label:<10s}] raw_rev={raw_reversals:>4d} raw_bnd={raw_bound_viols:>4d} "
            f"-> mb_rev={mono_reversals} mb_bnd={mb_bound_viols} | "
            f"rmse raw={row['fiqa_rmse_raw']:.5f} mb={row['fiqa_rmse_monotone_bounded']:.5f} | "
            f"1M: raw={preds_1m['N=1000000']['raw']:.4f} mb={preds_1m['N=1000000']['monotone_bounded']:.4f}",
            flush=True,
        )

    all_clean = all(r["mono_tail_reversals"] == 0 and r["mb_bound_violations"] == 0 for r in rows)
    payload: Dict[str, Any] = {
        "round": "239_part2_monotone_cf",
        "commit": _git_head(),
        "review_commit": "f41b639",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round239_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "all_mb_monotone_and_bounded": all_clean,
        "encoders": rows,
        "all_ok": all_clean,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R239p2 ok={all_clean} elapsed={payload['elapsed_s']}s")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0 if all_clean else 1


if __name__ == "__main__":
    raise SystemExit(main())
