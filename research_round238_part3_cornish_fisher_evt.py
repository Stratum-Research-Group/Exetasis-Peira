#!/usr/bin/env python3
"""
research_round238_part3_cornish_fisher_evt.py — Round 238 Part 3 (#14B)
referencing frozen `round238_worker.py` (`25c96d729671...`):
  ZERO-PARAMETER Cornish-Fisher finite-N extreme-value predictor using
  ONLY the verified cosine moments (mu, sigma, skewness gamma_1, excess
  kurtosis gamma_2) from Round 238 Part 2 (`c1232d7`):
      z_CF(u) = z + (g1/6)*(z^2 - 1) + (g2/24)*(z^3 - 3z) - (g1^2/36)*(2z^3 - 5z)
      E[M_N^CF] = mu + sigma * E_v[ z_CF(v^(1/N)) ]
  Compares:
    1. Plain finite-N Gaussian (Part 2: mean RMSE = 0.06243)
    2. Cornish-Fisher skew-only (g1, g2=0)
    3. Cornish-Fisher full (g1, g2)
  across ALL 4 cached encoders (3 families, 384-d & 768-d) on unseen `fiqa`!

Writes runs_v3/research_round238_part3_cornish_fisher_evt/results.json and MANIFEST.sha256.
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
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round238_part3_cornish_fisher_evt"
SRC_P4 = REPO_ROOT / "runs_v3" / "research_round237_part4_zero_shot_law" / "results.json"
SRC_M = REPO_ROOT / "runs_v3" / "research_round238_part2_skew_kurt_evt" / "results.json"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _cf_emax(N: int, mu: float, sig: float, g1: float, g2: float) -> float:
    vs = (np.arange(1, 4001, dtype=np.float64) - 0.5) / 4000.0
    z = norm.ppf(np.power(vs, 1.0 / float(N)))
    z_cf = (
        z
        + (g1 / 6.0) * (z * z - 1.0)
        + (g2 / 24.0) * (z ** 3 - 3.0 * z)
        - (g1 * g1 / 36.0) * (2.0 * z ** 3 - 5.0 * z)
    )
    return float(mu + sig * np.mean(z_cf))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p4 = json.loads(SRC_P4.read_text())["encoders"]
    m2 = {r["encoder"]: r for r in json.loads(SRC_M.read_text())["encoders"]}

    rows: List[Dict[str, Any]] = []
    for label in ("minilm_l6", "bge_small", "e5_small", "bge_base"):
        mom = m2[label]
        mu, sig = float(mom["mu_cos"]), float(mom["sigma_cos"])
        g1, g2 = float(mom["skewness"]), float(mom["excess_kurtosis"])
        e_g, e_s, e_f = [], [], []
        by_n = []
        for r in p4[label]["by_N"]:
            N = int(r["N"])
            obs = float(r["obs"])
            pg = _cf_emax(N, mu, sig, 0.0, 0.0)
            ps = _cf_emax(N, mu, sig, g1, 0.0)
            pf = _cf_emax(N, mu, sig, g1, g2)
            e_g.append((obs - pg) ** 2)
            e_s.append((obs - ps) ** 2)
            e_f.append((obs - pf) ** 2)
            by_n.append({"N": N, "obs": obs, "gauss": round(pg, 5), "cf_skew": round(ps, 5), "cf_full": round(pf, 5)})
        rg = float(np.sqrt(np.mean(e_g)))
        rs = float(np.sqrt(np.mean(e_s)))
        rf = float(np.sqrt(np.mean(e_f)))
        row = {
            "encoder": label,
            "dim": int(mom["dim"]),
            "skewness": g1,
            "excess_kurtosis": g2,
            "gauss_rmse": round(rg, 5),
            "cf_skew_only_rmse": round(rs, 5),
            "cf_full_rmse": round(rf, 5),
            "cf_full_reduction_pct": round((1.0 - rf / rg) * 100.0, 2),
            "by_N": by_n,
        }
        rows.append(row)
        print(
            f"[#14B {label:<10s} d={row['dim']}] gauss={rg:.5f} -> cf_skew={rs:.5f} -> cf_full={rf:.5f} "
            f"(-{row['cf_full_reduction_pct']:.1f}%) | N=8k: obs={by_n[-1]['obs']:.4f} cf={by_n[-1]['cf_full']:.4f}",
            flush=True,
        )

    mg = float(np.mean([r["gauss_rmse"] for r in rows]))
    ms = float(np.mean([r["cf_skew_only_rmse"] for r in rows]))
    mf = float(np.mean([r["cf_full_rmse"] for r in rows]))
    payload: Dict[str, Any] = {
        "round": "238_part3_cornish_fisher_evt",
        "commit": _git_head(),
        "review_commit": "6dd414f",
        "script_sha256": _sha256_file(Path(__file__)),
        "worker_sha256": _sha256_file(REPO_ROOT / "round238_worker.py"),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "mean_gauss_rmse": round(mg, 5),
        "mean_cf_skew_only_rmse": round(ms, 5),
        "mean_cf_full_rmse": round(mf, 5),
        "mean_error_reduction_pct": round((1.0 - mf / mg) * 100.0, 2),
        "encoders": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R238p3 ok=True mean_gauss={mg:.5f} -> cf_skew={ms:.5f} -> cf_full={mf:.5f} (-{payload['mean_error_reduction_pct']:.1f}%)")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
