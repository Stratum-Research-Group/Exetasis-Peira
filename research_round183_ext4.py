#!/usr/bin/env python3
"""
research_round183_ext4.py — Dimensionality scaling of the validated Round 183
#9 Beta spherical interference law (`MAE <= 1.0%` across SciFact, NFCorpus, FiQA).

Computes exact survival curves P_survival(d, rho, N, k=3) and critical
capacity N_critical(d, rho) = inf{N : P_survival < 0.40} across embedding
dimensions d in {64, 128, 384, 768, 1536} and rho in {0.70, 0.80, 0.85, 0.90, 0.95}
for representative target cosine s = 0.65 (midpoint of NFCorpus/FiQA/SciFact).

Spot-checks d in {128, 384, 768} at rho=0.85, N=50,000 directly on GPU.

Writes runs_v3/research_round183_ext4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.stats import beta as beta_dist  # type: ignore
from scipy.stats import binom as binom_dist  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round183_ext4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _p_surv(d: int, rho: float, s: float, N: int, k: int = 3) -> float:
    a = (d - 2) / 2.0
    denom = math.sqrt((1.0 - rho * rho) * (1.0 - s * s))
    z_crit = (s * (1.0 - rho)) / denom
    if z_crit >= 1.0:
        p_gt = 0.0
    elif z_crit <= -1.0:
        p_gt = 1.0
    else:
        p_gt = float(beta_dist.sf(0.5 * (z_crit + 1.0), a, a))
    return float(binom_dist.cdf(k - 1, N, p_gt))


@torch.no_grad()
def _gpu_spotcheck(d: int, rho: float, s: float, N: int = 50_000, k: int = 3, trials: int = 200) -> float:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(183940 + d)
    # Construct canonical unit target x = e_0 and query q = s*e_0 + sqrt(1-s^2)*e_1
    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    sqrt_rho = math.sqrt(1.0 - rho * rho)
    hits = 0
    for _ in range(trials):
        U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
        U[:, 0] = 0.0
        U /= torch.linalg.norm(U, dim=1, keepdim=True)
        Y = rho * x.unsqueeze(0) + sqrt_rho * U
        t3 = torch.topk(Y @ q, k=k).values[k - 1].item()
        if s >= t3:
            hits += 1
    return hits / trials


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s_ref = 0.65
    dims = [64, 128, 384, 768, 1536]
    rhos = [0.70, 0.80, 0.85, 0.90, 0.95]
    n_grid = [1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 10_000_000]

    curve_rows: List[Dict[str, Any]] = []
    for d in dims:
        entry: Dict[str, Any] = {"d": d, "by_rho": {}}
        for rho in rhos:
            p_at_100k = _p_surv(d, rho, s_ref, 100_000, k=3)
            p_at_1m = _p_surv(d, rho, s_ref, 1_000_000, k=3)
            n_crit = None
            for N in n_grid:
                if _p_surv(d, rho, s_ref, N, k=3) < 0.40:
                    n_crit = N
                    break
            entry["by_rho"][f"{rho:.2f}"] = {
                "P_surv_100k": round(p_at_100k, 4),
                "P_surv_1m": round(p_at_1m, 4),
                "N_crit_lt_0_40": n_crit,
            }
        curve_rows.append(entry)

    # GPU spot-checks at rho=0.85, N=50k
    spot = []
    for d in (128, 384, 768):
        pred = _p_surv(d, 0.85, s_ref, 50_000, k=3)
        emp = _gpu_spotcheck(d, 0.85, s_ref, 50_000, k=3, trials=200)
        spot.append({"d": d, "rho": 0.85, "N": 50_000, "pred": round(pred, 4), "emp_gpu": round(emp, 4), "abs_err": round(abs(pred - emp), 4)})

    max_err = max(x["abs_err"] for x in spot)
    all_ok = bool(max_err < 0.08)
    payload = {
        "round": "183_ext4_dimensionality_scaling",
        "commit": _git_head(),
        "review_commit": "1edf75e",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "s_ref": s_ref,
        "k": 3,
        "curves": curve_rows,
        "gpu_spotchecks": spot,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R183ext4 Dimensionality vs N_critical(rho=0.85, k=3, s=0.65):")
    for r in curve_rows:
        v = r["by_rho"]["0.85"]
        print(f"  d={r['d']:4d}: P(100k)={v['P_surv_100k']:.4f} P(1M)={v['P_surv_1m']:.4f} N_crit={v['N_crit_lt_0_40']}")
    print(f"GPU spot-checks: {spot}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
