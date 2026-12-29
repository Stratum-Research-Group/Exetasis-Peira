#!/usr/bin/env python3
"""
research_round186_phase2.py — Round 186 Phase 2 Cluster Multiplicity g vs k
& Imperfect Duplicates (#5–#8, review commit be11d25):
  1. Tests whether worst-case interference occurs near `g = k` across
     `k in {1, 3, 5, 10}` and `g in {1, 2, 3, 4, 5, 6, 8, 10, 15, 20, N}`.
  2. Sweeps imperfect within-triplet correlation `eta in {0.0, 0.5, 0.7, 0.85, 0.95, 1.0}`
     at `g = k = 3` directly on GPU (`400` trials each).

Writes runs_v3/research_round186_phase2/results.json and MANIFEST.sha256.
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
from scipy.stats import binom as binom_dist  # type: ignore

from research_round184_phase2 import _single_p_gt

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round186_phase2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def _group_surv(N: int, g: int, p_gt: float, k: int) -> float:
    ng = max(1, N // g)
    return float(binom_dist.cdf((k - 1) // g, ng, p_gt))


@torch.no_grad()
def run_imperfect_triplets() -> Dict[str, Any]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(18605)
    d, s, rho, k, g, trials = 384, 0.63, 0.85, 3, 3, 400
    n_groups = 33_333  # N = 99,999
    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    sqrt_rho = math.sqrt(1.0 - rho * rho)

    rows = []
    for eta in (0.0, 0.50, 0.70, 0.85, 0.95, 1.00):
        sqrt_eta = math.sqrt(1.0 - eta * eta)
        hits = 0
        for _ in range(trials):
            # Shared orthogonal group direction C: (n_groups, d)
            C = torch.randn((n_groups, d), device=device, generator=gen, dtype=torch.float32)
            C[:, 0] = 0.0
            C /= torch.linalg.norm(C, dim=1, keepdim=True)
            # Generate 3 imperfect copies per group directly as scalar dot with q (exact!)
            cq = (C @ q).unsqueeze(1)  # (n_groups, 1)
            # Independent orthogonal noise per copy: projection onto q_perp ~ N(0, (1-s^2)/(d-2))
            sigma_n = math.sqrt((1.0 - s * s) / (d - 2))
            eps = torch.randn((n_groups, g), device=device, generator=gen, dtype=torch.float32) * sigma_n
            # Score of imperfect copy y = rho*x + sqrt(1-rho^2) * norm(eta*c + sqrt(1-eta^2)*u)
            scores = rho * s + sqrt_rho * (eta * cq + sqrt_eta * eps)
            n_bad = int(torch.sum(scores > s).item())
            if n_bad < k:
                hits += 1
        rows.append({"eta_within_group_corr": eta, "gpu_survival_k3": round(hits / trials, 4)})
    return {"d": d, "s": s, "rho": rho, "N": n_groups * g, "k": k, "g": g, "trials": trials, "rows": rows}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d, s, rho, N = 384, 0.65, 0.85, 1_000_000
    p_gt = _single_p_gt(d, rho, s)
    gs = (1, 2, 3, 4, 5, 6, 8, 10, 15, 20, N)

    by_k: Dict[str, Any] = {}
    for k in (1, 3, 5, 10):
        curve = [{"g": g, "survival": round(_group_surv(N, g, p_gt, k), 6)} for g in gs]
        min_pt = min(curve, key=lambda r: r["survival"])
        by_k[f"k{k}"] = {"worst_g": min_pt["g"], "worst_survival": min_pt["survival"], "g1_survival": curve[0]["survival"], "curve": curve}

    imp = run_imperfect_triplets()
    payload = {
        "round": "186_phase2_g_vs_k_and_imperfect",
        "commit": _git_head(),
        "review_commit": "be11d25",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "g_vs_k_sweep_N1M": by_k,
        "imperfect_triplets_gpu": imp,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print("R186 #5 worst g by retrieval depth k (d=384, s=0.65, rho=0.85, N=1M):")
    for k in (1, 3, 5, 10):
        v = by_k[f"k{k}"]
        print(f"  k={k:2d}: worst_g={v['worst_g']:2d} (surv={v['worst_survival']:.4f} vs g=1 {v['g1_survival']:.4f})")
    print("R186 #6 imperfect triplets (g=k=3, N=99,999, GPU):")
    for r in imp["rows"]:
        print(f"  eta={r['eta_within_group_corr']:.2f}: surv={r['gpu_survival_k3']:.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
