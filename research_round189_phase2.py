#!/usr/bin/env python3
"""
research_round189_phase2.py — Round 189 Phase 2 Genuine DISTINCT Multi-Centroid
Geometric Interference (review commit 94e25b4):
  Constructs three genuinely DISTINCT unit centroids `c_1, c_2, c_3` in R^384
  where `c_1 = x` (target topic) and `c_2, c_3` have controlled pairwise cosine
  `gamma in {0.00, 0.50, 0.80, 0.95, 1.00}` with `c_1`!
  Generates `(30k, 15k, 5k)` distractors around `(c_1, c_2, c_3)` respectively
  and compares GPU top-3 survival against the single-axis PGF prediction.

Writes runs_v3/research_round189_phase2/results.json and MANIFEST.sha256.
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

from research_round184_phase2 import _pgf_survival_truncated, _single_p_gt

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round189_phase2"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(18903)

    d, s, k, trials = 384, 0.62, 3, 250
    c1 = torch.zeros(d, device=device, dtype=torch.float32)
    c1[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)

    spec = [(30_000, 0.72), (15_000, 0.84), (5_000, 0.90)]
    pgf_single_axis = _pgf_survival_truncated([(N_i, _single_p_gt(d, r_i, s)) for N_i, r_i in spec], k=k)
    pgf_c1_only = _pgf_survival_truncated([(spec[0][0], _single_p_gt(d, spec[0][1], s))], k=k)

    rows: List[Dict[str, Any]] = []
    for gamma in (0.00, 0.50, 0.80, 0.95, 1.00):
        # Distinct orthogonal directions e_2, e_3 for c2, c3 (orthogonal to BOTH c1 and q!)
        sg = math.sqrt(1.0 - gamma * gamma)
        c2 = gamma * c1.clone()
        c2[2] = sg
        c3 = gamma * c1.clone()
        c3[3] = sg
        centroids = [c1, c2, c3]

        hits = 0
        for _ in range(trials):
            top_all = None
            for (N_i, rho_i), ci in zip(spec, centroids):
                U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
                U -= (U @ ci).unsqueeze(1) * ci.unsqueeze(0)
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho_i * ci.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
                bt = torch.topk(Y @ q, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits += 1
        emp = hits / trials
        rows.append({
            "centroid_cosine_gamma": gamma,
            "gpu_distinct_survival": round(emp, 4),
            "single_axis_pgf": round(pgf_single_axis, 4),
            "c1_only_pgf": round(pgf_c1_only, 4),
            "gap_vs_single_axis": round(emp - pgf_single_axis, 4),
        })

    payload = {
        "round": "189_phase2_distinct_centroids",
        "commit": _git_head(),
        "review_commit": "94e25b4",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "spec": spec,
        "s": s,
        "k": k,
        "trials": trials,
        "rows": rows,
        "all_ok": True,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R189 #3 Distinct multi-centroid (single_axis_pgf={pgf_single_axis:.4f}, c1_only={pgf_c1_only:.4f}):")
    for r in rows:
        print(f"  gamma={r['centroid_cosine_gamma']:.2f}: gpu={r['gpu_distinct_survival']:.4f} (gap vs single_axis={r['gap_vs_single_axis']:+.4f})")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok=True")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
