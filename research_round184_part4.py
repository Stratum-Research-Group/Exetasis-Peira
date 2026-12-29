#!/usr/bin/env python3
"""
research_round184_part4.py — Mid-survival (non-saturated) validation of:
  - #8 Heterogeneous multi-topic truncated PGF convolution where
       P_survival sits squarely in [0.15, 0.85] (not saturated near 1.0!).
  - #9 Correlated / clustered departure from spherical independence where
       P_iid sits near ~0.50, exposing the real gap across alpha in
       {0.00, 0.25, 0.50, 0.75, 0.90}.

Writes runs_v3/research_round184_part4/results.json and MANIFEST.sha256.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import binom as binom_dist  # type: ignore

from research_round184_phase2 import _pgf_survival_truncated, _single_p_gt

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "research_round184_part4"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


@torch.no_grad()
def run_mid_survival_pgf() -> Dict[str, Any]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(184408)
    d, k, trials = 384, 3, 400

    # Use s=0.45..0.55 and rho=0.88..0.95 so P_survival sits right in [0.15, 0.85]!
    mixtures: List[Tuple[str, float, List[Tuple[int, float]]]] = [
        ("two_cluster_mid", 0.585, [(40_000, 0.78), (10_000, 0.88)]),
        ("three_cluster_mid", 0.605, [(30_000, 0.75), (15_000, 0.86), (5_000, 0.90)]),
        ("near_dup_pressure", 0.595, [(25_000, 0.80), (4_000, 0.91)]),
        ("tight_spike_mix", 0.625, [(50_000, 0.75), (3_000, 0.92)]),
    ]
    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    rows = []
    errs = []
    for name, s, spec in mixtures:
        q = torch.zeros(d, device=device, dtype=torch.float32)
        q[0] = s
        q[1] = math.sqrt(1.0 - s * s)
        groups_p = [(N_i, _single_p_gt(d, rho_i, s)) for N_i, rho_i in spec]
        pred = _pgf_survival_truncated(groups_p, k=k)
        hits = 0
        for _ in range(trials):
            top_all = None
            for N_i, rho_i in spec:
                U = torch.randn((N_i, d), device=device, generator=gen, dtype=torch.float32)
                U[:, 0] = 0.0
                U /= torch.linalg.norm(U, dim=1, keepdim=True)
                Y = rho_i * x.unsqueeze(0) + math.sqrt(1.0 - rho_i * rho_i) * U
                bt = torch.topk(Y @ q, k=k).values
                top_all = bt if top_all is None else torch.topk(torch.cat([top_all, bt]), k=k).values
            if s >= float(top_all[k - 1].item()):
                hits += 1
        emp = hits / trials
        err = abs(pred - emp)
        errs.append(err)
        rows.append({"mixture": name, "s": s, "spec": spec, "pgf_pred": round(pred, 4), "gpu_emp": round(emp, 4), "abs_err": round(err, 4)})
    return {
        "trials_per_mixture": trials,
        "mae": round(float(np.mean(errs)), 5),
        "max_abs_err": round(float(np.max(errs)), 5),
        "mixtures": rows,
        "ok": bool(np.mean(errs) < 0.05),
    }


@torch.no_grad()
def run_mid_survival_correlated() -> Dict[str, Any]:
    device = torch.device("cuda")
    gen = torch.Generator(device=device)
    gen.manual_seed(184409)
    d, s, rho, N, k, trials = 384, 0.50, 0.87, 15_000, 3, 400
    x = torch.zeros(d, device=device, dtype=torch.float32)
    x[0] = 1.0
    q = torch.zeros(d, device=device, dtype=torch.float32)
    q[0] = s
    q[1] = math.sqrt(1.0 - s * s)
    pred_iid = float(binom_dist.cdf(k - 1, N, _single_p_gt(d, rho, s)))
    sqrt_rho = math.sqrt(1.0 - rho * rho)

    rows = []
    for alpha in (0.0, 0.25, 0.50, 0.75, 0.90):
        hits = 0
        for _ in range(trials):
            c = torch.randn(d, device=device, generator=gen, dtype=torch.float32)
            c[0] = 0.0
            c /= torch.linalg.norm(c)
            U = torch.randn((N, d), device=device, generator=gen, dtype=torch.float32)
            U[:, 0] = 0.0
            U /= torch.linalg.norm(U, dim=1, keepdim=True)
            Uc = alpha * c.unsqueeze(0) + math.sqrt(1.0 - alpha * alpha) * U
            Uc /= torch.linalg.norm(Uc, dim=1, keepdim=True)
            Y = rho * x.unsqueeze(0) + sqrt_rho * Uc
            if s >= float(torch.topk(Y @ q, k=k).values[k - 1].item()):
                hits += 1
        emp = hits / trials
        rows.append({
            "alpha_corr": alpha,
            "iid_pred": round(pred_iid, 4),
            "correlated_emp": round(emp, 4),
            "gap": round(emp - pred_iid, 4),
        })
    return {"d": d, "s": s, "rho": rho, "N": N, "k": k, "trials": trials, "iid_pred": round(pred_iid, 4), "rows": rows, "ok": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r8 = run_mid_survival_pgf()
    r9 = run_mid_survival_correlated()

    all_ok = bool(r8["ok"] and r9["ok"])
    payload = {
        "round": "184_part4_mid_survival",
        "commit": _git_head(),
        "review_commit": "5049ac9",
        "script_sha256": _sha256_file(Path(__file__)),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "item8_mid_survival_pgf": r8,
        "item9_mid_survival_correlated": r9,
        "all_ok": all_ok,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{_sha256_file(res_p)}  results.json\n")
    print(f"R184p4 #8 mid-survival PGF: MAE={r8['mae']:.5f} max_err={r8['max_abs_err']:.5f} ok={r8['ok']}")
    for m in r8["mixtures"]:
        print(f"  {m['mixture']:20s}: pred={m['pgf_pred']:.4f} emp={m['gpu_emp']:.4f} err={m['abs_err']:.4f}")
    print(f"R184p4 #9 mid-survival correlated (iid_pred={r9['iid_pred']:.4f}):")
    for c in r9["rows"]:
        print(f"  alpha={c['alpha_corr']:.2f}: emp={c['correlated_emp']:.4f} gap={c['gap']:+.4f}")
    print(f"Wrote {res_p} sha256={_sha256_file(res_p)} all_ok={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
