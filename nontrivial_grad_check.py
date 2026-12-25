#!/usr/bin/env python3
"""
nontrivial_grad_check.py — Tests gradient preservation under NON-TRIVIAL losses
(NOT squared norm ||z_L||^2, whose gradient is identically 2*z_0 for any
norm-preserving map regardless of tangent-space distortion).

Measures for SymplecticCayleyClutch (per_token_gate=True), DissipativeClutch,
and tanh-RNN at depths L in {64, 128, 256}:
  1. Directional probe loss: L = v^T z_L (random unit v, 8 trials)
  2. Readout MSE task loss:  L = MSE(W z_L, y_target)
  3. Full end-to-end Jacobian J_L = d(z_L)/d(z_0) singular value spectrum
     (sv_min, sv_max, cond = sv_max / sv_min)

Writes results to runs_v3/nontrivial_grad_check/results.json.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

from clutch.symplectic_clutch import DissipativeClutch, SymplecticCayleyClutch

REPO_ROOT = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "runs_v3" / "nontrivial_grad_check"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()


def _eval_model(kind: str, L: int, d_h: int = 8, d_l: int = 4) -> Dict[str, Any]:
    D = d_h + d_l
    torch.manual_seed(11)
    if kind == "symplectic_clutch_adaptive":
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.1, dt_max=0.25, tau=0.25, per_token_gate=True).double()
        cell.eval()
    elif kind == "symplectic_clutch_controlled":
        cell = SymplecticCayleyClutch(d_h, d_l, dt=0.05, dt_max=0.25, tau=2.0, per_token_gate=True).double()
        cell.eval()
    elif kind == "dissipative_clutch":
        cell = DissipativeClutch(d_h, d_l, dt=0.1, gamma_c=1.5).double()
        cell.eval()
    else:
        cell = None
        w_rnn = torch.randn(D, D, dtype=torch.float64) * (1.2 / math.sqrt(D))

    def forward_L(z0: torch.Tensor) -> torch.Tensor:
        if cell is not None:
            h = z0[:d_h].unsqueeze(0)
            l = z0[d_h:].unsqueeze(0)
            for _ in range(L):
                h, l, _ = cell(h, l)
            return torch.cat([h[0], l[0]], dim=0)
        z = z0
        for _ in range(L):
            z = torch.tanh(z @ w_rnn.T)
        return z

    rng = torch.Generator().manual_seed(2026)
    z0_base = torch.randn(D, dtype=torch.float64, generator=rng)
    W_probe = torch.randn(4, D, dtype=torch.float64, generator=rng) / math.sqrt(D)
    y_target = torch.randn(4, dtype=torch.float64, generator=rng)

    # 1. Full L-step Jacobian singular values
    J_L = torch.autograd.functional.jacobian(forward_L, z0_base).detach().numpy()
    sv = np.linalg.svd(J_L, compute_uv=False)

    # 2. Random unit directional probe loss: L = v^T z_L (v orthogonal to z_L)
    zL_det = forward_L(z0_base).detach()
    probe_norms = []
    for _ in range(8):
        v = torch.randn(D, dtype=torch.float64, generator=rng)
        v = v - (torch.dot(v, zL_det) / (torch.dot(zL_det, zL_det) + 1e-12)) * zL_det
        v = v / (torch.norm(v) + 1e-12)
        z0 = z0_base.clone().requires_grad_(True)
        loss = torch.dot(v, forward_L(z0))
        loss.backward()
        probe_norms.append(float(z0.grad.norm().item()))

    # 3. Readout MSE task loss: L = MSE(W z_L, y_target)
    z0_m = z0_base.clone().requires_grad_(True)
    pred = W_probe @ forward_L(z0_m)
    loss_m = F.mse_loss(pred, y_target)
    loss_m.backward()
    mse_grad_norm = float(z0_m.grad.norm().item())

    # Also record baseline (L=0) MSE gradient norm for ratio
    z0_0 = z0_base.clone().requires_grad_(True)
    loss_0 = F.mse_loss(W_probe @ z0_0, y_target)
    loss_0.backward()
    mse_grad_0 = float(z0_0.grad.norm().item())

    return {
        "sv_min": float(sv[-1]),
        "sv_max": float(sv[0]),
        "sv_cond": float(sv[0] / max(sv[-1], 1e-30)),
        "linear_probe_grad_min": float(min(probe_norms)),
        "linear_probe_grad_mean": float(np.mean(probe_norms)),
        "linear_probe_grad_max": float(max(probe_norms)),
        "mse_grad_norm": mse_grad_norm,
        "mse_grad_ratio_vs_L0": float(mse_grad_norm / max(mse_grad_0, 1e-30)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = [
        "symplectic_clutch_adaptive",
        "symplectic_clutch_controlled",
        "dissipative_clutch",
        "tanh_rnn",
    ]
    results: Dict[str, Any] = {}
    for L in (64, 128, 256):
        print(f"\n=== Depth L = {L} ===", flush=True)
        results[f"L={L}"] = {}
        for m in models:
            r = _eval_model(m, L)
            results[f"L={L}"][m] = r
            print(
                f"  {m:28s} | sv=[{r['sv_min']:.3e}, {r['sv_max']:.3e}] cond={r['sv_cond']:.3e} | "
                f"probe_grad={r['linear_probe_grad_mean']:.3e} | mse_ratio={r['mse_grad_ratio_vs_L0']:.3e}",
                flush=True,
            )

    payload = {
        "protocol": "exetasis-peira-nontrivial-gradient-check",
        "commit": _git_head(),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "results": results,
    }
    res_p = OUT_DIR / "results.json"
    res_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    res_sha = _sha256(res_p)
    (OUT_DIR / "MANIFEST.sha256").write_text(f"{res_sha}  results.json\n", encoding="utf-8")
    print(f"\nresults.json sha256: {res_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
