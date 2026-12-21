"""
cuda_cayley_ref.py — Reference GPU batched Cayley solve.

Implements the exact contract named in protocol v2/v3 for Arm A4:
    fused_cayley_solve_batched(z, omega, dt)

One LU factorization per step (torch.linalg.lu_factor), applied to the full batch
of right-hand sides via torch.linalg.lu_solve on CUDA (float64).

Note: This is a standalone PyTorch LU reference implementation in this repo;
the compiled SM 12.0 CUDA kernel lives in csrc/fused_cayley_solve_d.cu and
clutch/cuda_cayley_solve_d.py.
"""
from __future__ import annotations

import torch


def fused_cayley_solve_batched(
    z: torch.Tensor,
    omega: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Compute z_next = (I - dt/2 * omega)^-1 (I + dt/2 * omega) z^T for a batch z.

    Args:
        z: shape (B, D) state batch
        omega: shape (D, D) skew-symmetric generator
        dt: scalar step size

    Returns:
        z_next: shape (B, D)
    """
    if z.ndim != 2 or omega.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got z={z.shape}, omega={omega.shape}")
    if z.shape[1] != omega.shape[0] or omega.shape[0] != omega.shape[1]:
        raise ValueError(f"Shape mismatch: z={z.shape}, omega={omega.shape}")
    d = omega.shape[0]
    eye = torch.eye(d, device=z.device, dtype=z.dtype)
    lhs = eye - 0.5 * dt * omega
    rhs_mat = eye + 0.5 * dt * omega
    # rhs has shape (D, B) so one LU solve handles the entire batch
    rhs = rhs_mat @ z.T
    lu, pivots = torch.linalg.lu_factor(lhs)
    out = torch.linalg.lu_solve(lu, pivots, rhs)
    return out.T.contiguous()
