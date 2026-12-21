"""
cuda_cayley_solve_d.py — Exact float64 batched Cayley solve for D <= 32.

Implements the contract specified in imf-cayley-d12-float64-spec.txt:
    fused_cayley_solve_batched(z, omega, dt) -> Tensor

Uses the compiled CUDA kernel build/libfused_cayley_solve_d.so (LU with partial
pivoting, factor once, substitute per row in float64). Falls back to PyTorch
float64 LU on CPU or if the .so cannot be loaded. Exposes SOLVE_BATCHED_PATH
("cuda" | "torch-fallback") so tests can assert the active path.
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional, Tuple

import torch

_SO_PATH = Path(__file__).resolve().parent.parent / "build" / "libfused_cayley_solve_d.so"
_LIB: Optional[ctypes.CDLL] = None
SOLVE_BATCHED_PATH: str = "torch-fallback"


def _load_lib() -> Optional[ctypes.CDLL]:
    global _LIB, SOLVE_BATCHED_PATH
    if _LIB is None and _SO_PATH.is_file() and torch.cuda.is_available():
        try:
            lib = ctypes.CDLL(str(_SO_PATH))
            lib.fused_cayley_solve_d_factor.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.fused_cayley_solve_d_factor.restype = ctypes.c_int
            lib.fused_cayley_solve_d_apply.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            lib.fused_cayley_solve_d_apply.restype = ctypes.c_int
            _LIB = lib
            SOLVE_BATCHED_PATH = "cuda"
        except Exception:  # noqa: BLE001
            _LIB = None
            SOLVE_BATCHED_PATH = "torch-fallback"
    return _LIB


# Initialize on import so SOLVE_BATCHED_PATH is accurate immediately
_load_lib()


def _validate_inputs(z: torch.Tensor, omega: torch.Tensor, dt) -> Tuple[int, int, float]:
    if z.dtype != torch.float64 or omega.dtype != torch.float64:
        raise TypeError(
            f"fused_cayley_solve_batched requires float64 inputs, got z={z.dtype}, omega={omega.dtype}"
        )
    if z.ndim != 2 or omega.ndim != 2:
        raise ValueError(f"Expected 2D tensors, got z={tuple(z.shape)}, omega={tuple(omega.shape)}")
    B, D = z.shape
    if omega.shape != (D, D):
        raise ValueError(f"Shape mismatch: z={tuple(z.shape)}, omega={tuple(omega.shape)}")
    if D < 1 or D > 32:
        raise ValueError(f"D must be in [1, 32], got D={D}")
    if B < 1:
        raise ValueError(f"B must be >= 1, got B={B}")
    if z.device != omega.device:
        raise ValueError(f"Device mismatch: z={z.device}, omega={omega.device}")
    if isinstance(dt, torch.Tensor):
        if dt.ndim != 0 or dt.dtype != torch.float64:
            raise TypeError(f"dt tensor must be 0-dim float64, got shape={tuple(dt.shape)}, dtype={dt.dtype}")
        dt_val = float(dt.item())
    else:
        dt_val = float(dt)
    return B, D, dt_val


def factor_cayley_a(omega: torch.Tensor, dt: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factor A = I - (dt/2) * omega using the CUDA kernel; returns (LU, piv, Bm)."""
    D = omega.shape[0]
    eye = torch.eye(D, device=omega.device, dtype=torch.float64)
    A = (eye - 0.5 * dt * omega).contiguous()
    Bm = (eye + 0.5 * dt * omega).contiguous()
    lib = _load_lib()
    if lib is None or not omega.is_cuda:
        raise RuntimeError("CUDA library unavailable for factor_cayley_a")
    LU = torch.empty_like(A)
    piv = torch.empty((D,), device=omega.device, dtype=torch.int32)
    singular_flag = torch.zeros((1,), device=omega.device, dtype=torch.int32)
    stream = torch.cuda.current_stream(omega.device).cuda_stream
    rc = lib.fused_cayley_solve_d_factor(
        A.data_ptr(), D, LU.data_ptr(), piv.data_ptr(), singular_flag.data_ptr(), stream
    )
    if rc != 0:
        raise RuntimeError(f"fused_cayley_solve_d_factor failed with cudaError={rc}")
    if int(singular_flag.item()) != 0:
        raise ValueError("singular matrix in fused_cayley_solve_d_factor (zero pivot encountered)")
    return LU, piv, Bm


def fused_cayley_solve_batched_torch_fallback(
    z: torch.Tensor,
    omega: torch.Tensor,
    dt,
) -> torch.Tensor:
    """Explicit torch float64 LU fallback (used on CPU or for T7 parity)."""
    _B, D, dt_val = _validate_inputs(z, omega, dt)
    eye = torch.eye(D, device=z.device, dtype=torch.float64)
    A = eye - 0.5 * dt_val * omega
    Bm = eye + 0.5 * dt_val * omega
    rhs = Bm @ z.T
    lu, pivots = torch.linalg.lu_factor(A)
    return torch.linalg.lu_solve(lu, pivots, rhs).T.contiguous()


def fused_cayley_solve_batched(
    z: torch.Tensor,
    omega: torch.Tensor,
    dt,
) -> torch.Tensor:
    """Compute out[i] = (I - dt/2*omega)^-1 (I + dt/2*omega) z[i] in exact float64."""
    B, D, dt_val = _validate_inputs(z, omega, dt)
    lib = _load_lib()
    if lib is not None and z.is_cuda:
        z_c = z.contiguous()
        LU, piv, Bm = factor_cayley_a(omega, dt_val)
        out = torch.empty((B, D), device=z.device, dtype=torch.float64)
        stream = torch.cuda.current_stream(z.device).cuda_stream
        rc = lib.fused_cayley_solve_d_apply(
            z_c.data_ptr(), Bm.data_ptr(), LU.data_ptr(), piv.data_ptr(),
            B, D, out.data_ptr(), stream,
        )
        if rc != 0:
            raise RuntimeError(f"fused_cayley_solve_d_apply failed with cudaError={rc}")
        return out
    return fused_cayley_solve_batched_torch_fallback(z, omega, dt_val)
