"""
clutch/cuda_clutch_op.py
=====================
Registers `build/libfused_symplectic_clutch.so` (Blackwell SM 12.0 warp-shuffle
Pade-(2,2) kernel) as a `torch.library.custom_op` with autograd support so it
can be called cleanly inside `IMFNextGenPolytopeLM` and `torch.compile`.
"""

import ctypes
from pathlib import Path
from typing import Optional

import torch

_SO_PATH = Path(__file__).resolve().parent.parent / "build" / "libfused_symplectic_clutch.so"
_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> Optional[ctypes.CDLL]:
    global _LIB
    if _LIB is None and _SO_PATH.exists():
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.launch_fused_symplectic_clutch_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_transposed_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_transposed_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_per_block_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_bwd_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_per_block_bwd_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_per_block_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.launch_fused_symplectic_clutch_per_block_bwd_bf16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        _LIB = lib
    return _LIB


@torch.library.custom_op("clutch::fused_symplectic_clutch", mutates_args=())
def fused_symplectic_clutch_op(z: torch.Tensor, a_mat: torch.Tensor) -> torch.Tensor:
    N, D = z.shape
    lib = _get_lib()
    if lib is not None and z.is_cuda and D <= 32:
        stream = torch.cuda.current_stream(z.device).cuda_stream
        if z.dtype == torch.bfloat16:
            z_c = z.contiguous()
            a_c = a_mat.contiguous().bfloat16()
            out = torch.empty_like(z_c)
            lib.launch_fused_symplectic_clutch_bf16(
                z_c.data_ptr(), a_c.data_ptr(), out.data_ptr(), N, D, stream
            )
            return out
        z_c = z.contiguous().float()
        a_c = a_mat.contiguous().float()
        out = torch.empty_like(z_c)
        lib.launch_fused_symplectic_clutch_f32(
            z_c.data_ptr(), a_c.data_ptr(), out.data_ptr(), N, D, stream
        )
        return out.to(z.dtype)
    az = z @ a_mat.T
    a2z = az @ a_mat.T
    a3z = a2z @ a_mat.T
    return z + 2.0 * (az + a2z + a3z)


@fused_symplectic_clutch_op.register_fake
def _fused_symplectic_clutch_fake(z: torch.Tensor, a_mat: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(z)


def _setup_context(ctx, inputs, output):
    z, a_mat = inputs
    ctx.save_for_backward(z, a_mat)


def _backward(ctx, grad_out: torch.Tensor):
    z, a_mat = ctx.saved_tensors
    g = grad_out.contiguous().float()
    zf = z.contiguous().float()
    af = a_mat.contiguous().float()
    N, D = zf.shape
    lib = _get_lib()
    if lib is not None and z.is_cuda and D <= 32:
        grad_z_f = torch.empty_like(zf)
        grad_a_f = torch.zeros_like(af)
        stream = torch.cuda.current_stream(z.device).cuda_stream
        lib.launch_fused_symplectic_clutch_bwd_f32(
            zf.data_ptr(), g.data_ptr(), af.data_ptr(),
            grad_z_f.data_ptr(), grad_a_f.data_ptr(),
            N, D, stream
        )
        return grad_z_f.to(z.dtype), grad_a_f.to(a_mat.dtype)

    grad_z = fused_symplectic_clutch_op(g, -af).to(z.dtype)
    z1 = zf @ af.T
    z2 = z1 @ af.T
    g1 = g @ af
    g2 = g1 @ af
    grad_a = 2.0 * (
        (g.T @ zf)
        + (g.T @ z1 + g1.T @ zf)
        + (g.T @ z2 + g1.T @ z1 + g2.T @ zf)
    )
    return grad_z, grad_a.to(a_mat.dtype)


fused_symplectic_clutch_op.register_autograd(_backward, setup_context=_setup_context)


@torch.library.custom_op("clutch::fused_symplectic_clutch_transposed", mutates_args=())
def fused_symplectic_clutch_transposed(
    z_blocks: torch.Tensor,
    a_mat: torch.Tensor,
    num_blocks: int,
    b_high: int,
    b_low: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused SM 12.0 Pade-(2,2) step + global (num_blocks, b_dim) transpose write.
    Supports float32 & native bfloat16 on CUDA with full autograd support.
    """
    N_rows, D = z_blocks.shape
    N_batch = N_rows // num_blocks
    lib = _get_lib()
    if lib is not None and z_blocks.is_cuda and D <= 32:
        stream = torch.cuda.current_stream(z_blocks.device).cuda_stream
        if z_blocks.dtype == torch.bfloat16:
            z_c = z_blocks.contiguous()
            a_c = a_mat.contiguous().bfloat16()
            hh_out = torch.empty((N_batch, b_high * num_blocks), device=z_blocks.device, dtype=torch.bfloat16)
            hl_out = torch.empty((N_batch, b_low * num_blocks), device=z_blocks.device, dtype=torch.bfloat16)
            lib.launch_fused_symplectic_clutch_transposed_bf16(
                z_c.data_ptr(), a_c.data_ptr(), hh_out.data_ptr(), hl_out.data_ptr(),
                N_rows, num_blocks, b_high, b_low, stream
            )
            return hh_out, hl_out
        z_c = z_blocks.contiguous().float()
        a_c = a_mat.contiguous().float()
        hh_out = torch.empty((N_batch, b_high * num_blocks), device=z_blocks.device, dtype=torch.float32)
        hl_out = torch.empty((N_batch, b_low * num_blocks), device=z_blocks.device, dtype=torch.float32)
        lib.launch_fused_symplectic_clutch_transposed_f32(
            z_c.data_ptr(), a_c.data_ptr(), hh_out.data_ptr(), hl_out.data_ptr(),
            N_rows, num_blocks, b_high, b_low, stream
        )
        return hh_out.to(z_blocks.dtype), hl_out.to(z_blocks.dtype)

    out = fused_symplectic_clutch_op(z_blocks, a_mat).view(N_batch, num_blocks, D)
    hh_p = out[:, :, :b_high].transpose(1, 2).contiguous().reshape(N_batch, num_blocks * b_high)
    hl_p = out[:, :, b_high:].transpose(1, 2).contiguous().reshape(N_batch, num_blocks * b_low)
    return hh_p, hl_p


@fused_symplectic_clutch_transposed.register_fake
def _fused_symplectic_clutch_transposed_fake(
    z_blocks: torch.Tensor,
    a_mat: torch.Tensor,
    num_blocks: int,
    b_high: int,
    b_low: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N_batch = z_blocks.shape[0] // num_blocks
    return (
        torch.empty((N_batch, b_high * num_blocks), device=z_blocks.device, dtype=z_blocks.dtype),
        torch.empty((N_batch, b_low * num_blocks), device=z_blocks.device, dtype=z_blocks.dtype),
    )


def _setup_transposed_context(ctx, inputs, output):
    z_blocks, a_mat, num_blocks, b_high, b_low = inputs
    ctx.save_for_backward(z_blocks, a_mat)
    ctx.num_blocks = num_blocks
    ctx.b_high = b_high
    ctx.b_low = b_low


def _backward_transposed(ctx, grad_hh: torch.Tensor, grad_hl: torch.Tensor):
    z_blocks, a_mat = ctx.saved_tensors
    nb, bh, bl = ctx.num_blocks, ctx.b_high, ctx.b_low
    N_batch = grad_hh.shape[0]
    g_hh_b = grad_hh.view(N_batch, bh, nb).transpose(1, 2)
    g_hl_b = grad_hl.view(N_batch, bl, nb).transpose(1, 2)
    g = torch.cat([g_hh_b, g_hl_b], dim=-1).reshape(-1, bh + bl).contiguous().float()
    zf = z_blocks.contiguous().float()
    af = a_mat.contiguous().float()
    N_rows, D = zf.shape
    lib = _get_lib()
    if lib is not None and z_blocks.is_cuda and D <= 32:
        grad_z_f = torch.empty_like(zf)
        grad_a_f = torch.zeros_like(af)
        stream = torch.cuda.current_stream(z_blocks.device).cuda_stream
        lib.launch_fused_symplectic_clutch_bwd_f32(
            zf.data_ptr(), g.data_ptr(), af.data_ptr(),
            grad_z_f.data_ptr(), grad_a_f.data_ptr(),
            N_rows, D, stream
        )
        return grad_z_f.to(z_blocks.dtype), grad_a_f.to(a_mat.dtype), None, None, None

    grad_z = fused_symplectic_clutch_op(g, -af).to(z_blocks.dtype)
    z1 = zf @ af.T
    z2 = z1 @ af.T
    g1 = g @ af
    g2 = g1 @ af
    grad_a = 2.0 * (
        (g.T @ zf)
        + (g.T @ z1 + g1.T @ zf)
        + (g.T @ z2 + g1.T @ z1 + g2.T @ zf)
    )
    return grad_z, grad_a.to(a_mat.dtype), None, None, None


fused_symplectic_clutch_transposed.register_autograd(
    _backward_transposed, setup_context=_setup_transposed_context
)


@torch.library.custom_op("clutch::fused_symplectic_clutch_per_block", mutates_args=())
def fused_symplectic_clutch_per_block(
    z_blocks: torch.Tensor,
    a_blocks: torch.Tensor,
    num_blocks: int,
    b_high: int,
    b_low: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-block distinct skew generators: a_blocks has shape (num_blocks, D, D).
    Uses SM 12.0 CUDA kernel for both forward and backward; falls back to bmm on CPU.
    """
    N_rows, D = z_blocks.shape
    N_batch = N_rows // num_blocks
    lib = _get_lib()
    if lib is not None and z_blocks.is_cuda and D <= 32:
        stream = torch.cuda.current_stream(z_blocks.device).cuda_stream
        if z_blocks.dtype == torch.bfloat16:
            z_c = z_blocks.contiguous()
            a_c = a_blocks.contiguous().bfloat16()
            hh_out = torch.empty((N_batch, b_high * num_blocks), device=z_blocks.device, dtype=torch.bfloat16)
            hl_out = torch.empty((N_batch, b_low * num_blocks), device=z_blocks.device, dtype=torch.bfloat16)
            lib.launch_fused_symplectic_clutch_per_block_bf16(
                z_c.data_ptr(), a_c.data_ptr(), hh_out.data_ptr(), hl_out.data_ptr(),
                N_rows, num_blocks, b_high, b_low, stream
            )
            return hh_out, hl_out
        z_c = z_blocks.contiguous().float()
        a_c = a_blocks.contiguous().float()
        hh_out = torch.empty((N_batch, b_high * num_blocks), device=z_blocks.device, dtype=torch.float32)
        hl_out = torch.empty((N_batch, b_low * num_blocks), device=z_blocks.device, dtype=torch.float32)
        lib.launch_fused_symplectic_clutch_per_block_f32(
            z_c.data_ptr(), a_c.data_ptr(), hh_out.data_ptr(), hl_out.data_ptr(),
            N_rows, num_blocks, b_high, b_low, stream
        )
        return hh_out.to(z_blocks.dtype), hl_out.to(z_blocks.dtype)

    zb = z_blocks.view(N_batch, num_blocks, D).permute(1, 0, 2)
    at = a_blocks.transpose(-1, -2)
    az = torch.bmm(zb, at)
    a2z = torch.bmm(az, at)
    a3z = torch.bmm(a2z, at)
    out = (zb + 2.0 * (az + a2z + a3z)).permute(1, 0, 2)
    hh_p = out[:, :, :b_high].transpose(1, 2).contiguous().reshape(N_batch, num_blocks * b_high)
    hl_p = out[:, :, b_high:].transpose(1, 2).contiguous().reshape(N_batch, num_blocks * b_low)
    return hh_p, hl_p


@fused_symplectic_clutch_per_block.register_fake
def _fused_symplectic_clutch_per_block_fake(
    z_blocks: torch.Tensor,
    a_blocks: torch.Tensor,
    num_blocks: int,
    b_high: int,
    b_low: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N_batch = z_blocks.shape[0] // num_blocks
    return (
        torch.empty((N_batch, b_high * num_blocks), device=z_blocks.device, dtype=z_blocks.dtype),
        torch.empty((N_batch, b_low * num_blocks), device=z_blocks.device, dtype=z_blocks.dtype),
    )


def _setup_per_block_context(ctx, inputs, output):
    z_blocks, a_blocks, num_blocks, b_high, b_low = inputs
    ctx.save_for_backward(z_blocks, a_blocks)
    ctx.num_blocks = num_blocks
    ctx.b_high = b_high
    ctx.b_low = b_low


def _backward_per_block(ctx, grad_hh: torch.Tensor, grad_hl: torch.Tensor):
    z_blocks, a_blocks = ctx.saved_tensors
    nb, bh, bl = ctx.num_blocks, ctx.b_high, ctx.b_low
    D = bh + bl
    N_batch = grad_hh.shape[0]
    N_rows = z_blocks.shape[0]
    lib = _get_lib()
    if lib is not None and z_blocks.is_cuda and D <= 32 and z_blocks.dtype == torch.bfloat16:
        z_c = z_blocks.contiguous()
        ghh_c = grad_hh.contiguous().bfloat16()
        ghl_c = grad_hl.contiguous().bfloat16()
        af = a_blocks.contiguous().float()
        grad_z_bf16 = torch.empty_like(z_c)
        grad_a_f = torch.zeros_like(af)
        stream = torch.cuda.current_stream(z_blocks.device).cuda_stream
        lib.launch_fused_symplectic_clutch_per_block_bwd_bf16(
            z_c.data_ptr(), ghh_c.data_ptr(), ghl_c.data_ptr(), af.data_ptr(),
            grad_z_bf16.data_ptr(), grad_a_f.data_ptr(),
            N_rows, nb, bh, bl, stream
        )
        return grad_z_bf16, grad_a_f.to(a_blocks.dtype), None, None, None

    g_hh_b = grad_hh.view(N_batch, bh, nb).transpose(1, 2)
    g_hl_b = grad_hl.view(N_batch, bl, nb).transpose(1, 2)
    g = torch.cat([g_hh_b, g_hl_b], dim=-1).reshape(-1, D).contiguous().float()
    zf = z_blocks.contiguous().float()
    af = a_blocks.contiguous().float()
    if lib is not None and z_blocks.is_cuda and D <= 32:
        grad_z_f = torch.empty_like(zf)
        grad_a_f = torch.zeros_like(af)
        stream = torch.cuda.current_stream(z_blocks.device).cuda_stream
        lib.launch_fused_symplectic_clutch_per_block_bwd_f32(
            zf.data_ptr(), g.data_ptr(), af.data_ptr(),
            grad_z_f.data_ptr(), grad_a_f.data_ptr(),
            N_rows, nb, D, stream
        )
        return grad_z_f.to(z_blocks.dtype), grad_a_f.to(a_blocks.dtype), None, None, None

    zb = zf.view(N_batch, nb, D).permute(1, 0, 2)
    gb = g.view(N_batch, nb, D).permute(1, 0, 2)
    at = af.transpose(-1, -2)
    z1 = torch.bmm(zb, at)
    z2 = torch.bmm(z1, at)
    g1 = torch.bmm(gb, af)
    g2 = torch.bmm(g1, af)
    g3 = torch.bmm(g2, af)
    grad_z = (gb + 2.0 * (g1 + g2 + g3)).permute(1, 0, 2).reshape(N_rows, D)
    grad_a = 2.0 * (
        torch.bmm(gb.transpose(-1, -2), zb + z1 + z2)
        + torch.bmm(g1.transpose(-1, -2), zb + z1)
        + torch.bmm(g2.transpose(-1, -2), zb)
    )
    return grad_z.to(z_blocks.dtype), grad_a.to(a_blocks.dtype), None, None, None


fused_symplectic_clutch_per_block.register_autograd(
    _backward_per_block, setup_context=_setup_per_block_context
)

# Re-export the exact float64 batched Cayley solve (D <= 32, partial pivoting)
from clutch.cuda_cayley_solve_d import (  # noqa: E402, F401
    SOLVE_BATCHED_PATH,
    factor_cayley_a,
    fused_cayley_solve_batched,
    fused_cayley_solve_batched_torch_fallback,
)
