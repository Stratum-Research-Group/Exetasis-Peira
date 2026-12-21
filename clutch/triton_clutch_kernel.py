"""
clutch/triton_clutch_kernel.py
===========================
Fused Triton 3.9 kernel for computing per-token cosine similarity gates and
applying pre-solved Cayley orthogonal rotations on CUDA (SM 12.0), with a
pure-PyTorch fallback on CPU.
"""

from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _fused_cosine_gate_kernel(
        p_ptr,      # [N, D_LOW]
        hl_ptr,     # [N, D_LOW]
        out_ptr,    # [N]
        gamma,      # float32 scalar
        inv_tau,    # float32 scalar
        N,
        D_LOW: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_LOW
        base = row * D_LOW + offs
        p_val = tl.load(p_ptr + base, mask=mask, other=0.0).to(tl.float32)
        hl_val = tl.load(hl_ptr + base, mask=mask, other=0.0).to(tl.float32)

        dot = tl.sum(p_val * hl_val, axis=0)
        np_sq = tl.sum(p_val * p_val, axis=0)
        nh_sq = tl.sum(hl_val * hl_val, axis=0)
        cos_sim = dot / (tl.sqrt(np_sq * nh_sq) + 1e-12)
        logit = (cos_sim - gamma) * inv_tau
        gate = 1.0 / (1.0 + tl.exp(-logit))
        tl.store(out_ptr + row, gate)


def fused_cosine_gate(
    p_hh: torch.Tensor,
    h_low: torch.Tensor,
    gamma: float,
    tau: float,
) -> torch.Tensor:
    """
    Computes per-token sigmoid((cos_sim(p_hh, h_low) - gamma) / tau).
    Uses fused Triton 3.9 kernel on CUDA when inputs are contiguous float32/bfloat16/float16
    and no autograd graph is required; otherwise falls back to PyTorch.
    """
    if (
        _HAS_TRITON
        and p_hh.is_cuda
        and not (p_hh.requires_grad or h_low.requires_grad)
        and p_hh.ndim == 2
        and p_hh.shape == h_low.shape
    ):
        N, D_LOW = p_hh.shape
        if D_LOW <= 1024:
            p_c = p_hh.contiguous()
            hl_c = h_low.contiguous()
            out = torch.empty((N,), device=p_hh.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(D_LOW)
            _fused_cosine_gate_kernel[(N,)](
                p_c, hl_c, out, float(gamma), float(1.0 / tau), N, D_LOW=D_LOW, BLOCK_D=block_d
            )
            return out

    cos_sim = torch.nn.functional.cosine_similarity(p_hh, h_low, dim=-1)
    return torch.sigmoid((cos_sim - gamma) / tau)


if _HAS_TRITON:
    @triton.jit
    def _fused_pade2_step_kernel(
        z_ptr,      # [N, D]
        a_ptr,      # [D, D] (row-major A = 0.5 * dt * Omega)
        out_ptr,    # [N, D]
        N,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        z_vec = tl.load(z_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)

        # Compute az = A @ z, a2z = A @ az, a3z = A @ a2z in registers/L1
        az = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in range(0, D):
            zk = tl.load(z_ptr + row * D + k).to(tl.float32)
            a_col = tl.load(a_ptr + offs * D + k, mask=mask, other=0.0).to(tl.float32)
            az += a_col * zk

        a2z = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in range(0, D):
            # Gather az[k] via mask sum
            k_mask = offs == k
            azk = tl.sum(tl.where(k_mask, az, 0.0), axis=0)
            a_col = tl.load(a_ptr + offs * D + k, mask=mask, other=0.0).to(tl.float32)
            a2z += a_col * azk

        a3z = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for k in range(0, D):
            k_mask = offs == k
            a2zk = tl.sum(tl.where(k_mask, a2z, 0.0), axis=0)
            a_col = tl.load(a_ptr + offs * D + k, mask=mask, other=0.0).to(tl.float32)
            a3z += a_col * a2zk

        out_vec = z_vec + 2.0 * (az + a2z + a3z)
        tl.store(out_ptr + row * D + offs, out_vec, mask=mask)


class _FusedPade2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z: torch.Tensor, a_mat: torch.Tensor) -> torch.Tensor:
        N, D = z.shape
        z_c = z.contiguous()
        a_c = a_mat.contiguous()
        out = torch.empty_like(z_c, dtype=torch.float32)
        block_d = triton.next_power_of_2(D)
        _fused_pade2_step_kernel[(N,)](z_c, a_c, out, N, D=D, BLOCK_D=block_d)
        ctx.save_for_backward(z_c, a_c)
        return out.to(z.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        z_c, a_c = ctx.saved_tensors
        g = grad_out.contiguous().float()
        zf = z_c.float()
        af = a_c.float()
        N, D = zf.shape
        block_d = triton.next_power_of_2(D)

        # Adjoint of P(A) is P(A^T) = P(-A) for skew-symmetric A
        grad_z = torch.empty_like(zf)
        _fused_pade2_step_kernel[(N,)](g, (-af).contiguous(), grad_z, N, D=D, BLOCK_D=block_d)

        z1 = zf @ af.T
        z2 = z1 @ af.T
        g1 = g @ af
        g2 = g1 @ af
        grad_a = 2.0 * (
            (g.T @ zf)
            + (g.T @ z1 + g1.T @ zf)
            + (g.T @ z2 + g1.T @ z1 + g2.T @ zf)
        )
        return grad_z.to(grad_out.dtype), grad_a.to(a_c.dtype)


def fused_pade2_step(z: torch.Tensor, a_mat: torch.Tensor) -> torch.Tensor:
    """
    Fused Pade-(2,2) Cayley step: z + 2*(A z + A^2 z + A^3 z).
    Dispatches to:
      1) Blackwell SM 12.0 warp-shuffle CUDA `.so` custom_op when CUDA & D <= 32
      2) Fused Triton 3.9 kernel (with custom autograd backward) when CUDA & 32 < D <= 128
      3) PyTorch matmuls on CPU or D > 128.
    """
    if z.is_cuda and z.ndim == 2 and a_mat.ndim == 2 and z.shape[1] == a_mat.shape[0] == a_mat.shape[1]:
        D = z.shape[1]
        if D <= 32:
            from clutch.cuda_clutch_op import fused_symplectic_clutch_op
            return fused_symplectic_clutch_op(z, a_mat)
        if _HAS_TRITON and D <= 128:
            return _FusedPade2Function.apply(z, a_mat)

    az = z @ a_mat.T
    a2z = az @ a_mat.T
    a3z = a2z @ a_mat.T
    return z + 2.0 * (az + a2z + a3z)
