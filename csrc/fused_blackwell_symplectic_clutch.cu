/*
 * csrc/fused_blackwell_symplectic_clutch.cu
 * =========================================
 * Warp-shuffle Blackwell SM 12.0 CUDA kernel for the Pade-(2,2) symplectic
 * Cayley clutch step: out = z + 2 * (A z + A^2 z + A^3 z) for D <= 32.
 * Each 32-thread warp processes one state vector row entirely in registers
 * using `__shfl_sync` without shared-memory bank conflicts or cuSOLVER calls.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

extern "C" __global__ void fused_blackwell_symplectic_clutch_f32(
    const float* __restrict__ z_in,   // [N, D]
    const float* __restrict__ a_mat,  // [D, D] row-major A = 0.5 * dt * Omega
    float* __restrict__ z_out,        // [N, D]
    int N,
    int D
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;  // 0..31
    if (row >= N) return;

    float z_val = (lane < D) ? z_in[row * D + lane] : 0.0f;

    float az = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z_val, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        az += a_lk * zk;
    }

    float a2z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float azk = __shfl_sync(0xffffffff, az, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        a2z += a_lk * azk;
    }

    float a3z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float a2zk = __shfl_sync(0xffffffff, a2z, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        a3z += a_lk * a2zk;
    }

    if (lane < D) {
        z_out[row * D + lane] = z_val + 2.0f * (az + a2z + a3z);
    }
}

extern "C" void launch_fused_symplectic_clutch_f32(
    const float* z_in,
    const float* a_mat,
    float* z_out,
    int N,
    int D,
    cudaStream_t stream
) {
    if (D > 32 || N <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    fused_blackwell_symplectic_clutch_f32<<<grid, block, 0, stream>>>(z_in, a_mat, z_out, N, D);
}

extern "C" __global__ void fused_blackwell_symplectic_clutch_bf16(
    const __nv_bfloat16* __restrict__ z_in,   // [N, D]
    const __nv_bfloat16* __restrict__ a_mat,  // [D, D]
    __nv_bfloat16* __restrict__ z_out,        // [N, D]
    int N,
    int D
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= N) return;

    float z_val = (lane < D) ? __bfloat162float(z_in[row * D + lane]) : 0.0f;

    float az = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z_val, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        az += a_lk * zk;
    }

    float a2z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float azk = __shfl_sync(0xffffffff, az, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        a2z += a_lk * azk;
    }

    float a3z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float a2zk = __shfl_sync(0xffffffff, a2z, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        a3z += a_lk * a2zk;
    }

    if (lane < D) {
        z_out[row * D + lane] = __float2bfloat16(z_val + 2.0f * (az + a2z + a3z));
    }
}

extern "C" void launch_fused_symplectic_clutch_bf16(
    const void* z_in,
    const void* a_mat,
    void* z_out,
    int N,
    int D,
    cudaStream_t stream
) {
    if (D > 32 || N <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    fused_blackwell_symplectic_clutch_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(z_in),
        reinterpret_cast<const __nv_bfloat16*>(a_mat),
        reinterpret_cast<__nv_bfloat16*>(z_out),
        N, D
    );
}

extern "C" __global__ void fused_blackwell_symplectic_clutch_transposed_f32(
    const float* __restrict__ z_in,   // [N_batch * num_blocks, b_high + b_low]
    const float* __restrict__ a_mat,  // [D, D] where D = b_high + b_low
    float* __restrict__ hh_out,       // [N_batch, b_high * num_blocks]
    float* __restrict__ hl_out,       // [N_batch, b_low * num_blocks]
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int D = b_high + b_low;
    if (row >= N_rows) return;

    float z_val = (lane < D) ? z_in[row * D + lane] : 0.0f;

    float az = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z_val, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        az += a_lk * zk;
    }

    float a2z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float azk = __shfl_sync(0xffffffff, az, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        a2z += a_lk * azk;
    }

    float a3z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float a2zk = __shfl_sync(0xffffffff, a2z, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        a3z += a_lk * a2zk;
    }

    if (lane < D) {
        float out_val = z_val + 2.0f * (az + a2z + a3z);
        int batch_idx = row / num_blocks;
        int block_idx = row % num_blocks;
        if (lane < b_high) {
            hh_out[batch_idx * (b_high * num_blocks) + lane * num_blocks + block_idx] = out_val;
        } else {
            int l_lane = lane - b_high;
            hl_out[batch_idx * (b_low * num_blocks) + l_lane * num_blocks + block_idx] = out_val;
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_transposed_f32(
    const float* z_in,
    const float* a_mat,
    float* hh_out,
    float* hl_out,
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low,
    cudaStream_t stream
) {
    if (b_high + b_low > 32 || N_rows <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N_rows + 3) / 4);
    fused_blackwell_symplectic_clutch_transposed_f32<<<grid, block, 0, stream>>>(
        z_in, a_mat, hh_out, hl_out, N_rows, num_blocks, b_high, b_low
    );
}

extern "C" __global__ void fused_blackwell_symplectic_clutch_transposed_bf16(
    const __nv_bfloat16* __restrict__ z_in,   // [N_batch * num_blocks, b_high + b_low]
    const __nv_bfloat16* __restrict__ a_mat,  // [D, D] where D = b_high + b_low
    __nv_bfloat16* __restrict__ hh_out,       // [N_batch, b_high * num_blocks]
    __nv_bfloat16* __restrict__ hl_out,       // [N_batch, b_low * num_blocks]
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int D = b_high + b_low;
    if (row >= N_rows) return;

    float z_val = (lane < D) ? __bfloat162float(z_in[row * D + lane]) : 0.0f;

    float az = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z_val, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        az += a_lk * zk;
    }

    float a2z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float azk = __shfl_sync(0xffffffff, az, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        a2z += a_lk * azk;
    }

    float a3z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float a2zk = __shfl_sync(0xffffffff, a2z, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        a3z += a_lk * a2zk;
    }

    if (lane < D) {
        __nv_bfloat16 out_val = __float2bfloat16(z_val + 2.0f * (az + a2z + a3z));
        int batch_idx = row / num_blocks;
        int block_idx = row % num_blocks;
        if (lane < b_high) {
            hh_out[batch_idx * (b_high * num_blocks) + lane * num_blocks + block_idx] = out_val;
        } else {
            int l_lane = lane - b_high;
            hl_out[batch_idx * (b_low * num_blocks) + l_lane * num_blocks + block_idx] = out_val;
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_transposed_bf16(
    const void* z_in,
    const void* a_mat,
    void* hh_out,
    void* hl_out,
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low,
    cudaStream_t stream
) {
    if (b_high + b_low > 32 || N_rows <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N_rows + 3) / 4);
    fused_blackwell_symplectic_clutch_transposed_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(z_in),
        reinterpret_cast<const __nv_bfloat16*>(a_mat),
        reinterpret_cast<__nv_bfloat16*>(hh_out),
        reinterpret_cast<__nv_bfloat16*>(hl_out),
        N_rows, num_blocks, b_high, b_low
    );
}

/* Per-block distinct skew generators: a_blocks has shape [num_blocks, D, D] */
extern "C" __global__ void fused_blackwell_symplectic_clutch_per_block_f32(
    const float* __restrict__ z_in,     // [N_batch * num_blocks, D]
    const float* __restrict__ a_blocks, // [num_blocks, D, D]
    float* __restrict__ hh_out,         // [N_batch, b_high * num_blocks]
    float* __restrict__ hl_out,         // [N_batch, b_low * num_blocks]
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int D = b_high + b_low;
    if (row >= N_rows) return;

    int batch_idx = row / num_blocks;
    int block_idx = row % num_blocks;
    const float* a_mat = a_blocks + block_idx * D * D;

    float z_val = (lane < D) ? z_in[row * D + lane] : 0.0f;

    float az = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z_val, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        az += a_lk * zk;
    }

    float a2z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float azk = __shfl_sync(0xffffffff, az, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        a2z += a_lk * azk;
    }

    float a3z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float a2zk = __shfl_sync(0xffffffff, a2z, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        a3z += a_lk * a2zk;
    }

    if (lane < D) {
        float out_val = z_val + 2.0f * (az + a2z + a3z);
        if (lane < b_high) {
            hh_out[batch_idx * (b_high * num_blocks) + lane * num_blocks + block_idx] = out_val;
        } else {
            int l_lane = lane - b_high;
            hl_out[batch_idx * (b_low * num_blocks) + l_lane * num_blocks + block_idx] = out_val;
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_per_block_f32(
    const float* z_in,
    const float* a_blocks,
    float* hh_out,
    float* hl_out,
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low,
    cudaStream_t stream
) {
    if (b_high + b_low > 32 || N_rows <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N_rows + 3) / 4);
    fused_blackwell_symplectic_clutch_per_block_f32<<<grid, block, 0, stream>>>(
        z_in, a_blocks, hh_out, hl_out, N_rows, num_blocks, b_high, b_low
    );
}

/* Fused backward kernel computing both grad_z and grad_a in warp registers without HBM intermediates */
extern "C" __global__ void fused_blackwell_symplectic_clutch_bwd_f32(
    const float* __restrict__ z_in,     // [N, D]
    const float* __restrict__ g_in,     // [N, D]
    const float* __restrict__ a_mat,    // [D, D]
    float* __restrict__ grad_z_out,     // [N, D]
    float* __restrict__ grad_a_out,     // [D, D] (zero-initialized before launch)
    int N,
    int D
) {
    __shared__ float s_ga[32][33];  // padded to avoid bank conflicts
    int lane = threadIdx.x;
    int warp_id = threadIdx.y;

    for (int r = warp_id; r < 32; r += blockDim.y) {
        s_ga[r][lane] = 0.0f;
    }
    __syncthreads();

    int row = blockIdx.x * blockDim.y + warp_id;
    if (row < N) {
        float z0 = (lane < D) ? z_in[row * D + lane] : 0.0f;
        float g0 = (lane < D) ? g_in[row * D + lane] : 0.0f;

        // Forward chain in registers: z1 = A z0, z2 = A z1
        // Adjoint chain in registers: g1 = A^T g0, g2 = A^T g1, g3 = A^T g2
        float z1 = 0.0f, g1 = 0.0f;
        for (int k = 0; k < D; ++k) {
            float zk = __shfl_sync(0xffffffff, z0, k);
            float gk = __shfl_sync(0xffffffff, g0, k);
            float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
            float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
            z1 += a_lk * zk;
            g1 += a_kl * gk;
        }

        float z2 = 0.0f, g2 = 0.0f;
        for (int k = 0; k < D; ++k) {
            float z1k = __shfl_sync(0xffffffff, z1, k);
            float g1k = __shfl_sync(0xffffffff, g1, k);
            float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
            float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
            z2 += a_lk * z1k;
            g2 += a_kl * g1k;
        }

        float g3 = 0.0f;
        for (int k = 0; k < D; ++k) {
            float g2k = __shfl_sync(0xffffffff, g2, k);
            float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
            g3 += a_kl * g2k;
        }

        if (lane < D) {
            grad_z_out[row * D + lane] = g0 + 2.0f * (g1 + g2 + g3);
        }

        // Accumulate outer-product contributions into shared s_ga[i][lane] (column = lane)
        for (int i = 0; i < D; ++i) {
            float g0_i = __shfl_sync(0xffffffff, g0, i);
            float g1_i = __shfl_sync(0xffffffff, g1, i);
            float g2_i = __shfl_sync(0xffffffff, g2, i);
            if (lane < D) {
                float contrib = 2.0f * (
                    g0_i * (z0 + z1 + z2)
                    + g1_i * (z0 + z1)
                    + g2_i * z0
                );
                atomicAdd(&s_ga[i][lane], contrib);
            }
        }
    }
    __syncthreads();

    for (int i = warp_id; i < D; i += blockDim.y) {
        if (lane < D) {
            atomicAdd(&grad_a_out[i * D + lane], s_ga[i][lane]);
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_bwd_f32(
    const float* z_in,
    const float* g_in,
    const float* a_mat,
    float* grad_z_out,
    float* grad_a_out,
    int N,
    int D,
    cudaStream_t stream
) {
    if (D > 32 || N <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N + 3) / 4);
    fused_blackwell_symplectic_clutch_bwd_f32<<<grid, block, 0, stream>>>(
        z_in, g_in, a_mat, grad_z_out, grad_a_out, N, D
    );
}

/* Per-block backward kernel computing grad_z [N_rows, D] and grad_a [num_blocks, D, D] */
extern "C" __global__ void fused_blackwell_symplectic_clutch_per_block_bwd_f32(
    const float* __restrict__ z_in,       // [N_rows, D]
    const float* __restrict__ g_in,       // [N_rows, D]
    const float* __restrict__ a_blocks,   // [num_blocks, D, D]
    float* __restrict__ grad_z_out,       // [N_rows, D]
    float* __restrict__ grad_a_out,       // [num_blocks, D, D] (zero-initialized)
    int N_rows,
    int num_blocks,
    int D
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    if (row >= N_rows) return;

    int block_idx = row % num_blocks;
    const float* a_mat = a_blocks + block_idx * D * D;
    float* ga_blk = grad_a_out + block_idx * D * D;

    float z0 = (lane < D) ? z_in[row * D + lane] : 0.0f;
    float g0 = (lane < D) ? g_in[row * D + lane] : 0.0f;

    float z1 = 0.0f, g1 = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z0, k);
        float gk = __shfl_sync(0xffffffff, g0, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
        z1 += a_lk * zk;
        g1 += a_kl * gk;
    }

    float z2 = 0.0f, g2 = 0.0f;
    for (int k = 0; k < D; ++k) {
        float z1k = __shfl_sync(0xffffffff, z1, k);
        float g1k = __shfl_sync(0xffffffff, g1, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
        z2 += a_lk * z1k;
        g2 += a_kl * g1k;
    }

    float g3 = 0.0f;
    for (int k = 0; k < D; ++k) {
        float g2k = __shfl_sync(0xffffffff, g2, k);
        float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
        g3 += a_kl * g2k;
    }

    if (lane < D) {
        grad_z_out[row * D + lane] = g0 + 2.0f * (g1 + g2 + g3);
    }

    for (int i = 0; i < D; ++i) {
        float g0_i = __shfl_sync(0xffffffff, g0, i);
        float g1_i = __shfl_sync(0xffffffff, g1, i);
        float g2_i = __shfl_sync(0xffffffff, g2, i);
        if (lane < D) {
            float contrib = 2.0f * (
                g0_i * (z0 + z1 + z2)
                + g1_i * (z0 + z1)
                + g2_i * z0
            );
            atomicAdd(&ga_blk[i * D + lane], contrib);
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_per_block_bwd_f32(
    const float* z_in,
    const float* g_in,
    const float* a_blocks,
    float* grad_z_out,
    float* grad_a_out,
    int N_rows,
    int num_blocks,
    int D,
    cudaStream_t stream
) {
    if (D > 32 || N_rows <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N_rows + 3) / 4);
    fused_blackwell_symplectic_clutch_per_block_bwd_f32<<<grid, block, 0, stream>>>(
        z_in, g_in, a_blocks, grad_z_out, grad_a_out, N_rows, num_blocks, D
    );
}

/* Native bfloat16 per-block forward kernel (zero HBM bf16->f32 activation casts) */
extern "C" __global__ void fused_blackwell_symplectic_clutch_per_block_bf16(
    const __nv_bfloat16* __restrict__ z_in,     // [N_batch * num_blocks, D]
    const __nv_bfloat16* __restrict__ a_blocks, // [num_blocks, D, D]
    __nv_bfloat16* __restrict__ hh_out,         // [N_batch, b_high * num_blocks]
    __nv_bfloat16* __restrict__ hl_out,         // [N_batch, b_low * num_blocks]
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int D = b_high + b_low;
    if (row >= N_rows) return;

    int batch_idx = row / num_blocks;
    int block_idx = row % num_blocks;
    const __nv_bfloat16* a_mat = a_blocks + block_idx * D * D;

    float z_val = (lane < D) ? __bfloat162float(z_in[row * D + lane]) : 0.0f;

    float az = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z_val, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        az += a_lk * zk;
    }

    float a2z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float azk = __shfl_sync(0xffffffff, az, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        a2z += a_lk * azk;
    }

    float a3z = 0.0f;
    for (int k = 0; k < D; ++k) {
        float a2zk = __shfl_sync(0xffffffff, a2z, k);
        float a_lk = (lane < D) ? __bfloat162float(a_mat[lane * D + k]) : 0.0f;
        a3z += a_lk * a2zk;
    }

    if (lane < D) {
        __nv_bfloat16 out_val = __float2bfloat16(z_val + 2.0f * (az + a2z + a3z));
        if (lane < b_high) {
            hh_out[batch_idx * (b_high * num_blocks) + lane * num_blocks + block_idx] = out_val;
        } else {
            int l_lane = lane - b_high;
            hl_out[batch_idx * (b_low * num_blocks) + l_lane * num_blocks + block_idx] = out_val;
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_per_block_bf16(
    const void* z_in,
    const void* a_blocks,
    void* hh_out,
    void* hl_out,
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low,
    cudaStream_t stream
) {
    if (b_high + b_low > 32 || N_rows <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N_rows + 3) / 4);
    fused_blackwell_symplectic_clutch_per_block_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(z_in),
        reinterpret_cast<const __nv_bfloat16*>(a_blocks),
        reinterpret_cast<__nv_bfloat16*>(hh_out),
        reinterpret_cast<__nv_bfloat16*>(hl_out),
        N_rows, num_blocks, b_high, b_low
    );
}

/* Native bfloat16 per-block backward kernel with fused transposed grad_hh/grad_hl read */
extern "C" __global__ void fused_blackwell_symplectic_clutch_per_block_bwd_bf16(
    const __nv_bfloat16* __restrict__ z_in,      // [N_rows, D]
    const __nv_bfloat16* __restrict__ g_hh_in,   // [N_batch, b_high * num_blocks]
    const __nv_bfloat16* __restrict__ g_hl_in,   // [N_batch, b_low * num_blocks]
    const float* __restrict__ a_blocks,          // [num_blocks, D, D]
    __nv_bfloat16* __restrict__ grad_z_out,      // [N_rows, D]
    float* __restrict__ grad_a_out,              // [num_blocks, D, D] (FP32 accumulators)
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low
) {
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    int lane = threadIdx.x;
    int D = b_high + b_low;
    if (row >= N_rows) return;

    int batch_idx = row / num_blocks;
    int block_idx = row % num_blocks;
    const float* a_mat = a_blocks + block_idx * D * D;
    float* ga_blk = grad_a_out + block_idx * D * D;

    float z0 = (lane < D) ? __bfloat162float(z_in[row * D + lane]) : 0.0f;
    float g0 = 0.0f;
    if (lane < b_high) {
        g0 = __bfloat162float(g_hh_in[batch_idx * (b_high * num_blocks) + lane * num_blocks + block_idx]);
    } else if (lane < D) {
        int l_lane = lane - b_high;
        g0 = __bfloat162float(g_hl_in[batch_idx * (b_low * num_blocks) + l_lane * num_blocks + block_idx]);
    }

    float z1 = 0.0f, g1 = 0.0f;
    for (int k = 0; k < D; ++k) {
        float zk = __shfl_sync(0xffffffff, z0, k);
        float gk = __shfl_sync(0xffffffff, g0, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
        z1 += a_lk * zk;
        g1 += a_kl * gk;
    }

    float z2 = 0.0f, g2 = 0.0f;
    for (int k = 0; k < D; ++k) {
        float z1k = __shfl_sync(0xffffffff, z1, k);
        float g1k = __shfl_sync(0xffffffff, g1, k);
        float a_lk = (lane < D) ? a_mat[lane * D + k] : 0.0f;
        float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
        z2 += a_lk * z1k;
        g2 += a_kl * g1k;
    }

    float g3 = 0.0f;
    for (int k = 0; k < D; ++k) {
        float g2k = __shfl_sync(0xffffffff, g2, k);
        float a_kl = (lane < D) ? a_mat[k * D + lane] : 0.0f;
        g3 += a_kl * g2k;
    }

    if (lane < D) {
        grad_z_out[row * D + lane] = __float2bfloat16(g0 + 2.0f * (g1 + g2 + g3));
    }

    for (int i = 0; i < D; ++i) {
        float g0_i = __shfl_sync(0xffffffff, g0, i);
        float g1_i = __shfl_sync(0xffffffff, g1, i);
        float g2_i = __shfl_sync(0xffffffff, g2, i);
        if (lane < D) {
            float contrib = 2.0f * (
                g0_i * (z0 + z1 + z2)
                + g1_i * (z0 + z1)
                + g2_i * z0
            );
            atomicAdd(&ga_blk[i * D + lane], contrib);
        }
    }
}

extern "C" void launch_fused_symplectic_clutch_per_block_bwd_bf16(
    const void* z_in,
    const void* g_hh_in,
    const void* g_hl_in,
    const float* a_blocks,
    void* grad_z_out,
    float* grad_a_out,
    int N_rows,
    int num_blocks,
    int b_high,
    int b_low,
    cudaStream_t stream
) {
    if (b_high + b_low > 32 || N_rows <= 0) return;
    dim3 block(32, 4);
    dim3 grid((N_rows + 3) / 4);
    fused_blackwell_symplectic_clutch_per_block_bwd_bf16<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(z_in),
        reinterpret_cast<const __nv_bfloat16*>(g_hh_in),
        reinterpret_cast<const __nv_bfloat16*>(g_hl_in),
        a_blocks,
        reinterpret_cast<__nv_bfloat16*>(grad_z_out),
        grad_a_out,
        N_rows, num_blocks, b_high, b_low
    );
}
