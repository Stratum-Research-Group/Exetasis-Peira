#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

/**
 * Exact float64 batched Cayley solve for D <= 32 (SM 12.0 / Blackwell compatible).
 *
 * Factor once:   A = I - (dt/2) * omega  ->  P A = L U   (LU with partial pivoting)
 * Apply per row: out[i] = U^{-1} L^{-1} P (Bm @ z[i])    where Bm = I + (dt/2) * omega
 *
 * Double precision throughout. No fast-math, no explicit matrix inverse.
 * Both launchers are extern "C" for direct ctypes loading.
 */

#define MAX_D 32
#define ROWS_PER_BLOCK 4

__global__ void fused_cayley_solve_d_factor_kernel(
    const double* __restrict__ A,
    int D,
    double* __restrict__ LU,
    int* __restrict__ piv,
    int* __restrict__ singular_flag
) {
    __shared__ double sLU[MAX_D][MAX_D];
    __shared__ int spiv[MAX_D];
    __shared__ int spivot_row;

    int tid = threadIdx.x; // 0..31

    if (tid == 0) {
        *singular_flag = 0;
    }

    // Load A into shared memory and initialize identity permutation
    for (int r = 0; r < D; ++r) {
        if (tid < D) {
            sLU[r][tid] = A[r * D + tid];
        }
    }
    if (tid < D) {
        spiv[tid] = tid;
    }
    __syncthreads();

    // LU factorization with partial pivoting
    for (int k = 0; k < D; ++k) {
        if (tid == 0) {
            int p = k;
            double max_val = fabs(sLU[k][k]);
            for (int r = k + 1; r < D; ++r) {
                double v = fabs(sLU[r][k]);
                if (v > max_val) {
                    max_val = v;
                    p = r;
                }
            }
            spivot_row = p;
        }
        __syncthreads();

        int p = spivot_row;
        if (p != k) {
            if (tid < D) {
                double tmp = sLU[k][tid];
                sLU[k][tid] = sLU[p][tid];
                sLU[p][tid] = tmp;
            }
            if (tid == 0) {
                int tp = spiv[k];
                spiv[k] = spiv[p];
                spiv[p] = tp;
            }
            __syncthreads();
        }

        double pivot = sLU[k][k];
        if (pivot == 0.0) {
            if (tid == 0) {
                *singular_flag = 1;
            }
            __syncthreads();
            return;
        }
        for (int i = k + 1; i < D; ++i) {
            double lik = sLU[i][k] / pivot;
            if (tid > k && tid < D) {
                sLU[i][tid] -= lik * sLU[k][tid];
            }
            __syncthreads();
            if (tid == 0) {
                sLU[i][k] = lik;
            }
            __syncthreads();
        }
    }

    // Store LU and piv back to global memory
    for (int r = 0; r < D; ++r) {
        if (tid < D) {
            LU[r * D + tid] = sLU[r][tid];
        }
    }
    if (tid < D) {
        piv[tid] = spiv[tid];
    }
}

__global__ void fused_cayley_solve_d_apply_kernel(
    const double* __restrict__ z,
    const double* __restrict__ Bm,
    const double* __restrict__ LU,
    const int* __restrict__ piv,
    int B,
    int D,
    double* __restrict__ out
) {
    __shared__ double sLU[MAX_D][MAX_D];
    __shared__ double sBm[MAX_D][MAX_D];
    __shared__ int spiv[MAX_D];
    __shared__ double sb[ROWS_PER_BLOCK][MAX_D];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int n_threads = ROWS_PER_BLOCK * 32;

    // Cooperatively load LU, Bm, and piv once per block
    int total = D * D;
    for (int idx = tid; idx < total; idx += n_threads) {
        int r = idx / D;
        int c = idx % D;
        sLU[r][c] = LU[idx];
        sBm[r][c] = Bm[idx];
    }
    if (tid < D) {
        spiv[tid] = piv[tid];
    }
    __syncthreads();

    int row = blockIdx.x * ROWS_PER_BLOCK + warp_id;
    if (row >= B) {
        return;
    }

    const double* z_row = z + (size_t)row * D;

    // Compute b = Bm @ z[row] in double
    if (lane < D) {
        double sum = 0.0;
        for (int c = 0; c < D; ++c) {
            sum += sBm[lane][c] * z_row[c];
        }
        sb[warp_id][lane] = sum;
    }
    __syncwarp(0xffffffffu);

    // Permute: y_init[i] = b[piv[i]]
    double pb_val = 0.0;
    if (lane < D) {
        pb_val = sb[warp_id][spiv[lane]];
    }
    __syncwarp(0xffffffffu);
    if (lane < D) {
        sb[warp_id][lane] = pb_val;
    }
    __syncwarp(0xffffffffu);

    // Forward substitution: L y = P b  (unit lower triangular L)
    if (lane == 0) {
        for (int i = 1; i < D; ++i) {
            double s = sb[warp_id][i];
            for (int j = 0; j < i; ++j) {
                s -= sLU[i][j] * sb[warp_id][j];
            }
            sb[warp_id][i] = s;
        }
    }
    __syncwarp(0xffffffffu);

    // Back substitution: U x = y
    if (lane == 0) {
        for (int i = D - 1; i >= 0; --i) {
            double s = sb[warp_id][i];
            for (int j = i + 1; j < D; ++j) {
                s -= sLU[i][j] * sb[warp_id][j];
            }
            double diag = sLU[i][i];
            sb[warp_id][i] = (diag != 0.0) ? (s / diag) : 0.0;
        }
    }
    __syncwarp(0xffffffffu);

    // Write result
    if (lane < D) {
        out[(size_t)row * D + lane] = sb[warp_id][lane];
    }
}

extern "C" int fused_cayley_solve_d_factor(
    const double* A,
    int D,
    double* LU,
    int* piv,
    int* singular_flag,
    cudaStream_t stream
) {
    if (D < 1 || D > MAX_D) return 1;
    fused_cayley_solve_d_factor_kernel<<<1, 32, 0, stream>>>(A, D, LU, piv, singular_flag);
    return (int)cudaGetLastError();
}

extern "C" int fused_cayley_solve_d_apply(
    const double* z,
    const double* Bm,
    const double* LU,
    const int* piv,
    int B,
    int D,
    double* out,
    cudaStream_t stream
) {
    if (D < 1 || D > MAX_D || B < 1) return 1;
    int grid = (B + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    fused_cayley_solve_d_apply_kernel<<<grid, ROWS_PER_BLOCK * 32, 0, stream>>>(
        z, Bm, LU, piv, B, D, out
    );
    return (int)cudaGetLastError();
}
