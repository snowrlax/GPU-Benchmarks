#include <string.h>

#include "kernels.h"

static inline int min_int(int a, int b) { return a < b ? a : b; }

/* Multiply one tile: rows [i0,i1) of C, using columns [k0,k1) of A and columns [j0,j1) of B. */
static void tile_kernel(int n, const float *restrict A, const float *restrict B,
                        float *restrict C, int i0, int i1, int k0, int k1, int j0, int j1) {
    for (int i = i0; i < i1; ++i) {
        for (int k = k0; k < k1; ++k) {
            const float a = A[i * n + k];
            for (int j = j0; j < j1; ++j) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

/* C3: cache blocking. Work on tile x tile sub-blocks so the piece of B being reused
 * stays in L1/L2 cache instead of being re-fetched from main memory. */
void matmul_blocked_tile(int n, const float *A, const float *B, float *C, int tile) {
    memset(C, 0, (size_t)n * n * sizeof(float));
    for (int ii = 0; ii < n; ii += tile) {
        for (int kk = 0; kk < n; kk += tile) {
            for (int jj = 0; jj < n; jj += tile) {
                tile_kernel(n, A, B, C, ii, min_int(ii + tile, n), kk, min_int(kk + tile, n),
                            jj, min_int(jj + tile, n));
            }
        }
    }
}

void matmul_blocked(int n, const float *A, const float *B, float *C) {
    matmul_blocked_tile(n, A, B, C, DEFAULT_TILE);
}

/* C4: same tiles, rows of tiles shared out across threads. Each thread owns whole rows
 * of C, so no two threads ever write the same element (no locks needed).
 * schedule(runtime) lets the benchmark switch between static and dynamic scheduling. */
void matmul_omp(int n, const float *A, const float *B, float *C) {
    const int tile = DEFAULT_TILE;
    memset(C, 0, (size_t)n * n * sizeof(float));
#pragma omp parallel for schedule(runtime)
    for (int ii = 0; ii < n; ii += tile) {
        for (int kk = 0; kk < n; kk += tile) {
            for (int jj = 0; jj < n; jj += tile) {
                tile_kernel(n, A, B, C, ii, min_int(ii + tile, n), kk, min_int(kk + tile, n),
                            jj, min_int(jj + tile, n));
            }
        }
    }
}
