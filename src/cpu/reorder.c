#include <string.h>

#include "kernels.h"

/* C1 + C2: swap the j and k loops. Now the inner loop reads one row of B and writes one row
 * of C, both contiguous in memory. Same maths, same operation count, far fewer cache misses.
 * C1 forbids the compiler from using SIMD so the two effects can be measured separately. */

void matmul_reorder_scalar(int n, const float *A, const float *B, float *C) {
    memset(C, 0, (size_t)n * n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const float a = A[i * n + k];
#pragma clang loop vectorize(disable) interleave(disable)
            for (int j = 0; j < n; ++j) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

/* C2: identical loops; 'restrict' promises no aliasing, so clang emits SIMD for the inner
 * loop (NEON on Arm: 4 floats per instruction; AVX2 on x86: 8 floats per instruction). */
void matmul_reorder_simd(int n, const float *restrict A, const float *restrict B,
                         float *restrict C) {
    memset(C, 0, (size_t)n * n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            const float a = A[i * n + k];
            for (int j = 0; j < n; ++j) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}
