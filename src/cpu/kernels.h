/* The CPU optimisation ladder. Each function computes C = A * B for n x n row-major floats.
 * Every kernel overwrites C completely. */
#ifndef MATMUL_KERNELS_H
#define MATMUL_KERNELS_H

#define DEFAULT_TILE 64

void matmul_naive(int n, const float *A, const float *B, float *C);          /* C0: i-j-k */
void matmul_reorder_scalar(int n, const float *A, const float *B, float *C); /* C1: i-k-j, SIMD off */
void matmul_reorder_simd(int n, const float *A, const float *B, float *C);   /* C2: i-k-j, SIMD on */
void matmul_blocked(int n, const float *A, const float *B, float *C);        /* C3: cache tiles */
void matmul_blocked_tile(int n, const float *A, const float *B, float *C, int tile);
void matmul_omp(int n, const float *A, const float *B, float *C);            /* C4: tiles + threads */
void matmul_blas(int n, const float *A, const float *B, float *C);           /* C5: vendor BLAS */

/* CSV label for C5. Kept as "accelerate" on macOS so the existing Apple M3 results still plot. */
#ifdef __APPLE__
#define BLAS_KERNEL_NAME "C5_accelerate_blas"
#else
#define BLAS_KERNEL_NAME "C5_openblas"
#endif

#endif
