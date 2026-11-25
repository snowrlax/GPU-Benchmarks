/* Shared helpers: matrix allocation, random fill, error checks, timing.
 * All matrices are square, n x n, row-major, single precision (float). */
#ifndef MATMUL_COMMON_H
#define MATMUL_COMMON_H

typedef void (*matmul_fn)(int n, const float *A, const float *B, float *C);

float *matrix_alloc(int n);                       /* 64-byte aligned, zeroed; exits on failure */
void matrix_fill_random(int n, float *M, unsigned seed); /* values in [-1, 1] */
double matrix_rel_error(int n, const float *ref, const float *got); /* max|ref-got| / max|ref| */
double now_seconds(void);
double gemm_gflops(int n, double seconds);        /* GEMM does 2*n^3 floating-point ops */

#endif
