/* Correctness test: every kernel must match the naive triple loop on awkward sizes
 * (1, primes, non-multiples of the tile size). Exit code 0 = all pass. */
#include <stdio.h>
#include <stdlib.h>

#include "../src/cpu/common.h"
#include "../src/cpu/kernels.h"

#define TOLERANCE 1e-4

static int g_tile_for_test = 7;
static void blocked_odd_tile(int n, const float *A, const float *B, float *C) {
    matmul_blocked_tile(n, A, B, C, g_tile_for_test);
}

int main(void) {
    static const int SIZES[] = {1, 2, 7, 64, 65, 100, 129, 257};
    static const struct {
        const char *name;
        matmul_fn fn;
    } KERNELS[] = {
        {"reorder_scalar", matmul_reorder_scalar}, {"reorder_simd", matmul_reorder_simd},
        {"blocked", matmul_blocked},               {"blocked_tile7", blocked_odd_tile},
        {"openmp", matmul_omp},                    {"blas", matmul_blas},
    };
    int failures = 0, checks = 0;
    for (size_t s = 0; s < sizeof(SIZES) / sizeof(SIZES[0]); ++s) {
        int n = SIZES[s];
        float *A = matrix_alloc(n), *B = matrix_alloc(n), *ref = matrix_alloc(n),
              *got = matrix_alloc(n);
        matrix_fill_random(n, A, 11u + (unsigned)n);
        matrix_fill_random(n, B, 23u + (unsigned)n);
        matmul_naive(n, A, B, ref);
        for (size_t k = 0; k < sizeof(KERNELS) / sizeof(KERNELS[0]); ++k) {
            matrix_fill_random(n, got, 99u); /* garbage in C: kernels must overwrite it */
            KERNELS[k].fn(n, A, B, got);
            double err = matrix_rel_error(n, ref, got);
            ++checks;
            if (err > TOLERANCE) {
                ++failures;
                printf("FAIL %-15s n=%-4d rel_error=%.3e\n", KERNELS[k].name, n, err);
            }
        }
        free(A); free(B); free(ref); free(got);
    }
    printf("%d/%d checks passed\n", checks - failures, checks);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
