#include "common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

float *matrix_alloc(int n) {
    size_t bytes = (size_t)n * (size_t)n * sizeof(float);
    size_t rounded = (bytes + 63) / 64 * 64; /* aligned_alloc needs a multiple of the alignment */
    float *M = aligned_alloc(64, rounded);
    if (M == NULL) {
        fprintf(stderr, "error: could not allocate %zu bytes for a %dx%d matrix\n", rounded, n, n);
        exit(EXIT_FAILURE);
    }
    memset(M, 0, rounded);
    return M;
}

void matrix_fill_random(int n, float *M, unsigned seed) {
    unsigned state = seed ? seed : 1u;
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        state = state * 1664525u + 1013904223u; /* simple LCG: reproducible, fast */
        M[i] = (float)((state >> 8) / (double)(1u << 24)) * 2.0f - 1.0f;
    }
}

double matrix_rel_error(int n, const float *ref, const float *got) {
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        double d = fabs((double)ref[i] - (double)got[i]);
        double r = fabs((double)ref[i]);
        if (d > max_diff) max_diff = d;
        if (r > max_ref) max_ref = r;
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

double gemm_gflops(int n, double seconds) {
    return 2.0 * (double)n * n * n / seconds / 1e9;
}
