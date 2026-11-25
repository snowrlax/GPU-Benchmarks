#include "kernels.h"

/* C0: the textbook triple loop. The inner loop walks B down a column, jumping n floats
 * each step, so almost every access to B misses the cache once n is large. */
void matmul_naive(int n, const float *A, const float *B, float *C) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += A[i * n + k] * B[k * n + j];
            }
            C[i * n + j] = sum;
        }
    }
}
