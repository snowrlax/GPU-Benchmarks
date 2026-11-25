#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include "kernels.h"

/* C5: Apple's tuned BLAS. This is the "vendor ceiling" the hand-written kernels are
 * measured against. */
void matmul_blas(int n, const float *A, const float *B, float *C) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
}
