#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h> /* OpenBLAS on Linux: apt install libopenblas-dev */
#endif

#include "kernels.h"

/* C5: the platform's tuned BLAS (Apple Accelerate on macOS, OpenBLAS on Linux). This is the
 * "vendor ceiling" the hand-written kernels are measured against. */
void matmul_blas(int n, const float *A, const float *B, float *C) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 0.0f, C, n);
}
