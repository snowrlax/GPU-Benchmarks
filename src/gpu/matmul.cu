// GPU optimisation ladder for C = A * B (n x n, row-major, FP32), plus cuBLAS as the ceiling.
// Prints CSV to stdout (same columns as the CPU benchmark), progress to stderr.
//
// Build & run (Linux + CUDA toolkit):  make gpu-bench        -> results/linux/gpu.csv
//                                      (or by hand: nvcc -O3 -arch=native -o matmul matmul.cu -lcublas
//                                       ./matmul [max_n] > gpu.csv)
// Google Colab (T4 GPU):               see notebooks/colab_gpu.ipynb
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err_ = (call);                                                         \
        if (err_ != cudaSuccess) {                                                         \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_), __FILE__, \
                    __LINE__);                                                             \
            exit(EXIT_FAILURE);                                                            \
        }                                                                                  \
    } while (0)

#define CUBLAS_CHECK(call)                                                                   \
    do {                                                                                     \
        cublasStatus_t st_ = (call);                                                         \
        if (st_ != CUBLAS_STATUS_SUCCESS) {                                                  \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)st_, __FILE__, __LINE__);     \
            exit(EXIT_FAILURE);                                                              \
        }                                                                                    \
    } while (0)

constexpr int REPS = 5;
constexpr int TILE = 32;                             // G2 shared-memory tile
constexpr int BM = 64, BN = 64, BK = 8, TM = 8;      // G3 register-tiling block shape

// ---------------------------------------------------------------------------------------
// G0: naive. Consecutive threads in a warp get consecutive ROWS, so their reads of A and
// writes of C are n floats apart: every access is a separate memory transaction.
__global__ void sgemm_naive(int n, const float* A, const float* B, float* C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

// G1: coalesced. Swap the mapping: consecutive threads get consecutive COLUMNS, so a warp
// reads 32 neighbouring floats of B and writes 32 neighbouring floats of C in one go.
__global__ void sgemm_coalesced(int n, const float* A, const float* B, float* C) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < n && col < n) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

// G2: shared-memory tiling. A block cooperatively loads a 32x32 tile of A and of B into
// fast on-chip shared memory, then every thread reuses it 32 times. This is the GPU twin
// of CPU cache blocking (C3).
__global__ void sgemm_shared(int n, const float* A, const float* B, float* C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;
    for (int t = 0; t < n; t += TILE) {
        As[ty][tx] = (row < n && t + tx < n) ? A[row * n + t + tx] : 0.0f;
        Bs[ty][tx] = (t + ty < n && col < n) ? B[(t + ty) * n + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; ++k) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    if (row < n && col < n) C[row * n + col] = sum;
}

// G3: register tiling. Each thread computes TM=8 outputs down a column, keeping them in
// registers. One value of B loaded from shared memory is reused 8 times, which raises
// arithmetic intensity (FLOPs per byte moved). Requires n % 64 == 0.
// Block = BM*BN/TM = 512 threads computing a 64x64 tile of C.
__global__ void sgemm_regtile(int n, const float* A, const float* B, float* C) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int threadCol = threadIdx.x % BN;   // 0..63
    const int threadRow = threadIdx.x / BN;   // 0..7, each owns TM rows
    const int innerColA = threadIdx.x % BK, innerRowA = threadIdx.x / BK;  // 64x8 tile of A
    const int innerColB = threadIdx.x % BN, innerRowB = threadIdx.x / BN;  // 8x64 tile of B

    A += blockIdx.y * BM * n;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * n + blockIdx.x * BN;

    float acc[TM] = {0.0f};
    for (int bk = 0; bk < n; bk += BK) {
        As[innerRowA * BK + innerColA] = A[innerRowA * n + innerColA];
        Bs[innerRowB * BN + innerColB] = B[innerRowB * n + innerColB];
        __syncthreads();
        A += BK;
        B += BK * n;
        for (int k = 0; k < BK; ++k) {
            const float b = Bs[k * BN + threadCol];
            for (int r = 0; r < TM; ++r) acc[r] += As[(threadRow * TM + r) * BK + k] * b;
        }
        __syncthreads();
    }
    for (int r = 0; r < TM; ++r) C[(threadRow * TM + r) * n + threadCol] = acc[r];
}

// ---------------------------------------------------------------------------------------
// Host helpers

static void fill_random(std::vector<float>& m, unsigned seed) {  // same LCG as the CPU code
    unsigned state = seed ? seed : 1u;
    for (float& x : m) {
        state = state * 1664525u + 1013904223u;
        x = (float)((state >> 8) / (double)(1u << 24)) * 2.0f - 1.0f;
    }
}

static double rel_error(const std::vector<float>& ref, const std::vector<float>& got) {
    double max_diff = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs((double)ref[i] - (double)got[i]));
        max_ref = std::max(max_ref, std::fabs((double)ref[i]));
    }
    return max_ref > 0.0 ? max_diff / max_ref : max_diff;
}

// One untimed warm-up launch, then REPS timed launches; returns the median in milliseconds.
static float time_ms(const std::function<void()>& launch) {
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<float> times;
    for (int r = 0; r < REPS; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(ms);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    std::sort(times.begin(), times.end());
    return times[REPS / 2];
}

static void print_row(const std::string& device, const char* experiment, const char* kernel, int n,
                      double seconds, double err) {
    const double gflops = seconds > 0.0 ? 2.0 * n * (double)n * n / seconds / 1e9 : 0.0;
    printf("%s,%s,%s,%d,0,-,0,%.6e,%.3f,%.3e\n", device.c_str(), experiment, kernel, n, seconds,
           gflops, err);
    fflush(stdout);
    if (err > 1e-3) fprintf(stderr, "WARNING: %s n=%d relative error %.3e\n", kernel, n, err);
}

static void run_size(int n, cublasHandle_t handle, const std::string& device) {
    const size_t count = (size_t)n * n, bytes = count * sizeof(float);
    std::vector<float> hA(count), hB(count), hC(count), hRef(count);
    fill_random(hA, 42u);
    fill_random(hB, 7u);

    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    // Transfer cost: copy A and B to the GPU, C back. This is the "tax" a CPU never pays.
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    float h2d_ms = 0.0f, d2h_ms = 0.0f;
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&h2d_ms, e0, e1));

    // Reference: cuBLAS is column-major, so compute C^T = B^T * A^T, which is row-major C.
    const float alpha = 1.0f, beta = 0.0f;
    auto cublas = [&] {
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dB, n, dA, n,
                                 &beta, dC, n));
    };
    const float cublas_ms = time_ms(cublas);
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(hRef.data(), dC, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e1));
    CUDA_CHECK(cudaEventSynchronize(e1));
    CUDA_CHECK(cudaEventElapsedTime(&d2h_ms, e0, e1));
    print_row(device, "transfer", "h2d_A_and_B", n, h2d_ms / 1e3, 0.0);
    print_row(device, "transfer", "d2h_C", n, d2h_ms / 1e3, 0.0);

    const dim3 block32(32, 32), grid32((n + 31) / 32, (n + 31) / 32);
    const struct {
        const char* name;
        std::function<void()> launch;
        bool needs_multiple_of_64;
    } kernels[] = {
        {"G0_naive", [&] { sgemm_naive<<<grid32, block32>>>(n, dA, dB, dC); }, false},
        {"G1_coalesced", [&] { sgemm_coalesced<<<grid32, block32>>>(n, dA, dB, dC); }, false},
        {"G2_shared_tiling", [&] { sgemm_shared<<<grid32, block32>>>(n, dA, dB, dC); }, false},
        {"G3_register_tiling",
         [&] { sgemm_regtile<<<dim3(n / BN, n / BM), BM * BN / TM>>>(n, dA, dB, dC); }, true},
    };
    for (const auto& k : kernels) {
        if (k.needs_multiple_of_64 && n % 64 != 0) continue;
        fprintf(stderr, "n=%-5d %s\n", n, k.name);
        CUDA_CHECK(cudaMemset(dC, 0, bytes));
        const float ms = time_ms(k.launch);
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
        print_row(device, "ladder", k.name, n, ms / 1e3, rel_error(hRef, hC));
    }
    print_row(device, "ladder", "G4_cublas_fp32", n, cublas_ms / 1e3, 0.0);

    // FP64: scientific HPC usually needs double precision. Consumer/inference GPUs like the
    // T4 run it far slower than FP32; this row makes that visible.
    std::vector<double> hA64(hA.begin(), hA.end()), hB64(hB.begin(), hB.end()), hC64(count);
    double *dA64, *dB64, *dC64;
    CUDA_CHECK(cudaMalloc(&dA64, count * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dB64, count * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&dC64, count * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(dA64, hA64.data(), count * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB64, hB64.data(), count * sizeof(double), cudaMemcpyHostToDevice));
    const double alpha64 = 1.0, beta64 = 0.0;
    const float fp64_ms = time_ms([&] {
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha64, dB64, n,
                                 dA64, n, &beta64, dC64, n));
    });
    CUDA_CHECK(cudaMemcpy(hC64.data(), dC64, count * sizeof(double), cudaMemcpyDeviceToHost));
    print_row(device, "ladder", "G5_cublas_fp64", n, fp64_ms / 1e3,
              rel_error(hRef, std::vector<float>(hC64.begin(), hC64.end())));

    CUDA_CHECK(cudaFree(dA64));
    CUDA_CHECK(cudaFree(dB64));
    CUDA_CHECK(cudaFree(dC64));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
}

int main(int argc, char** argv) {
    int max_n = 4096;
    if (argc > 1) {
        max_n = atoi(argv[1]);
        if (max_n < 128) {
            fprintf(stderr, "usage: %s [max_n >= 128]\n", argv[0]);
            return EXIT_FAILURE;
        }
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::string device = std::string("gpu_") + prop.name;
    std::replace(device.begin(), device.end(), ' ', '_');
    std::replace(device.begin(), device.end(), ',', '_');
    fprintf(stderr, "GPU: %s, %d SMs, compute capability %d.%d\n", prop.name,
            prop.multiProcessorCount, prop.major, prop.minor);

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    printf("device,experiment,kernel,n,threads,schedule,tile,time_s,gflops,rel_error\n");
    for (int n : {128, 256, 512, 1024, 2048, 4096}) {
        if (n <= max_n) run_size(n, handle, device);
    }
    CUBLAS_CHECK(cublasDestroy(handle));
    return EXIT_SUCCESS;
}
