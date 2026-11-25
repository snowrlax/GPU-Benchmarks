/* CPU benchmark driver. Prints CSV to stdout and progress to stderr.
 *
 * usage: bench [all|ladder|tiles|threads] [--quick]
 *   ladder  : every kernel across matrix sizes            (GFLOP/s vs N)
 *   tiles   : cache-blocked kernel across tile sizes      (finds the cache sweet spot)
 *   threads : OpenMP kernel, 1..8 threads, static vs dynamic scheduling
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "kernels.h"

#define MIN_REPS 3
#define MAX_REPS 7
#define TIME_BUDGET_S 1.5
#define ERROR_TOLERANCE 1e-3

typedef struct {
    const char *name;
    matmul_fn fn;
    int max_n; /* skip sizes above this: the slow kernels would take minutes */
} kernel_entry;

static const kernel_entry KERNELS[] = {
    {"C0_naive", matmul_naive, 1024},
    {"C1_reorder_scalar", matmul_reorder_scalar, 2048},
    {"C2_reorder_simd", matmul_reorder_simd, 2048},
    {"C3_blocked", matmul_blocked, 4096},
    {"C4_openmp", matmul_omp, 4096},
    {"C5_accelerate_blas", matmul_blas, 4096},
};
static const int N_KERNELS = sizeof(KERNELS) / sizeof(KERNELS[0]);

static int compare_doubles(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* One untimed warm-up run, then repeat until MIN_REPS and the time budget are met.
 * Returns the median time in seconds. */
static double time_kernel(matmul_fn fn, int n, const float *A, const float *B, float *C) {
    double times[MAX_REPS];
    double total = 0.0;
    int reps = 0;
    fn(n, A, B, C);
    while (reps < MAX_REPS && (reps < MIN_REPS || total < TIME_BUDGET_S)) {
        double t0 = now_seconds();
        fn(n, A, B, C);
        times[reps] = now_seconds() - t0;
        total += times[reps];
        ++reps;
    }
    qsort(times, (size_t)reps, sizeof(double), compare_doubles);
    return times[reps / 2];
}

static void print_row(const char *experiment, const char *kernel, int n, int threads,
                      const char *schedule, int tile, double seconds, double rel_err) {
    printf("cpu,%s,%s,%d,%d,%s,%d,%.6e,%.3f,%.3e\n", experiment, kernel, n, threads, schedule,
           tile, seconds, gemm_gflops(n, seconds), rel_err);
    fflush(stdout);
    if (rel_err > ERROR_TOLERANCE) {
        fprintf(stderr, "WARNING: %s n=%d relative error %.3e exceeds %.0e\n", kernel, n, rel_err,
                ERROR_TOLERANCE);
    }
}

typedef struct {
    float *A, *B, *C, *ref;
} problem;

static problem problem_create(int n) {
    problem p = {matrix_alloc(n), matrix_alloc(n), matrix_alloc(n), matrix_alloc(n)};
    matrix_fill_random(n, p.A, 42u);
    matrix_fill_random(n, p.B, 7u);
    matmul_blas(n, p.A, p.B, p.ref); /* reference answer for the error check */
    return p;
}

static void problem_free(problem p) {
    free(p.A);
    free(p.B);
    free(p.C);
    free(p.ref);
}

static void run_ladder(const int *sizes, int n_sizes, int max_threads) {
    omp_set_num_threads(max_threads);
    omp_set_schedule(omp_sched_dynamic, 1);
    for (int s = 0; s < n_sizes; ++s) {
        int n = sizes[s];
        problem p = problem_create(n);
        for (int k = 0; k < N_KERNELS; ++k) {
            if (n > KERNELS[k].max_n) continue;
            fprintf(stderr, "ladder  n=%-5d %s\n", n, KERNELS[k].name);
            double t = time_kernel(KERNELS[k].fn, n, p.A, p.B, p.C);
            int threads = strcmp(KERNELS[k].name, "C4_openmp") == 0 ? max_threads : 1;
            print_row("ladder", KERNELS[k].name, n, threads, "-", DEFAULT_TILE, t,
                      matrix_rel_error(n, p.ref, p.C));
        }
        problem_free(p);
    }
}

/* Tile-size sweep needs a fixed tile per call, so wrap it in a small trampoline. */
static int g_tile = DEFAULT_TILE;
static void blocked_with_global_tile(int n, const float *A, const float *B, float *C) {
    matmul_blocked_tile(n, A, B, C, g_tile);
}

static void run_tiles(int n) {
    static const int TILES[] = {8, 16, 32, 64, 128, 256, 512};
    problem p = problem_create(n);
    for (size_t i = 0; i < sizeof(TILES) / sizeof(TILES[0]); ++i) {
        g_tile = TILES[i];
        fprintf(stderr, "tiles   n=%-5d tile=%d\n", n, g_tile);
        double t = time_kernel(blocked_with_global_tile, n, p.A, p.B, p.C);
        print_row("tiles", "C3_blocked", n, 1, "-", g_tile, t, matrix_rel_error(n, p.ref, p.C));
    }
    problem_free(p);
}

static void run_threads(int n, int max_threads) {
    static const struct {
        const char *name;
        omp_sched_t kind;
        int chunk;
    } SCHEDULES[] = {{"static", omp_sched_static, 0}, {"dynamic", omp_sched_dynamic, 1}};
    problem p = problem_create(n);
    for (size_t s = 0; s < 2; ++s) {
        omp_set_schedule(SCHEDULES[s].kind, SCHEDULES[s].chunk);
        for (int t = 1; t <= max_threads; ++t) {
            omp_set_num_threads(t);
            fprintf(stderr, "threads n=%-5d %s threads=%d\n", n, SCHEDULES[s].name, t);
            double secs = time_kernel(matmul_omp, n, p.A, p.B, p.C);
            print_row("threads", "C4_openmp", n, t, SCHEDULES[s].name, DEFAULT_TILE, secs,
                      matrix_rel_error(n, p.ref, p.C));
        }
    }
    problem_free(p);
}

int main(int argc, char **argv) {
    const char *mode = argc > 1 ? argv[1] : "all";
    int quick = argc > 2 && strcmp(argv[2], "--quick") == 0;
    if (strcmp(mode, "all") && strcmp(mode, "ladder") && strcmp(mode, "tiles") &&
        strcmp(mode, "threads")) {
        fprintf(stderr, "usage: %s [all|ladder|tiles|threads] [--quick]\n", argv[0]);
        return EXIT_FAILURE;
    }

    static const int FULL_SIZES[] = {128, 256, 512, 1024, 2048, 4096};
    static const int QUICK_SIZES[] = {128, 256, 512};
    const int *sizes = quick ? QUICK_SIZES : FULL_SIZES;
    int n_sizes = quick ? 3 : 6;
    int max_threads = omp_get_num_procs();

    printf("device,experiment,kernel,n,threads,schedule,tile,time_s,gflops,rel_error\n");
    if (!strcmp(mode, "all") || !strcmp(mode, "ladder")) run_ladder(sizes, n_sizes, max_threads);
    if (!strcmp(mode, "all") || !strcmp(mode, "tiles")) run_tiles(quick ? 256 : 1024);
    if (!strcmp(mode, "all") || !strcmp(mode, "threads")) run_threads(quick ? 256 : 2048, max_threads);
    return EXIT_SUCCESS;
}
