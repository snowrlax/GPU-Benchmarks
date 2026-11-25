# Project Plan: "How Fast Can a Matrix Multiply Go?"

A CPU vs GPU performance study of matrix multiplication (GEMM), built step by step
from a naive triple loop up to near-vendor-library speed, with every step measured
and explained against the hardware.

## The one question the project answers

> For matrix multiplication, **where does the time actually go** on a CPU and on a GPU,
> **how close can hand-written code get** to vendor libraries, and **at what problem
> size does the GPU start to win** once you count data transfer?

Everything below exists to answer that question with your own numbers.

## Why this project (and not something flashier)

- **Simple to describe, deep to explore.** One algorithm, `C = A × B`. Anyone can
  understand the goal; the depth is in the optimisation ladder and the analysis.
- **It is the core kernel of HPC and AI.** Dense linear algebra drives scientific
  simulation, the LINPACK benchmark behind the TOP500 list, and every neural network.
- **It maps almost one-to-one onto Trinity's MSc modules** (checked against the
  School of Mathematics module list, Nov 2026):

| What you do in the project | Trinity module it previews |
|---|---|
| Write everything in plain C | MAP55613 C Programming |
| Cache blocking, memory hierarchy, roofline analysis | MAP55621 HPC Hardware & Architecture ("how a specific code interacts with these components") |
| OpenMP multithreading | MAP55611 / MAP55612 HPC Software I & II (OpenMP, pthreads) |
| Optional MPI distributed version | MAP55611 HPC Software I (MPI) |
| CUDA kernels and profiling | MAP55616 GPU Programming with CUDA (elective) |
| Floating-point error, FP32 vs FP64 | MAP55631 Numerical Methods |
| Writing it up as a report | MAP55690 HPC Project (30 ECTS summer project) |

The honest pitch: *"I taught myself the first chapter of this course, and I now know
exactly which questions I can't answer without the rest of it."*

## Your hardware and setup

| Where | What | Use it for |
|---|---|---|
| This Mac | Apple M3, 4 performance + 4 efficiency cores, 10-core GPU, 16 GB unified memory | All CPU work, OpenMP, optional MPI |
| Google Colab (free tier) | NVIDIA T4 GPU (about 8 TFLOP/s FP32 peak, 320 GB/s memory bandwidth) | All CUDA work |

Setup on the Mac:

```bash
brew install libomp open-mpi        # OpenMP runtime for Apple clang, plus MPI
# compile with OpenMP:
clang -O3 -march=native -Xpreprocessor -fopenmp \
  -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp \
  src/cpu/*.c -o bin/matmul_cpu
```

On Colab: `!nvcc -O3 -arch=sm_75 matmul.cu -o matmul && ./matmul` (T4 is compute capability 7.5).

## The optimisation ladder

Each rung is one small, separate function. You keep every version so you can show the jump.

### CPU (C, on the M3)

| # | Version | The idea it teaches |
|---|---|---|
| C0 | Naive `i-j-k` loops | Baseline. Strided access to `B` thrashes the cache. |
| C1 | Loop reorder `i-k-j` | Same maths, contiguous memory access. Often a large speedup from one line. |
| C2 | Cache blocking (tiling) | Reuse data while it is still in L1/L2. Sweep the tile size and plot it. |
| C3 | SIMD (vectorisation) | Check the compiler auto-vectorises (`-Rpass=loop-vectorize`), or use NEON intrinsics. |
| C4 | OpenMP threads | Parallel speedup and its limits. |
| C5 | Apple Accelerate `cblas_sgemm` | The "vendor ceiling" you compare against. |

### GPU (CUDA, on the Colab T4)

| # | Version | The idea it teaches |
|---|---|---|
| G0 | Naive, one thread per output element | Baseline GPU kernel. |
| G1 | Coalesced memory access | Why thread-to-data mapping matters. |
| G2 | Shared-memory tiling | The GPU version of cache blocking from C2. |
| G3 | Register tiling (each thread computes several outputs) | Raising arithmetic intensity. |
| G4 | cuBLAS `cublasSgemm` | The vendor ceiling. |

The best public walkthrough of G0 to G3 is Simon Boehm's
[How to Optimize a CUDA Matmul Kernel](https://siboehm.com/articles/22/CUDA-MMM).
Read it, but write your own code and explain your own numbers.

### Stretch (pick at most one)

- **MPI distributed GEMM** (SUMMA or Cannon's algorithm) with 4 to 8 processes on the
  Mac. This is the most "Trinity-aligned" stretch because MPI is compulsory there.
- **Apple Metal kernel** on the M3 GPU, to compare unified memory against the T4's
  discrete memory.

## What to measure (this is what makes it HPC, not just coding)

1. **GFLOP/s** for every version, for N = 128, 256, 512, 1024, 2048, 4096.
   GEMM does `2·N³` floating-point operations.
2. **Percent of peak.** Compare against the vendor library and the hardware's theoretical peak.
3. **Roofline plot.** Plot arithmetic intensity against GFLOP/s for each version
   ([Williams, Waterman & Patterson, 2009](https://doi.org/10.1145/1498765.1498785)).
   This one chart shows *why* each optimisation helped.
4. **Thread scaling.** OpenMP speedup for 1 to 8 threads.
5. **CPU vs GPU crossover.** GPU time with and without host-to-device copies.
   Find the N where the GPU starts to win.
6. **FP32 vs FP64.** The T4 runs FP64 far slower than FP32. Scientific HPC usually
   needs FP64, so this becomes a real discussion point.
7. **Correctness.** Compare every version against a reference result with a relative
   error tolerance. Report the error, not just "it works".

Run each timing several times, report the median, and note the compiler flags.

## Three findings that will make the project *yours*

Good statements quote something the applicant discovered, not something they read.
These are likely places for a genuine discovery:

- **Mixed cores on the M3.** With 8 OpenMP threads and `schedule(static)`, the 4
  fast cores may finish and then wait for the 4 slow ones. Compare `static` against
  `dynamic`, and 4 threads against 8. Explaining this is a real hardware insight.
- **The transfer tax.** For small matrices the GPU may lose to the CPU once copy
  time is included. The crossover size is a concrete number you can quote.
- **The last 20%.** Your best hand-written kernel will probably stall well short of
  cuBLAS or Accelerate. Write down *what you think is missing*. That gap is the
  honest reason you want the MSc.

## Suggested repo layout

```
GPU Programming/
├── README.md              # results summary + headline plots
├── docs/
│   ├── project-plan.md    # this file
│   ├── sop-guide.md       # statement of purpose guide
│   └── report.pdf         # final 4–6 page technical report
├── src/cpu/               # one file per version: naive.c, reorder.c, blocked.c, omp.c ...
├── src/gpu/               # matmul.cu with kernels G0–G3 + cuBLAS
├── bench/                 # timing harness, writes results/*.csv
├── tests/                 # correctness checks against a reference
├── notebooks/colab.ipynb  # reproducible CUDA run
└── plots/                 # GFLOP/s, roofline, scaling, crossover charts
```

## Timeline: 2-day sprint (version 1 is already built)

The working skeleton exists: CPU ladder C0 to C5, correctness tests, benchmark, plots,
and a ready-to-run Colab notebook for the GPU ladder G0 to G5. What is left:

| When | Task | Done when |
|---|---|---|
| Day 1, morning | Read every kernel in `src/` until you can explain each line out loud | You can explain why C1 beats C0 without notes |
| Day 1, afternoon | Run `notebooks/colab_gpu.ipynb` on a free T4, save `results/gpu.csv`, run `make plots` | GPU charts appear in `plots/` |
| Day 1, evening | Fill in the GPU numbers and "what I learned" in the README | README has no TODOs |
| Day 2, morning | Write a 1 to 2 page report: question, method, 4 charts, findings, open questions | `docs/report.md` exists |
| Day 2, afternoon | Push to GitHub, draft the statement using `docs/sop-guide.md` | Repo link works; first draft written |

Later, if you have time before applying: roofline chart, MPI version, a Metal kernel.

Trinity's next intake is **September 2027**. Applications close **31 July 2027**, but
places can fill early, so aim to apply around **February to March 2027**. That leaves
time for this plan before you write the statement.

## Key references

- Goto & van de Geijn, *Anatomy of High-Performance Matrix Multiplication*, ACM TOMS, 2008.
- Williams, Waterman & Patterson, *Roofline: An Insightful Visual Performance Model*, CACM, 2009.
- Simon Boehm, [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM).
- Trinity MSc HPC [course page](https://www.tcd.ie/courses/postgraduate/courses/high-performance-computing-msc--pgraddip/) and [module list](https://www.maths.tcd.ie/postgraduate/masters/modules/).
