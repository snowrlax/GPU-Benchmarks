# CPU benchmark builds on macOS (Apple clang + Homebrew libomp + Accelerate) and on Linux
# (clang + libomp + OpenBLAS). The GPU benchmark builds wherever nvcc is installed
# (a Linux box with an NVIDIA card, or Google Colab via notebooks/colab_gpu.ipynb).
#
# Results and plots go to a per-machine folder so runs on different hardware never mix:
#   macOS -> results/ and plots/          (the original Apple M3 runs)
#   Linux -> results/linux/ and plots/linux/
# Override with e.g.  make bench RESULTS_DIR=results/beast PLOTS_DIR=plots/beast
UNAME_S  := $(shell uname -s)
CC       := clang
CPU_SRC  := src/cpu/common.c src/cpu/naive.c src/cpu/reorder.c src/cpu/blocked.c src/cpu/blas.c
PYTHON   := .venv/bin/python
NVCC     ?= nvcc
GPU_ARCH ?= native

ifeq ($(UNAME_S),Darwin)
  OMP         := $(shell brew --prefix libomp 2>/dev/null)
  CFLAGS      := -O3 -mcpu=native -std=c11 -Wall -Wextra -Xpreprocessor -fopenmp -I$(OMP)/include
  LDFLAGS     := -L$(OMP)/lib -lomp -framework Accelerate
  RESULTS_DIR ?= results
  PLOTS_DIR   ?= plots
  PLOT_ARGS   ?=
else
  # clang (not gcc): reorder.c uses '#pragma clang loop' to keep C1 scalar; gcc ignores it.
  # _POSIX_C_SOURCE exposes clock_gettime/CLOCK_MONOTONIC under strict -std=c11 on glibc.
  CFLAGS      := -O3 -march=native -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -fopenmp
  LDFLAGS     := -fopenmp -lopenblas -lm
  RESULTS_DIR ?= results/linux
  PLOTS_DIR   ?= plots/linux
  CPU_LABEL   := $(shell lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)
  # Hybrid CPUs (e.g. i9-14900K: 8 P-cores) can mark where E-cores join: make plots PERF_CORES=8
  PERF_CORES  ?= 0
  PLOT_ARGS   ?= --cpu-label "$(CPU_LABEL)" --perf-cores $(PERF_CORES)
endif

.PHONY: all test bench bench-quick gpu gpu-bench gpu-quick specs venv embed-venv embed-bench plots notebook clean

all: bin/bench bin/test_kernels

bin/bench: $(CPU_SRC) src/cpu/bench.c src/cpu/*.h | bin
	$(CC) $(CFLAGS) $(CPU_SRC) src/cpu/bench.c -o $@ $(LDFLAGS)

bin/test_kernels: $(CPU_SRC) tests/test_kernels.c src/cpu/*.h | bin
	$(CC) $(CFLAGS) $(CPU_SRC) tests/test_kernels.c -o $@ $(LDFLAGS)

bin/matmul_gpu: src/gpu/matmul.cu | bin
	$(NVCC) -O3 -arch=$(GPU_ARCH) -o $@ $< -lcublas

bin $(RESULTS_DIR):
	mkdir -p $@

test: bin/test_kernels
	./bin/test_kernels

# Write to a .tmp file first so an interrupted run never clobbers good results.
bench: bin/bench | $(RESULTS_DIR)
	./bin/bench all > $(RESULTS_DIR)/cpu.csv.tmp && mv $(RESULTS_DIR)/cpu.csv.tmp $(RESULTS_DIR)/cpu.csv

bench-quick: bin/bench | $(RESULTS_DIR)
	./bin/bench all --quick > $(RESULTS_DIR)/cpu_quick.csv

gpu: bin/matmul_gpu

gpu-bench: bin/matmul_gpu | $(RESULTS_DIR)
	./bin/matmul_gpu > $(RESULTS_DIR)/gpu.csv.tmp && mv $(RESULTS_DIR)/gpu.csv.tmp $(RESULTS_DIR)/gpu.csv

gpu-quick: bin/matmul_gpu | $(RESULTS_DIR)
	./bin/matmul_gpu 512 > $(RESULTS_DIR)/gpu_quick.csv

specs: | $(RESULTS_DIR)
	sh scripts/specs.sh > $(RESULTS_DIR)/specs.txt
	cat $(RESULTS_DIR)/specs.txt

venv:
	python3 -m venv .venv && $(PYTHON) -m pip install --quiet matplotlib

# Semantic-search embedding job, CPU (thread sweep) vs GPU. Separate venv: PyTorch is ~3 GB.
embed-venv:
	python3 -m venv .venv-embed && .venv-embed/bin/python -m pip install --quiet -r requirements-embed.txt

embed-bench: | $(RESULTS_DIR)
	.venv-embed/bin/python scripts/embed_bench.py --out $(RESULTS_DIR)/embed.csv

plots:
	$(PYTHON) scripts/plot.py --results $(RESULTS_DIR) --plots $(PLOTS_DIR) $(PLOT_ARGS)

notebook:
	$(PYTHON) scripts/make_notebook.py

clean:
	rm -rf bin
