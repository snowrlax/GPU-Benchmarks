# CPU side builds on macOS (Apple clang + Homebrew libomp + Accelerate).
# GPU side is built on Google Colab, see notebooks/colab_gpu.ipynb.
CC       := clang
OMP      := $(shell brew --prefix libomp 2>/dev/null)
CFLAGS   := -O3 -mcpu=native -std=c11 -Wall -Wextra -Xpreprocessor -fopenmp -I$(OMP)/include
LDFLAGS  := -L$(OMP)/lib -lomp -framework Accelerate
CPU_SRC  := src/cpu/common.c src/cpu/naive.c src/cpu/reorder.c src/cpu/blocked.c src/cpu/blas.c
PYTHON   := .venv/bin/python

.PHONY: all test bench bench-quick plots notebook clean

all: bin/bench bin/test_kernels

bin/bench: $(CPU_SRC) src/cpu/bench.c src/cpu/*.h | bin
	$(CC) $(CFLAGS) $(CPU_SRC) src/cpu/bench.c -o $@ $(LDFLAGS)

bin/test_kernels: $(CPU_SRC) tests/test_kernels.c src/cpu/*.h | bin
	$(CC) $(CFLAGS) $(CPU_SRC) tests/test_kernels.c -o $@ $(LDFLAGS)

bin:
	mkdir -p bin

test: bin/test_kernels
	./bin/test_kernels

bench: bin/bench
	./bin/bench all > results/cpu.csv

bench-quick: bin/bench
	./bin/bench all --quick > results/cpu_quick.csv

plots:
	$(PYTHON) scripts/plot.py

notebook:
	$(PYTHON) scripts/make_notebook.py

clean:
	rm -rf bin
