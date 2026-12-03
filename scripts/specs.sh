#!/bin/sh
# Print the hardware and toolchain this benchmark ran on, so every result is reproducible.
# usage: sh scripts/specs.sh > results/linux/specs.txt   (or: make specs)

section() { printf '\n===== %s\n' "$1"; }
run() { "$@" 2>/dev/null || echo "(not available: $1)"; }

section "date / host"
date -u '+%Y-%m-%dT%H:%M:%SZ'
uname -srm
grep -E '^(PRETTY_NAME)=' /etc/os-release 2>/dev/null

section "CPU"
if command -v lscpu >/dev/null 2>&1; then
    lscpu | grep -E '^(Model name|Architecture|Socket\(s\)|Core\(s\) per socket|Thread\(s\) per core|CPU\(s\)|CPU max MHz|CPU min MHz|L1d cache|L2 cache|L3 cache|NUMA node\(s\))'
else
    sysctl -n machdep.cpu.brand_string hw.ncpu 2>/dev/null
fi
printf 'SIMD flags: '
grep -o -w -E 'avx|avx2|fma|avx512f|avx512_bf16|neon|asimd' /proc/cpuinfo 2>/dev/null | sort -u | tr '\n' ' '
echo
printf 'cpufreq governor: '
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "(unknown)"

section "memory"
run free -h
if sudo -n true 2>/dev/null; then
    sudo dmidecode -t memory | grep -E '^\s+(Size|Speed|Configured Memory Speed|Type):' | grep -v 'No Module' | sort | uniq -c
else
    echo "(RAM speed needs root: sudo dmidecode -t memory)"
fi

section "GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap,clocks.max.sm,clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max --format=csv
    echo
    echo "processes currently on the GPU (should be empty while benchmarking):"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
else
    echo "(nvidia-smi not found)"
fi

section "toolchain"
run clang --version | head -1
run gcc --version | head -1
if command -v nvcc >/dev/null 2>&1; then nvcc --version | tail -2; else echo "(nvcc not found)"; fi
echo "BLAS / OpenMP libraries:"
ldconfig -p 2>/dev/null | grep -E 'libopenblas|libcblas|libomp\.so|libgomp\.so' | awk '{print "  " $1}' | sort -u
