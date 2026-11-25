"""Turn results/cpu.csv (and results/gpu.csv, if present) into charts in plots/.

usage: .venv/bin/python scripts/plot.py
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, PLOTS = ROOT / "results", ROOT / "plots"


def load(path):
    if not path.exists():
        return []
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["n"], r["threads"], r["tile"] = int(r["n"]), int(r["threads"]), int(r["tile"])
        r["time_s"], r["gflops"] = float(r["time_s"]), float(r["gflops"])
    return rows


def series(rows, experiment, key="kernel"):
    """Group rows of one experiment into {series_name: [(x, row), ...]}."""
    out = defaultdict(list)
    for r in rows:
        if r["experiment"] == experiment:
            out[r[key]].append(r)
    return out


def save(fig, name):
    PLOTS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=150)
    plt.close(fig)
    print(f"wrote plots/{name}")


def plot_ladder(rows, title, name):
    fig, ax = plt.subplots(figsize=(8, 5))
    for kernel, pts in sorted(series(rows, "ladder").items()):
        pts.sort(key=lambda r: r["n"])
        ax.plot([r["n"] for r in pts], [r["gflops"] for r in pts], marker="o", label=kernel)
    ax.set(xscale="log", yscale="log", xlabel="matrix size N (N x N)", ylabel="GFLOP/s (log)",
           title=title)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([128, 256, 512, 1024, 2048, 4096], labels=["128", "256", "512", "1k", "2k", "4k"])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, name)


def plot_tiles(cpu):
    pts = sorted((r for r in cpu if r["experiment"] == "tiles"), key=lambda r: r["tile"])
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r["tile"] for r in pts], [r["gflops"] for r in pts], marker="o")
    ax.set(xscale="log", xlabel="tile size (floats per side)", ylabel="GFLOP/s",
           title=f"Cache blocking: tile-size sweep, N={pts[0]['n']}, 1 thread")
    ax.set_xticks([r["tile"] for r in pts], labels=[str(r["tile"]) for r in pts])
    ax.grid(True, alpha=0.3)
    save(fig, "cpu_tiles.png")


def plot_threads(cpu):
    groups = series(cpu, "threads", key="schedule")
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for schedule, pts in sorted(groups.items()):
        pts.sort(key=lambda r: r["threads"])
        base = pts[0]["time_s"]
        ax.plot([r["threads"] for r in pts], [base / r["time_s"] for r in pts], marker="o",
                label=f"schedule({schedule})")
    max_t = max(r["threads"] for pts in groups.values() for r in pts)
    ax.plot([1, max_t], [1, max_t], "k--", alpha=0.4, label="ideal (linear)")
    ax.axvline(4.5, color="grey", alpha=0.3)
    ax.text(4.6, 1.2, "beyond 4 threads, the\nefficiency cores join in", fontsize=8, color="grey")
    n = next(iter(groups.values()))[0]["n"]
    ax.set(xlabel="OpenMP threads", ylabel="speedup vs 1 thread",
           title=f"OpenMP scaling on Apple M3 (4P + 4E cores), N={n}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "cpu_threads.png")


def best_by_n(rows, kernels):
    """For each N, the fastest time among the given kernels."""
    best = {}
    for r in rows:
        if r["experiment"] == "ladder" and r["kernel"] in kernels:
            best[r["n"]] = min(best.get(r["n"], float("inf")), r["time_s"])
    return best


def plot_cpu_vs_gpu(cpu, gpu):
    transfer = defaultdict(float)
    for r in gpu:
        if r["experiment"] == "transfer":
            transfer[r["n"]] += r["time_s"]
    lines = {
        "CPU: my best (OpenMP)": best_by_n(cpu, {"C4_openmp"}),
        "CPU: Apple Accelerate": best_by_n(cpu, {"C5_accelerate_blas"}),
        "GPU: my best kernel": best_by_n(gpu, {"G2_shared_tiling", "G3_register_tiling"}),
        "GPU: cuBLAS": best_by_n(gpu, {"G4_cublas_fp32"}),
    }
    lines["GPU: cuBLAS + copies"] = {n: t + transfer[n] for n, t in lines["GPU: cuBLAS"].items()}
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, pts in lines.items():
        ns = sorted(pts)
        style = "--" if "copies" in label else "-"
        ax.plot(ns, [pts[n] * 1e3 for n in ns], style, marker="o", label=label)
    ax.set(xscale="log", yscale="log", xlabel="matrix size N", ylabel="time (ms, log)",
           title="Who wins? CPU vs GPU, including the cost of copying data to the GPU")
    sizes = sorted({n for pts in lines.values() for n in pts})
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(sizes, labels=[str(n) for n in sizes])
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "cpu_vs_gpu.png")


def print_summary(rows, label):
    largest = defaultdict(lambda: None)
    for r in rows:
        if r["experiment"] == "ladder":
            cur = largest[r["kernel"]]
            if cur is None or r["n"] > cur["n"]:
                largest[r["kernel"]] = r
    print(f"\n{label}: GFLOP/s at the largest N each kernel ran")
    for kernel in sorted(largest):
        r = largest[kernel]
        print(f"  {kernel:22s} N={r['n']:5d}  {r['gflops']:10.1f} GFLOP/s  err={r['rel_error']}")


def main():
    cpu, gpu = load(RESULTS / "cpu.csv"), load(RESULTS / "gpu.csv")
    if not cpu:
        sys.exit("results/cpu.csv not found: run `make bench` first")
    plot_ladder(cpu, "CPU ladder on Apple M3: GFLOP/s by optimisation step", "cpu_ladder.png")
    plot_tiles(cpu)
    plot_threads(cpu)
    print_summary(cpu, "CPU")
    if gpu:
        plot_ladder(gpu, f"GPU ladder on {gpu[0]['device'][4:]}: GFLOP/s by step", "gpu_ladder.png")
        plot_cpu_vs_gpu(cpu, gpu)
        print_summary(gpu, "GPU")
    else:
        print("\nresults/gpu.csv not found: GPU charts skipped (run notebooks/colab_gpu.ipynb)")


if __name__ == "__main__":
    main()
