"""Time a semantic-search embedding job on the CPU (across thread counts) and on the GPU.

Embeds the first N news articles of the public AG News dataset with a standard
sentence-transformers model, checks the GPU embeddings against the CPU ones, and writes
one CSV row per run.

usage: .venv-embed/bin/python scripts/embed_bench.py [--n 20000] [--threads 1,2,4,8,16,24,32]
                                                     [--out results/linux/embed.csv]
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

DATASET = "fancyzhx/ag_news"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WARMUP_DOCS = 512
CHECK_DOCS = 1000
MIN_COSINE = 0.999  # GPU and CPU must give (numerically) the same embeddings


@dataclass(frozen=True)
class Run:
    device: str
    threads: int
    n_docs: int
    seconds: float

    @property
    def docs_per_s(self) -> float:
        return self.n_docs / self.seconds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=20_000, help="number of documents to embed")
    p.add_argument("--threads", default="1,2,4,8,16,24,32", help="CPU thread counts to try")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--out", default="results/linux/embed.csv")
    args = p.parse_args()
    try:
        args.thread_list = sorted({int(t) for t in args.threads.split(",") if t.strip()})
    except ValueError:
        p.error("--threads must be a comma-separated list of integers, e.g. 1,4,8")
    if args.n < CHECK_DOCS or args.batch_size < 1 or not args.thread_list or min(args.thread_list) < 1:
        p.error(f"need --n >= {CHECK_DOCS}, --batch-size >= 1 and thread counts >= 1")
    return args


def load_docs(n: int) -> list[str]:
    split = load_dataset(DATASET, split="train")
    if n > len(split):
        sys.exit(f"--n {n} is larger than the dataset ({len(split)} documents)")
    return list(split.select(range(n))["text"])


def encode(model: SentenceTransformer, docs: list[str], batch_size: int) -> np.ndarray:
    return model.encode(docs, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False)


def timed_encode(model: SentenceTransformer, docs: list[str], batch_size: int,
                 device: str) -> tuple[float, np.ndarray]:
    encode(model, docs[:WARMUP_DOCS], batch_size)  # untimed warm-up (allocations, kernels)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    emb = encode(model, docs, batch_size)
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - t0, emb


def run_cpu(model_name: str, docs: list[str], threads: list[int],
            batch_size: int) -> tuple[list[Run], np.ndarray]:
    model = SentenceTransformer(model_name, device="cpu")
    runs, reference = [], None
    for t in threads:
        torch.set_num_threads(t)
        print(f"cpu threads={t:<3d} ...", file=sys.stderr, flush=True)
        secs, emb = timed_encode(model, docs, batch_size, "cpu")
        runs.append(Run("cpu", t, len(docs), secs))
        print(f"  {secs:8.2f} s  {len(docs) / secs:9.1f} docs/s", file=sys.stderr)
        reference = emb if reference is None else reference
    return runs, reference


def run_gpu(model_name: str, docs: list[str], batch_size: int) -> tuple[Run, np.ndarray]:
    model = SentenceTransformer(model_name, device="cuda")
    print("gpu ...", file=sys.stderr, flush=True)
    secs, emb = timed_encode(model, docs, batch_size, "cuda")
    print(f"  {secs:8.2f} s  {len(docs) / secs:9.1f} docs/s", file=sys.stderr)
    return Run(f"gpu_{torch.cuda.get_device_name(0).replace(' ', '_')}", 0, len(docs), secs), emb


def check_match(cpu_emb: np.ndarray, gpu_emb: np.ndarray) -> float:
    """Lowest cosine similarity between CPU and GPU embeddings of the same document."""
    cos = np.sum(cpu_emb[:CHECK_DOCS] * gpu_emb[:CHECK_DOCS], axis=1)  # rows are unit vectors
    return float(cos.min())


def write_csv(path: Path, runs: list[Run], model_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "threads", "model", "n_docs", "time_s", "docs_per_s"])
        for r in runs:
            w.writerow([r.device, r.threads, model_name, r.n_docs, f"{r.seconds:.4f}",
                        f"{r.docs_per_s:.1f}"])
    print(f"wrote {path}", file=sys.stderr)


def summarise(cpu_runs: list[Run], gpu_run: Run, min_cos: float) -> None:
    best = min(cpu_runs, key=lambda r: r.seconds)
    one = next(r for r in cpu_runs if r.threads == min(r.threads for r in cpu_runs))
    print(f"\n{gpu_run.n_docs} documents")
    print(f"  CPU, {one.threads} thread(s): {one.seconds:8.2f} s")
    print(f"  CPU, best ({best.threads} threads): {best.seconds:8.2f} s "
          f"({one.seconds / best.seconds:.1f}x over {one.threads} thread(s))")
    print(f"  GPU:                {gpu_run.seconds:8.2f} s "
          f"({best.seconds / gpu_run.seconds:.1f}x faster than the best CPU run)")
    print(f"  CPU/GPU embeddings: min cosine similarity {min_cos:.6f}")


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available to PyTorch: cannot run the GPU half of the benchmark")
    docs = load_docs(args.n)
    cpu_runs, cpu_emb = run_cpu(args.model, docs, args.thread_list, args.batch_size)
    gpu_run, gpu_emb = run_gpu(args.model, docs, args.batch_size)
    min_cos = check_match(cpu_emb, gpu_emb)
    write_csv(Path(args.out), [*cpu_runs, gpu_run], args.model)
    summarise(cpu_runs, gpu_run, min_cos)
    if min_cos < MIN_COSINE:
        sys.exit(f"FAIL: CPU and GPU embeddings differ (min cosine {min_cos:.6f} < {MIN_COSINE})")


if __name__ == "__main__":
    main()
