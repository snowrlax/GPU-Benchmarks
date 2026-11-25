"""Build notebooks/colab_gpu.ipynb from src/gpu/matmul.cu so the two never drift apart."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = (ROOT / "src/gpu/matmul.cu").read_text()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text}


cells = [
    md("# GPU matrix multiplication ladder\n\n"
       "1. **Runtime → Change runtime type → T4 GPU** (free tier).\n"
       "2. **Runtime → Run all**.\n"
       "3. The last cell downloads `gpu.csv`. Save it as `results/gpu.csv` in the repo, "
       "then run `make plots` on your Mac."),
    code("!nvidia-smi"),
    code("%%writefile matmul.cu\n" + SOURCE),
    code("!nvcc -O3 -arch=native -o matmul matmul.cu -lcublas || nvcc -O3 -arch=sm_75 -o matmul matmul.cu -lcublas"),
    code("!./matmul > gpu.csv && column -t -s, gpu.csv"),
    code("from google.colab import files\nfiles.download('gpu.csv')"),
]

notebook = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"}},
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = ROOT / "notebooks/colab_gpu.ipynb"
out.write_text(json.dumps(notebook, indent=1))
print(f"wrote {out.relative_to(ROOT)}")
