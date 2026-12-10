#!/usr/bin/env bash
# Create the benchmark environment on a Linux machine: released warp-lang, ../warp-nn, cuBLAS 13, CUTLASS DSL, PyTorch.
set -euo pipefail
cd "$(dirname "$0")"
uv venv -q -p 3.12 .venv
uv pip install -q --python .venv/bin/python "warp-lang==1.20.0" "nvidia-cublas>=13" "nvidia-cutlass-dsl[cu13]==4.9.0" numpy torch
uv pip install -q --python .venv/bin/python -e ../warp-nn
.venv/bin/python fetch_cutlass.py
