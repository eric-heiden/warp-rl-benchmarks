#!/usr/bin/env bash
# Run the checks and both sweeps; results go to results/raw/<gpu>_*.jsonl.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
GPU=$($PY -c "import torch; print(torch.cuda.get_device_name().replace('NVIDIA ', '').replace(' ', '_'))")
mkdir -p results/raw
$PY check_impls.py results/raw/${GPU}_check.json > results/raw/${GPU}_check.log 2>&1
$PY bench_rl.py results/raw/${GPU}_rl.jsonl > results/raw/${GPU}_rl.log 2>&1
$PY bench_fp64.py results/raw/${GPU}_fp64.jsonl > results/raw/${GPU}_fp64.log 2>&1
echo done > results/raw/${GPU}_done
