#!/bin/bash
# Tensor workloads of the report on a second machine: the PyTorch side, then every Warp probe; logs in results_rtx4090/.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=$ROOT/mujoco_playground/.venv/bin/python
cd $ROOT/warp-tensor-bench
mkdir -p results_rtx4090
export PYTHONPATH=${WARP_PATH:+$WARP_PATH:}$ROOT/warp-nn:.
$PY bench_torch.py > results_rtx4090/torch.log 2>&1 && cp results_torch.json results_rtx4090/results_torch.json && git checkout -q results_torch.json
for p in probe_gemm probe_ew probe_lnsm2 probe_mlp_big probe_rl_gemm probe_tile_mlp probe_overhead; do
  $PY $p.py > results_rtx4090/$p.log 2>&1
done
# the Warp side of the RL policy rows (wpg.nn MLP on wp.gemm)
(cd $ROOT/warp-playground && PYTHONPATH=$PYTHONPATH:$ROOT/warp-playground $PY bench/tensor_rl_mlp.py $ROOT/warp-tensor-bench/results_rtx4090/warp_rl_mlp.json > $ROOT/warp-tensor-bench/results_rtx4090/tensor_rl_mlp.log 2>&1)
echo TENSOR_DONE
