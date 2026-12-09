#!/bin/bash
# learning curves (return every 200 iterations) for every framework, TF32 and bf16, default configuration
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd $REPO/warp-sac
export PYTHONPATH=${WARP_PATH:+$WARP_PATH:}$REPO/warp-nn:.
PY=${TORCH_PY:-$REPO/mujoco_playground/.venv/bin/python}
JAX=${JAX_PY:-$REPO/env/jax-rl/bin/python}
for prec in tf32 bf16; do
  $PY train.py --iterations 1200 --log-every 200 --precision $prec --json results/curve_warp_$prec.json > /dev/null 2>&1
  $PY baselines/torch_sac.py --mode compile+graph --iterations 1200 --log-every 200 --precision $prec --json results/curve_torch_$prec.json > /dev/null 2>&1
  $JAX baselines/jax_sac.py --iterations 1200 --log-every 200 --precision $prec --json results/curve_jax_$prec.json > /dev/null 2>&1
done
echo CURVES_DONE
