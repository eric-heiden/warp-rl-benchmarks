#!/bin/bash
# Final Warp runs after the sampler fix, then XMimic's evaluator on both.
cd "$(dirname "$0")/.."
.venv-warp/bin/python train_warp.py --iterations 3500 --overlap 0 --log_dir runs/warp_seq > runs/warp_seq.log 2>&1
.venv-warp/bin/python train_warp.py --iterations 3500 --overlap 1 --log_dir runs/warp_ovl > runs/warp_ovl.log 2>&1
cd third_party/xmimic
for r in warp_seq warp_ovl; do
  JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-$HOME/.cache/xmimic/jax} ../../.venv-jax/bin/python -m xmimic.evaluate ../../runs/$r --reps 4 > ../../runs/eval_$r.log 2>&1
done
echo finished
