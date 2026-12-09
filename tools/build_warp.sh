#!/bin/bash
# Build Warp's native libraries for a checkout of the eric/warp-tensor branch (quick build, CUDA 12.9 toolkit).
# Usage: tools/build_warp.sh <warp checkout> [CUDA 12.9 root, default ~/opt/cuda-12.9]
set -e
WARP_DIR=${1:?usage: build_warp.sh <warp checkout> [cuda root]}
CUDA_ROOT=${2:-$HOME/opt/cuda-12.9}
cd "$WARP_DIR"
export CPATH=$CUDA_ROOT/targets/x86_64-linux/include LIBRARY_PATH=$CUDA_ROOT/targets/x86_64-linux/lib
WARP_CUDA_PATH=$CUDA_ROOT uv run build_lib.py --quick
