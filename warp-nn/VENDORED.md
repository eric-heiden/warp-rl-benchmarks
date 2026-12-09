# Vendored: Warp NN (with a performance study)

| | |
|---|---|
| Upstream | https://github.com/NVIDIA/warp-nn (Apache-2.0) |
| Base | `develop` at `7413c22` (2026-11-08, "Add global cache with separate storage for each module and ONNX operation"), i.e. release 0.4.1 plus three develop commits |
| This snapshot | local study branch `eric/perf-study` at `392551d` (never pushed upstream), plus the untracked `scratch/` directory |


## Changes compared to upstream

Seven commits on top of the base (35 files, +2,421 / −117 lines in `warp_nn/`, `benchmarks/` and `examples/`):

| Commit | Change |
|---|---|
| `88de727` | Fuse small MLPs (`modules/layers/fused_mlp.py`) and recurrent cells (`_small_rnn.py`) into per-sample kernels; `Linear` uses `wp.gemm` (cuBLASLt) when available |
| `7808167` | Fused LayerNorm / RMSNorm / GroupNorm (`_fused_norm.py`), BatchNorm (`_fused_batch_norm.py`), softmax / log-softmax (`activations/_fused_softmax.py`), pooling (`_pooling.py`, `_row_mean.py`, `max_pool.py`, `global_pool.py`) and dropout kernels; cuBLASLt recurrent layers (`_gemm_rnn.py`); a direct convolution backward (`_conv_backward.py`); a fused multi-tensor Adam (`optimizers/_multi_tensor.py`, `adam.py`) |
| `480875a` | Convolution channel blocking adapted to small batches; one warp per row in the norm / softmax forward kernels |
| `c5d3655` | Hand-written backward passes for the GEMM-based recurrent layers and cells (`lstm.py`, `gru.py`, `rnn.py`, `*_cell.py`) |
| `3864e2e` | `wp.gemm(record_tape=False)` in the recurrent layers' recorded forward pass |
| `4a6d0c1` | Build the fused Adam tensor table and fused-MLP sizes eagerly, never during a CUDA graph capture (a captured host-to-device copy read freed host memory) |
| `392551d` | Use `wp.gemm` only when cuBLASLt is available (`wp.is_cublaslt_available()`), otherwise the existing tile paths |

Smaller edits:

* `utils/config.py`: `set_allow_tf32()` / `WARP_NN_ALLOW_TF32=1` to allow TF32 in the cuBLASLt GEMMs
* `modules/layers/sequential.py`: detects small `Linear` + activation stacks and runs them through `FusedMLP`
  (disable with `WARP_NN_FUSE_MLP=0`; not used while a tape records)
* `benchmarks/benchmark_modules.py`: `--warp-tf32` option, to compare at matched precision with PyTorch's TF32 default
* `examples/vae/main.py`: the BCE and KL losses reduce a tile per thread block with one atomic per block, instead of
  one atomic on the same address per element

`git diff 7413c22..392551d` on a clone of upstream shows the exact patch.

After the study, the cuBLASLt GEMM moved from the Warp branch into this package as `warp_nn.linalg.gemm`
(`warp_nn/linalg/`, tests in `tests/linalg/`): the same plans, epilogues (bias, ReLU, bias gradient), mixed
precision, batches, autotuning, `wp.Tape` support and CUDA-graph capture as the branch's `wp.gemm`, called through
`ctypes` on Warp's streams, so it works with the released `warp-lang`. It loads cuBLASLt from the `nvidia-cublas`
wheels (`pip install warp-nn[cublas]`, or `[cublas-cu12]` for CUDA 12 builds of Warp) or a CUDA toolkit
(`WARP_CUBLASLT_PATH` overrides), and falls back to Warp kernels without it, or for problems cuBLASLt rejects.
`Linear` and the recurrent layers use it (`scratch/linalg_speed.py` times it against the branch). The study's
measurements used the branch's `wp.gemm`. The fused tile kernels work with stock Warp.

## Added files not in upstream: `scratch/`

Benchmark, correctness and report scripts of the study (untracked in the study branch):

* `bench_adam.py`, `bench_vae.py`, `prof_*.py`, `time_linear.py`, `gemm_shapes.py`: workload timings and profiles
* `check_*.py`: correctness checks of every fused kernel against the original modules and PyTorch
* `compare.py`, `mod_table.py`, `newton_table.py`: comparison tables from benchmark JSON
* `run_with_pdl.py`: the same benchmarks with programmatic dependent launch
* `results/`: benchmark outputs (`full` = develop baseline, `stock118` = Linear/MLP with stock Warp 1.18, `newton_base`)
* `report/`: generator of the study report (`gen.py <results dir> <out.html> extra.json`)

## How it was run

```bash
cd warp-nn
PYTHONPATH=. ../mujoco_playground/.venv/bin/python -m benchmarks.benchmark_modules \
    --cuda-graph [--no-baseline] [--warp-tf32] --categories <...> --format json
PYTHONPATH=. ../mujoco_playground/.venv/bin/python -m benchmarks.benchmark_newton_networks --cuda-graph --format json
```

The study ran with a checkout of the Warp branch first on `PYTHONPATH` (see `../warp/VENDORED.md`). Tests: install `hypothesis onnx
pytest pytest-xdist` into a separate target directory, add it to `PYTHONPATH`, and run `pytest -n 6` (about 20 minutes;
two float16 GELU extreme-value failures are pre-existing on develop).
