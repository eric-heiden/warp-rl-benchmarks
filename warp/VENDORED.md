# Vendored: NVIDIA Warp (as a patch series)

| | |
|---|---|
| Upstream | https://github.com/NVIDIA/warp (Apache-2.0) |
| Base | `main` at `416577971d0c39e8ea2fbe6d0894229b749125cd` (2026-11-09, "Record bsr_compress() in CPU graph capture and saved graphs [GH-2272]") |
| Branch | `eric/warp-tensor` on the fork https://github.com/eric-heiden/warp (public), at `4eeddb15b` (the patches reproduce its tree; the fork has 22–23 after 24–25, as `ee8bc3fe2` and `bfba1caf1`) |

The projects of this repository now run with the released `warp-lang`: the GEMM moved into `../warp-nn` as
`warp_nn.linalg.gemm`, and capture arenas and PDL are optional (`../warp-playground/wpg/compat.py`). This branch is the
record of what the report's measurements ran on.

Warp itself is not copied here (300 MB with build artifacts). `patches/` holds the branch as `git format-patch` output,
26 commits from the base. Patches 1–18 (to `ab05b24f5`) are the branch the RTX PRO 6000 results used; 19–21 (to `43b65936d`) are what the RTX 4090 results used; 22–23 were found while measuring on that machine (23 for its PDL check); 24–25 are the fork's `70a1ee47b` and `fea5bf345` (`wp.func` activations, ASV benchmarks), which `../warp-mimic`'s results used on top of 1–21; 26 (`4eeddb15b`) removes the `wp.func` activations again, because as a second kernel after the GEMM they were no faster than a `wp.launch`. To rebuild it:

```bash
git clone https://github.com/NVIDIA/warp && cd warp
git checkout -b eric/warp-tensor 416577971d0c39e8ea2fbe6d0894229b749125cd
git am ../warp-rl-benchmarks/warp/patches/*.patch      # or: git fetch https://github.com/eric-heiden/warp eric/warp-tensor
bash ../warp-rl-benchmarks/tools/build_warp.sh .       # native build (CUDA 12.9 toolkit), then put it first on PYTHONPATH
```

## Changes compared to upstream (net effect of the 26 commits)

* **`wp.gemm`** (`warp/_src/gemm.py`, `warp/native/cublaslt.cpp`): a dense GEMM backed by cuBLASLt, loaded at
  runtime with `dlopen` (no link-time dependency). One cached plan per shape and pointer alignment, autotuned over the
  top heuristic candidates on first use; one kernel launch per call, CUDA-graph capturable.
  `out = act(alpha * op(a) @ op(b) + bias) + beta * out` with transposes, strided rows, 3D batched operands,
  FP16 / BF16 / FP32 / FP64, mixed precision (16-bit operands, FP32 output), a fused bias, a fused ReLU (differentiable on `wp.Tape`
  since patch 24), and the fused bias gradient of a
  weight-gradient GEMM (`bias_grad`). Differentiable through `wp.Tape` (`record_tape=False` opts
  out). CPU arrays, devices without cuBLASLt and API captures use a built-in Warp kernel with the same arguments.
  `wp.is_cublaslt_available()`; `cublas-cu12` / `cublas-cu13` extras in `pyproject.toml`.
* **Capture arenas**: `wp.ScopedCapture(static_alloc=True)` / `wp.capture_begin(static_alloc=True)` serve allocations
  made during a capture from graph-owned memory instead of graph alloc / free nodes, so code that allocates
  temporaries can run inside conditional graph bodies (`warp/_src/context.py`, `warp/native/warp.cu`).
* **Programmatic dependent launch**: `wp.config.enable_pdl` launches kernels with PDL attributes and makes them wait
  at their start (`warp/config.py`, `warp/native/warp.cu`, `cuda_util.*`, `builtin.h`, codegen), on compute capability
  9.0 and newer only (patch 23: below 9.0 the attribute alone made each captured launch about 5x slower on an RTX 4090).
* **Runtime-indexed struct vector / matrix fields** are read in place instead of copying the whole value to local
  memory (`warp/_src/codegen.py`, `warp/native/vec.h`, `mat.h`).
* **Faster tile reductions in one-warp blocks** (no new API): in CUDA tile blocks with `block_dim <= 32`,
  `wp.tile_extract` reads register tiles with warp shuffles instead of forcing them into shared memory (forward and
  adjoint), and full-warp `tile_sum` / `tile_max` / `tile_min` / `tile_reduce` use an xor butterfly
  (`warp/native/tile.h`, `tile_reduce.h`, `warp/_src/builtins.py`; codegen records the target backend).
* **Saved graphs keep cuBLASLt** (patch 19): API captures record `wp.gemm` as a native GEMM operation, which
  `wp.capture_load` plans again with the loading process's cuBLASLt. Patch 20 sums batched bias gradients on cuBLASLt
  as the fallback does; patch 21 loads the newest cuBLASLt that the driver and GPUs support.
* **Windows** (patch 22): the cuBLASLt wrapper builds with MSVC (`NOMINMAX`, `WP_API` on the exported entry point).
* ASV benchmarks for `wp.gemm` layers with and without the fused ReLU (patch 25, `asv/benchmarks/`).
* Tests: `warp/tests/test_gemm.py`, `warp/tests/cuda/test_capture_static_alloc.py`, `warp/tests/cuda/test_pdl.py`,
  `warp/tests/test_struct_vec_index.py`, `test_tile_extract_register` in `warp/tests/tile/test_tile_load_extract.py`;
  changelog fragments in `changelog/`; docs entries for `gemm` and `is_cublaslt_available`.

## Experiments that the series adds and later removes

The history keeps them; the final tree does not contain them:

* `tools/tensor_bench/` (commits 1–3): benchmark probes, moved out in the last commit, now in `../warp-tensor-bench`.
* `wp.gemm` GELU forward / backward epilogues with `aux` / `grad_aux` buffers: removed as narrow and unused.
* `wp.func` activations in `wp.gemm` (patch 24): a generated kernel launched after the GEMM, removed by patch 26
  until a `wp.func` can be fused into the GEMM itself.
* `wp.warp_sum` / `wp.warp_max` built-ins and ReLU-bitmask GEMM epilogues (`wp.gemm_relu_mask_shape`): added for the
  NeRD kernels, then replaced by the general one-warp tile reduction path above (commit `a882523fb` reverts them).

The native library grows by about 12 KB compared with upstream built with the same flags.
