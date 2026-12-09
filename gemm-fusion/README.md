# gemm-fusion: would a CUTLASS or cuTile GEMM help FlashNeRD?

Measured on the RTX 4090 of the second machine (see the top-level README); the report's RTX 4090 section, "Would a
CUTLASS or cuTile GEMM help FlashNeRD?", shows the results. BF16 operands, FP32 accumulation, best of 10 replays of a
CUDA graph of 20 calls after the GPU reached its boost clock (the desktop GPU is shared with other applications).

| File | What it does |
|---|---|
| `make_fused_gemm.py` | Derives `fused_gemm.py` from CUTLASS's CuTe DSL Ampere tensor-core GEMM example: configurable CTA tile and pipeline stages, a fix for output tiles narrower than 128 columns, and `swiglu=True`, a dual GEMM that writes silu(gate) · up from registers (gate and up weight columns interleaved in blocks of half the tile width; the main loop is unchanged) |
| `bench_cutlass.py` | FlashNeRD's GEMM shapes with cuBLASLt (`warp_nn.linalg.gemm`) and CUTLASS (best of six tiles), and the SwiGLU projection unfused (cuBLASLt + a Warp kernel) and fused (CUTLASS) |
| `bench_cutile.py` | The same shapes and the fused SwiGLU projection with cuTile, and the fused SwiGLU backward GEMM (gate and up gradients in the epilogue) |
| `flash_parts.py` | The pieces of the Warp FlashNeRD (`../warp-flashnerd`) that a fused SwiGLU GEMM would replace, per block |
| `gen_tables.py`, `assemble_report.py` | The report's tables and the inserted section |
| `probe_tiles.py`, `cutile_probe.py` | Single-configuration checks in a fresh process |
| `results_*.jsonl`, `*.log` | Measurements |

Setup:

* CUTLASS: `nvidia-cutlass-dsl` 4.8.1 in a Python 3.12 environment with PyTorch 2.11.0+cu130, under WSL2. The
  example is `examples/python/CuTeDSL/cute/ampere/kernel/dense_gemm/tensorop_gemm.py` of
  https://github.com/NVIDIA/cutlass at `cd9d8a7` (BSD-3-Clause); `python make_fused_gemm.py <that file> fused_gemm.py`.
  The CTA tile 256 × 128 crashes and tiles with bN = 64 give wrong results in this example; `bench_cutlass.py`
  checks every configuration against PyTorch and skips them.
* cuTile: `cuda-tile` 1.8.1 with `nvidia-cuda-tileiras`, `nvidia-cuda-nvcc` and `nvidia-nvvm` pinned to 13.4 (the
  driver's CUDA version; the 13.5 compiler's cubins and mixed 13.4 / 13.5 packages fail), natively on Windows: under
  WSL2, loading cuTile's kernels fails with `CUDA_ERROR_JIT_COMPILER_NOT_FOUND`, because WSL's driver libraries do not
  include the PTX JIT library.
* cuBLASLt: the measurements used `wp.gemm` of the Warp branch (`../warp`) in both environments, which measured the
  same within 2%. The scripts now call `warp_nn.linalg.gemm` (`../warp-nn`), which makes the same cuBLASLt calls with
  the released `warp-lang` and times the same (`../warp-nn/scratch/linalg_speed.py`).
* `results_flash_parts.jsonl`: `flash_parts.py` on newton-neural's FlashNeRD (`../warp-flashnerd`) with the released
  `warp-lang` 1.20.0, natively on Windows, measured after the CUTLASS and cuTile runs.
