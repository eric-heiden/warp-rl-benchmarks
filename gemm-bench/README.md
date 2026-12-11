# GEMM backends for `warp_nn.linalg.gemm`

Benchmarks that decide which GEMM implementations `warp_nn.linalg.gemm` should use:

* **RL-sized layers** (`bench_rl.py`): every GEMM of a linear layer (forward, input gradient, weight gradient) for
  batches of 256 to 65,536 rows and layers from 64 → 256 to 1024 → 1024, in BF16, FP16 and FP32. cuBLASLt (its top
  heuristic algorithm and the best of all its candidates) against CUTLASS CuTe DSL kernels (tensor-core GEMM with nine
  tile configurations, SIMT SGEMM, the sm_120 TMA GEMM), plus cuBLASLt TF32 and BF16x9 for FP32 inputs.
* **FP64** (`bench_fp64.py`): square products from n = 512 to 16,384 with native DGEMM, cuBLASLt's fixed-point
  emulation (`CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT`: fixed retained bits, dynamic bits and the PERFORMANT strategy)
  and an Ozaki scheme II implementation on INT8 tensor cores written in Warp (`gemmbench/ozaki.py`).

Every result is checked against exact products (`gemmbench/reference.py`). Times are medians of CUDA graph replays
(`gemmbench/timing.py`).

Results of four GPUs (RTX 4090, L40, L4, one MIG 1g.24gb partition of an RTX PRO 6000 Blackwell Server Edition) are in
`results/raw/`, and the report built from them is `results/report.html`.

## Running

Linux (`setup_linux.sh` creates `.venv` with `warp-lang` 1.20, `nvidia-cublas` 13, `nvidia-cutlass-dsl` 4.9 and PyTorch,
installs `../warp-nn` and fetches the CUTLASS example kernels):

```bash
./setup_linux.sh
./run_all.sh            # checks, RL sweep and FP64 sweep into results/raw/<gpu>_*.jsonl
```

Windows or by hand, in an environment with the same packages:

```bash
python fetch_cutlass.py                              # CUTLASS 4.9.0 example kernels into gemmbench/_cutlass (patched)
python check_impls.py results/raw/<gpu>_check.json   # correctness of every implementation on a few shapes
python bench_rl.py results/raw/<gpu>_rl.jsonl        # --quick, --precisions, --backends sm120 --static, --large-only
python bench_fp64.py results/raw/<gpu>_fp64.jsonl    # --sizes, --kinds, --only performant
python analyze.py results/raw results/summary.json
python make_report.py results/summary.json results/report.html
```

Run the benchmarks on an otherwise idle GPU: `bench_rl.py` records how many other processes used the GPU around each
problem (`other_gpu_processes`, -1 where `nvidia-smi` cannot tell); discard and re-run problems where it is positive.

## Files

| File | What it is |
|---|---|
| `gemmbench/lt.py` | cuBLASLt matmul plans through `ctypes` with all heuristic candidates, compute types and the FP64 emulation descriptor |
| `gemmbench/cutlass_impl.py` | CUTLASS CuTe DSL kernels compiled per tile configuration (and per shape with `static=True`) |
| `gemmbench/ozaki.py` | Ozaki scheme II on INT8: Warp kernels for scaling, residues and CRT reconstruction, cuBLASLt INT8 GEMMs |
| `gemmbench/reference.py`, `timing.py` | exact sampled references and error measures; CUDA graph timing and machine description |
| `fetch_cutlass.py` | downloads the CuTe DSL examples and patches the Ampere tensor-core GEMM for configurable tiles |
| `analyze.py`, `charts.py`, `make_report.py`, `report_template.html`, `report_text.py` | summaries, Pareto fronts and the report |
