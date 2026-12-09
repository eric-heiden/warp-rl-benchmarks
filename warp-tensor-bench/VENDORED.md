# warp-tensor-bench: original code (not a fork)

Written for this study. These scripts started on the Warp branch as `tools/tensor_bench/` and were moved here
(local repository, snapshot at commit `fc9773c`) when the branch was trimmed to library code only. They compare basic
tensor workloads (GEMMs, element-wise chains, LayerNorm + softmax, MLP training steps, RL policy and actuator
networks) between Warp and PyTorch under CUDA graphs. `RESULTS.md` has the measured table.

Differences from the version on the Warp branch:

* `mlp_gemm.py`: the fused-epilogue option (`fused_epilogue=True`, GELU `aux` / `grad_aux` epilogues of `wp.gemm`) no
  longer works, because the trimmed branch removed those epilogues; the default is now the unfused path, which is
  also the one the reported numbers used.
* `__pycache__` is no longer tracked.
