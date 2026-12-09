# Warp tensor benchmarks and probes

Moved out of the `eric/warp-tensor` Warp branch (was `tools/tensor_bench/`) so the branch carries only library
changes. They run with the released `warp-lang` and `../warp-nn` (the GEMMs are `warp_nn.linalg.gemm`, the same
cuBLASLt calls as the branch's `wp.gemm`, with which `RESULTS.md`, the numbers of the All-Warp RL Training report, was
measured).
