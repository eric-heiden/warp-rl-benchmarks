"""Time warp_nn.linalg.gemm in CUDA graphs on a few shapes (BF16 operands, FP32 accumulation)."""

import time

import numpy as np
import warp as wp

from warp_nn import linalg

wp.config.quiet = True
wp.init()
print("cuBLASLt", linalg.cublaslt_version())


def graph_ms(fn, per=20, reps=10):
    fn()
    wp.synchronize_device()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.3:  # boost clock
        fn()
        wp.synchronize_device()
    with wp.ScopedCapture() as cap:
        for _ in range(per):
            fn()
    best = 1e9
    for _ in range(reps):
        wp.synchronize_device()
        t0 = time.perf_counter()
        wp.capture_launch(cap.graph)
        wp.synchronize_device()
        best = min(best, (time.perf_counter() - t0) / per * 1e3)
    return best


rng = np.random.default_rng(0)
for name, (m, n, k, ta, tb, out_dtype) in {
    "packed projection 65536 x 2688, K 512": (65536, 2688, 512, False, False, wp.bfloat16),
    "packed projection 4096 x 2688, K 512": (4096, 2688, 512, False, False, wp.bfloat16),
    "input gradient 65536 x 512, K 2688 (B^T)": (65536, 512, 2688, False, True, wp.bfloat16),
    "weight gradient 512 x 2688, K 65536 (A^T, FP32 out)": (512, 2688, 65536, True, False, wp.float32),
}.items():
    a = wp.array(rng.standard_normal((k, m) if ta else (m, k)).astype(np.float32) * 0.1, dtype=wp.bfloat16)
    b = wp.array(rng.standard_normal((n, k) if tb else (k, n)).astype(np.float32) * 0.1, dtype=wp.bfloat16)
    c = wp.zeros((m, n), dtype=out_dtype)
    print(f"{name:52s} {graph_ms(lambda: linalg.gemm(a, b, c, trans_a=ta, trans_b=tb)) * 1e3:8.1f} us")
