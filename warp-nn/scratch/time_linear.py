import time, numpy as np, warp as wp
wp.config.quiet = True
import warp_nn.nn as nn
import warp_nn.modules.layers.linear as L
print("use_gemm fn:", L._use_gemm, "env", L._GEMM_ENV, "cuBLASLt", L.linalg.is_cublaslt_available())
lin = nn.Linear(256, 256)
x = wp.array(np.random.rand(4096, 256).astype(np.float32), device="cuda:0")
print("use_gemm(x) =", L._use_gemm(x))
y = lin(x); wp.synchronize()
with wp.ScopedCapture() as c:
    lin(x)
for _ in range(3): wp.capture_launch(c.graph)
wp.synchronize(); t0 = time.perf_counter()
for _ in range(100): wp.capture_launch(c.graph)
wp.synchronize(); print("Linear 4096x256x256 fwd us:", (time.perf_counter() - t0) / 100 * 1e6)
