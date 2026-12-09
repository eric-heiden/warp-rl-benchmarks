import time, numpy as np, warp as wp
from warp_nn import linalg
wp.config.quiet = True
import warp_nn.nn as nn
from warp_nn.modules.layers.fused_mlp import FusedMLP
def bench(fn, reps=50):
    fn(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(reps): fn()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); t0 = time.perf_counter()
    for _ in range(20): wp.capture_launch(c.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 20 / reps * 1e6
for fi, fo in [(8, 1), (2, 32), (32, 32), (64, 64), (48, 64), (64, 12)]:
    lin = nn.Linear(fi, fo)
    fused = FusedMLP([lin], [None])
    row = []
    for B in [1, 50, 4096, 32768]:
        x = wp.array(np.random.rand(B, fi).astype(np.float32), device="cuda:0")
        y = wp.empty((B, fo), dtype=float, device="cuda:0")
        b = lin.bias.data.reshape((fo,))
        tg = bench(lambda: linalg.gemm(x, lin.weight.data, y, trans_b=True, bias=b))
        tf = bench(lambda: fused(x, y))
        y2 = wp.empty_like(y); linalg.gemm(x, lin.weight.data, y2, trans_b=True, bias=b); fused(x, y)
        err = np.abs(y.numpy() - y2.numpy()).max()
        row.append(f"B={B}: gemm {tg:5.1f} fused {tf:5.1f} (err {err:.0e})")
    print(f"{fi:3d}->{fo:3d}  " + " | ".join(row), flush=True)
