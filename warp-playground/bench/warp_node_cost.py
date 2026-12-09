import time, numpy as np, warp as wp
from wpg import compat
wp.config.quiet = True
import sys
if len(sys.argv) > 1: wp.config.cuda_output = sys.argv[1]
import os
if os.environ.get("LEAN"): wp.config.default_grid_stride = False
if os.environ.get("PDL"): compat.set_pdl(True)
@wp.kernel
def k1(a: wp.array[float], b: wp.array[float]):
    i = wp.tid()
    a[i] = a[i] * 0.999 + b[i]
@wp.kernel
def k2(a: wp.array2d[float], b: wp.array2d[float]):
    i, j = wp.tid()
    a[i, j] = a[i, j] * 0.999 + b[i, j]
n = 8192
import os
if os.environ.get('NOPOOL'): wp.set_mempool_enabled('cuda:0', False)
a1, b1 = wp.zeros(n, dtype=float), wp.zeros(n, dtype=float)
a2, b2 = wp.zeros((4096, 2), dtype=float), wp.zeros((4096, 2), dtype=float)
def bench(fn, nk=300):
    fn(); wp.synchronize()
    with wp.ScopedCapture() as c:
        for _ in range(nk): fn()
    for _ in range(3): wp.capture_launch(c.graph)
    wp.synchronize(); best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20): wp.capture_launch(c.graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 20 / nk)
    return best * 1e6
print(f"warp 1D trivial: {bench(lambda: wp.launch(k1, n, [a1, b1])):.2f} us/node")
print(f"warp 2D trivial: {bench(lambda: wp.launch(k2, (4096, 2), [a2, b2])):.2f} us/node")
print(f"warp 2D trivial bd=64: {bench(lambda: wp.launch(k2, (4096, 2), [a2, b2], block_dim=64)):.2f} us/node")
