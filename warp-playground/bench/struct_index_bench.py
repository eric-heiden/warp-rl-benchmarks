"""Microbenchmark: runtime-indexed reads of struct vector fields vs plain arrays (G1 action kernel pattern)."""
import time, numpy as np, warp as wp
wp.config.quiet = True
NJ = 29
vecJ = wp.types.vector(length=NJ, dtype=float)
vecJi = wp.types.vector(length=NJ, dtype=int)
@wp.struct
class C:
    scale: vecJ
    offset: vecJ
    ids: vecJi
@wp.kernel(enable_backward=False)
def k_struct(a: wp.array2d[float], c: C, out: wp.array2d[float]):
    i, j = wp.tid()
    out[i, c.ids[j]] = a[i, j] * c.scale[j] + c.offset[j]
@wp.kernel(enable_backward=False)
def k_arrays(a: wp.array2d[float], ids: wp.array[int], scale: wp.array[float], offset: wp.array[float], out: wp.array2d[float]):
    i, j = wp.tid()
    out[i, ids[j]] = a[i, j] * scale[j] + offset[j]
n = 4096
a = wp.array(np.random.randn(n, NJ).astype(np.float32)); out = wp.zeros_like(a)
c = C(); c.scale = vecJ(*np.random.rand(NJ)); c.offset = vecJ(*np.random.rand(NJ)); c.ids = vecJi(*np.random.permutation(NJ))
ids = wp.array(np.array(c.ids), dtype=int); sc = wp.array(np.array(c.scale), dtype=float); of = wp.array(np.array(c.offset), dtype=float)
def bench(f, nk=200):
    f(); wp.synchronize()
    with wp.ScopedCapture() as g:
        for _ in range(nk): f()
    wp.capture_launch(g.graph); wp.synchronize(); t0 = time.perf_counter()
    for _ in range(5): wp.capture_launch(g.graph)
    wp.synchronize(); return (time.perf_counter() - t0) / 5 / nk * 1e6
print(f"struct fields: {bench(lambda: wp.launch(k_struct, (n, NJ), [a, c, out])):.2f} us/launch")
print(f"plain arrays : {bench(lambda: wp.launch(k_arrays, (n, NJ), [a, ids, sc, of, out])):.2f} us/launch")
