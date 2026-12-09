import ctypes, os, time, numpy as np, warp as wp
wp.config.quiet = True
wp.init()
rt = wp._src.context.runtime
dev = wp.get_device("cuda:0")
core = rt.core
mod = core.wp_cuda_load_module(dev.context, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdl/rawk.cubin").encode())
fn = core.wp_cuda_get_kernel(dev.context, mod, b"rawA")
n = 8192
a = wp.zeros(n, dtype=float); b = wp.zeros(n, dtype=float)
pa, pb, pn = ctypes.c_void_p(a.ptr), ctypes.c_void_p(b.ptr), ctypes.c_int(n)
args = (ctypes.c_void_p * 3)(ctypes.addressof(pa), ctypes.addressof(pb), ctypes.addressof(pn))
libcuda = ctypes.CDLL("libcuda.so.1")
def launch():
    r = libcuda.cuLaunchKernel(ctypes.c_void_p(fn), (n + 255) // 256, 1, 1, 256, 1, 1, 0, ctypes.c_void_p(dev.stream.cuda_stream), args, None)
    assert r == 0, r
nk = 300
launch(); wp.synchronize()
with wp.ScopedCapture() as c:
    for _ in range(nk): launch()
for _ in range(3): wp.capture_launch(c.graph)
wp.synchronize(); best = 1e9
for _ in range(5):
    t0 = time.perf_counter()
    for _ in range(20): wp.capture_launch(c.graph)
    wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 20 / nk)
print(f"raw nvcc kernel launched inside Warp's context/stream/graph: {best*1e6:.2f} us/node")
