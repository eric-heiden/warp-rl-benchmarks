"""Prototype: capture mjw.step with a graph-owned arena allocator (no alloc/free graph nodes)."""
import ctypes, sys, time
import warp as wp
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry

class GraphArena:
    """Bump allocator with free-list reuse over memory reserved before capture (single-stream capture)."""
    def __init__(self, device, capacity):
        self.device = wp.get_device(device)
        self.buf = wp.empty(capacity, dtype=wp.uint8, device=self.device)
        self.base, self.cap, self.off = self.buf.ptr, capacity, 0
        self.free = {}
        self.fallback = self.device.current_allocator
        self.overflow = 0
    def allocate(self, n):
        n = (n + 255) & ~255
        lst = self.free.get(n)
        if lst:
            return lst.pop()
        if self.off + n <= self.cap:
            p = self.base + self.off; self.off += n; return p
        self.overflow += n
        return self.fallback.allocate(n)
    def deallocate(self, p, n):
        if self.base <= p < self.base + self.cap:
            self.free.setdefault((n + 255) & ~255, []).append(p)
        else:
            self.fallback.deallocate(p, n)

def nodes(graph):
    libcuda = ctypes.CDLL("libcuda.so.1"); n = ctypes.c_size_t(0)
    g = graph.graph.value if hasattr(graph.graph, "value") else graph.graph
    libcuda.cuGraphGetNodes(ctypes.c_void_p(g), None, ctypes.byref(n)); return n.value

def bench(graph, iters=200):
    for _ in range(10): wp.capture_launch(graph)
    wp.synchronize(); best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters): wp.capture_launch(graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / iters)
    return best * 1e6

env_id = sys.argv[1] if len(sys.argv) > 1 else "CartpoleBalance"
nworld = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
env = env_registry.get(env_id).env_builder(nworld=nworld)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
mjw.step(m, d); wp.synchronize()
with wp.ScopedCapture() as cap:
    mjw.step(m, d)
print(f"{env_id} warp {wp.__version__} baseline: nodes {nodes(cap.graph)}  {bench(cap.graph):.1f} us/step")
arena = GraphArena("cuda:0", 256 << 20)
with wp.ScopedAllocator("cuda:0", arena):
    with wp.ScopedCapture() as cap2:
        mjw.step(m, d)
print(f"{env_id} arena: nodes {nodes(cap2.graph)}  {bench(cap2.graph):.1f} us/step  (arena used {arena.off/1e6:.2f} MB, overflow {arena.overflow})")
