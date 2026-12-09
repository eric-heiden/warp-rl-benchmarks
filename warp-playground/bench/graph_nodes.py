"""Count kernel nodes in a captured mjw.step graph."""
import ctypes, sys
import warp as wp
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry
env_id = sys.argv[1] if len(sys.argv) > 1 else "CartpoleBalance"
env = env_registry.get(env_id).env_builder(nworld=4096)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
mjw.step(m, d); wp.synchronize()
with wp.ScopedCapture() as cap:
    mjw.step(m, d)
libcuda = ctypes.CDLL("libcuda.so.1")
n = ctypes.c_size_t(0)
r = libcuda.cuGraphGetNodes(ctypes.c_void_p(cap.graph.graph.value if hasattr(cap.graph.graph, "value") else cap.graph.graph), None, ctypes.byref(n))
print(env_id, "graph nodes:", n.value, "rc", r)

class KP(ctypes.Structure):
    _fields_ = [("func", ctypes.c_void_p), ("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
                ("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint), ("smem", ctypes.c_uint),
                ("params", ctypes.c_void_p), ("extra", ctypes.c_void_p)]
nodes = (ctypes.c_void_p * n.value)()
libcuda.cuGraphGetNodes(ctypes.c_void_p(cap.graph.graph.value if hasattr(cap.graph.graph, "value") else cap.graph.graph), nodes, ctypes.byref(n))
import collections
types = collections.Counter(); grids = collections.Counter()
for nd in nodes:
    t = ctypes.c_int(); libcuda.cuGraphNodeGetType(ctypes.c_void_p(nd), ctypes.byref(t)); types[t.value] += 1
    if t.value == 0:
        kp = KP(); rc = libcuda.cuGraphKernelNodeGetParams_v2(ctypes.c_void_p(nd), ctypes.byref(kp))
        grids[(kp.gx * kp.gy * kp.gz, kp.bx)] += 1
print("node types (0=kernel,1=memcpy,2=memset):", dict(types))
print("kernel (blocks, blockdim) histogram:", sorted(grids.items(), key=lambda x: -x[1])[:15])
