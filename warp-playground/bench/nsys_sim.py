import ctypes, sys
import warp as wp
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry
env_id, nworld = sys.argv[1], int(sys.argv[2])
env = env_registry.get(env_id).env_builder(nworld=nworld)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
# step a bit so contacts exist
for _ in range(50): mjw.step(m, d)
wp.synchronize()
with wp.ScopedCapture() as c:
    mjw.step(m, d)
for _ in range(3): wp.capture_launch(c.graph)
wp.synchronize()
lib = ctypes.CDLL("libcuda.so.1"); lib.cuProfilerStart()
for _ in range(20): wp.capture_launch(c.graph)
wp.synchronize(); lib.cuProfilerStop()
print("nacon", d.nacon.numpy(), "nefc mean", d.nefc.numpy().mean())
