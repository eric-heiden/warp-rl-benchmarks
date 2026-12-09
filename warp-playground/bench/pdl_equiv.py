import os, sys, numpy as np
import warp as wp
from wpg import compat
if os.environ.get("PDL"): compat.set_pdl(True)
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry
env_id = sys.argv[1]; nworld = int(sys.argv[2])
env = env_registry.get(env_id).env_builder(nworld=nworld)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
rng = np.random.default_rng(0)
ctrl = wp.array(rng.uniform(-1, 1, d.ctrl.shape).astype(np.float32), device="cuda:0")
wp.copy(d.ctrl, ctrl)
with wp.ScopedCapture() as c:
    mjw.step(m, d)
for _ in range(300): wp.capture_launch(c.graph)
np.save(sys.argv[3], np.concatenate([d.qpos.numpy().ravel(), d.qvel.numpy().ravel()]))
