"""Probe: does a smaller default block_dim speed up MJWarp's step for small batches?"""
import sys, time
import warp as wp
import warp._src.context as ctx
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry
env_id = sys.argv[1]; nworld = int(sys.argv[2]); bd = int(sys.argv[3])
env = env_registry.get(env_id).env_builder(nworld=nworld)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
if bd > 0:
    orig = ctx.launch
    def patched(kernel, dim, *a, **k):
        if "block_dim" not in k or k["block_dim"] in (None, 256):
            if not getattr(kernel.adj, "_uses_tiles_probe", False) and "tile" not in kernel.key:
                k["block_dim"] = bd
        return orig(kernel, dim, *a, **k)
    ctx.launch = patched; wp.launch = patched
mjw.step(m, d); wp.synchronize()
with wp.ScopedCapture() as cap:
    mjw.step(m, d)
for _ in range(10): wp.capture_launch(cap.graph)
wp.synchronize(); best = 1e9
for _ in range(5):
    t0 = time.perf_counter()
    for _ in range(200): wp.capture_launch(cap.graph)
    wp.synchronize(); best = min(best, (time.perf_counter() - t0) / 200)
print(f"{env_id} nworld={nworld} block_dim={bd if bd>0 else 'default'}: {best*1e6:.1f} us/step")
