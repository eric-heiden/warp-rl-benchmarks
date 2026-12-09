import sys, collections
import warp as wp
import warp._src.context as ctx
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry
env_id = sys.argv[1] if len(sys.argv) > 1 else "CartpoleBalance"
env = env_registry.get(env_id).env_builder(nworld=4096)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
mjw.step(m, d); wp.synchronize()
cnt = collections.Counter()
orig = ctx.launch
def patched(kernel, *a, **k):
    cnt[getattr(kernel, "key", str(kernel))] += 1
    return orig(kernel, *a, **k)
ctx.launch = patched; wp.launch = patched
orig_t = ctx.launch_tiled
def patched_t(kernel, *a, **k):
    cnt["tiled:" + getattr(kernel, "key", str(kernel))] += 1
    return orig_t(kernel, *a, **k)
ctx.launch_tiled = patched_t; wp.launch_tiled = patched_t
mjw.step(m, d); wp.synchronize()
print("total launches", sum(cnt.values()), "unique", len(cnt))
for k, v in cnt.most_common(60): print(v, k)
