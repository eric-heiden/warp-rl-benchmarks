import sys, collections
import warp as wp
import mujoco_warp as mjw
from mujoco_playground._src.rl import env_registry
env_id = sys.argv[1] if len(sys.argv) > 1 else "CartpoleBalance"
env = env_registry.get(env_id).env_builder(nworld=4096)
sim = env.device_layer.sim
m, d = sim.warp_model, sim.warp_data
for _ in range(3): mjw.step(m, d)
wp.synchronize()
wp.timing_begin(cuda_filter=wp.TIMING_ALL)
for _ in range(10): mjw.step(m, d)
res = wp.timing_end()
agg = collections.defaultdict(lambda: [0, 0.0])
for r in res:
    agg[r.name][0] += 1; agg[r.name][1] += r.elapsed
tot = sum(v[1] for v in agg.values()) / 10
print(f"{env_id}: total GPU time per step {tot*1000:.1f} us over {sum(v[0] for v in agg.values())/10:.0f} activities")
for k, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:25]:
    print(f"{t/10*1000:8.1f} us  {c/10:5.1f}x  {k}")
