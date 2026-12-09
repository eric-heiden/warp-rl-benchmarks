import sys, collections
import warp as wp
from wpg.train import make
from wpg.ppo import PPO
wp.config.quiet = True
env, cfg = make(sys.argv[1] if len(sys.argv) > 1 else "CartpoleBalance", 4096, 0, "full")
ppo = PPO(env, cfg)
ppo.iteration(); wp.synchronize()
for phase, fn in [("rollout", ppo.rollout), ("returns+update", lambda: (ppo.compute_returns(), ppo.update()))]:
    wp.timing_begin(cuda_filter=wp.TIMING_ALL)
    fn()
    res = wp.timing_end()
    agg = collections.defaultdict(lambda: [0, 0.0])
    for r in res:
        name = r.name.split(" ")[-1] if "kernel" in r.name else r.name
        name = name.rsplit("_", 1)[0] if name[-8:].isalnum() and "_" in name else name
        agg[name][0] += 1; agg[name][1] += r.elapsed
    tot = sum(v[1] for v in agg.values())
    print(f"== {phase}: {tot:.2f} ms GPU (event-timed), {sum(v[0] for v in agg.values())} activities")
    for k, (c, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:14]:
        print(f"  {t:8.3f} ms {c:5d}x  {k}")
