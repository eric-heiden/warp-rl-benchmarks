import sys, time
t0 = time.perf_counter()
import warp as wp
wp.config.quiet = True
wp.init()
sys.path.insert(0, ".")
from warpsac.envs import MultiPendulum
from warpsac.sac import SAC, SACConfig
prec = sys.argv[1] if len(sys.argv) > 1 else "tf32"
env = MultiPendulum(1024, 1)
agent = SAC(env, SACConfig(num_envs=1024, precision=prec))
t1 = time.perf_counter()
agent.run(train=False, random_actions=True); agent.run(train=False, random_actions=True)
agent.run(train=True); agent.run(train=True)  # eager (compile + cuBLASLt plans), then capture
wp.synchronize()
t2 = time.perf_counter()
print(f"{prec}: import+init+setup {t1 - t0:.1f} s, first iterations incl. compile/plans/capture {t2 - t1:.1f} s, total {t2 - t0:.1f} s")
