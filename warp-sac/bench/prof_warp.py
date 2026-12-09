import sys, warp as wp
sys.path.insert(0, ".")
wp.config.quiet = True
from warpsac.envs import MultiPendulum
from warpsac.sac import SAC, SACConfig
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
k = int(sys.argv[2]) if len(sys.argv) > 2 else 1
B = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
prec = sys.argv[4] if len(sys.argv) > 4 else 'tf32'
env = MultiPendulum(N, k)
agent = SAC(env, SACConfig(num_envs=N, batch_size=B, precision=prec))
for _ in range(10):
    agent.run(train=False, random_actions=True)
for _ in range(3):
    agent.run(train=True)
wp.synchronize()
for _ in range(20):
    agent.run(train=True)
wp.synchronize()
