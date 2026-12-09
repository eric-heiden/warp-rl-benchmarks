import sys, time
import warp as wp
from wpg import compat
import mujoco_warp as mjw
from wpg.train import make
from wpg.ppo import PPO, k_act, k_inc
wp.config.quiet = True
env, cfg = make("CartpoleBalance", 4096, 0, "full")
ppo = PPO(env, cfg)
ppo.iteration(); wp.synchronize()

def tgraph(fn, iters=100):
    fn(); wp.synchronize()
    with compat.scoped_capture() as c:
        fn()
    for _ in range(5): wp.capture_launch(c.graph)
    wp.synchronize(); best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(iters): wp.capture_launch(c.graph)
        wp.synchronize(); best = min(best, (time.perf_counter() - t0) / iters)
    return best * 1e6

def policy():
    x = env.obs
    mu = ppo.actor.forward(x, ppo.act_bufs); v = ppo.critic.forward(x, ppo.crit_bufs)
    wp.launch(k_act, ppo.N, [mu, v, ppo.ps.p_views[ppo.std_idx], env.obs, ppo.rng_ctr, 0, 0, ppo.actions, ppo.buf_obs, ppo.buf_act, ppo.buf_mu, ppo.buf_logp, ppo.buf_val])
print(f"mjw.step            {tgraph(lambda: mjw.step(env.m, env.d)):8.1f} us")
print(f"mjw.forward         {tgraph(lambda: mjw.forward(env.m, env.d)):8.1f} us")
print(f"env.step (full)     {tgraph(lambda: env.step(ppo.actions)):8.1f} us")
print(f"policy inference    {tgraph(policy):8.1f} us")
print(f"one actor forward   {tgraph(lambda: ppo.actor.forward(env.obs, ppo.act_bufs)):8.1f} us")
print(f"rollout (24 steps)  {tgraph(ppo.rollout, 20):8.1f} us")
print(f"update              {tgraph(lambda: (ppo.compute_returns(), ppo.update()), 20):8.1f} us")
