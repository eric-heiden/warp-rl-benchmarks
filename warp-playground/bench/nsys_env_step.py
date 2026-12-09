import sys
import warp as wp
from wpg import compat
from wpg.train import make
from wpg.ppo import PPO
wp.config.quiet = True
what = sys.argv[1] if len(sys.argv) > 1 else "env"
import os
env, cfg = make(os.environ.get("ENV", "CartpoleBalance"), int(os.environ.get("NENV", "4096")), 0, "full")
ppo = PPO(env, cfg)
ppo.iteration(); wp.synchronize()
from wpg.ppo import k_act
def one_step():
    x = ppo.norm_a.apply(env.obs, ppo.obs_in); xc = ppo.norm_c.apply(ppo._cobs_src, ppo.cobs_in)
    mu = ppo.actor.forward(x, ppo.act_bufs); v = ppo.critic.forward(xc, ppo.crit_bufs)
    wp.launch(k_act, ppo.N, [mu, v, ppo.ps.p_views[ppo.std_idx], env.obs, ppo.rng_ctr, 0, 0, ppo.actions, ppo.buf_obs, ppo.buf_act, ppo.buf_mu, ppo.buf_logp, ppo.buf_val])
    env.step(ppo.actions)
    ppo.norm_a.update(env.obs); ppo.norm_c.update(ppo._cobs_src)
fn = {"env": lambda: env.step(ppo.actions), "update": lambda: (ppo.compute_returns(), ppo.update()), "rollstep": one_step}[what]
with compat.scoped_capture() as c:
    fn()
for _ in range(3): wp.capture_launch(c.graph)
wp.synchronize()
import ctypes
cudart = ctypes.CDLL("libcuda.so.1")
cudart.cuProfilerStart()
for _ in range(int(os.environ.get("REPS", "20"))): wp.capture_launch(c.graph)
wp.synchronize()
cudart.cuProfilerStop()
