"""Distribution of per-world Newton iterations (d.solver_niter) during rollouts."""
import os, sys, numpy as np, warp as wp
wp.config.quiet = True
import mujoco_warp as mjw
from wpg.train import make
from wpg.ppo import PPO
env_name = sys.argv[1]
env, cfg = make(env_name, int(sys.argv[2]), 0, "full")
ppo = PPO(env, cfg)
for _ in range(int(sys.argv[3]) if len(sys.argv) > 3 else 1):
    ppo.iteration()
d = env.d
hist = []
orig = mjw.step
def stepper(m, dd):
    orig(m, dd)
    hist.append(dd.solver_niter.numpy().copy())
import wpg.envs.g1_tracking, wpg.envs.pick_cube, wpg.envs.cartpole
for mod in (wpg.envs.g1_tracking, wpg.envs.pick_cube, wpg.envs.cartpole):
    mod.mjw.step = stepper
ppo.rollout()
for mod in (wpg.envs.g1_tracking, wpg.envs.pick_cube, wpg.envs.cartpole):
    mod.mjw.step = orig
h = np.stack(hist)
print(f"{env_name}: substeps {h.shape[0]}, worlds {h.shape[1]}")
print("  mean iters per world-substep", h.mean().round(2), " mean of per-substep max", h.max(axis=1).mean().round(2))
for q in (50, 90, 99, 99.9, 100):
    print(f"  p{q}: {np.percentile(h, q):.0f}")
print("  fraction of the max-driven iteration budget spent on worlds already converged:", round(1 - h.mean() / h.max(axis=1).mean(), 3))
