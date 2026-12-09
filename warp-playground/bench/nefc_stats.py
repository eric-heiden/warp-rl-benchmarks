import numpy as np, warp as wp
from wpg.train import make
from wpg.ppo import PPO
wp.config.quiet = True
env, cfg = make("CartpoleBalance", 4096, 0, "full")
ppo = PPO(env, cfg)
for it in range(31):
    if it in (0, 10, 30):
        cnt = []
        for t in range(24):
            ppo.actor.forward(env.obs, ppo.act_bufs)  # just to have actions; reuse rollout pieces
        # run a rollout step by step and record nefc after each env.step
        anyc = 0; tot = 0
        orig = env.step
        def stepper(a):
            nonlocal_vals = None
            orig(a)
            n = env.d.nefc.numpy()
            stepper.anyc += int(n.max() > 0); stepper.frac += float((n > 0).mean()); stepper.tot += 1
        stepper.anyc = 0; stepper.frac = 0.0; stepper.tot = 0
        env.step = stepper
        ppo.rollout()
        env.step = orig
        print(f"iter {it}: steps with any active constraint {stepper.anyc}/{stepper.tot}, mean fraction of worlds {stepper.frac/stepper.tot:.4f}")
        ppo.compute_returns(); ppo.update()
    else:
        ppo.iteration()
