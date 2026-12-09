import numpy as np, warp as wp
import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
wp.config.quiet = True
import mujoco_warp as mjw
from wpg.envs.g1_tracking import G1TrackingEnv
env = G1TrackingEnv(512, os.environ.get("G1_TRAJECTORY", os.path.join(REPO, "data/lafan1_g1/dance1_subject2.npz")))
rng = np.random.default_rng(0)
for _ in range(20):
    env.step(wp.array((0.3 * rng.standard_normal((512, 29))).astype(np.float32)))
st = {f: wp.clone(getattr(env.d, f)) for f in ("qpos", "qvel", "ctrl", "time", "qacc_warmstart")}
ctr = wp.clone(env.rng_ctr)
def obs_after(mode):
    for f, v in st.items(): wp.copy(getattr(env.d, f), v)
    wp.copy(env.rng_ctr, ctr)
    env.reset_forward = mode; env._forward()
    env.reset_mask.fill_(True); wp.copy(env.rng_ctr, ctr); env._reset_obs(env.reset_mask)
    return env.obs.numpy().copy(), env.critic_obs.numpy().copy()
a = obs_after("full"); b = obs_after("kinematics")
print("lean vs full reset obs: policy max|d|", np.abs(a[0] - b[0]).max(), " critic max|d|", np.abs(a[1] - b[1]).max())
