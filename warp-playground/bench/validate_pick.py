"""Step the torch (reaf) SO101PickCube env and the Warp port in lockstep from identical states and compare."""
import numpy as np, torch, warp as wp
wp.config.quiet = True
from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101_task
from reaf.simulation.torch import flat_scene as build_env
from wpg.envs.pick_cube import PickCubeEnv

N, K = 64, 60
cfg = so101_task.so101_pick_cube_env()
cfg.resetters.pop("domain_randomization")
cfg.observation_adapter["policy"].enable_noise = False
cfg.device_layer.command_processors = {}
cfg.sim.nworld = N; cfg.sim.xpu_device = "cuda:0"; cfg.sim.impl = "warp"
tenv = build_env.build_env(cfg)
ts = tenv.reset()
wenv = PickCubeEnv(N, randomize=False, obs_noise=False, control_delay=False)
# copy torch state into the Warp env
td = tenv.device_layer.sim.data
wd = wenv.d
for f in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "time", "act", "qacc_warmstart"):
    src = getattr(td, f)
    dst = getattr(wd, f)
    wp.copy(dst, wp.from_torch(src.contiguous(), dtype=dst.dtype))
rs = tenv.environment_reset if hasattr(tenv, "environment_reset") else None
pick = [r for r in tenv.environment_reset._resetters] if hasattr(tenv.environment_reset, "_resetters") else []
print("resetters:", [type(r).__name__ for r in pick] or type(tenv.environment_reset).__name__)
pr = next((r for r in pick if type(r).__name__ == "PickCubeResetter"), tenv.environment_reset)
wp.copy(wenv.time_since, wp.from_torch(pr._time_since_resample.contiguous()))
wp.copy(wenv.next_time, wp.from_torch(pr._next_resample_time.contiguous()))
import mujoco_warp as mjw
mjw.forward(wenv.m, wenv.d)
wenv._compute_obs()
to = ts.observation["critic"].cpu().numpy(); wo = wenv.critic_obs.numpy()
print("reset obs max diff", np.abs(to - wo).max())
rng = np.random.default_rng(0)
for k in range(K):
    a = (0.5 * rng.standard_normal((N, 6))).astype(np.float32)
    ts = tenv.step({"actions": torch.tensor(a, device="cuda")})
    wenv.step(wp.array(a, device="cuda:0"))
    tr = ts.reward["reward"].cpu().numpy() if isinstance(ts.reward, dict) else ts.reward.cpu().numpy()
    wr = wenv.reward.numpy()
    to = ts.observation["critic"].cpu().numpy(); wo = wenv.critic_obs.numpy()
    if k % 10 == 0 or k == K - 1:
        terms = {kk: float(v.float().mean()) for kk, v in ts.reward["terms"].items() if kk.startswith("weighted/")} if isinstance(ts.reward, dict) else {}
        print(f"step {k}: obs max|d| {np.abs(to - wo).max():.2e} (per-block {[float(np.abs(to-wo)[:, s:e].max()) for s, e in [(0,6),(6,12),(12,15),(15,18),(18,24)]]}), reward max|d| {np.abs(tr - wr).max():.2e}, torch mean {tr.mean():.5f} warp mean {wr.mean():.5f}")
if isinstance(ts.reward, dict):
    print("torch weighted terms (last step):", {k: round(v, 5) for k, v in terms.items()})
