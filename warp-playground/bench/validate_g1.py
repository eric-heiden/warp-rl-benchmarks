"""Lockstep comparison of the torch (reaf) G1WholeBodyTracking env and the Warp port (play mode: no noise/pushes/RSI)."""
import numpy as np, torch, warp as wp
import os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
wp.config.quiet = True
import mujoco_warp as mjw
from mujoco_playground.tasks.whole_body.tracking import task as g1_task
from reaf.simulation.torch import flat_scene as build_env
from wpg.envs.g1_tracking import G1TrackingEnv

TRAJ = os.environ.get("G1_TRAJECTORY", os.path.join(REPO, "data/lafan1_g1/dance1_subject2.npz"))
N, K = 64, 40
cfg = g1_task.g1_env(trajectory_path=TRAJ, play=True)
cfg.sim.nworld = N; cfg.sim.xpu_device = "cuda:0"; cfg.sim.impl = "warp"
from mujoco_playground._src.rl.rsl_rl.vecenv_wrapper import RslRlVecEnvWrapper
tenv = build_env.build_env(cfg)
venv = RslRlVecEnvWrapper(tenv)
ts = tenv._last_timestep if hasattr(tenv, "_last_timestep") else None
obs0 = venv.get_observations()
wenv = G1TrackingEnv(N, TRAJ, play=True, randomize=False)
tm = tenv.device_layer.sim.model
for f in ("body_ipos", "geom_friction"):
    src = getattr(tm, f)
    npv = src.detach().contiguous().cpu().numpy().astype(np.float32)
    npv = npv.reshape(-1, getattr(wenv.m, f).shape[1], 3)
    print(f, "torch shape", tuple(src.shape), "per-world varies:", bool(np.abs(npv - npv[:1]).max() > 0) if npv.shape[0] > 1 else False)
    arr = wp.array(npv, dtype=getattr(wenv.m, f).dtype)
    if arr.shape[0] != N:
        arr = wp.array(np.tile(arr.numpy(), (N,) + (1,) * (arr.ndim - 1)), dtype=arr.dtype)
    setattr(wenv.m, f, arr)
mjw.set_const(wenv.m, wenv.d)
td, wd = tenv.device_layer.sim.data, wenv.d
def sync():
    for f in ("qpos", "qvel", "ctrl", "time", "act", "qacc_warmstart", "mocap_pos", "mocap_quat"):
        src, dst = getattr(td, f), getattr(wd, f)
        if src.numel():
            wp.copy(dst, wp.from_torch(src.contiguous(), dtype=dst.dtype))
    motion = tenv.task_layer.get_component_by_name("motion")
    wp.copy(wenv.time_steps, wp.from_torch(motion.time_steps.int().contiguous()))
sync()
mjw.forward(wenv.m, wenv.d)
wenv.reset_mask.fill_(True); wenv._reset_obs(wenv.reset_mask)
for g, wo in (("policy", wenv.obs), ("critic", wenv.critic_obs)):
    print("reset", g, "max|d|", float(np.abs(obs0[g].cpu().numpy() - wo.numpy()).max()))
rng = np.random.default_rng(0)
blocks_c = [("command", 0, 58), ("anchor_pos", 58, 61), ("anchor_ori", 61, 67), ("body_pos", 67, 109), ("body_ori", 109, 193), ("lin", 193, 196), ("ang", 196, 199), ("jpos", 199, 228), ("jvel", 228, 257), ("act", 257, 286)]
for k in range(K):
    a = (0.1 * rng.standard_normal((N, 29))).astype(np.float32)
    tobs, trew, tdones, _ = venv.step(torch.tensor(a, device="cuda"))
    wenv.step(wp.array(a, device="cuda:0"))
    tr = trew.cpu().numpy(); wr = wenv.reward.numpy()
    tc = tobs["critic"].cpu().numpy(); wc = wenv.critic_obs.numpy()
    tp = tobs["policy"].cpu().numpy(); wpo = wenv.obs.numpy()
    tdone = tdones.cpu().numpy() != 0; wdone = wenv.done.numpy() != 0
    if k % 8 == 0 or k == K - 1:
        print(f"step {k}: critic max|d| {np.abs(tc - wc).max():.2e} policy {np.abs(tp - wpo).max():.2e} reward max|d| {np.abs(tr - wr).max():.2e} "
              f"(mean {tr.mean():.4f}/{wr.mean():.4f}) done agree {int((tdone == wdone).sum())}/{N} (torch done {int(tdone.sum())})")
        print("   per-block critic:", {n: float(f"{np.abs(tc[:, s:e] - wc[:, s:e]).max():.1e}") for n, s, e in blocks_c})
