import json, mujoco, numpy as np, os, torch
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from mujoco_playground._src.rl import env_registry
from reaf.simulation.torch._src.core import simulator as simmod
levels = []
orig = simmod.Simulator.set_const
def patched(self):
    lv = orig(self); levels.append(int(lv)); return lv
simmod.Simulator.set_const = patched
env = env_registry.get("SO101PickCube").env_builder(nworld=4)
env.reset()
print("set_const levels during reset:", levels)
sim = env.device_layer.sim
model = sim.model
spec = env._spec if hasattr(env, "_spec") else None
# find spec
for k, v in vars(env).items():
    if isinstance(v, mujoco.MjSpec): spec = v
if spec is None:
    for k, v in vars(sim).items():
        if isinstance(v, mujoco.MjSpec): spec = v
print("spec found:", spec is not None)
out = {}
for name, objtype, pattern in [("friction_geoms", mujoco.mjtObj.mjOBJ_GEOM, r"robot/(fixed_jaw|moving_jaw).*"), ("size_geoms", mujoco.mjtObj.mjOBJ_GEOM, "cube/cube"),
                               ("gain_actuators", mujoco.mjtObj.mjOBJ_ACTUATOR, r"robot/.*"), ("damping_dofs", mujoco.mjtObj.mjOBJ_JOINT, r"robot/.*")]:
    b = model.bind_pattern(spec, objtype, pattern)
    ids = None
    for attr in ("ids", "_ids", "id"):
        if hasattr(b, attr):
            ids = getattr(b, attr); break
    out[name] = ids.tolist() if hasattr(ids, "tolist") else ids
    print(name, out[name], [a for a in dir(b) if not a.startswith("__")][:30] if ids is None else "")
from mujoco_playground.robots.so101.sim import constant as sim_constant
from mujoco_playground.robots.so101.real import constant as real_constant
stiff = [sim_constant.STIFFNESS[jn] for jn in real_constant.JOINTS]
scale = [12.5 * sim_constant.FORCERANGE / s for s in stiff[:5]] + [25.0 * sim_constant.FORCERANGE / stiff[5]]
out["action_scale"] = scale; out["action_offset"] = list(real_constant.HOVER_POSE_OPEN_GRIPPER)
print("action scale", scale, "offset", out["action_offset"])
info = json.load(open(os.path.join(REPO, "warp-playground/assets/so101_pick_cube_info.json"))); info.update(out); info["set_const_levels_on_reset"] = levels
json.dump(info, open(os.path.join(REPO, "warp-playground/assets/so101_pick_cube_info.json"), "w"), indent=1, default=str)
ts = env.reset()
print("obs keys", list(ts.observation.keys()), {k: tuple(v.shape) for k, v in ts.observation.items()})
