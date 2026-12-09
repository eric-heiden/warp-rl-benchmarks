"""Introspect the torch SO101PickCube env: export its MjModel and the task constants the Warp port needs."""
import json, os, re
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import mujoco, numpy as np, torch
from mujoco_playground._src.rl import env_registry
from mujoco_playground.tasks.manipulation.pick_cube.so101 import task as so101_task
env = env_registry.get("SO101PickCube").env_builder(nworld=4)
sim = env.device_layer.sim; m = sim._mj_model
mujoco.mj_saveModel(m, os.path.join(REPO, "warp-playground/assets/so101_pick_cube.mjb"), None)
info = {"control_dt": float(env.device_layer.control_timestep), "sim_dt": float(m.opt.timestep), "nconmax": sim._nconmax, "njmax": sim._njmax}
tl = env.task_layer
for c in tl._termination_checkers: info.setdefault("terminations", []).append(type(c).__name__ + (f" timeout={c.timeout}" if hasattr(c, "timeout") else ""))
info["sensors"] = [dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i), type=int(m.sensor_type[i]), adr=int(m.sensor_adr[i]), dim=int(m.sensor_dim[i]), objtype=int(m.sensor_objtype[i]), objid=int(m.sensor_objid[i]), reftype=int(m.sensor_reftype[i]), refid=int(m.sensor_refid[i]), intprm=m.sensor_intprm[i].tolist()) for i in range(m.nsensor)]
dl = env.device_layer
for name in ["robot_state", "robot", "ee", "object", "target", "floor_contact"]:
    dev = dl.get_device(name)
    d = {k: (v.tolist() if isinstance(v, torch.Tensor) else v) for k, v in vars(dev).items() if isinstance(v, (int, float, str, torch.Tensor, list, tuple)) and not k.startswith("__") and (not isinstance(v, torch.Tensor) or v.numel() < 64)}
    info["dev_" + name] = d
info["joint_names"] = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
info["jnt_qposadr"] = m.jnt_qposadr.tolist(); info["jnt_dofadr"] = m.jnt_dofadr.tolist(); info["jnt_range"] = m.jnt_range.tolist(); info["jnt_limited"] = m.jnt_limited.tolist()
info["actuators"] = [dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a), trnid=int(m.actuator_trnid[a, 0]), gainprm=m.actuator_gainprm[a, :3].tolist(), biasprm=m.actuator_biasprm[a, :3].tolist(), ctrlrange=m.actuator_ctrlrange[a].tolist()) for a in range(m.nu)]
info["geoms"] = [dict(id=g, name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), type=int(m.geom_type[g]), body=int(m.geom_bodyid[g]), contype=int(m.geom_contype[g]), conaff=int(m.geom_conaffinity[g]), size=m.geom_size[g].tolist(), friction=m.geom_friction[g].tolist()) for g in range(m.ngeom)]
info["bodies"] = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
info["sites"] = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in range(m.nsite)]
info["body_mocapid"] = m.body_mocapid.tolist(); info["dof_damping"] = m.dof_damping.tolist(); info["qpos0"] = m.qpos0.tolist()
info["hover_ee_xmat"] = list(so101_task._hover_ee_xmat())
cp = tl._command_processors if hasattr(tl, "_command_processors") else None
info["command_processors"] = repr(cp)[:2000]
json.dump(info, open(os.path.join(REPO, "warp-playground/assets/so101_pick_cube_info.json"), "w"), indent=1, default=str)
print(json.dumps({k: info[k] for k in ["control_dt", "sim_dt", "terminations", "sensors", "nconmax", "njmax"]}, indent=0, default=str))
print("geoms with contype/conaff>0:", [(g["id"], g["name"], g["type"]) for g in info["geoms"] if g["contype"] or g["conaff"]])
print("actuators:", info["actuators"])
print("joints:", info["joint_names"], info["jnt_qposadr"])
print("sites:", info["sites"], "bodies:", info["bodies"], "mocap:", info["body_mocapid"])
