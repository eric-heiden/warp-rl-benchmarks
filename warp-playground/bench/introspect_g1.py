"""Export the G1WholeBodyTracking model + task constants for the Warp port."""
import json, os, re, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
import mujoco, numpy as np, torch
from mujoco_playground._src.rl import env_registry
from mujoco_playground.robots.g1.sim import device as g1_device
from mujoco_playground.tasks.whole_body.tracking import task as g1_task
from reaf.simulation.torch import mujoco_types
traj = sys.argv[1]
env = env_registry.get("G1WholeBodyTracking").env_builder(nworld=4, trajectory_path=traj)
sim = env.device_layer.sim; m = sim._mj_model
out_dir = os.path.join(REPO, "warp-playground/assets")
mujoco.mj_saveModel(m, f"{out_dir}/g1_tracking.mjb", None)
info = {"control_dt": float(env.device_layer.control_timestep), "sim_dt": float(m.opt.timestep), "nconmax": sim._nconmax, "njmax": sim._njmax}
info["joint_names"] = list(g1_device.JOINT_NAMES)
info["qadr"] = [int(m.joint(j).qposadr[0]) for j in g1_device.JOINT_NAMES]
info["vadr"] = [int(m.joint(j).dofadr[0]) for j in g1_device.JOINT_NAMES]
info["actuator_trn_joint"] = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0])) for a in range(m.nu)]
info["ctrlrange"] = m.actuator_ctrlrange.tolist(); info["ctrllimited"] = m.actuator_ctrllimited.tolist()
info["action_scale"] = list(map(float, g1_device.ACTION_SCALE_VECTOR)); info["default_joint_pos"] = list(map(float, g1_device.KNEES_BENT_JOINT_POS))
rm = g1_task.g1_scene.g1_robot_spec(None).compile()
info["soft_limits"] = np.array(mujoco_types.soft_joint_limits(rm, g1_device.JOINT_NAMES, g1_device.SOFT_JOINT_POS_LIMIT_FACTOR)).tolist()
names = list(g1_task.TRACKING_BODY_NAMES)
info["track_body_ids"] = [int(m.body(n).id) for n in names]
info["track_body_rootids"] = [int(m.body_rootid[m.body(n).id]) for n in names]
info["motion_body_indexes"] = [int(rm.body(n).id) - 1 for n in names]
info["anchor_index"] = names.index(g1_task.ANCHOR_BODY_NAME)
info["ee_indexes"] = [names.index(n) for n in g1_task.EE_BODY_NAMES]
for s in (g1_device.IMU_LIN_VEL_SENSOR, g1_device.IMU_ANG_VEL_SENSOR):
    info["sensor_" + s] = int(m.sensor(s).adr[0])
info["sensors"] = [dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i), type=int(m.sensor_type[i]), adr=int(m.sensor_adr[i]), dim=int(m.sensor_dim[i]), intprm=m.sensor_intprm[i].tolist()) for i in range(m.nsensor)]
info["foot_geoms"] = [g for g in range(m.ngeom) if re.fullmatch(g1_device.FOOT_GEOM_REGEX, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
info["foot_geoms_search"] = [g for g in range(m.ngeom) if re.search(g1_device.FOOT_GEOM_REGEX, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
info["foot_geom_regex"] = g1_device.FOOT_GEOM_REGEX
info["com_body"] = int(m.body(g1_task.COM_BODY_NAME).id)
info["root_free_qadr"] = int(m.joint("floating_base_joint").qposadr[0]); info["root_free_vadr"] = int(m.joint("floating_base_joint").dofadr[0])
info["gainprm0"] = m.actuator_gainprm[:, :3].tolist(); info["biasprm0"] = m.actuator_biasprm[:, :3].tolist()
info["nq"], info["nv"], info["nu"], info["nbody"] = m.nq, m.nv, m.nu, m.nbody
tl = env.task_layer
info["terminations"] = [type(c).__name__ + (f" timeout={c.timeout}" if hasattr(c, "timeout") else "") for c in tl._termination_checkers]
json.dump(info, open(f"{out_dir}/g1_tracking_info.json", "w"), indent=1)
print({k: info[k] for k in ["control_dt", "sim_dt", "nconmax", "njmax", "anchor_index", "ee_indexes", "com_body", "terminations", "foot_geoms", "foot_geoms_search", "foot_geom_regex"]})
print("sensors", info["sensors"])
print("qadr", info["qadr"][:5], "act joints match order:", info["actuator_trn_joint"] == info["joint_names"])
ts = env.reset(); print({k: tuple(v.shape) for k, v in ts.observation.items()})
