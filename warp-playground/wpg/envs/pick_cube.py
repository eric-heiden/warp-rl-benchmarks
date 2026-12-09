"""MuJoCo Playground SO101PickCube written entirely in Warp + MuJoCo Warp (no torch at runtime).

Mirrors mujoco_playground/tasks/manipulation/pick_cube (+ so101 overrides) as built by reaf-sim:

* control: actions -> ctrl = action * scale + offset, 4 physics substeps per control step (5 ms / 20 ms),
  stochastic per-world control delay of 0 or 1 substep (``delay=(0, 0.004)`` s, resampled on reset)
* observations (24): joint_pos - home, joint_vel, cube - ee, target - cube, last action; the policy group adds
  uniform noise, the critic group is noise-free
* rewards: reaching, lift, bringing, success, action_rate, joint_vel_hinge, joint_pos_limits, floor_contact,
  grasp, arm_nominal_pose, ee_nominal_orientation (weights as configured, scaled by the control dt)
* termination: time > 20 s (truncation), NaN state (termination)
* reset: home pose + uniform joint perturbation (clamped to limits), random cube pose/yaw, random target,
  target resampling every 4-7 s, and per-world domain randomization (fingertip friction, cube size + bounds,
  actuator kp/kd, joint damping), followed by set_const(FIXED) and forward() as in reaf-sim.

The compiled MjModel is exported once from the playground builder (``bench/introspect_pick.py``).
"""
from __future__ import annotations

import json
import math
import os

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from wpg.compat import capture_if_alloc

_ASSETS = os.path.join(os.path.dirname(__file__), "..", "..", "assets")

NJ = 6  # robot joints / actions
QPOS_ADR = 7  # robot qpos start (after the cube free joint)
QVEL_ADR = 6
EE_SITE = 1
CUBE_BODY = 1
CUBE_GEOM = 1
TARGET_MOCAP = 0
N_CONTACT_SENSORS = 3

# reward parameters (pick_cube task + so101 overrides)
TABLE_Z = 0.018
REACH_STD = 0.05
BRING_STD = 0.08
SUCCESS_DIST = 0.05
LIFT_THRESH = 0.04
ACTION_RATE_SCALE = -0.02
VEL_MAX = 0.4
VEL_SCALE = -0.015
LIMIT_SCALE = -10.0
LIMIT_MARGIN = 0.9
FLOOR_SCALE = -1.0
GRASP_STD = 0.025
GRIP_OPEN = 0.80
GRIP_CLOSED = 0.15
W_REACH, W_LIFT, W_BRING, W_SUCCESS, W_GRASP, W_NOMINAL, W_ORIENT = 1.0, 3.0, 3.0, 2.0, 1.5, 0.05, 0.05
ORIENT_STD = 0.5

vec6 = wp.types.vector(length=6, dtype=float)
mat33 = wp.mat33


@wp.struct
class Consts:
    scale: vec6
    offset: vec6
    home: vec6
    jlo: vec6
    jhi: vec6
    nominal_xmat: mat33
    control_dt: float
    timeout: float


@wp.func
def u01(rng: wp.uint32):
    return wp.randf(rng)


@wp.kernel
def k_begin_control_step(
    actions: wp.array2d[float],
    act_cur: wp.array2d[float],
    act_prev: wp.array2d[float],
    time_since: wp.array[float],
    next_time: wp.array[float],
    mocap_pos: wp.array2d[wp.vec3],
    seed: int,
    ctr: wp.array[int],
    c: Consts,
):
    i = wp.tid()
    # action history: previous <- current, current <- raw policy action
    for j in range(NJ):
        act_prev[i, j] = act_cur[i, j]
        act_cur[i, j] = actions[i, j]
    # PickCubeResetter.on_step: mid-episode target resampling
    t = time_since[i] + c.control_dt
    if t >= next_time[i]:
        rng = wp.rand_init(seed + 31, ctr[0] * act_cur.shape[0] + i)
        mocap_pos[i, TARGET_MOCAP] = wp.vec3(0.20 + 0.10 * u01(rng), -0.1 + 0.2 * u01(rng), 0.08 + 0.12 * u01(rng))
        next_time[i] = 4.0 + 3.0 * u01(rng)
        t = 0.0
    time_since[i] = t


@wp.kernel
def k_set_ctrl(
    act_cur: wp.array2d[float], last_cmd: wp.array2d[float], lag: wp.array[int], fresh: wp.array[int], substep: int, c: Consts,
    ctrl: wp.array2d[float],
):
    i = wp.tid()
    use_prev = substep == 0 and lag[i] == 1 and fresh[i] == 0
    for j in range(NJ):
        cmd = act_cur[i, j] * c.scale[j] + c.offset[j]
        if use_prev:
            ctrl[i, j] = last_cmd[i, j]
        else:
            ctrl[i, j] = cmd
        last_cmd[i, j] = cmd
    fresh[i] = 0


@wp.func
def sqr(x: float):
    return x * x


@wp.kernel
def k_post_step(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    site_xpos: wp.array2d[wp.vec3],
    site_xmat: wp.array2d[wp.mat33],
    xpos: wp.array2d[wp.vec3],
    mocap_pos: wp.array2d[wp.vec3],
    sensordata: wp.array2d[float],
    time: wp.array[float],
    act_cur: wp.array2d[float],
    act_prev: wp.array2d[float],
    c: Consts,
    reward: wp.array[float],
    done: wp.array[int],
    timeout: wp.array[int],
    reset_mask: wp.array[bool],
    any_done: wp.array[int],
    ep_ret: wp.array[float],
    ep_stats: wp.array[float],
):
    i = wp.tid()
    ee = site_xpos[i, EE_SITE]
    cube = xpos[i, CUBE_BODY]
    target = mocap_pos[i, TARGET_MOCAP]
    d_ec = ee - cube
    reach_err = wp.dot(d_ec, d_ec)
    reaching = wp.exp(-reach_err / (REACH_STD * REACH_STD))
    lift = wp.clamp((cube[2] - TABLE_Z) / (target[2] - TABLE_Z + 1.0e-6), 0.0, 1.0)
    d_tc = target - cube
    dist_sq = wp.dot(d_tc, d_tc)
    bringing = wp.where(cube[2] > TABLE_Z, 1.0, 0.0) * wp.exp(-dist_sq / (BRING_STD * BRING_STD))
    success = wp.where(cube[2] > LIFT_THRESH and wp.sqrt(dist_sq) < SUCCESS_DIST, 1.0, 0.0)
    rate = float(0.0)
    vel = float(0.0)
    lim = float(0.0)
    nominal = float(0.0)
    nan = False
    for j in range(NJ):
        rate += sqr(act_cur[i, j] - act_prev[i, j])
        qv = qvel[i, QVEL_ADR + j]
        vel += sqr(wp.max(wp.abs(qv) - VEL_MAX, 0.0))
        q = qpos[i, QPOS_ADR + j]
        center = 0.5 * (c.jhi[j] + c.jlo[j])
        half = 0.5 * (c.jhi[j] - c.jlo[j])
        lo = center - LIMIT_MARGIN * half
        hi = center + LIMIT_MARGIN * half
        lim += -wp.min(q - lo, 0.0) + wp.max(q - hi, 0.0)
        if j < 5:
            nominal += sqr(q - c.home[j])
        nan = nan or wp.isnan(q) or wp.isnan(qv)
    for k in range(7):
        nan = nan or wp.isnan(qpos[i, k])
    contact = float(0.0)
    for s in range(N_CONTACT_SENSORS):
        if sensordata[i, s] != 0.0:
            contact = 1.0
    grip = qpos[i, QPOS_ADR + 5]
    closed_frac = wp.clamp((GRIP_OPEN - grip) / (GRIP_OPEN - GRIP_CLOSED + 1.0e-6), 0.0, 1.0)
    grasp = wp.exp(-reach_err / (GRASP_STD * GRASP_STD)) * closed_frac
    m = site_xmat[i, EE_SITE]
    oerr = float(0.0)
    for a in range(3):
        for b in range(3):
            oerr += sqr(m[a, b] - c.nominal_xmat[a, b])
    orient = wp.exp(-oerr / (ORIENT_STD * ORIENT_STD))
    r = (
        W_REACH * reaching + W_LIFT * lift + W_BRING * bringing + W_SUCCESS * success
        + ACTION_RATE_SCALE * rate + VEL_SCALE * vel + LIMIT_SCALE * lim + FLOOR_SCALE * contact
        + W_GRASP * grasp + W_NOMINAL * wp.exp(-nominal) + W_ORIENT * orient
    ) * c.control_dt
    if nan:
        r = 0.0
    reward[i] = r
    to = time[i] > c.timeout
    dn = to or nan
    done[i] = wp.where(dn, 1, 0)
    timeout[i] = wp.where(to and not nan, 1, 0)
    reset_mask[i] = dn
    er = ep_ret[i] + r
    if dn:
        wp.atomic_add(ep_stats, 0, er)
        wp.atomic_add(ep_stats, 1, 1.0)
        wp.atomic_add(ep_stats, 2, success)
        any_done[0] = 1
        er = 0.0
    ep_ret[i] = er


@wp.kernel
def k_reset_state(
    reset_mask: wp.array[bool],
    seed: int,
    ctr: wp.array[int],
    c: Consts,
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    ctrl: wp.array2d[float],
    mocap_pos: wp.array2d[wp.vec3],
    act_cur: wp.array2d[float],
    act_prev: wp.array2d[float],
    lag: wp.array[int],
    fresh: wp.array[int],
    time_since: wp.array[float],
    next_time: wp.array[float],
    # domain randomization (defaults -> per-world)
    geom_friction0: wp.array2d[wp.vec3],
    geom_size0: wp.array2d[wp.vec3],
    gainprm0: wp.array2d[mjw._src.types.vec10],
    biasprm0: wp.array2d[mjw._src.types.vec10],
    dof_damping0: wp.array2d[float],
    friction_geoms: wp.array[int],
    randomize: int,
    geom_friction: wp.array2d[wp.vec3],
    geom_size: wp.array2d[wp.vec3],
    geom_rbound: wp.array2d[float],
    geom_aabb: wp.array3d[wp.vec3],
    gainprm: wp.array2d[mjw._src.types.vec10],
    biasprm: wp.array2d[mjw._src.types.vec10],
    dof_damping: wp.array2d[float],
):
    i = wp.tid()
    if not reset_mask[i]:
        return
    rng = wp.rand_init(seed + 1234567, ctr[0] * qpos.shape[0] + i)
    # reset_joints: home + U(-0.1, 0.1), ctrl = home, qvel = 0; clamp to limits
    for j in range(NJ):
        q = c.home[j] + (-0.1 + 0.2 * u01(rng))
        qpos[i, QPOS_ADR + j] = wp.clamp(q, c.jlo[j], c.jhi[j])
        qvel[i, QVEL_ADR + j] = 0.0
        ctrl[i, j] = c.offset[j]
        act_cur[i, j] = 0.0
        act_prev[i, j] = 0.0
    # reset_free_body: cube position, random yaw, zero velocity
    qpos[i, 0] = 0.20 + 0.15 * u01(rng)
    qpos[i, 1] = -0.1 + 0.2 * u01(rng)
    qpos[i, 2] = 0.018
    yaw = -wp.pi + 2.0 * wp.pi * u01(rng)
    qpos[i, 3] = wp.cos(0.5 * yaw)
    qpos[i, 4] = 0.0
    qpos[i, 5] = 0.0
    qpos[i, 6] = wp.sin(0.5 * yaw)
    for k in range(6):
        qvel[i, k] = 0.0
    mocap_pos[i, TARGET_MOCAP] = wp.vec3(0.20 + 0.10 * u01(rng), -0.1 + 0.2 * u01(rng), 0.08 + 0.12 * u01(rng))
    time_since[i] = 0.0
    next_time[i] = 4.0 + 3.0 * u01(rng)
    # control delay buffer: new lag in {0, 1} substeps, filled with the first command
    lag[i] = wp.where(u01(rng) < 0.5, 0, 1)
    fresh[i] = 1
    # domain randomization: restore defaults, then sample
    if randomize == 0:
        return
    for k in range(friction_geoms.shape[0]):
        g = friction_geoms[k]
        f0 = geom_friction0[0, g]
        lo1, hi1 = wp.log(1.0e-4), wp.log(2.0e-2)
        lo2, hi2 = wp.log(1.0e-5), wp.log(5.0e-3)
        geom_friction[i, g] = wp.vec3(0.3 + 1.2 * u01(rng), wp.exp(lo1 + (hi1 - lo1) * u01(rng)), wp.exp(lo2 + (hi2 - lo2) * u01(rng)))
    s = wp.vec3(0.012 + 0.006 * u01(rng), 0.012 + 0.006 * u01(rng), 0.012 + 0.006 * u01(rng))
    geom_size[i, CUBE_GEOM] = s
    geom_rbound[i, CUBE_GEOM] = wp.length(s)
    geom_aabb[i, CUBE_GEOM, 1] = s
    for a in range(NJ):
        kp = gainprm0[0, a][0] * (0.8 + 0.4 * u01(rng))
        kd = -biasprm0[0, a][2] * (0.8 + 0.4 * u01(rng))
        gp = gainprm0[0, a]
        bp = biasprm0[0, a]
        gp[0] = kp
        bp[1] = -kp
        bp[2] = -kd
        gainprm[i, a] = gp
        biasprm[i, a] = bp
        dof_damping[i, QVEL_ADR + a] = dof_damping0[0, QVEL_ADR + a] * (0.8 + 0.4 * u01(rng))


@wp.kernel
def k_obs(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    site_xpos: wp.array2d[wp.vec3],
    xpos: wp.array2d[wp.vec3],
    mocap_pos: wp.array2d[wp.vec3],
    act_cur: wp.array2d[float],
    c: Consts,
    seed: int,
    ctr: wp.array[int],
    noise: int,
    mask: wp.array[bool],
    use_mask: int,
    obs: wp.array2d[float],
    cobs: wp.array2d[float],
):
    i = wp.tid()
    if use_mask != 0 and not mask[i]:
        return
    rng = wp.rand_init(seed + 777, ctr[0] * qpos.shape[0] + i)
    ee = site_xpos[i, EE_SITE]
    cube = xpos[i, CUBE_BODY]
    target = mocap_pos[i, TARGET_MOCAP]
    for j in range(NJ):
        v = qpos[i, QPOS_ADR + j] - c.home[j]
        cobs[i, j] = v
        obs[i, j] = v + float(noise) * (-0.0025 + 0.005 * u01(rng))
    for j in range(NJ):
        v = qvel[i, QVEL_ADR + j]
        cobs[i, 6 + j] = v
        obs[i, 6 + j] = v + float(noise) * (-0.2 + 0.4 * u01(rng))
    for k in range(3):
        v = cube[k] - ee[k]
        cobs[i, 12 + k] = v
        obs[i, 12 + k] = v + float(noise) * (-0.0025 + 0.005 * u01(rng))
    for k in range(3):
        v = target[k] - cube[k]
        cobs[i, 15 + k] = v
        obs[i, 15 + k] = v + float(noise) * (-0.0025 + 0.005 * u01(rng))
    for j in range(NJ):
        cobs[i, 18 + j] = act_cur[i, j]
        obs[i, 18 + j] = act_cur[i, j]


@wp.kernel
def k_clear_flag(f: wp.array[int]):
    f[0] = 0


@wp.kernel
def k_inc(ctr: wp.array[int]):
    ctr[0] = ctr[0] + 1


@wp.kernel
def k_random_time(time: wp.array[float], seed: int, max_len: int, dt: float):
    i = wp.tid()
    rng = wp.rand_init(seed + 99, i)
    time[i] = float(wp.randi(rng, 0, max_len)) * dt


def _tile(arr, n):
    """Expand a model array with a leading batch dim of 1 to n worlds."""
    a = arr.numpy()
    reps = (n,) + (1,) * (a.ndim - 1)
    return wp.array(np.tile(a, reps), dtype=arr.dtype, device=arr.device)


class PickCubeEnv:
    obs_dim = 24
    act_dim = 6

    def __init__(self, num_envs: int, seed: int = 0, device="cuda:0", reset_forward: str = "full", randomize: bool = True,
                 obs_noise: bool = True, control_delay: bool = True):
        self.num_envs, self.seed, self.device = num_envs, seed, device
        # "full": set_const(FIXED) + forward() after resets, as reaf-sim does (parity)
        # "kinematics": only recompute body/site/geom poses, which is all the post-reset observations read (the next
        #   mjw.step() recomputes everything else, and the reset kernel already updates the randomized geom bounds)
        assert reset_forward in ("full", "kinematics")
        self.reset_forward, self.randomize, self.obs_noise, self.control_delay = reset_forward, randomize, obs_noise, control_delay
        info = json.load(open(os.path.join(_ASSETS, "so101_pick_cube_info.json")))
        self.info = info
        self.mjm = mujoco.MjModel.from_binary_path(os.path.join(_ASSETS, "so101_pick_cube.mjb"))
        self.m = mjw.put_model(self.mjm)
        self.d = mjw.make_data(self.mjm, nworld=num_envs, nconmax=info["nconmax"], njmax=info["njmax"])
        self.substeps = int(round(info["control_dt"] / info["sim_dt"]))
        self.control_dt = float(info["control_dt"])
        self.timeout_s = 20.0
        self.max_episode_length = int(round(self.timeout_s / self.control_dt))

        # per-world model fields for domain randomization (defaults kept for restore-then-sample)
        m = self.m
        self.defaults = {k: wp.clone(getattr(m, k)) for k in ("geom_friction", "geom_size", "actuator_gainprm", "actuator_biasprm", "dof_damping")}
        for k in ("geom_friction", "geom_size", "geom_rbound", "geom_aabb", "actuator_gainprm", "actuator_biasprm", "dof_damping"):
            setattr(m, k, _tile(getattr(m, k), num_envs))
        self.friction_geoms = wp.array(info["friction_geoms"], dtype=int, device=device)

        c = Consts()
        c.scale = vec6(*info["action_scale"])
        c.offset = vec6(*[float(x) for x in info["action_offset"]])
        c.home = vec6(*info["dev_robot_state"]["_home_qpos"])
        rng_ = np.array(info["jnt_range"])[1:7]
        c.jlo, c.jhi = vec6(*rng_[:, 0]), vec6(*rng_[:, 1])
        c.nominal_xmat = wp.mat33(*info["hover_ee_xmat"])
        c.control_dt = self.control_dt
        c.timeout = self.timeout_s
        self.c = c

        n = num_envs
        z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=device)
        self.obs, self.critic_obs = z(n, self.obs_dim), z(n, self.obs_dim)
        self.reward, self.done, self.timeout = z(n), z(n, dt=int), z(n, dt=int)
        self.reset_mask = wp.zeros(n, dtype=bool, device=device)
        self.any_done = z(1, dt=int)
        self.rng_ctr = z(1, dt=int)
        self.act_cur, self.act_prev, self.last_cmd = z(n, NJ), z(n, NJ), z(n, NJ)
        self.lag, self.fresh = z(n, dt=int), z(n, dt=int)
        self.time_since, self.next_time = z(n), z(n)
        self.ep_ret = z(n)
        self.ep_stats = z(4)
        self.reset_all()

    # ------------------------------------------------------------------------------------------

    def _reset_masked(self):
        m, d = self.m, self.d
        mjw.reset_data(m, d, self.reset_mask)
        df = self.defaults
        wp.launch(
            k_reset_state, self.num_envs,
            [self.reset_mask, self.seed, self.rng_ctr, self.c, d.qpos, d.qvel, d.ctrl, d.mocap_pos, self.act_cur, self.act_prev,
             self.lag, self.fresh, self.time_since, self.next_time,
             df["geom_friction"], df["geom_size"], df["actuator_gainprm"], df["actuator_biasprm"], df["dof_damping"],
             self.friction_geoms, int(self.randomize), m.geom_friction, m.geom_size, m.geom_rbound, m.geom_aabb, m.actuator_gainprm, m.actuator_biasprm, m.dof_damping],
            device=self.device,
        )
        if not self.control_delay:
            self.lag.zero_()
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)

    def _after_reset(self):
        if self.reset_forward == "kinematics":
            mjw.kinematics(self.m, self.d)
            return
        mjw.set_const(self.m, self.d, groups=mjw.SetConstGroup.FIXED, restore=False)
        mjw.forward(self.m, self.d)

    def _compute_obs(self, mask=None):
        """Observations of all worlds, or (with ``mask``) only of freshly reset worlds after their forward().

        As in reaf-sim, the step observations of non-reset worlds are taken before the post-reset forward().
        """
        d = self.d
        wp.launch(
            k_obs, self.num_envs,
            [d.qpos, d.qvel, d.site_xpos, d.xpos, d.mocap_pos, self.act_cur, self.c, self.seed, self.rng_ctr, int(self.obs_noise),
             mask if mask is not None else self.reset_mask, int(mask is not None), self.obs, self.critic_obs],
            device=self.device,
        )
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)

    def reset_all(self, random_episode_length: bool = True):
        self.reset_mask.fill_(True)
        self._reset_masked()
        mjw.set_const(self.m, self.d, groups=mjw.SetConstGroup.FIXED, restore=False)
        mjw.forward(self.m, self.d)
        if random_episode_length:
            wp.launch(k_random_time, self.num_envs, [self.d.time, self.seed, self.max_episode_length, self.control_dt], device=self.device)
        self._compute_obs()

    def step(self, actions):
        """Capturable control step (4 physics substeps) with auto-reset of finished worlds."""
        n, d, m = self.num_envs, self.d, self.m
        wp.launch(k_begin_control_step, n, [actions, self.act_cur, self.act_prev, self.time_since, self.next_time, d.mocap_pos, self.seed, self.rng_ctr, self.c], device=self.device)
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)
        for s in range(self.substeps):
            wp.launch(k_set_ctrl, n, [self.act_cur, self.last_cmd, self.lag, self.fresh, s, self.c, d.ctrl], device=self.device)
            mjw.step(m, d)
        wp.launch(k_clear_flag, 1, [self.any_done], device=self.device)
        wp.launch(
            k_post_step, n,
            [d.qpos, d.qvel, d.site_xpos, d.site_xmat, d.xpos, d.mocap_pos, d.sensordata, d.time, self.act_cur, self.act_prev, self.c,
             self.reward, self.done, self.timeout, self.reset_mask, self.any_done, self.ep_ret, self.ep_stats],
            device=self.device,
        )
        self._compute_obs()
        self._reset_masked()

        def after_reset():
            self._after_reset()
            self._compute_obs(self.reset_mask)

        capture_if_alloc(self.any_done, on_true=after_reset)
