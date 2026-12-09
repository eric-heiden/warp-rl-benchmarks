"""MuJoCo Playground G1WholeBodyTracking (BeyondMimic-style motion tracking) in Warp + MuJoCo Warp.

Mirrors mujoco_playground/tasks/whole_body/tracking (task.py, motion_command.py, mdp.py, reset.py) as built by
reaf-sim, with every step expressed as capturable GPU work:

* motion reference: per-world time step into a retargeted clip, advanced each control step; adaptive start-time
  sampling (failure counts per 1 s bin, EMA alpha 0.001, 10% uniform mix) on reset; resample + teleport when a
  clip ends
* control: action * scale + knees-bent default -> position targets, 4 physics substeps per 20 ms control step
* observations: actor 160 (motion command, anchor pose in the robot anchor frame, IMU velocities, joint state,
  last action; uniform noise) and critic 286 (adds tracked body poses in the anchor frame; noise-free)
* rewards (x dt): anchor pos/ori, relative body pos/ori, body lin/ang velocity, action rate, soft joint limits,
  self collision (contact force > 10 N in any substep)
* termination: anchor height / tilt / end-effector height errors; truncation at 10 s
* resets: reference state initialization with pose / velocity / joint noise, random pushes every 1-3 s,
  startup domain randomization (torso CoM offset, foot friction)

Quaternions are MuJoCo wxyz everywhere (stored in vec4 / MuJoCo Warp quat arrays).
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

NJ = 29
NB = 14
ANCHOR = 7
EE = wp.constant(wp.types.vector(length=4, dtype=int)(3, 6, 10, 13))
CONTACT_ADR = 15  # self_collision/pelvis contact sensor: [found, fx, fy, fz]
IMU_ANG_ADR = 0
IMU_LIN_ADR = 3
FORCE_THRESHOLD = 10.0

vecJ = wp.types.vector(length=NJ, dtype=float)
vecJi = wp.types.vector(length=NJ, dtype=int)
vecB = wp.types.vector(length=NB, dtype=int)
vec6 = wp.types.vector(length=6, dtype=float)


@wp.struct
class Consts:
    scale: vecJ
    offset: vecJ
    soft_lo: vecJ
    soft_hi: vecJ
    qadr: vecJi
    vadr: vecJi
    ctrl_id: vecJi
    body_id: vecB
    body_root: vecB
    pose_lo: vec6
    pose_hi: vec6
    vel_lo: vec6
    vel_hi: vec6
    joint_noise: float
    control_dt: float
    timeout: float
    T: int  # motion frames
    nbins: int
    pushes: int
    obs_noise: int
    rsi: int  # 0: sampling_mode "start" (play), 1: adaptive


# ------------------------------------------------------------------------------------------------
# quaternion helpers (wxyz, matching reaf.simulation.torch.math)


@wp.func
def qmul(a: wp.vec4, b: wp.vec4):
    return wp.vec4(
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    )


@wp.func
def qconj(q: wp.vec4):
    return wp.vec4(q[0], -q[1], -q[2], -q[3])


@wp.func
def qinv(q: wp.vec4):
    return qconj(q) / wp.max(wp.dot(q, q), 1.0e-9)


@wp.func
def qrot(q: wp.vec4, v: wp.vec3):
    u = wp.vec3(q[1], q[2], q[3])
    s = q[0]
    return 2.0 * wp.dot(u, v) * u + (s * s - wp.dot(u, u)) * v + 2.0 * s * wp.cross(u, v)


@wp.func
def qrot_inv(q: wp.vec4, v: wp.vec3):
    u = wp.vec3(-q[1], -q[2], -q[3])
    s = q[0]
    return 2.0 * wp.dot(u, v) * u + (s * s - wp.dot(u, u)) * v + 2.0 * s * wp.cross(u, v)


@wp.func
def yaw_quat(q: wp.vec4):
    yaw = wp.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
    return wp.normalize(wp.vec4(wp.cos(0.5 * yaw), 0.0, 0.0, wp.sin(0.5 * yaw)))


@wp.func
def quat_err(q1: wp.vec4, q2: wp.vec4):
    d = qmul(q1, qconj(q2))
    return 2.0 * wp.atan2(wp.length(wp.vec3(d[1], d[2], d[3])), wp.abs(d[0]))


@wp.func
def q_from_euler_xyz(r: float, p: float, y: float):
    qx = wp.vec4(wp.cos(0.5 * r), wp.sin(0.5 * r), 0.0, 0.0)
    qy = wp.vec4(wp.cos(0.5 * p), 0.0, wp.sin(0.5 * p), 0.0)
    qz = wp.vec4(wp.cos(0.5 * y), 0.0, 0.0, wp.sin(0.5 * y))
    return qmul(qmul(qz, qy), qx)


@wp.func
def quat_to_mat(q: wp.vec4):
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    return wp.mat33(
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    )


@wp.func
def as4(q: wp.quat):
    # MuJoCo Warp stores wxyz in wp.quat containers
    return wp.vec4(q[0], q[1], q[2], q[3])


@wp.func
def uni(rng: wp.uint32, lo: float, hi: float):
    return lo + (hi - lo) * wp.randf(rng)


# ------------------------------------------------------------------------------------------------
# motion reference / adaptive sampling


@wp.kernel
def k_motion_advance(time_steps: wp.array[int], c: Consts, ended: wp.array[bool], any_ended: wp.array[int]):
    i = wp.tid()
    t = time_steps[i] + 1
    time_steps[i] = t
    e = t >= c.T
    ended[i] = e
    if e:
        any_ended[0] = 1


@wp.kernel
def k_bins_ema(bin_failed: wp.array[float], cur: wp.array[float], alpha: float):
    b = wp.tid()
    bin_failed[b] = alpha * cur[b] + (1.0 - alpha) * bin_failed[b]
    cur[b] = 0.0


@wp.kernel
def k_bincount(mask: wp.array[bool], latch: wp.array[int], fail_bin: wp.array[int], counts: wp.array[float]):
    i = wp.tid()
    if mask[i] and latch[i] != 0:
        wp.atomic_add(counts, fail_bin[i], 1.0)
        wp.atomic_add(counts, counts.shape[0] - 1, 1.0)  # total in the extra slot


@wp.kernel
def k_cdf(counts: wp.array[float], cur: wp.array[float], bin_failed: wp.array[float], nbins: int, uniform_ratio: float, cdf: wp.array[float]):
    # single thread: overwrite the current failure histogram when some reset episode failed, then build the CDF of
    # p ~ bin_failed + uniform_ratio / nbins (adaptive_kernel_size = 1 -> no smoothing)
    if counts[nbins] > 0.0:
        for b in range(nbins):
            cur[b] = counts[b]
    s = float(0.0)
    for b in range(nbins):
        s += bin_failed[b] + uniform_ratio / float(nbins)
        cdf[b] = s
    for b in range(nbins):
        cdf[b] = cdf[b] / s
    for b in range(nbins + 1):
        counts[b] = 0.0


@wp.func
def sample_bin(cdf: wp.array[float], nbins: int, u: float):
    lo = int(0)
    hi = nbins - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if u < cdf[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


@wp.kernel
def k_reset_worlds(
    mask: wp.array[bool],
    full_reset: int,
    seed: int,
    ctr: wp.array[int],
    c: Consts,
    cdf: wp.array[float],
    m_joint_pos: wp.array2d[float],
    m_joint_vel: wp.array2d[float],
    m_body_pos: wp.array2d[wp.vec3],
    m_body_quat: wp.array2d[wp.vec4],
    m_body_lin: wp.array2d[wp.vec3],
    m_body_ang: wp.array2d[wp.vec3],
    time_steps: wp.array[int],
    latch: wp.array[int],
    push_timer: wp.array[float],
    act_cur: wp.array2d[float],
    act_prev: wp.array2d[float],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    ctrl: wp.array2d[float],
):
    i = wp.tid()
    if not mask[i]:
        return
    rng = wp.rand_init(seed + 4242, ctr[0] * qpos.shape[0] + i)
    # MotionReferenceProducer.sample_time_steps
    if c.rsi != 0:
        b = sample_bin(cdf, c.nbins, wp.randf(rng))
        t = int((float(b) + wp.randf(rng)) / float(c.nbins) * float(c.T - 1))
    else:
        t = int(0)
    time_steps[i] = t
    if full_reset != 0:
        latch[i] = 0  # clear_fail_latch (episode resets only; clip-end teleports keep it)
    # MotionResetter._teleport_to_reference
    root_pos = m_body_pos[t, 0]
    root_ori = m_body_quat[t, 0]
    root_lin = m_body_lin[t, 0]
    root_ang = m_body_ang[t, 0]
    root_pos = root_pos + wp.vec3(uni(rng, c.pose_lo[0], c.pose_hi[0]), uni(rng, c.pose_lo[1], c.pose_hi[1]), uni(rng, c.pose_lo[2], c.pose_hi[2]))
    rr = uni(rng, c.pose_lo[3], c.pose_hi[3])
    rp = uni(rng, c.pose_lo[4], c.pose_hi[4])
    ry = uni(rng, c.pose_lo[5], c.pose_hi[5])
    root_ori = qmul(q_from_euler_xyz(rr, rp, ry), root_ori)
    root_lin = root_lin + wp.vec3(uni(rng, c.vel_lo[0], c.vel_hi[0]), uni(rng, c.vel_lo[1], c.vel_hi[1]), uni(rng, c.vel_lo[2], c.vel_hi[2]))
    root_ang = root_ang + wp.vec3(uni(rng, c.vel_lo[3], c.vel_hi[3]), uni(rng, c.vel_lo[4], c.vel_hi[4]), uni(rng, c.vel_lo[5], c.vel_hi[5]))
    for j in range(NJ):
        jp = m_joint_pos[t, j] + uni(rng, -c.joint_noise, c.joint_noise)
        qpos[i, c.qadr[j]] = wp.clamp(jp, c.soft_lo[j], c.soft_hi[j])
        qvel[i, c.vadr[j]] = m_joint_vel[t, j]
    for k in range(3):
        qpos[i, k] = root_pos[k]
        qvel[i, k] = root_lin[k]
    for k in range(4):
        qpos[i, 3 + k] = root_ori[k]
    w_b = qrot_inv(root_ori, root_ang)
    for k in range(3):
        qvel[i, 3 + k] = w_b[k]
    if full_reset != 0:
        # episode reset (not a clip-end teleport): push timer, action history, actuator targets
        push_timer[i] = uni(rng, 1.0, 3.0)
        for j in range(NJ):
            act_cur[i, j] = 0.0
            act_prev[i, j] = 0.0


@wp.kernel
def k_push(seed: int, ctr: wp.array[int], c: Consts, push_timer: wp.array[float], qpos: wp.array2d[float], qvel: wp.array2d[float]):
    i = wp.tid()
    t = push_timer[i] - c.control_dt
    if t < 1.0e-6:
        rng = wp.rand_init(seed + 777, ctr[0] * qpos.shape[0] + i)
        q = wp.vec4(qpos[i, 3], qpos[i, 4], qpos[i, 5], qpos[i, 6])
        lin = wp.vec3(qvel[i, 0], qvel[i, 1], qvel[i, 2]) + wp.vec3(uni(rng, c.vel_lo[0], c.vel_hi[0]), uni(rng, c.vel_lo[1], c.vel_hi[1]), uni(rng, c.vel_lo[2], c.vel_hi[2]))
        ang = qrot(q, wp.vec3(qvel[i, 3], qvel[i, 4], qvel[i, 5])) + wp.vec3(uni(rng, c.vel_lo[3], c.vel_hi[3]), uni(rng, c.vel_lo[4], c.vel_hi[4]), uni(rng, c.vel_lo[5], c.vel_hi[5]))
        ab = qrot_inv(q, ang)
        for k in range(3):
            qvel[i, k] = lin[k]
            qvel[i, 3 + k] = ab[k]
        t = uni(rng, 1.0, 3.0)
    push_timer[i] = t


@wp.kernel
def k_actions(
    actions: wp.array2d[float], ctrl_id: wp.array[int], scale: wp.array[float], offset: wp.array[float],
    act_cur: wp.array2d[float], act_prev: wp.array2d[float], ctrl: wp.array2d[float], hit: wp.array[int],
):
    i, j = wp.tid()
    a = actions[i, j]
    act_prev[i, j] = act_cur[i, j]
    act_cur[i, j] = a
    ctrl[i, ctrl_id[j]] = a * scale[j] + offset[j]
    if j == 0:
        hit[i] = 0


@wp.kernel
def k_contact(sensordata: wp.array2d[float], hit: wp.array[int]):
    i = wp.tid()
    f = wp.vec3(sensordata[i, CONTACT_ADR + 1], sensordata[i, CONTACT_ADR + 2], sensordata[i, CONTACT_ADR + 3])
    if wp.length(f) > FORCE_THRESHOLD:
        hit[i] = 1


# ------------------------------------------------------------------------------------------------
# features / observations / rewards


@wp.func
def write_obs(
    i: int,
    t: int,
    c: Consts,
    m_joint_pos: wp.array2d[float],
    m_joint_vel: wp.array2d[float],
    m_body_pos: wp.array2d[wp.vec3],
    m_body_quat: wp.array2d[wp.vec4],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    sensordata: wp.array2d[float],
    act_cur: wp.array2d[float],
    rng: wp.uint32,
    obs: wp.array2d[float],
    cobs: wp.array2d[float],
):
    n = float(c.obs_noise)
    a_pos = xpos[i, c.body_id[ANCHOR]]
    a_quat = as4(xquat[i, c.body_id[ANCHOR]])
    r_pos = m_body_pos[t, ANCHOR]
    r_quat = m_body_quat[t, ANCHOR]
    # subtract_frame_transforms(robot anchor, ref anchor)
    a_inv = qinv(a_quat)
    pos_b = qrot(a_inv, r_pos - a_pos)
    rm = quat_to_mat(qmul(a_inv, r_quat))
    # actor: command(58) anchor_pos_b(3) anchor_ori_b(6) base_lin(3) base_ang(3) joint_pos(29) joint_vel(29) actions(29)
    # critic: command(58) anchor_pos_b(3) anchor_ori_b(6) body_pos(42) body_ori(84) base_lin(3) base_ang(3) jp jv act
    for j in range(NJ):
        cobs[i, j] = m_joint_pos[t, j]
        obs[i, j] = m_joint_pos[t, j]
        cobs[i, NJ + j] = m_joint_vel[t, j]
        obs[i, NJ + j] = m_joint_vel[t, j]
    for k in range(3):
        cobs[i, 58 + k] = pos_b[k]
        obs[i, 58 + k] = pos_b[k] + n * uni(rng, -0.25, 0.25)
    for r in range(3):
        for col in range(2):
            v = rm[r, col]
            cobs[i, 61 + 2 * r + col] = v
            obs[i, 61 + 2 * r + col] = v + n * uni(rng, -0.05, 0.05)
    for b in range(NB):
        bp = xpos[i, c.body_id[b]]
        bq = as4(xquat[i, c.body_id[b]])
        pb = qrot(a_inv, bp - a_pos)
        mb = quat_to_mat(qmul(a_inv, bq))
        for k in range(3):
            cobs[i, 67 + 3 * b + k] = pb[k]
        for r in range(3):
            for col in range(2):
                cobs[i, 109 + 6 * b + 2 * r + col] = mb[r, col]
    for k in range(3):
        lin = sensordata[i, IMU_LIN_ADR + k]
        ang = sensordata[i, IMU_ANG_ADR + k]
        cobs[i, 193 + k] = lin
        cobs[i, 196 + k] = ang
        obs[i, 67 + k] = lin + n * uni(rng, -0.5, 0.5)
        obs[i, 70 + k] = ang + n * uni(rng, -0.2, 0.2)
    for j in range(NJ):
        jp = qpos[i, c.qadr[j]] - c.offset[j]
        jv = qvel[i, c.vadr[j]]
        cobs[i, 199 + j] = jp
        cobs[i, 228 + j] = jv
        cobs[i, 257 + j] = act_cur[i, j]
        obs[i, 73 + j] = jp + n * uni(rng, -0.01, 0.01)
        obs[i, 102 + j] = jv + n * uni(rng, -0.5, 0.5)
        obs[i, 131 + j] = act_cur[i, j]


@wp.func
def vcomp(v: wp.vec3, k: int):
    return wp.where(k == 0, v[0], wp.where(k == 1, v[1], v[2]))


@wp.func
def rotmat_entry(q: wp.vec4, k: int):
    # entry (k // 2, k % 2) of the rotation matrix of q (first two columns, row-major flattening)
    w = q[0]
    x = q[1]
    y = q[2]
    z = q[3]
    r = float(0.0)
    if k == 0:
        r = 1.0 - 2.0 * (y * y + z * z)
    elif k == 1:
        r = 2.0 * (x * y - w * z)
    elif k == 2:
        r = 2.0 * (x * y + w * z)
    elif k == 3:
        r = 1.0 - 2.0 * (x * x + z * z)
    elif k == 4:
        r = 2.0 * (x * z - w * y)
    else:
        r = 2.0 * (y * z + w * x)
    return r


@wp.kernel
def k_obs2d(
    mask: wp.array[bool],
    use_mask: int,
    obs_noise: int,
    T: int,
    seed: int,
    ctr: wp.array[int],
    body_id: wp.array[int],
    qadr: wp.array[int],
    vadr: wp.array[int],
    offset: wp.array[float],
    time_steps: wp.array[int],
    m_joint_pos: wp.array2d[float],
    m_joint_vel: wp.array2d[float],
    m_body_pos: wp.array2d[wp.vec3],
    m_body_quat: wp.array2d[wp.vec4],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    sensordata: wp.array2d[float],
    act_cur: wp.array2d[float],
    obs: wp.array2d[float],
    cobs: wp.array2d[float],
):
    """One thread per (world, critic column): coalesced writes of both observation groups."""
    i, col = wp.tid()
    if use_mask != 0 and not mask[i]:
        return
    t = wp.clamp(time_steps[i], 0, T - 1)
    val = float(0.0)
    aidx = int(-1)  # actor column, -1 if critic-only
    half = float(0.0)  # actor noise half width
    if col < 58:
        if col < NJ:
            val = m_joint_pos[t, col]
        else:
            val = m_joint_vel[t, col - NJ]
        aidx = col
    elif col < 193:
        ab = body_id[ANCHOR]
        a_pos = xpos[i, ab]
        a_inv = qinv(as4(xquat[i, ab]))
        if col < 61:
            val = vcomp(qrot(a_inv, m_body_pos[t, ANCHOR] - a_pos), col - 58)
            aidx = col
            half = 0.25
        elif col < 67:
            val = rotmat_entry(qmul(a_inv, m_body_quat[t, ANCHOR]), col - 61)
            aidx = col
            half = 0.05
        elif col < 109:
            b = (col - 67) // 3
            val = vcomp(qrot(a_inv, xpos[i, body_id[b]] - a_pos), (col - 67) % 3)
        else:
            b = (col - 109) // 6
            val = rotmat_entry(qmul(a_inv, as4(xquat[i, body_id[b]])), (col - 109) % 6)
    elif col < 196:
        val = sensordata[i, IMU_LIN_ADR + col - 193]
        aidx = col - 126
        half = 0.5
    elif col < 199:
        val = sensordata[i, IMU_ANG_ADR + col - 196]
        aidx = col - 126
        half = 0.2
    elif col < 228:
        j = col - 199
        val = qpos[i, qadr[j]] - offset[j]
        aidx = col - 126
        half = 0.01
    elif col < 257:
        val = qvel[i, vadr[col - 228]]
        aidx = col - 126
        half = 0.5
    else:
        val = act_cur[i, col - 257]
        aidx = col - 126
    cobs[i, col] = val
    if aidx >= 0:
        if obs_noise != 0 and half > 0.0:
            rng = wp.rand_init(seed + 999, (ctr[0] * qpos.shape[0] + i) * 286 + col)
            val = val + uni(rng, -half, half)
        obs[i, aidx] = val


@wp.kernel
def k_post_step(
    c: Consts,
    seed: int,
    ctr: wp.array[int],
    time_steps: wp.array[int],
    m_joint_pos: wp.array2d[float],
    m_joint_vel: wp.array2d[float],
    m_body_pos: wp.array2d[wp.vec3],
    m_body_quat: wp.array2d[wp.vec4],
    m_body_lin: wp.array2d[wp.vec3],
    m_body_ang: wp.array2d[wp.vec3],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    cvel: wp.array2d[wp.spatial_vector],
    subtree_com: wp.array2d[wp.vec3],
    sensordata: wp.array2d[float],
    time: wp.array[float],
    act_cur: wp.array2d[float],
    act_prev: wp.array2d[float],
    hit: wp.array[int],
    latch: wp.array[int],
    fail_bin: wp.array[int],
    reward: wp.array[float],
    done: wp.array[int],
    timeout: wp.array[int],
    reset_mask: wp.array[bool],
    any_done: wp.array[int],
    ep_ret: wp.array[float],
    ep_len: wp.array[float],
    ep_stats: wp.array[float],
    obs: wp.array2d[float],
    cobs: wp.array2d[float],
):
    i = wp.tid()
    t = wp.clamp(time_steps[i], 0, c.T - 1)
    a_pos = xpos[i, c.body_id[ANCHOR]]
    a_quat = as4(xquat[i, c.body_id[ANCHOR]])
    r_apos = m_body_pos[t, ANCHOR]
    r_aquat = m_body_quat[t, ANCHOR]
    # _compute_relative_body_poses: reference bodies re-expressed around the robot anchor (yaw-only alignment)
    delta_pos = wp.vec3(a_pos[0], a_pos[1], r_apos[2])
    delta_ori = yaw_quat(qmul(a_quat, qinv(r_aquat)))
    e_pos = float(0.0)
    e_ori = float(0.0)
    e_lin = float(0.0)
    e_ang = float(0.0)
    ee_fail = False
    for b in range(NB):
        bid = c.body_id[b]
        rel_pos = delta_pos + qrot(delta_ori, m_body_pos[t, b] - r_apos)
        rel_quat = qmul(delta_ori, m_body_quat[t, b])
        bp = xpos[i, bid]
        bq = as4(xquat[i, bid])
        d = rel_pos - bp
        e_pos += wp.dot(d, d)
        qe = quat_err(rel_quat, bq)
        e_ori += qe * qe
        cv = cvel[i, bid]
        ang = wp.vec3(cv[0], cv[1], cv[2])
        lin = wp.vec3(cv[3], cv[4], cv[5]) - wp.cross(ang, subtree_com[i, c.body_root[b]] - bp)
        dl = m_body_lin[t, b] - lin
        da = m_body_ang[t, b] - ang
        e_lin += wp.dot(dl, dl)
        e_ang += wp.dot(da, da)
        for e in range(4):
            if b == EE[e]:
                if wp.abs(rel_pos[2] - bp[2]) > 0.25:
                    ee_fail = True
    inv_nb = 1.0 / float(NB)
    da_pos = r_apos - a_pos
    qa = quat_err(r_aquat, a_quat)
    rate = float(0.0)
    lim = float(0.0)
    for j in range(NJ):
        rate += (act_cur[i, j] - act_prev[i, j]) * (act_cur[i, j] - act_prev[i, j])
        q = qpos[i, c.qadr[j]]
        lim += -wp.min(q - c.soft_lo[j], 0.0) + wp.max(q - c.soft_hi[j], 0.0)
    r = (
        0.5 * wp.exp(-wp.dot(da_pos, da_pos) / (0.3 * 0.3))
        + 0.5 * wp.exp(-qa * qa / (0.4 * 0.4))
        + wp.exp(-e_pos * inv_nb / (0.3 * 0.3))
        + wp.exp(-e_ori * inv_nb / (0.4 * 0.4))
        + wp.exp(-e_lin * inv_nb / (1.0 * 1.0))
        + wp.exp(-e_ang * inv_nb / (3.14 * 3.14))
        - 0.1 * rate
        - 10.0 * lim
        - 10.0 * float(hit[i])
    ) * c.control_dt
    # terminations + failure latch for adaptive sampling
    g = wp.vec3(0.0, 0.0, -1.0)
    proj_ref = qrot_inv(r_aquat, g)
    proj_rob = qrot_inv(a_quat, g)
    fail = wp.abs(r_apos[2] - a_pos[2]) > 0.25 or wp.abs(proj_ref[2] - proj_rob[2]) > 0.8 or ee_fail
    nan = False
    for k in range(7):
        nan = nan or wp.isnan(qpos[i, k])
    if fail and latch[i] == 0:
        fail_bin[i] = wp.clamp((time_steps[i] * c.nbins) // wp.max(c.T, 1), 0, c.nbins - 1)
    if fail:
        latch[i] = 1
    to = time[i] > c.timeout
    dn = fail or to or nan
    if nan:
        r = 0.0
    reward[i] = r
    done[i] = wp.where(dn, 1, 0)
    timeout[i] = wp.where(to and not fail and not nan, 1, 0)
    reset_mask[i] = dn
    er = ep_ret[i] + r
    el = ep_len[i] + 1.0
    if dn:
        wp.atomic_add(ep_stats, 0, er)
        wp.atomic_add(ep_stats, 1, 1.0)
        wp.atomic_add(ep_stats, 2, el)
        any_done[0] = 1
        er = 0.0
        el = 0.0
    ep_ret[i] = er
    ep_len[i] = el


@wp.kernel
def k_reset_obs(
    mask: wp.array[bool],
    c: Consts,
    seed: int,
    ctr: wp.array[int],
    time_steps: wp.array[int],
    m_joint_pos: wp.array2d[float],
    m_joint_vel: wp.array2d[float],
    m_body_pos: wp.array2d[wp.vec3],
    m_body_quat: wp.array2d[wp.vec4],
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    xpos: wp.array2d[wp.vec3],
    xquat: wp.array2d[wp.quat],
    sensordata: wp.array2d[float],
    act_cur: wp.array2d[float],
    obs: wp.array2d[float],
    cobs: wp.array2d[float],
):
    # observations of freshly reset worlds (after forward); other worlds keep their step observations
    i = wp.tid()
    if not mask[i]:
        return
    t = wp.clamp(time_steps[i], 0, c.T - 1)
    rng = wp.rand_init(seed + 555, ctr[0] * qpos.shape[0] + i)
    write_obs(i, t, c, m_joint_pos, m_joint_vel, m_body_pos, m_body_quat, qpos, qvel, xpos, xquat, sensordata, act_cur, rng, obs, cobs)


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
    a = arr.numpy()
    return wp.array(np.tile(a, (n,) + (1,) * (a.ndim - 1)), dtype=arr.dtype, device=arr.device)


class G1TrackingEnv:
    obs_dim = 160
    critic_dim = 286
    act_dim = NJ

    def __init__(self, num_envs: int, trajectory_path: str, seed: int = 0, device="cuda:0", reset_forward: str = "full",
                 play: bool = False, randomize: bool = True):
        self.num_envs, self.seed, self.device = num_envs, seed, device
        assert reset_forward in ("full", "kinematics")
        self.reset_forward = reset_forward
        info = self.info = json.load(open(os.path.join(_ASSETS, "g1_tracking_info.json")))
        self.mjm = mujoco.MjModel.from_binary_path(os.path.join(_ASSETS, "g1_tracking.mjb"))
        self.m = mjw.put_model(self.mjm)
        self.d = mjw.make_data(self.mjm, nworld=num_envs, nconmax=info["nconmax"], njmax=info["njmax"])
        self.substeps = int(round(info["control_dt"] / info["sim_dt"]))
        self.control_dt = float(info["control_dt"])
        self.timeout_s = 10.0
        self.max_episode_length = int(round(self.timeout_s / self.control_dt))

        # reference motion (tracked bodies only)
        mo = np.load(trajectory_path)
        idx = info["motion_body_indexes"]
        dev = device
        self.T = int(mo["joint_pos"].shape[0])
        self.nbins = int(self.T // (1.0 / self.control_dt)) + 1
        self.m_joint_pos = wp.array(mo["joint_pos"].astype(np.float32), device=dev)
        self.m_joint_vel = wp.array(mo["joint_vel"].astype(np.float32), device=dev)
        self.m_body_pos = wp.array(mo["body_pos_w"][:, idx].astype(np.float32), dtype=wp.vec3, device=dev)
        self.m_body_quat = wp.array(mo["body_quat_w"][:, idx].astype(np.float32), dtype=wp.vec4, device=dev)
        self.m_body_lin = wp.array(mo["body_lin_vel_w"][:, idx].astype(np.float32), dtype=wp.vec3, device=dev)
        self.m_body_ang = wp.array(mo["body_ang_vel_w"][:, idx].astype(np.float32), dtype=wp.vec3, device=dev)

        c = Consts()
        c.scale, c.offset = vecJ(*info["action_scale"]), vecJ(*info["default_joint_pos"])
        sl = np.array(info["soft_limits"])
        c.soft_lo, c.soft_hi = vecJ(*sl[:, 0]), vecJ(*sl[:, 1])
        c.qadr, c.vadr = vecJi(*info["qadr"]), vecJi(*info["vadr"])
        c.ctrl_id = vecJi(*[info["actuator_trn_joint"].index(j) for j in info["joint_names"]])
        c.body_id, c.body_root = vecB(*info["track_body_ids"]), vecB(*info["track_body_rootids"])
        if play:
            c.pose_lo = c.pose_hi = c.vel_lo = c.vel_hi = vec6()
            c.joint_noise = 0.0
        else:
            c.pose_lo, c.pose_hi = vec6(-0.05, -0.05, -0.01, -0.1, -0.1, -0.2), vec6(0.05, 0.05, 0.01, 0.1, 0.1, 0.2)
            c.vel_lo, c.vel_hi = vec6(-0.5, -0.5, -0.2, -0.52, -0.52, -0.78), vec6(0.5, 0.5, 0.2, 0.52, 0.52, 0.78)
            c.joint_noise = 0.1
        c.control_dt, c.timeout = self.control_dt, self.timeout_s
        c.T, c.nbins = self.T, self.nbins
        c.pushes, c.obs_noise, c.rsi = int(not play), int(not play), int(not play)
        self.c = c
        # lookup tables for kernels indexing them with runtime indices (struct vectors would go to local memory)
        self.t_ctrl_id = wp.array([info["actuator_trn_joint"].index(j) for j in info["joint_names"]], dtype=int, device=device)
        self.t_scale = wp.array(info["action_scale"], dtype=float, device=device)
        self.t_offset = wp.array(info["default_joint_pos"], dtype=float, device=device)
        self.t_body_id = wp.array(info["track_body_ids"], dtype=int, device=device)
        self.t_qadr = wp.array(info["qadr"], dtype=int, device=device)
        self.t_vadr = wp.array(info["vadr"], dtype=int, device=device)

        n = num_envs
        z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=device)
        self.obs, self.critic_obs = z(n, self.obs_dim), z(n, self.critic_dim)
        self.reward, self.done, self.timeout = z(n), z(n, dt=int), z(n, dt=int)
        self.reset_mask = wp.zeros(n, dtype=bool, device=device)
        self.ended = wp.zeros(n, dtype=bool, device=device)
        self.any_done, self.any_ended = z(1, dt=int), z(1, dt=int)
        self.rng_ctr = z(1, dt=int)
        self.time_steps, self.latch, self.fail_bin, self.hit = z(n, dt=int), z(n, dt=int), z(n, dt=int), z(n, dt=int)
        self.push_timer = z(n)
        self.act_cur, self.act_prev = z(n, NJ), z(n, NJ)
        self.bin_failed, self.cur_failed, self.counts, self.cdf = z(self.nbins), z(self.nbins), z(self.nbins + 1), z(self.nbins)
        self.ep_ret, self.ep_len, self.ep_stats = z(n), z(n), z(4)

        if randomize:
            self._startup_randomization()
        self.reset_all()

    # ------------------------------------------------------------------------------------------

    def _startup_randomization(self):
        """DomainRandomizationResetter (trigger="startup"): torso CoM offset and foot friction, once per world."""
        rng = np.random.default_rng(self.seed + 17)
        n = self.num_envs
        ipos = np.tile(self.m.body_ipos.numpy(), (n, 1, 1))
        cb = self.info["com_body"]
        ipos[:, cb, 0] += rng.uniform(-0.025, 0.025, n)
        ipos[:, cb, 1] += rng.uniform(-0.05, 0.05, n)
        ipos[:, cb, 2] += rng.uniform(-0.05, 0.05, n)
        self.m.body_ipos = wp.array(ipos.astype(np.float32), dtype=wp.vec3, device=self.device)
        fr = np.tile(self.m.geom_friction.numpy(), (n, 1, 1))
        fg = self.info["foot_geoms"]
        fr[:, fg, 0] = rng.uniform(0.3, 1.2, (n, len(fg)))
        self.m.geom_friction = wp.array(fr.astype(np.float32), dtype=wp.vec3, device=self.device)
        mjw.set_const(self.m, self.d)

    def _motion_args(self):
        return [self.m_joint_pos, self.m_joint_vel, self.m_body_pos, self.m_body_quat, self.m_body_lin, self.m_body_ang]

    def _reset_masked(self, mask, full_reset: bool):
        d = self.d
        if full_reset:
            mjw.reset_data(self.m, d, mask)
            wp.launch(k_bincount, self.num_envs, [mask, self.latch, self.fail_bin, self.counts], device=self.device)
        wp.launch(k_cdf, 1, [self.counts, self.cur_failed, self.bin_failed, self.nbins, 0.1, self.cdf], device=self.device)
        wp.launch(
            k_reset_worlds, self.num_envs,
            [mask, int(full_reset), self.seed, self.rng_ctr, self.c, self.cdf, *self._motion_args(), self.time_steps, self.latch,
             self.push_timer, self.act_cur, self.act_prev, d.qpos, d.qvel, d.ctrl],
            device=self.device,
        )
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)

    def _forward(self):
        if self.reset_forward == "kinematics":
            # only what the reset observations read: body poses, CoM velocities and the IMU velocity sensors
            mjw.kinematics(self.m, self.d)
            mjw.com_pos(self.m, self.d)
            mjw.com_vel(self.m, self.d)
            mjw.sensor_vel(self.m, self.d)
        else:
            mjw.forward(self.m, self.d)

    def _obs(self, mask=None):
        """Observations of all worlds, or (with ``mask``) only of freshly reset worlds after their forward()."""
        d = self.d
        wp.launch(
            k_obs2d, (self.num_envs, self.critic_dim),
            [mask if mask is not None else self.reset_mask, int(mask is not None), self.c.obs_noise, self.T, self.seed, self.rng_ctr,
             self.t_body_id, self.t_qadr, self.t_vadr, self.t_offset, self.time_steps,
             self.m_joint_pos, self.m_joint_vel, self.m_body_pos, self.m_body_quat, d.qpos, d.qvel, d.xpos, d.xquat, d.sensordata,
             self.act_cur, self.obs, self.critic_obs],
            device=self.device,
        )
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)

    def _reset_obs(self, mask):
        self._obs(mask)

    def reset_all(self, random_episode_length: bool = True):
        self.reset_mask.fill_(True)
        self._reset_masked(self.reset_mask, True)
        mjw.forward(self.m, self.d)
        if random_episode_length:
            wp.launch(k_random_time, self.num_envs, [self.d.time, self.seed, self.max_episode_length, self.control_dt], device=self.device)
        self._reset_obs(self.reset_mask)

    def step(self, actions):
        """Capturable control step (4 substeps) with motion advance, pushes and auto-reset."""
        n, d, m, dev = self.num_envs, self.d, self.m, self.device
        # resetter on_step hooks: motion advance (+ clip-end resample/teleport/forward), then pushes
        wp.launch(k_clear_flag, 1, [self.any_ended], device=dev)
        wp.launch(k_motion_advance, n, [self.time_steps, self.c, self.ended, self.any_ended], device=dev)
        if self.c.rsi:
            wp.launch(k_bins_ema, self.nbins, [self.bin_failed, self.cur_failed, 0.001], device=dev)
        if self.reset_forward == "full":
            # reaf-sim calls forward() after a clip-end teleport; the next mjw.step() recomputes it anyway
            capture_if_alloc(self.any_ended, on_true=lambda: (self._reset_masked(self.ended, False), mjw.forward(m, d)))
        else:
            wp.capture_if(self.any_ended, on_true=lambda: self._reset_masked(self.ended, False))
        if self.c.pushes:
            wp.launch(k_push, n, [self.seed, self.rng_ctr, self.c, self.push_timer, d.qpos, d.qvel], device=dev)
            wp.launch(k_inc, 1, [self.rng_ctr], device=dev)
        wp.launch(k_actions, (n, NJ), [actions, self.t_ctrl_id, self.t_scale, self.t_offset, self.act_cur, self.act_prev, d.ctrl, self.hit], device=dev)
        for _ in range(self.substeps):
            mjw.step(m, d)
            wp.launch(k_contact, n, [d.sensordata, self.hit], device=dev)
        wp.launch(k_clear_flag, 1, [self.any_done], device=dev)
        wp.launch(
            k_post_step, n,
            [self.c, self.seed, self.rng_ctr, self.time_steps, *self._motion_args(), d.qpos, d.qvel, d.xpos, d.xquat, d.cvel, d.subtree_com,
             d.sensordata, d.time, self.act_cur, self.act_prev, self.hit, self.latch, self.fail_bin, self.reward, self.done, self.timeout,
             self.reset_mask, self.any_done, self.ep_ret, self.ep_len, self.ep_stats, self.obs, self.critic_obs],
            device=dev,
        )
        self._obs()

        def after_reset():
            self._reset_masked(self.reset_mask, True)
            self._forward()
            self._reset_obs(self.reset_mask)

        capture_if_alloc(self.any_done, on_true=after_reset)
