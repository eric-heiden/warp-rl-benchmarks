"""The motion library and task constants on the device (exported from XMimic by tools/export_xmimic_data.py).

State layouts:
  S76 (learner, imagined states): p 0:3, R 3:12 (row-major), v 12:15, w 15:18, q 18:47, qd 47:76
  S71 (replay buffer, XMimic's flatten_state): p 0:3, quat wxyz 3:7, v 7:10, w 10:13, q 13:42, qd 42:71
"""

from __future__ import annotations

import numpy as np

import warp as wp

J = 29
SD = 76  # learner state width
FD = 71  # buffer state width
OBS = 3 * J + 12  # 99
XI = 1 + J + 3  # 33
INV = 13 + 2 * J  # 71
WM_IN = INV + J + XI  # 133
WM_OUT = 12 + 2 * J  # 70
NT = 14  # tracked bodies
CRIT_FEAT = INV + J + NT * 3 + 3 + 6 + XI  # 184
K_GOAL = 10
GOAL_PER = 3 + 6 + 3 + 3 + 2 * J  # 73
GOAL = K_GOAL * GOAL_PER  # 730
CRIT_IN = CRIT_FEAT + GOAL  # 914
GOAL_Q_OFFSET = 15
CONTROL_DT = 0.02
BIN_FRAMES = 50
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@wp.struct
class Motion:
    root_p: wp.array(dtype=wp.vec3)
    root_R: wp.array(dtype=wp.mat33)
    root_v: wp.array(dtype=wp.vec3)
    root_w: wp.array(dtype=wp.vec3)
    root_v_local: wp.array(dtype=wp.vec3)
    root_w_local: wp.array(dtype=wp.vec3)
    q: wp.array2d(dtype=float)
    qd: wp.array2d(dtype=float)
    body_p: wp.array2d(dtype=wp.vec3)
    body_R: wp.array2d(dtype=wp.mat33)
    body_v: wp.array2d(dtype=wp.vec3)
    body_w: wp.array2d(dtype=wp.vec3)
    clip_id: wp.array(dtype=int)
    clip_start: wp.array(dtype=int)
    clip_end: wp.array(dtype=int)
    frame_bin: wp.array(dtype=int)
    bin_clip: wp.array(dtype=int)
    bin_start: wp.array(dtype=int)
    bin_prev: wp.array(dtype=int)
    ref_contact: wp.array2d(dtype=float)
    num_frames: int
    num_bins: int


@wp.struct
class Consts:
    default_q: wp.array(dtype=float)
    alpha: wp.array(dtype=float)
    soft_lo: wp.array(dtype=float)
    soft_hi: wp.array(dtype=float)
    q_lo: wp.array(dtype=float)
    q_hi: wp.array(dtype=float)
    xi_center: wp.array(dtype=float)
    xi_scale: wp.array(dtype=float)
    obs_noise: wp.array(dtype=float)
    err_floor: wp.array(dtype=float)
    mirror_perm: wp.array(dtype=int)
    mirror_sign: wp.array(dtype=float)


def load(path, meta, device):
    """(Motion, Consts, numpy dict) from the exported npz and XMimic's G1 metadata."""
    z = np.load(path)
    h = {k: z[k] for k in z.files}
    m = Motion()
    a = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=device)  # noqa: E731
    m.root_p, m.root_R = a(h["motion_root_p"], wp.vec3), a(h["motion_root_R"], wp.mat33)
    m.root_v, m.root_w = a(h["motion_root_v"], wp.vec3), a(h["motion_root_w"], wp.vec3)
    m.root_v_local, m.root_w_local = a(h["motion_root_v_local"], wp.vec3), a(h["motion_root_w_local"], wp.vec3)
    m.q, m.qd = a(h["motion_q"]), a(h["motion_qd"])
    m.body_p, m.body_R = a(h["motion_body_p"], wp.vec3), a(h["motion_body_R"], wp.mat33)
    m.body_v, m.body_w = a(h["motion_body_v"], wp.vec3), a(h["motion_body_w"], wp.vec3)
    for k in ("clip_id", "clip_start", "clip_end", "frame_bin", "bin_clip", "bin_start"):
        setattr(m, k, a(h["motion_" + k].astype(np.int32), int))
    m.bin_prev = a(h["bin_prev"].astype(np.int32), int)
    m.ref_contact = a(h["motion_ref_contact"])
    m.num_frames = int(h["motion_clip_id"].shape[0])
    m.num_bins = int(h["motion_bin_start"].shape[0])
    c = Consts()
    c.default_q, c.alpha = a(h["default_q"]), a(np.asarray(meta["action_scale"], np.float32))
    c.soft_lo, c.soft_hi = a(h["soft_lo"]), a(h["soft_hi"])
    c.q_lo, c.q_hi = a(h["kin_q_lo"]), a(h["kin_q_hi"])
    c.xi_center, c.xi_scale = a(h["xi_center"]), a(h["xi_scale"])
    c.obs_noise, c.err_floor = a(h["obs_noise"]), a(h["err_floor"])
    c.mirror_perm, c.mirror_sign = a(h["mirror_perm"].astype(np.int32), int), a(h["mirror_sign"])
    return m, c, h
