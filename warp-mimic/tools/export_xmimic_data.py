"""Export XMimic's motion library and task constants to one npz, so the Warp trainer runs on exactly the same data.

Run in the JAX environment (CPU is enough):
    JAX_PLATFORMS=cpu .venv-jax/bin/python tools/export_xmimic_data.py data/xmimic_g1.npz
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "third_party", "xmimic")
sys.path.insert(0, XM)

from xmimic.algorithm import ERR_FLOOR_PARTS, Mirror  # noqa: E402
from xmimic.kin import Kinematics  # noqa: E402
from xmimic.mdp import MDP  # noqa: E402
from xmimic.model import load_model  # noqa: E402
from xmimic.motion import load_motion  # noqa: E402
from xmimic.sim import XiLayout  # noqa: E402


def main(out):
    _, meta = load_model()
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    layout = XiLayout(meta)
    mdp = MDP(kin, meta["default_joint_pos"], feet, layout.dim)
    motion = load_motion(os.path.join(XM, "data", "lafan1_g1"), kin, feet)
    J = len(meta["joint_names"])
    d = {}
    for k in ("root_p", "root_R", "root_v", "root_w", "q", "qd", "body_p", "body_R", "body_v", "body_w", "root_v_local",
              "root_w_local", "clip_id", "clip_start", "clip_end", "bin_clip", "bin_start", "frame_bin", "ref_contact"):
        d["motion_" + k] = np.asarray(getattr(motion, k))
    d["motion_names"] = np.asarray(motion.names)
    for k in ("parent", "joint_idx", "tracked_idx"):
        d["kin_" + k] = np.asarray(getattr(kin, k), np.int32)
    for k in ("axes", "off_p", "off_R", "q_lo", "q_hi"):
        d["kin_" + k] = np.asarray(getattr(kin, k), np.float32)
    d["feet"] = np.asarray(feet, np.int32)
    d["default_q"] = mdp.default_q
    d["soft_lo"], d["soft_hi"] = mdp.soft_lo.astype(np.float32), mdp.soft_hi.astype(np.float32)
    d["obs_noise"] = mdp.obs_noise
    d["xi_center"], d["xi_scale"], d["xi_offset_half"] = layout.center, layout.scale, layout.offset_half
    mir = Mirror(meta["joint_names"], layout)
    d["mirror_perm"], d["mirror_sign"] = mir.perm.astype(np.int32), mir.sign
    d["err_floor"] = np.concatenate([np.full((n,), v, np.float32) for n, v in ERR_FLOOR_PARTS]
                                    + [np.full((J,), 3e-3, np.float32), np.full((J,), 5e-2, np.float32)])
    nb = motion.num_bins
    prev = np.arange(nb) - 1
    bin_clip = np.asarray(motion.bin_clip)
    d["bin_prev"] = np.where((prev >= 0) & (bin_clip[np.maximum(prev, 0)] == bin_clip), prev, prev + 1).astype(np.int32)
    np.savez(out, **d)
    print(out, {k: v.shape for k, v in d.items()})


if __name__ == "__main__":
    main(sys.argv[1])
