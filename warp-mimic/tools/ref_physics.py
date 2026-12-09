"""One control step (4 physics substeps) of XMimic's MJX simulator from reset states with random actions, for checking
the Warp trainer's direct MuJoCo Warp calls (tests/check_physics.py).

    XLA_PYTHON_CLIENT_PREALLOCATE=false .venv-jax/bin/python tools/ref_physics.py data/ref_physics.npz
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "third_party", "xmimic")
sys.path.insert(0, XM)
os.chdir(XM)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xmimic.config import Config  # noqa: E402
from xmimic.kin import Kinematics  # noqa: E402
from xmimic.mdp import MDP  # noqa: E402
from xmimic.model import load_model  # noqa: E402
from xmimic.motion import load_motion  # noqa: E402
from xmimic.sim import Sim  # noqa: E402


def main(out):
    cfg = Config()
    mj, meta = load_model()
    meta["sim"]["njmax"] = cfg.njmax
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    N = 256
    sim = Sim(mj, meta, N, None, gamma=cfg.gamma, fail_reset=cfg.fail_reset)
    sim.mdp = MDP(kin, meta["default_joint_pos"], feet, sim.layout.dim)
    motion = load_motion(cfg.motion_dir, kin, feet)
    model_b, st = sim.init(jax.random.PRNGKey(0), motion)
    a = jax.random.normal(jax.random.PRNGKey(1), (N, len(meta["joint_names"]))) * 0.5
    d0 = st["data"]
    res = {"qpos0": np.asarray(d0.qpos), "qvel0": np.asarray(d0.qvel), "ctrl0": np.asarray(d0.ctrl), "xi": np.asarray(st["xi"]),
           "a": np.asarray(a), "geom_friction": np.asarray(model_b.geom_friction), "body_ipos": np.asarray(model_b.body_ipos)}  # fmt: skip
    step = jax.jit(lambda st, a: sim.step_core(model_b, motion, st, a))
    st1, o = step(st, a)
    res["qpos1"], res["qvel1"] = np.asarray(st1["data"].qpos), np.asarray(st1["data"].qvel)
    res["r"], res["term"] = np.asarray(o["r"]), np.asarray(o["term"])
    # a second step from there (warm start carried)
    st2, o2 = step(st1, a)
    res["qpos2"], res["qvel2"] = np.asarray(st2["data"].qpos), np.asarray(st2["data"].qvel)
    np.savez(out, **res)
    print("wrote", out, {k: v.shape for k, v in res.items()})


if __name__ == "__main__":
    main(sys.argv[1])
