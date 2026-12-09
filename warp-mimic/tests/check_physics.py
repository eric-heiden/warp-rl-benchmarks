"""Two control steps of MuJoCo Warp called directly (as the Warp trainer does) from XMimic's MJX reset states with the same
actions, per-world friction and CoM (data/ref_physics.npz from tools/ref_physics.py)."""

import os
import sys

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))
wp.config.quiet = True

from xmimic.model import load_model  # noqa: E402


def main():
    r = dict(np.load(os.path.join(ROOT, "data", "ref_physics.npz")))
    wp.init()
    import mujoco_warp as mjw

    mj, meta = load_model()
    N = r["qpos0"].shape[0]
    mx = mjw.put_model(mj)
    dx = mjw.make_data(mj, nworld=N, naconmax=N * meta["sim"]["nconmax"], njmax=256)
    mx.geom_friction = wp.array(r["geom_friction"], dtype=wp.vec3)
    mx.body_ipos = wp.array(r["body_ipos"], dtype=wp.vec3)
    wp.copy(dx.qpos, wp.array(r["qpos0"], dtype=float))
    wp.copy(dx.qvel, wp.array(r["qvel0"], dtype=float))
    default_q = np.asarray(meta["default_joint_pos"], np.float32)
    alpha = np.asarray(meta["action_scale"], np.float32)
    target = default_q + r["xi"][:, 1:30] + alpha * r["a"]
    tgt = wp.array(target.astype(np.float32), dtype=float)

    def ctl_step():
        wp.copy(dx.ctrl, tgt)
        for _ in range(4):
            mjw.step(mx, dx)

    graph = None
    if "--graph" in sys.argv:
        # capture the control step once (from a scratch copy of the state), then restore the state and replay the graph
        q0, v0 = wp.clone(dx.qpos), wp.clone(dx.qvel)
        ctl_step()
        with wp.ScopedCapture() as cap:
            ctl_step()
        graph = cap.graph
        wp.copy(dx.qpos, q0)
        wp.copy(dx.qvel, v0)
        dx.qacc_warmstart.zero_()
        print("graph mode; opt.graph_conditional =", getattr(mx.opt, "graph_conditional", None))
    for k in (1, 2):
        if graph is not None:
            wp.capture_launch(graph)
        else:
            ctl_step()
        qp, qv = dx.qpos.numpy(), dx.qvel.numpy()
        ep = np.abs(qp - r[f"qpos{k}"]).max(1)
        ev = np.abs(qv - r[f"qvel{k}"]).max(1)
        print(f"step {k}: qpos max err median {np.median(ep):.2e} max {ep.max():.2e} | qvel max err median {np.median(ev):.2e} max {ev.max():.2e}"
              f" | worlds with qvel err > 1e-2: {(ev > 1e-2).sum()} of {N}")  # fmt: skip


if __name__ == "__main__":
    main()
