"""Reference values of XMimic's task functions (and gradients) on test inputs, for checking the Warp kernels.

    JAX_PLATFORMS=cpu .venv-jax/bin/python tools/ref_mdp.py data/xmimic_g1.npz data/ref_mdp.npz
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", False)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))

from xmimic import nets  # noqa: E402
from xmimic.algorithm import XMimic  # noqa: E402,F401
from xmimic.kin import Kinematics  # noqa: E402
from xmimic.mdp import MDP, flatten_state  # noqa: E402
from xmimic.model import load_model  # noqa: E402
from xmimic.motion import load_motion  # noqa: E402
from xmimic.rot import so3_exp  # noqa: E402
from xmimic.sim import XiLayout  # noqa: E402


def main(out):
    _, meta = load_model()
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    layout = XiLayout(meta)
    mdp = MDP(kin, meta["default_joint_pos"], feet, layout.dim)
    motion = load_motion(os.path.join(ROOT, "third_party", "xmimic", "data", "lafan1_g1"), kin, feet)
    rng = np.random.default_rng(0)
    B, J = 256, 29
    f = rng.integers(0, motion.num_frames - 40, B).astype(np.int32)
    p, R, v, w, q, qd = (np.asarray(x) for x in motion.ref_state(jnp.asarray(f)))
    p = p + rng.normal(0, 0.05, p.shape).astype(np.float32)
    R = np.asarray(jnp.einsum("nij,njk->nik", so3_exp(jnp.asarray(rng.normal(0, 0.2, (B, 3)).astype(np.float32))), R))
    v = v + rng.normal(0, 0.3, v.shape).astype(np.float32)
    w = w + rng.normal(0, 0.5, w.shape).astype(np.float32)
    q = q + rng.normal(0, 0.1, q.shape).astype(np.float32)
    qd = qd + rng.normal(0, 0.5, qd.shape).astype(np.float32)
    S = tuple(jnp.asarray(x, jnp.float32) for x in (p, R, v, w, q, qd))
    a = jnp.asarray(rng.normal(0, 1, (B, J)).astype(np.float32))
    ap = jnp.asarray(rng.normal(0, 1, (B, J)).astype(np.float32))
    xi = jnp.asarray(np.concatenate([rng.uniform(0.3, 1.2, (B, 1)), rng.uniform(-0.01, 0.01, (B, J)), rng.uniform(-0.05, 0.05, (B, 3))], -1).astype(np.float32))
    xi_n = layout.normalize(xi)
    y = jnp.asarray(rng.normal(0, 0.5, (B, 70)).astype(np.float32))
    st = lambda D: {"mean": jnp.asarray(rng.normal(0, 0.2, D).astype(np.float32)), "var": jnp.asarray(rng.uniform(0.2, 2.0, D).astype(np.float32)), "count": jnp.ones(())}  # noqa: E731
    out_norm, inc_norm = st(70), st(70)
    S1 = nets.wm_integrate(S, y * nets.rn_std(out_norm, 1e-4) + out_norm["mean"], 0.02)
    res = {"f": f, "S_p": p, "S_R": R, "S_v": v, "S_w": w, "S_q": q, "S_qd": qd, "a": np.asarray(a), "ap": np.asarray(ap), "xi": np.asarray(xi),
           "y": np.asarray(y), "out_mean": np.asarray(out_norm["mean"]), "out_var": np.asarray(out_norm["var"]),
           "inc_mean": np.asarray(inc_norm["mean"]), "inc_var": np.asarray(inc_norm["var"])}
    res["obs"] = np.asarray(mdp.obs(motion, S, ap, xi, jnp.asarray(f)))
    res["goal"] = np.asarray(motion.goal(jnp.asarray(f), 10))
    res["reward"] = np.asarray(mdp.reward(motion, S, jnp.asarray(f), a, ap))
    res["reward_c"] = np.asarray(mdp.reward(motion, S, jnp.asarray(f), a, ap, w_contact=0.25))
    res["soft_term"] = np.asarray(mdp.soft_termination(motion, S, jnp.asarray(f)))
    res["term"] = np.asarray(mdp.termination(motion, S, jnp.asarray(f)))
    res["critic_feat"] = np.asarray(mdp.critic_features(motion, S, jnp.asarray(f), xi_n))
    res["wm_inputs"] = np.asarray(nets.wm_inputs(S, a, xi_n))
    res["flat"] = np.asarray(flatten_state(S))
    for i, k in enumerate(("p", "R", "v", "w", "q", "qd")):
        res["S1_" + k] = np.asarray(S1[i])
    res["wm_targets"] = np.asarray(nets.wm_targets(S, S1, 0.02))
    res["increments"] = np.asarray(nets.increments(S, S1))
    std = jnp.maximum(nets.rn_std(inc_norm, 1e-4), jnp.asarray(np.load(sys.argv[1])["err_floor"]))
    e = ((nets.state_error(S1, S) / std) ** 2).mean(-1)
    res["wm_e"] = np.asarray(e)

    # gradients
    def g_reward(S, a, ap):
        return mdp.reward(motion, S, jnp.asarray(f), a, ap, w_contact=0.25).sum()

    gS, ga, gap = jax.grad(g_reward, argnums=(0, 1, 2))(S, a, ap)
    for i, k in enumerate(("p", "R", "v", "w", "q", "qd")):
        res["grad_reward_" + k] = np.asarray(gS[i])
    res["grad_reward_a"], res["grad_reward_ap"] = np.asarray(ga), np.asarray(gap)

    def g_chain(S, y):
        S1 = nets.wm_integrate(S, y * nets.rn_std(out_norm, 1e-4) + out_norm["mean"], 0.02)
        return (((nets.state_error(S1, S) / std) ** 2).mean(-1)).sum() + mdp.critic_features(motion, S1, jnp.asarray(f) + 1, xi_n).sum()

    gS, gy = jax.grad(g_chain, argnums=(0, 1))(S, y)
    for i, k in enumerate(("p", "R", "v", "w", "q", "qd")):
        res["grad_chain_" + k] = np.asarray(gS[i])
    res["grad_chain_y"] = np.asarray(gy)
    np.savez(out, **res)
    print("wrote", out, len(res))


if __name__ == "__main__":
    main(sys.argv[2])
