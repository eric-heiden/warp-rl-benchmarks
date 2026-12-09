"""Reference losses and parameter gradients of XMimic's learner (algorithm.py: imagine and wm_loss) on fixed inputs, in
XMimic's bf16 arithmetic and in float32, for checking the Warp learner end to end (tests/check_learner.py).

    JAX_PLATFORMS=cpu taskset -c 3 .venv-jax/bin/python tools/ref_learner.py data/ref_learner.npz
"""

import os
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))

from xmimic import nets  # noqa: E402
from xmimic.algorithm import ERR_FLOOR_PARTS, XMimic  # noqa: E402
from xmimic.config import Config  # noqa: E402
from xmimic.kin import Kinematics  # noqa: E402
from xmimic.mdp import MDP, flatten_state  # noqa: E402
from xmimic.model import load_model  # noqa: E402
from xmimic.motion import GOAL_Q_OFFSET, load_motion  # noqa: E402
from xmimic.rot import so3_exp  # noqa: E402
from xmimic.sim import XiLayout  # noqa: E402


def rand_norm(rng, D, scale=1.0):
    return {"mean": jnp.asarray(rng.normal(0, 0.1 * scale, D).astype(np.float32)), "var": jnp.asarray(rng.uniform(0.5, 1.5, D).astype(np.float32) * scale ** 2),
            "count": jnp.asarray(1e5, jnp.float32)}  # fmt: skip


def main(out):
    cfg = Config()
    _, meta = load_model()
    J = len(meta["joint_names"])
    kin = Kinematics(meta)
    feet = [meta["tracked_bodies"].index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    layout = XiLayout(meta)
    mdp = MDP(kin, meta["default_joint_pos"], feet, layout.dim)
    mdp.obs_noise = np.zeros_like(mdp.obs_noise)  # deterministic: no observation noise
    motion = load_motion(os.path.join(ROOT, "third_party", "xmimic", "data", "lafan1_g1"), kin, feet)
    err_floor = np.concatenate([np.full((n,), v, np.float32) for n, v in ERR_FLOOR_PARTS] + [np.full((J,), 3e-3, np.float32), np.full((J,), 5e-2, np.float32)])
    fake = types.SimpleNamespace(cfg=cfg, mdp=mdp, layout=layout, err_floor=err_floor,
                                 ref=(GOAL_Q_OFFSET, np.asarray(meta["default_joint_pos"], np.float32), np.asarray(meta["action_scale"], np.float32)))
    rng = np.random.default_rng(5)
    B, H = 64, cfg.horizon
    ks = jax.random.split(jax.random.PRNGKey(5), 4)
    goal_dim, obs_dim = motion.goal_dim(cfg.goal_frames), 3 * J + 12
    pi, pi_b = nets.pi_init(ks[0], obs_dim, goal_dim, J, cfg.hist)
    wm, wm_b = nets.wm_init(ks[1], 13 + 2 * J + J + layout.dim, 12 + 2 * J)
    wm["net"][-1]["w"] = jnp.asarray(rng.normal(0, 0.02, wm["net"][-1]["w"].shape).astype(np.float32))
    wm["net"][-1]["b"] = jnp.asarray(rng.normal(0, 0.02, wm["net"][-1]["b"].shape).astype(np.float32))
    for layer in wm["net"][:-1]:
        layer["ln_g"] = layer["ln_g"] + jnp.asarray(rng.normal(0, 0.1, layer["ln_g"].shape).astype(np.float32))
        layer["ln_b"] = jnp.asarray(rng.normal(0, 0.1, layer["ln_b"].shape).astype(np.float32))
    pi["dec"][-1]["w"] = pi["dec"][-1]["w"] * 10.0  # a policy whose actions matter
    critic, critic_b = nets.critic_init(ks[2], 13 + 2 * J + mdp.critic_extra + goal_dim)
    pi_b = {"obs_norm": rand_norm(rng, obs_dim), "goal_norm": rand_norm(rng, goal_dim, 0.5)}
    wm_b = {"in_norm": rand_norm(rng, 13 + 2 * J + J + layout.dim), "out_norm": rand_norm(rng, 12 + 2 * J, 0.01),
            "inc_norm": rand_norm(rng, 12 + 2 * J, 0.01)}
    critic_b = {"norm": rand_norm(rng, 13 + 2 * J + mdp.critic_extra + goal_dim)}
    # starts: reference states with noise, inside their clips for H frames
    f = rng.integers(0, motion.num_frames - 40, B).astype(np.int32)
    ce = np.asarray(motion.clip_end)[np.asarray(motion.clip_id)[f]]
    f = np.minimum(f, ce - H - 1).astype(np.int32)
    p, R, v, w, q, qd = (np.asarray(x) for x in motion.ref_state(jnp.asarray(f)))
    p = p + rng.normal(0, 0.02, p.shape).astype(np.float32)
    R = np.asarray(jnp.einsum("nij,njk->nik", so3_exp(jnp.asarray(rng.normal(0, 0.05, (B, 3)).astype(np.float32))), R))
    S = tuple(jnp.asarray(x, jnp.float32) for x in (p, R, v + rng.normal(0, 0.1, v.shape).astype(np.float32), w, q, qd))
    xi = jnp.asarray(np.concatenate([rng.uniform(0.3, 1.2, (B, 1)), rng.uniform(-0.01, 0.01, (B, J)), rng.uniform(-0.05, 0.05, (B, 3))], -1).astype(np.float32))
    a_prev = jnp.asarray(rng.normal(0, 0.3, (B, J)).astype(np.float32))
    o = mdp.obs(motion, S, a_prev, xi, jnp.asarray(f))
    o_hist0 = jnp.broadcast_to(o[:, None], (B, cfg.hist, obs_dim)) + jnp.asarray(rng.normal(0, 0.05, (B, cfg.hist, obs_dim)).astype(np.float32))
    start = {"s": flatten_state(S), "xi": xi, "f": jnp.asarray(f), "a_prev": a_prev}
    keys = jax.random.split(ks[3], H)
    # world-model windows
    K = cfg.wm_window
    fw = rng.integers(0, motion.num_frames - 40, B).astype(np.int32)
    Sw = [motion.ref_state(jnp.asarray(fw + j)) for j in range(K + 1)]
    flat = lambda s: np.asarray(flatten_state(tuple(jnp.asarray(x) for x in s)))  # noqa: E731
    s_all = np.stack([flat(Sw[j]) for j in range(K + 1)], 1) + rng.normal(0, 0.01, (B, K + 1, 13 + 2 * J)).astype(np.float32)
    s_all[..., 3:7] /= np.linalg.norm(s_all[..., 3:7], axis=-1, keepdims=True)
    cut = (rng.uniform(0, 1, (B, K)) < 0.05)
    win = {"s": jnp.asarray(s_all[:, :K]), "s1": jnp.asarray(s_all[:, 1:]), "a": jnp.asarray(rng.normal(0, 0.5, (B, K, J)).astype(np.float32)),
           "xi": jnp.broadcast_to(xi[:, None], (B, K, layout.dim)), "cut": jnp.asarray(cut)}  # fmt: skip
    d = win["cut"].astype(jnp.float32)
    win["mask"] = jnp.cumprod(jnp.concatenate((jnp.ones((B, 1)), 1 - d[:, :-1]), -1), -1)
    res = {}
    for mode in ("bf16", "f32"):
        if mode == "bf16":
            nets.MM_OUT, nets.BF16 = jnp.bfloat16, jnp.bfloat16
        else:
            nets.MM_OUT, nets.BF16 = jnp.float32, jnp.float32

        def pi_loss(pi_):
            return XMimic.imagine(fake, pi_, pi_b, wm, wm_b, critic, critic_b, motion, start, o_hist0, keys)

        (loss, aux), g = jax.jit(jax.value_and_grad(pi_loss, has_aux=True))(pi)
        res[f"{mode}_pi_loss"] = np.asarray(loss)
        res[f"{mode}_r"], res[f"{mode}_d"] = np.asarray(aux["r"]), np.asarray(aux["d"])
        for name in ("enc", "dec"):
            for i, layer in enumerate(g[name]):
                for k in ("w", "b"):
                    res[f"{mode}_g_{name}.{i}.{k}"] = np.asarray(layer[k])
        if mode == "f32":
            # the critic phase's inputs and GAE targets on this rollout (XMimic.policy_update)
            S_c = tuple(jnp.concatenate((aux["S0"][i][None], aux["S_all"][i]), 0) for i in range(6))
            f_c = jnp.concatenate((aux["F"][:1], aux["F"] + 1), 0)
            g_c = jnp.concatenate((aux["G"], aux["g_H"][None]), 0)
            xi_c = jnp.broadcast_to(aux["xi_n"], (H + 1,) + aux["xi_n"].shape)
            X = jnp.concatenate((mdp.critic_features(motion, S_c, f_c, xi_c), g_c), -1)
            cb = {"norm": nets.rn_update(critic_b["norm"], X)}
            V = nets.critic_apply(critic, cb, X)
            R_ = V[-1]
            tg = [None] * H
            for t in range(H - 1, -1, -1):
                R_ = aux["r"][t] + cfg.gamma * (1 - aux["d"][t]) * ((1 - cfg.lam) * V[t + 1] + cfg.lam * R_)
                tg[t] = R_
            res["crit_X"], res["crit_V"], res["crit_Y"] = np.asarray(X), np.asarray(V), np.asarray(jnp.stack(tg))
            res["crit_norm1"] = np.concatenate([np.asarray(cb["norm"]["mean"]), np.asarray(cb["norm"]["var"]), [float(cb["norm"]["count"])]])
            res["im_S"] = np.concatenate([np.asarray(flatten_state(tuple(x[None] for x in aux["S0"])))] +
                                         [np.asarray(flatten_state(tuple(x for x in aux["S_all"])))], 0)
            res["im_S_R"] = np.concatenate([np.asarray(aux["S0"][1])[None], np.asarray(aux["S_all"][1])], 0)
        (wl, _), gw = jax.jit(jax.value_and_grad(lambda m: XMimic.wm_loss(fake, m, wm_b, win), has_aux=True))(wm)
        res[f"{mode}_wm_loss"] = np.asarray(wl)
        for i, layer in enumerate(gw["net"]):
            for k, v_ in layer.items():
                res[f"{mode}_gw_net.{i}.{ {'ln_g': 'ln_g', 'ln_b': 'ln_b'}.get(k, k)}"] = np.asarray(v_)
        print(mode, "pi loss", float(loss), "wm loss", float(wl), flush=True)
    # five consecutive policy updates on this batch (XMimic policy_update's clipping and fast_nets.optim_step), bf16
    from xmimic import fast_nets as fn
    from xmimic import optim as xo

    pi_mask = {"enc": nets.muon_mask(pi["enc"]), "dec": nets.muon_mask(pi["dec"])}

    for mode in ("f32", "bf16"):  # bf16 last: its results are the seq_* reference
        nets.MM_OUT, nets.BF16 = (jnp.bfloat16, jnp.bfloat16) if mode == "bf16" else (jnp.float32, jnp.float32)
        @jax.jit
        def upd(p_, opt):
            (loss, _), g = jax.value_and_grad(lambda q: XMimic.imagine(fake, q, pi_b, wm, wm_b, critic, critic_b, motion, start, o_hist0, keys),
                                              has_aux=True)(p_)
            g, gn = xo.clip_by_global_norm(g, 1.0)
            g = jax.tree.map(lambda x: jnp.clip(x, -cfg.pi_clip_value, cfg.pi_clip_value), g)
            p_, opt = fn.optim_step(p_, g, opt, pi_mask, jnp.float32(1.6e-3), betas=(cfg.pi_beta1, 0.95))
            return p_, opt, loss, gn
        opt = xo.init(pi, pi_mask)
        p_ = pi
        losses, gns = [], []
        upd_m = upd
        for k in range(5):
            p_, opt, loss, gn = upd_m(p_, opt)
            losses.append(float(loss))
            gns.append(float(gn))
        pre = "seq_" if mode == "bf16" else "seqf_"
        res[pre + "loss"], res[pre + "gn"] = np.asarray(losses), np.asarray(gns)
        for name in ("enc", "dec"):
            for i, layer in enumerate(p_[name]):
                res[f"{pre}{name}.{i}.w"], res[f"{pre}{name}.{i}.b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
        print(mode, "5 updates: losses", losses, "grad norms", gns, flush=True)
    # inputs
    for name in ("enc", "dec"):
        for i, layer in enumerate(pi[name]):
            res[f"p_{name}.{i}.w"], res[f"p_{name}.{i}.b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
    for i, layer in enumerate(wm["net"]):
        for k, v_ in layer.items():
            res[f"w_net.{i}.{k}"] = np.asarray(v_)
    for i, layer in enumerate(critic["net"]):
        res[f"c_net.{i}.w"], res[f"c_net.{i}.b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
    for name, st in (("obs", pi_b["obs_norm"]), ("goal", pi_b["goal_norm"]), ("in", wm_b["in_norm"]), ("out", wm_b["out_norm"]),
                     ("inc", wm_b["inc_norm"]), ("crit", critic_b["norm"])):
        res[f"n_{name}"] = np.concatenate([np.asarray(st["mean"]), np.asarray(st["var"]), [float(st["count"])]]).astype(np.float32)
    res["s0"], res["xi"], res["f0"], res["a_prev"], res["o_hist0"] = np.asarray(start["s"]), np.asarray(xi), f, np.asarray(a_prev), np.asarray(o_hist0)
    for k in ("s", "s1", "a", "xi", "mask"):
        res[f"win_{k}"] = np.asarray(win[k])
    np.savez(out, **res)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
