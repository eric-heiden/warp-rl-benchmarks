"""Train XMimic for 200 iterations, then export its replay buffer, networks and normalizers, and the learner's statistics
on fresh batches (world-model loss, imagined return, survival, policy gradient norm) without updating, so that the Warp
learner can be measured on the same state (tests/check_midtrain.py).

    .venv-jax/bin/python tools/ref_midtrain.py data/ref_midtrain.npz
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XM = os.path.join(ROOT, "third_party", "xmimic")
sys.path.insert(0, XM)
OUT = os.path.abspath(sys.argv[1])
os.chdir(XM)
import train  # noqa: E402

train.runtime_defaults()
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xmimic import buffer as rb  # noqa: E402
from xmimic import optim  # noqa: E402
from xmimic.algorithm import XMimic  # noqa: E402
from xmimic.config import Config  # noqa: E402
from xmimic.fast import FastXMimic  # noqa: E402


def main():
    cfg = Config(eprobe_share=0.0)
    xm = FastXMimic(cfg)
    consts, carry = xm.init(jax.random.PRNGKey(0))
    carry, _ = xm.make_warmup(cfg.warmup_steps)(consts, carry)
    chunk = xm.make_chunk(50)
    for _ in range(4):
        carry, st, _ = chunk(consts, carry)
    jax.block_until_ready(carry)
    print("trained 200 iterations", flush=True)
    motion = consts["motion"]

    @jax.jit
    def wm_stat(carry, key):
        w = rb.sample_windows(carry["buf"], key, cfg.wm_batch, cfg.wm_window)
        loss, _ = XMimic.wm_loss(xm, carry["wm"], carry["wm_b"], w)
        return loss / cfg.wm_window

    @jax.jit
    def pi_stat(carry, key):
        k_s, k_i = jax.random.split(key)
        start, o_hist0 = xm.sample_policy_batch(consts, carry["buf"], k_s)
        keys = jax.random.split(k_i, cfg.horizon)
        (loss, aux), g = jax.value_and_grad(lambda p: XMimic.imagine(xm, p, carry["pi_b"], carry["wm"], carry["wm_b"], carry["critic"],
                                                                     carry["critic_b"], motion, start, o_hist0, keys), has_aux=True)(carry["pi"])  # fmt: skip
        _, gn = optim.clip_by_global_norm(g, 1.0)
        ir = ((aux["c_t"] * aux["r"]).sum(0) / cfg.horizon / 0.1).mean()
        return loss, ir, aux["surv"].mean(), gn

    res = {}
    # one fixed start batch without observation noise, in float32 and bf16 matmuls: loss, aux and gradients
    from xmimic import nets
    from xmimic.mdp import flatten_state  # noqa: F401

    obs_noise = xm.mdp.obs_noise
    xm.mdp.obs_noise = np.zeros_like(obs_noise)
    start, o_hist0 = jax.jit(lambda c, k: xm.sample_policy_batch(consts, c["buf"], k))(carry, jax.random.PRNGKey(7))
    keys = jax.random.split(jax.random.PRNGKey(8), cfg.horizon)
    for mode in ("f32", "bf16"):
        nets.MM_OUT, nets.BF16 = (jnp.float32, jnp.float32) if mode == "f32" else (jnp.bfloat16, jnp.bfloat16)

        def fixed(p, carry=carry):
            return XMimic.imagine(xm, p, carry["pi_b"], carry["wm"], carry["wm_b"], carry["critic"], carry["critic_b"], motion, start, o_hist0, keys)

        (loss, aux), g = jax.jit(jax.value_and_grad(fixed, has_aux=True))(carry["pi"])
        _, gn = optim.clip_by_global_norm(g, 1.0)
        res[f"fx_{mode}_loss"], res[f"fx_{mode}_surv"], res[f"fx_{mode}_gn"] = np.asarray(loss), np.asarray(aux["surv"]), np.asarray(gn)
        res[f"fx_{mode}_r"], res[f"fx_{mode}_d"] = np.asarray(aux["r"]), np.asarray(aux["d"])
        res[f"fx_{mode}_S_p"] = np.asarray(aux["S_all"][0])
        for name in ("enc", "dec"):
            for i, layer in enumerate(g[name]):
                res[f"fx_{mode}_g_{name}.{i}.w"] = np.asarray(layer["w"])
        print(mode, "fixed batch: loss", float(loss), "surv", float(aux["surv"].mean()), "gn", float(gn), flush=True)
    # the collection policy (nets.pi_apply) on observation histories and goals from the buffer's start states
    oh = o_hist0
    g = motion.goal(start["f"], cfg.goal_frames)
    for mode in ("f32", "bf16"):
        nets.MM_OUT, nets.BF16 = (jnp.float32, jnp.float32) if mode == "f32" else (jnp.bfloat16, jnp.bfloat16)
        res[f"act_{mode}"] = np.asarray(jax.jit(lambda p, b, oh, g: nets.pi_apply(p, b, oh, g, xm.ref))(carry["pi"], carry["pi_b"], oh, g))
    res["act_goal"] = np.asarray(g)
    nets.MM_OUT, nets.BF16 = jnp.bfloat16, jnp.bfloat16
    xm.mdp.obs_noise = obs_noise
    for k in ("s", "a_prev", "xi", "f"):
        res["fx_start_" + k] = np.asarray(start[k])
    res["fx_o_hist0"] = np.asarray(o_hist0)
    W, P = [], []
    for k in range(16):
        W.append(float(wm_stat(carry, jax.random.PRNGKey(100 + k))))
        P.append([float(x) for x in pi_stat(carry, jax.random.PRNGKey(200 + k))])
    res["wm_stats"], res["pi_stats"] = np.asarray(W), np.asarray(P)
    print("wm loss/8 mean", np.mean(W), "std", np.std(W), "| pi loss, ir, surv, gn mean", np.mean(P, 0), "std", np.std(P, 0), flush=True)
    # optimizer states, then 40 learner-only iterations (no collection) and the statistics again
    def opt_export(prefix, params_tree, opt, names):
        res[prefix + "_t"] = np.asarray(opt["t"])
        flat_s, _ = jax.tree.flatten(opt["leaves"], is_leaf=lambda x: isinstance(x, dict) and ("buf" in x or "m" in x))
        for name, s_ in zip(names, flat_s):
            for k, v in s_.items():
                res[f"{prefix}_{k}_{name}"] = np.asarray(v)

    def leaf_names(tree, root):
        out = []
        for key in root:
            for i, layer in enumerate(tree[key]):
                for k in sorted(layer):
                    out.append(f"{key}.{i}.{k}")
        return out

    pi_names = leaf_names(carry["pi"], ("dec", "enc"))
    opt_export("opi", carry["pi"], carry["opt_pi"], pi_names)
    opt_export("owm", carry["wm"], carry["opt_wm"], leaf_names(carry["wm"], ("net",)))
    opt_export("ov", carry["critic"], carry["opt_v"], leaf_names(carry["critic"], ("net",)))
    print("leaf order (pi):", pi_names[:6], flush=True)
    state_200 = carry
    # one world-model update on a fixed (mirrored) window batch from this state: windows, loss, gradient norm, new params
    from xmimic import fast_nets as fnm

    w1 = xm.sample_wm_batch(carry["buf"], jax.random.PRNGKey(55))
    pre1 = xm._wm_targets(w1, carry["wm_b"])
    for k in ("s", "s1", "a", "xi", "mask"):
        res["w1_" + k] = np.asarray(w1[k])
    step1 = jax.jit(lambda c: xm.wm_update_presampled(c, w1, pre1, jnp.float32(4e-4)))
    cc, losses10 = carry, []
    for _ in range(10):
        cc, s_ = step1(cc)
        losses10.append(float(s_["wm"]))
    res["w10_losses"] = np.asarray(losses10)
    print("10 updates on one batch:", np.round(losses10, 5), flush=True)
    del cc
    c1, wst1 = step1(carry)
    res["w1_loss"] = np.asarray(wst1["wm"])
    for i, layer in enumerate(c1["wm"]["net"]):
        for k, v in layer.items():
            res[f"w1_new_net.{i}.{k}"] = np.asarray(v)
    # the clipped-gradient norm of that update
    taps0 = [jnp.zeros((cfg.wm_window, w1["s"].shape[0], layer["w"].shape[1]), jnp.bfloat16) for layer in carry["wm"]["net"]]
    (_, (_, ins)), (g1, gt1) = jax.value_and_grad(lambda p, t: xm.wm_loss(p, carry["wm_b"], w1, pre1, t), argnums=(0, 1), has_aux=True)(carry["wm"], taps0)
    dg = fnm.deferred_grads(ins, gt1)
    g1 = {"net": [{**gl, "w": d_["w"], "b": d_["b"]} for gl, d_ in zip(g1["net"], dg)]}
    res["w1_gn"] = np.asarray(optim.clip_by_global_norm(g1, 1.0)[1])
    print("one wm update: loss/8", float(wst1["wm"]), "grad norm", float(res["w1_gn"]), flush=True)
    del c1, g1, gt1, ins, dg, taps0, w1, pre1
    import gc

    gc.collect()
    lr, pi_lr = jnp.float32(4e-4), jnp.float32(1.6e-3)
    learn = jax.jit(lambda c, k: xm.policy_update(consts, xm.wm_updates(c, jax.random.fold_in(k, 1), lr)[0], jax.random.fold_in(k, 2), lr, pi_lr)[0])
    c2 = carry
    wm_only = jax.jit(lambda c, k: xm.wm_updates(c, k, lr))
    traj = []
    for i in range(40):
        _, wst = wm_only(c2, jax.random.fold_in(jax.random.PRNGKey(1000 + i), 1))
        traj.append(float(wst["wm"][-1]))
        c2 = learn(c2, jax.random.PRNGKey(1000 + i))
    print("xmimic wm loss per learner-only iteration:", np.round(traj[:10], 4), "...", np.round(traj[-3:], 4), flush=True)
    W2, P2 = [], []
    for k in range(16):
        W2.append(float(wm_stat(c2, jax.random.PRNGKey(300 + k))))
        P2.append([float(x) for x in pi_stat(c2, jax.random.PRNGKey(400 + k))])
    res["wm_stats40"], res["pi_stats40"] = np.asarray(W2), np.asarray(P2)
    print("after 40 learner-only iterations: wm", np.mean(W2), "| pi loss, ir, surv, gn", np.mean(P2, 0), flush=True)
    carry = state_200
    buf = jax.device_get(carry["buf"])
    for k in ("s", "s1", "a", "a_prev", "xi", "f", "ep_step", "cut", "ptr", "size"):
        res["buf_" + k] = np.asarray(buf[k])
    for name in ("enc", "dec"):
        for i, layer in enumerate(carry["pi"][name]):
            res[f"p_{name}.{i}.w"], res[f"p_{name}.{i}.b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
    for i, layer in enumerate(carry["wm"]["net"]):
        for k, v in layer.items():
            res[f"w_net.{i}.{k}"] = np.asarray(v)
    for i, layer in enumerate(carry["critic"]["net"]):
        res[f"c_net.{i}.w"], res[f"c_net.{i}.b"] = np.asarray(layer["w"]), np.asarray(layer["b"])
    for name, st_ in (("obs", carry["pi_b"]["obs_norm"]), ("goal", carry["pi_b"]["goal_norm"]), ("in", carry["wm_b"]["in_norm"]),
                      ("out", carry["wm_b"]["out_norm"]), ("inc", carry["wm_b"]["inc_norm"]), ("crit", carry["critic_b"]["norm"])):
        res[f"n_{name}"] = np.concatenate([np.asarray(st_["mean"]), np.asarray(st_["var"]), [float(st_["count"])]]).astype(np.float32)
    np.savez(OUT, **res)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
