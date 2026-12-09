"""Check the Warp task kernels (values and gradients) against XMimic's JAX functions (data/ref_mdp.npz)."""

import json
import os
import sys

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
wp.config.quiet = True

from warpmimic import data as D  # noqa: E402
from warpmimic import mdp, mdp_diff  # noqa: E402
from warpmimic._kin_gen import fk_critic, fk_reward  # noqa: E402




@wp.kernel
def t_reward(S: wp.array2d(dtype=float), A: wp.array2d(dtype=float), Ap: wp.array2d(dtype=float), f: wp.array(dtype=int),
             m: D.Motion, c: D.Consts, wc: float, r: wp.array(dtype=float), tot: wp.array(dtype=float)):  # fmt: skip
    b = wp.tid()
    v = fk_reward(S, b, A, b, Ap, b, m, c, f[b], wc)
    r[b] = v
    wp.atomic_add(tot, 0, v)


@wp.kernel
def t_soft(S: wp.array2d(dtype=float), f: wp.array(dtype=int), m: D.Motion, d: wp.array(dtype=float), term: wp.array(dtype=int)):
    b = wp.tid()
    fb = f[b]
    e_z = wp.abs(m.root_p[fb][2] - S[b, 2])
    e_tilt = wp.abs(m.root_R[fb][2, 2] - S[b, 11])
    d[b] = 1.0 - (1.0 - mdp.sigmoid((e_z - 0.25) / 0.02)) * (1.0 - mdp.sigmoid((e_tilt - 0.8) / 0.04))
    term[b] = int(mdp.termination(S, b, m, fb))


@wp.kernel
def t_feat(S: wp.array2d(dtype=float), f: wp.array(dtype=int), fo: int, xin: wp.array2d(dtype=float), m: D.Motion, c: D.Consts,
           out: wp.array2d(dtype=float)):  # fmt: skip
    b = wp.tid()
    fk_critic(S, b, m, c, f[b] + fo, xin, b, out, b)


@wp.kernel
def t_sum(x: wp.array2d(dtype=float), tot: wp.array(dtype=float)):
    i, j = wp.tid()
    wp.atomic_add(tot, 0, x[i, j])


@wp.kernel
def t_xin(xi: wp.array2d(dtype=float), c: D.Consts, out: wp.array2d(dtype=float)):
    b, j = wp.tid()
    out[b, j] = mdp.xi_norm(xi, b, j, c)


def s76(r, pre="S_"):
    B = r[pre + "p"].shape[0]
    return np.concatenate([r[pre + "p"], r[pre + "R"].reshape(B, 9), r[pre + "v"], r[pre + "w"], r[pre + "q"], r[pre + "qd"]], -1).astype(np.float32)


def g76(r, pre):
    return s76(r, pre)


def rel(a, b):
    return float(np.max(np.abs(a - b)) / (np.max(np.abs(b)) + 1e-12))


def main():
    wp.init()
    dev = "cuda:0"
    meta = json.load(open(os.path.join(ROOT, "third_party", "xmimic", "assets", "g1", "meta.json")))
    m, c, h = D.load(os.path.join(ROOT, "data", "xmimic_g1.npz"), meta, dev)
    r = dict(np.load(os.path.join(ROOT, "data", "ref_mdp.npz")))
    B = r["f"].shape[0]
    arr = lambda x, dt=float, g=False: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev, requires_grad=g)  # noqa: E731
    S = arr(s76(r), g=True)
    A, Ap, xi, f = arr(r["a"], g=True), arr(r["ap"], g=True), arr(r["xi"]), arr(r["f"], int)
    res = {}
    seed = wp.zeros(1, dtype=int, device=dev)
    o = wp.zeros((B, 99), dtype=float, device=dev)
    wp.launch(mdp.k_obs, dim=(B, 99), inputs=[S, Ap, xi, f, m, c, seed, 0, 0, o], device=dev)
    res["obs"] = rel(o.numpy(), r["obs"])
    G = wp.zeros((B, 730), dtype=float, device=dev)
    wp.launch(mdp.k_goal, dim=(B, 730), inputs=[f, m, G], device=dev)
    res["goal"] = rel(G.numpy(), r["goal"])
    for wc, key in ((0.0, "reward"), (0.25, "reward_c")):
        rr = wp.zeros(B, dtype=float, device=dev, requires_grad=True)
        tot = wp.zeros(1, dtype=float, device=dev, requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(t_reward, dim=B, inputs=[S, A, Ap, f, m, c, wc, rr, tot], device=dev)
        res[key] = rel(rr.numpy(), r[key])
        if wc > 0:
            tape.backward(loss=tot)
            gs = S.grad.numpy()
            bad = np.argwhere(~np.isfinite(gs))
            if len(bad):
                print("non-finite reward grads: rows", np.unique(bad[:, 0])[:10], "cols", np.unique(bad[:, 1]))
            res["grad_reward_S"] = rel(np.nan_to_num(gs), g76(r, "grad_reward_"))
            res["grad_reward_a"] = rel(A.grad.numpy(), r["grad_reward_a"])
            res["grad_reward_ap"] = rel(Ap.grad.numpy(), r["grad_reward_ap"])
            tape.zero()
    dd = wp.zeros(B, dtype=float, device=dev)
    tm = wp.zeros(B, dtype=int, device=dev)
    wp.launch(t_soft, dim=B, inputs=[S, f, m, dd, tm], device=dev)
    res["soft_term"] = rel(dd.numpy(), r["soft_term"])
    res["term_mismatch"] = int((tm.numpy().astype(bool) != r["term"]).sum())
    xin = wp.zeros((B, 33), dtype=float, device=dev)
    wp.launch(t_xin, dim=(B, 33), inputs=[xi, c, xin], device=dev)
    feat = wp.zeros((B, 184), dtype=float, device=dev)
    wp.launch(t_feat, dim=B, inputs=[S, f, 0, xin, m, c, feat], device=dev)
    res["critic_feat"] = rel(feat.numpy(), r["critic_feat"])
    # world model: integrate, targets, increments, error, and the gradient of a chain through them
    y = arr(r["y"], g=True)
    out_st = arr(np.concatenate([r["out_mean"], r["out_var"], [1.0]]).astype(np.float32))
    inc_st = arr(np.concatenate([r["inc_mean"], r["inc_var"], [1.0]]).astype(np.float32))
    S1 = wp.zeros((B, 76), dtype=float, device=dev, requires_grad=True)
    feat1 = wp.zeros((B, 184), dtype=float, device=dev, requires_grad=True)
    loss = wp.zeros(1, dtype=float, device=dev, requires_grad=True)
    st2 = wp.zeros(2, dtype=float, device=dev)
    ones = wp.full(B, 1.0, dtype=float, device=dev)
    S.grad.zero_()
    tape = wp.Tape()
    with tape:
        wp.launch(mdp_diff.k_integrate, dim=(B, 30), inputs=[S, y, out_st, 0.02, S1], device=dev)
        er = wp.zeros(B, dtype=float, device=dev, requires_grad=True)
        wp.launch(mdp_diff.k_wm_err, dim=(B, 30), inputs=[S1, S, inc_st, c, er], device=dev)
        wp.launch(mdp_diff.k_wm_rows, dim=B, inputs=[er, ones, 1.0, 0, loss, st2], device=dev)
        wp.launch(t_feat, dim=B, inputs=[S1, f, 1, xin, m, c, feat1], device=dev)
        wp.launch(t_sum, dim=(B, 184), inputs=[feat1, loss], device=dev)
    res["wm_integrate"] = rel(S1.numpy(), s76(r, "S1_"))
    tape.backward(loss=loss)
    res["grad_chain_S"] = rel(S.grad.numpy(), g76(r, "grad_chain_"))
    res["grad_chain_y"] = rel(y.grad.numpy(), r["grad_chain_y"])
    l2 = wp.zeros(1, dtype=float, device=dev)
    er2 = wp.zeros(B, dtype=float, device=dev)
    wp.launch(mdp_diff.k_wm_err, dim=(B, 30), inputs=[S1, S, inc_st, c, er2], device=dev)
    wp.launch(mdp_diff.k_wm_rows, dim=B, inputs=[er2, ones, 1.0, 0, l2, st2], device=dev)
    res["wm_e_sum"] = rel(l2.numpy(), np.asarray([r["wm_e"].sum()]))
    X = wp.zeros((B, 133), dtype=float, device=dev)
    Tg = wp.zeros((B, 70), dtype=float, device=dev)
    Inc = wp.zeros((B, 70), dtype=float, device=dev)
    wp.launch(mdp.k_wm_stats_inputs, dim=B, inputs=[S, S1, A, xi, c, 0.02, X, Tg, Inc], device=dev)
    res["wm_inputs"] = rel(X.numpy(), r["wm_inputs"])
    res["wm_targets"] = rel(Tg.numpy(), r["wm_targets"])
    res["increments"] = rel(Inc.numpy(), r["increments"])
    # flatten (quaternion) via k_data_state on qpos/qvel built from the state
    for k, v in res.items():
        flag = "" if (isinstance(v, int) and v == 0) or (isinstance(v, float) and v < 2e-3) else "   <-- CHECK"
        print(f"{k:16s} {v}{flag}")


if __name__ == "__main__":
    main()
