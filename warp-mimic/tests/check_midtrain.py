"""The Warp learner's statistics on XMimic's state after 200 training iterations (data/ref_midtrain.npz from
tools/ref_midtrain.py): world-model loss, imagined return, survival and policy gradient norm over fresh batches, against
XMimic's on the same state."""

import os
import sys
import tempfile

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
wp.config.quiet = True
from check_learner import load_params  # noqa: E402
from xmimic.config import Config  # noqa: E402


def main():
    r = np.load(os.path.join(ROOT, "data", "ref_midtrain.npz"))
    cfg = Config(eprobe_share=0.0, log_dir=tempfile.mkdtemp(prefix="warpmimic_"))
    wp.init()
    from warpmimic import sampling
    from warpmimic.trainer import WarpMimic, k_tick

    tr = WarpMimic(cfg, log=lambda *a: None)
    dev = tr.dev
    for k, dst in (("s", tr.b_s), ("s1", tr.b_s1), ("a", tr.b_a), ("a_prev", tr.b_ap), ("xi", tr.b_xi)):
        wp.copy(dst, wp.array(r["buf_" + k].astype(np.float32), dtype=float, device=dev))
    for k, dst in (("f", tr.b_f), ("ep_step", tr.b_ep), ("cut", tr.b_cut)):
        wp.copy(dst, wp.array(r["buf_" + k].astype(np.int32), dtype=int, device=dev))
    wp.copy(tr.ptr, wp.array([int(r["buf_ptr"])], dtype=int, device=dev))
    wp.copy(tr.size, wp.array([int(r["buf_size"])], dtype=int, device=dev))
    pre = lambda p: {k[len(p) :]: r[k] for k in r.files if k.startswith(p)}  # noqa: E731
    load_params(tr.P_pi, pre("p_"))
    load_params(tr.P_wm, pre("w_"))
    load_params(tr.P_v, pre("c_"))
    for name, st in (("obs", tr.obs_norm), ("goal", tr.goal_norm), ("in", tr.in_norm), ("out", tr.out_norm), ("inc", tr.inc_norm),
                     ("crit", tr.crit_norm)):
        wp.copy(st.state, wp.array(r["n_" + name], dtype=float, device=dev))
    # the fixed, noise-free start batch against XMimic in float32 and bf16
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from check_learner import rel, to76

    B, H, hist = tr.B, tr.H, cfg.hist
    a = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev)  # noqa: E731
    noise = tr.co.obs_noise
    tr.co.obs_noise = wp.zeros(99, dtype=float, device=dev)
    wp.copy(tr.im_S[0], a(to76(r["fx_start_s"])))
    wp.copy(tr.im_A[0], a(r["fx_start_a_prev"]))
    wp.copy(tr.im_xi, a(r["fx_start_xi"]))
    wp.copy(tr.im_xin, a((r["fx_start_xi"] - tr.h["xi_center"]) / tr.h["xi_scale"]))
    wp.copy(tr.im_f0, a(r["fx_start_f"].astype(np.int32), int))
    n = r["n_obs"]
    on = (np.transpose(r["fx_o_hist0"], (1, 0, 2)) - n[:99]) / np.sqrt(n[99:198] + 1e-4)
    ON = tr.ON.numpy()
    ON[:hist] = on
    wp.copy(tr.ON, a(ON))
    tr.policy_loss_and_grads()
    g = tr.P_pi.numpy(tr.P_pi.grad)
    gn = float(np.sqrt((tr.P_pi.grad.numpy().astype(np.float64) ** 2).sum()))
    surv = tr.im_stat.numpy()[1] / B
    print(f"fixed batch: loss warp {float(tr.pi_loss.numpy()[0]):.5f} bf16 {float(r['fx_bf16_loss']):.5f} f32 {float(r['fx_f32_loss']):.5f} | "
          f"surv warp {surv:.5f} bf16 {float(r['fx_bf16_surv'].mean()):.5f} f32 {float(r['fx_f32_surv'].mean()):.5f} | "
          f"grad norm warp {gn:.4f} bf16 {float(r['fx_bf16_gn']):.4f} f32 {float(r['fx_f32_gn']):.4f}")  # fmt: skip
    print(f"   rewards rel err vs f32: warp {rel(tr.r_im.numpy(), r['fx_f32_r']):.2e} bf16 {rel(r['fx_bf16_r'], r['fx_f32_r']):.2e}; "
          f"soft term: warp {rel(tr.d_im.numpy(), r['fx_f32_d']):.2e} bf16 {rel(r['fx_bf16_d'], r['fx_f32_d']):.2e}")  # fmt: skip
    for k in sorted(k_[len("fx_f32_g_") :] for k_ in r.files if k_.startswith("fx_f32_g_")):
        ref = r["fx_f32_g_" + k]
        mine = g[k][tuple(slice(0, s_) for s_ in ref.shape)]
        print(f"   grad {k:9s} rel err vs f32: warp {rel(mine, ref):.3e} bf16 {rel(r['fx_bf16_g_' + k], ref):.3e}")
    # the collection policy path (encoder, decoder input, decoder, action without noise) on the same histories and goals
    from warpmimic import data as Dm
    from warpmimic import mdp as mdpm

    Nn = B
    hist_arr = wp.array(np.ascontiguousarray(r["fx_o_hist0"]), dtype=float, device=dev)
    Gg = wp.array(np.ascontiguousarray(r["act_goal"]), dtype=float, device=dev)
    xi0 = wp.array(np.ascontiguousarray(r["fx_start_xi"]), dtype=float, device=dev)
    zc, outc, act, ctrl = (wp.zeros(s_, dtype=float, device=dev) for s_ in ((Nn, 32), (Nn, tr.dec.sizes[-1]), (Nn, 29), (Nn, 29)))
    from warpmimic import nn as nnm

    encr, decr = nnm.MLPRun(tr.enc, Nn, grad=False), nnm.MLPRun(tr.dec, Nn, grad=False)
    wp.launch(mdpm.k_norm_bf16, dim=(Nn, Dm.GOAL), inputs=[Gg, tr.goal_norm.state, 1.0e-2, encr.xb[0]], device=dev)
    encr.forward(encr.xb[0], zc)
    wp.launch(mdpm.k_dec_in, dim=(Nn, 32 + 99 * hist), inputs=[zc, hist_arr, tr.obs_norm.state, decr.xb[0]], device=dev)
    decr.forward(decr.xb[0], outc)
    wp.launch(mdpm.k_act, dim=(Nn, 29), inputs=[outc, Gg, xi0, tr.co, tr.seed, 0, 0.0, 0, act, ctrl], device=dev)
    print(f"collection actions rel err vs f32: warp {rel(act.numpy(), r['act_f32']):.2e}  xmimic bf16 {rel(r['act_bf16'], r['act_f32']):.2e}")
    tr.co.obs_noise = noise
    W, P = [], []
    for k in range(16):
        wp.launch(k_tick, dim=1, inputs=[tr.seed], device=dev)
        wp.launch(sampling.k_wm_windows, dim=(tr.Bw, tr.K), inputs=[tr.seed, 200, tr.ptr, tr.size, tr.T, tr.N, 0, tr.b_s, tr.b_s1, tr.b_a, tr.b_xi,
                                                                   tr.b_cut, tr.co, tr.ws_S[0], tr.ws_Tg, tr.ws_A, tr.ws_XI, tr.ws_mask], device=dev)  # fmt: skip
        tr.wm_loss_and_grads()
        W.append(float(tr.wm_loss.numpy()[0]) / tr.K)
        tr.policy_sample()
        tr.policy_loss_and_grads()
        g = tr.P_pi.grad.numpy()
        st = tr.im_stat.numpy()
        P.append([float(tr.pi_loss.numpy()[0]), st[0] / tr.H / 0.1 / tr.B, st[1] / tr.B, float(np.sqrt((g.astype(np.float64) ** 2).sum()))])
    P, Pj = np.asarray(P), r["pi_stats"]
    print(f"wm loss/8:      warp {np.mean(W):.4f} +- {np.std(W) / 4:.4f}   xmimic {r['wm_stats'].mean():.4f} +- {r['wm_stats'].std() / 4:.4f}")
    for i, name in enumerate(("policy loss", "imagined r", "survival", "grad norm")):
        print(f"{name:15s} warp {P[:, i].mean():.4f} +- {P[:, i].std() / 4:.4f}   xmimic {Pj[:, i].mean():.4f} +- {Pj[:, i].std() / 4:.4f}")
    if "pi_stats40" in r.files:
        learner_only(tr, r)



def learner_only(tr, r, P0_stats=None):
    """Load XMimic's optimizer states, run 40 learner-only iterations (world model, policy, critic; no collection), and
    measure the statistics again (compare with r['pi_stats40'] / r['wm_stats40'])."""
    from warpmimic import sampling
    from warpmimic.trainer import k_tick

    dev = tr.dev
    for prefix, opt, P in (("opi", tr.opt_pi, tr.P_pi), ("owm", tr.opt_wm, tr.P_wm), ("ov", tr.opt_v, tr.P_v)):
        m, v = opt.m.numpy(), opt.v.numpy()
        for idx, (name, shape, off, muon) in enumerate(P.entries):
            n = int(np.prod(shape))
            for key, dst in (("buf", m), ("m", m), ("v", v)):
                k = f"{prefix}_{key}_{name}"
                if k in r.files:
                    full = np.zeros(shape, np.float32)
                    src = r[k]
                    full[tuple(slice(0, s_) for s_ in src.shape)] = src
                    dst[off : off + n] = full.ravel()
        wp.copy(opt.m, wp.array(m, dtype=float, device=dev))
        wp.copy(opt.v, wp.array(v, dtype=float, device=dev))
        wp.copy(opt.t, wp.array([int(r[prefix + "_t"])], dtype=int, device=dev))
    wp.copy(tr.it_arr, wp.array([200], dtype=int, device=dev))
    # one world-model update on XMimic's window batch from this state
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    from check_learner import rel, to76

    a = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev)  # noqa: E731
    p0 = tr.P_wm.numpy()
    saved = [wp.clone(x) for x in (tr.P_wm.flat, tr.opt_wm.m, tr.opt_wm.v, tr.opt_wm.t)]
    wp.copy(tr.ws_S[0], a(to76(r["w1_s"][:, 0])))
    wp.copy(tr.ws_Tg, a(np.transpose(to76(r["w1_s1"]), (1, 0, 2))))
    wp.copy(tr.ws_A, a(np.transpose(r["w1_a"], (1, 0, 2))))
    wp.copy(tr.ws_XI, a(np.transpose(r["w1_xi"], (1, 0, 2))))
    wp.copy(tr.ws_mask, a(np.ascontiguousarray(r["w1_mask"].T)))
    cfg = tr.cfg
    wp.launch(__import__("warpmimic.trainer", fromlist=["k_lr"]).k_lr, dim=1, inputs=[tr.it_arr, tr.decay_at, cfg.lr, float(cfg.lr_decay_iters),
              cfg.pi_lr_mult, float(cfg.lr_decay_len), tr.lrs], device=dev)  # fmt: skip
    tr.wm_loss_and_grads()
    tr.opt_wm.step()
    p1 = tr.P_wm.numpy()
    l10 = [float(tr.wm_loss.numpy()[0]) / tr.K]
    for _ in range(9):
        tr.wm_loss_and_grads()
        tr.opt_wm.step()
        l10.append(float(tr.wm_loss.numpy()[0]) / tr.K)
    print("10 updates on one batch: warp", np.round(l10, 5))
    print("                       xmimic", np.round(r["w10_losses"], 5))
    print(f"one wm update: loss/8 warp {float(tr.wm_loss.numpy()[0]) / tr.K:.5f} xmimic {float(r['w1_loss']):.5f} | clipped grad norm warp "
          f"{float(np.sqrt(tr.opt_wm.norm2.numpy()[0])):.4f} xmimic {float(r['w1_gn']):.4f} | lr {tr.lrs.numpy()}")  # fmt: skip
    for name, shape, off, muon in tr.P_wm.entries:
        ref = r["w1_new_" + name] - r["w_" + name]
        mine = (p1[name] - p0[name])[tuple(slice(0, s_) for s_ in ref.shape)]
        print(f"   {name:12s} {'muon' if muon else 'adam'} update rel err {rel(mine, ref):.3e} norm ratio warp/xmimic "
              f"{np.linalg.norm(mine) / (np.linalg.norm(ref) + 1e-30):.4f}")
    for x, y in zip((tr.P_wm.flat, tr.opt_wm.m, tr.opt_wm.v, tr.opt_wm.t), saved):
        wp.copy(x, y)
    tr.P_wm.refresh_bf16()
    traj = []
    for i in range(40):
        tr.learn_wm()
        traj.append(float(tr.wm_loss.numpy()[0]) / tr.K)
        tr.learn_pol()
        tr.critic_fit()
    print("warp wm loss per learner-only iteration:", np.round(traj[:10], 4), "...", np.round(traj[-3:], 4))
    W, P = [], []
    for k in range(16):
        wp.launch(k_tick, dim=1, inputs=[tr.seed], device=dev)
        wp.launch(sampling.k_wm_windows, dim=(tr.Bw, tr.K), inputs=[tr.seed, 200, tr.ptr, tr.size, tr.T, tr.N, 0, tr.b_s, tr.b_s1, tr.b_a, tr.b_xi,
                                                                   tr.b_cut, tr.co, tr.ws_S[0], tr.ws_Tg, tr.ws_A, tr.ws_XI, tr.ws_mask], device=dev)  # fmt: skip
        tr.wm_loss_and_grads()
        W.append(float(tr.wm_loss.numpy()[0]) / tr.K)
        tr.policy_sample()
        tr.policy_loss_and_grads()
        g = tr.P_pi.grad.numpy()
        st = tr.im_stat.numpy()
        P.append([float(tr.pi_loss.numpy()[0]), st[0] / tr.H / 0.1 / tr.B, st[1] / tr.B, float(np.sqrt((g.astype(np.float64) ** 2).sum()))])
    P, Pj = np.asarray(P), r["pi_stats40"]
    print("after 40 learner-only iterations from XMimic's state at it 200:")
    print(f"wm loss/8:      warp {np.mean(W):.4f} +- {np.std(W) / 4:.4f}   xmimic {r['wm_stats40'].mean():.4f} +- {r['wm_stats40'].std() / 4:.4f}")
    for i, name in enumerate(("policy loss", "imagined r", "survival", "grad norm")):
        print(f"{name:15s} warp {P[:, i].mean():.4f} +- {P[:, i].std() / 4:.4f}   xmimic {Pj[:, i].mean():.4f} +- {Pj[:, i].std() / 4:.4f}")


if __name__ == "__main__":
    main()
