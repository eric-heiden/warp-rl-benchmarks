"""End-to-end check of the Warp learner against XMimic's (data/ref_learner.npz from tools/ref_learner.py): the imagined
policy loss, rewards and soft terminations, the policy's parameter gradients through 32 imagined steps, and the
world-model loss and its gradients, on identical parameters and batches (no observation noise).

Errors are reported against XMimic in float32, next to XMimic's own bf16 arithmetic, so the Warp bf16 error can be
judged against the reference's.
"""

import os
import sys
import tempfile

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))
wp.config.quiet = True

from xmimic.config import Config  # noqa: E402


def quat_to_mat(q):
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), -1)  # fmt: skip


def to76(s):
    return np.concatenate([s[..., 0:3], quat_to_mat(s[..., 3:7]), s[..., 7:13], s[..., 13:42], s[..., 42:71]], -1).astype(np.float32)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / (np.linalg.norm(b) + 1e-30))


def load_params(P, vals):
    host = P.flat.numpy()
    for name, shape, off, _ in P.entries:
        v = vals[name]
        full = np.zeros(shape, np.float32)
        full[tuple(slice(0, s) for s in v.shape)] = v
        host[off : off + full.size] = full.ravel()
    wp.copy(P.flat, wp.array(host, dtype=float, device=P.device))
    P.refresh_bf16()


def main():
    r = dict(np.load(os.path.join(ROOT, "data", "ref_learner.npz")))
    B = r["s0"].shape[0]
    cfg = Config(num_envs=64, buffer_steps=16, pi_batch=B, wm_batch=B, eprobe_share=0.0, log_dir=tempfile.mkdtemp(prefix="warpmimic_"))
    wp.init()
    from warpmimic.trainer import WarpMimic

    tr = WarpMimic(cfg, log=lambda *a: None)
    dev = tr.dev
    tr.co.obs_noise = wp.zeros(99, dtype=float, device=dev)
    pre = lambda p: {k[len(p) :]: v for k, v in r.items() if k.startswith(p)}  # noqa: E731
    load_params(tr.P_pi, pre("p_"))
    load_params(tr.P_wm, {k.replace("ln_g", "ln_g").replace("ln_b", "ln_b"): v for k, v in pre("w_").items()})
    load_params(tr.P_v, pre("c_"))
    for name, st in (("obs", tr.obs_norm), ("goal", tr.goal_norm), ("in", tr.in_norm), ("out", tr.out_norm), ("inc", tr.inc_norm),
                     ("crit", tr.crit_norm)):
        wp.copy(st.state, wp.array(r["n_" + name], dtype=float, device=dev))
    H, hist = cfg.horizon, cfg.hist
    a = lambda x, dt=float: wp.array(np.ascontiguousarray(x), dtype=dt, device=dev)  # noqa: E731
    wp.copy(tr.im_S[0], a(to76(r["s0"])))
    wp.copy(tr.im_A[0], a(r["a_prev"]))
    wp.copy(tr.im_xi, a(r["xi"]))
    xin = (r["xi"] - tr.h["xi_center"]) / tr.h["xi_scale"]
    wp.copy(tr.im_xin, a(xin))
    wp.copy(tr.im_f0, a(r["f0"].astype(np.int32), int))
    n = r["n_obs"]
    D = 99
    on = (np.transpose(r["o_hist0"], (1, 0, 2)) - n[:D]) / np.sqrt(n[D : 2 * D] + 1e-4)
    ON = tr.ON.numpy()
    ON[:hist] = on
    wp.copy(tr.ON, a(ON))
    tr.policy_loss_and_grads()
    wp.synchronize_device(dev)
    g = tr.P_pi.numpy(tr.P_pi.grad)
    print(f"policy loss: warp {float(tr.pi_loss.numpy()[0]):.6f}  xmimic bf16 {float(r['bf16_pi_loss']):.6f}  f32 {float(r['f32_pi_loss']):.6f}")
    print(f"rewards  rel err vs f32: warp {rel(tr.r_im.numpy(), r['f32_r']):.2e}  xmimic bf16 {rel(r['bf16_r'], r['f32_r']):.2e}")
    print(f"soft term rel err vs f32: warp {rel(tr.d_im.numpy(), r['f32_d']):.2e}  xmimic bf16 {rel(r['bf16_d'], r['f32_d']):.2e}")
    worst = []
    for k in sorted(k[len("f32_g_") :] for k in r if k.startswith("f32_g_")):
        ref, ref16 = r["f32_g_" + k], r["bf16_g_" + k]
        mine = g[k][tuple(slice(0, s) for s in ref.shape)]
        worst.append((rel(mine, ref), rel(ref16, ref), k))
    print("policy grads rel err vs f32 (warp | xmimic bf16):")
    for e, e16, k in worst:
        print(f"   {k:10s} {e:.3e} | {e16:.3e}")
    # five consecutive policy updates (loss, gradient norm, parameter change) against XMimic's bf16 learner
    if "seq_loss" in r:
        p0 = tr.P_pi.numpy()
        import warp as wpm

        wpm.copy(tr.lrs, wpm.array([4e-4, 1.6e-3], dtype=float, device=dev))
        losses, gns = [], []
        for k in range(5):
            tr.policy_loss_and_grads()
            tr.opt_pi.step()
            losses.append(float(tr.pi_loss.numpy()[0]))
            gns.append(float(np.sqrt(tr.opt_pi.norm2.numpy()[0])))
        p5 = tr.P_pi.numpy()
        print("5 updates: losses warp", np.round(losses, 5), "xmimic", np.round(r["seq_loss"], 5))
        print("           grad norms warp", np.round(gns, 4), "xmimic", np.round(r["seq_gn"], 4))
        worst = []
        for k in sorted(k_[len("seq_") :] for k_ in r if k_.startswith("seq_") and k_[4:7] in ("enc", "dec")):
            ref = r["seq_" + k] - r["p_" + k]
            mine = (p5[k] - p0[k])[tuple(slice(0, s_) for s_ in ref.shape)]
            worst.append((rel(mine, ref), float(np.sum(mine * ref) / (np.linalg.norm(mine) * np.linalg.norm(ref) + 1e-30)),
                          float(np.linalg.norm(mine) / (np.linalg.norm(ref) + 1e-30)), k))
        print("           parameter change vs XMimic float32: rel err warp | rel err XMimic bf16 (inherent bf16 spread)")
        for e, cs, nr, k in worst:
            ref32 = r["seqf_" + k] - r["p_" + k]
            mine = (p5[k] - p0[k])[tuple(slice(0, s_) for s_ in ref32.shape)]
            x16 = r["seq_" + k] - r["p_" + k]
            print(f"             {k:10s} {rel(mine, ref32):.3e} | {rel(x16, ref32):.3e}")
    # critic phase on XMimic's float32 rollout: inputs, normalizer update, values, GAE targets
    S_full = r["im_S"]  # (H+1, B, 71) flattened, with the exact rotation matrices separately
    S76 = to76(S_full)
    S76[..., 3:12] = r["im_S_R"].reshape(H + 1, B, 9)
    wp.copy(tr.im_S, a(S76))
    wp.copy(tr.r_im, a(r["f32_r"]))
    wp.copy(tr.d_im, a(r["f32_d"]))
    wp.copy(tr.crit_norm.state, wp.array(r["n_crit"], dtype=float, device=dev))
    import warpmimic.sampling as sampling
    from warpmimic import data as Dm
    from warpmimic import mdp as mdpm

    R1 = (H + 1) * B
    wp.launch(sampling.k_critic_rows, dim=R1, inputs=[tr.im_S.reshape((R1, 76)), tr.im_f0, B, tr.im_xin, tr.mo, tr.co, tr.Xc_all], device=dev)
    wp.launch(sampling.k_critic_goal, dim=(R1, Dm.GOAL), inputs=[tr.G_all, tr.Xc_all], device=dev)
    print(f"critic inputs rel err: {rel(tr.Xc_all.numpy(), r['crit_X'].reshape(R1, -1)):.2e}")
    tr.crit_norm.update(tr.Xc_all)
    print(f"critic normalizer rel err: {rel(tr.crit_norm.state.numpy(), r['crit_norm1']):.2e}")
    Xn = tr.crit_all.xb[0]
    wp.launch(mdpm.k_norm_bf16, dim=(R1, Dm.CRIT_IN), inputs=[tr.Xc_all, tr.crit_norm.state, 1.0e-2, Xn], device=dev)
    tr.crit_all.forward(Xn, tr.V_all)
    wp.launch(sampling.k_gae, dim=B, inputs=[tr.V_all, tr.r_im, tr.d_im, cfg.gamma, cfg.lam, tr.Y_gae], device=dev)
    V = tr.V_all.numpy()[:, 0].reshape(H + 1, B)
    print(f"critic values rel err (bf16 vs f32): {rel(V, r['crit_V']):.2e}; GAE targets rel err: {rel(tr.Y_gae.numpy().reshape(H, B), r['crit_Y']):.2e}")
    # world model
    K = cfg.wm_window
    wp.copy(tr.ws_S[0], a(to76(r["win_s"][:, 0])))
    wp.copy(tr.ws_Tg, a(np.transpose(to76(r["win_s1"]), (1, 0, 2))))
    wp.copy(tr.ws_A, a(np.transpose(r["win_a"], (1, 0, 2))))
    wp.copy(tr.ws_XI, a(np.transpose(r["win_xi"], (1, 0, 2))))
    wp.copy(tr.ws_mask, a(np.ascontiguousarray(r["win_mask"].T)))
    tr.wm_loss_and_grads()
    wp.synchronize_device(dev)
    gw = tr.P_wm.numpy(tr.P_wm.grad)
    print(f"wm loss: warp {float(tr.wm_loss.numpy()[0]):.4f}  xmimic bf16 {float(r['bf16_wm_loss']):.4f}  f32 {float(r['f32_wm_loss']):.4f}")
    print("wm grads rel err vs f32 (warp | xmimic bf16):")
    for k in sorted(k[len("f32_gw_") :] for k in r if k.startswith("f32_gw_")):
        ref, ref16 = r["f32_gw_" + k], r["bf16_gw_" + k]
        mine = gw[k][tuple(slice(0, s) for s in ref.shape)]
        print(f"   {k:12s} {rel(mine, ref):.3e} | {rel(ref16, ref):.3e}")


if __name__ == "__main__":
    main()
