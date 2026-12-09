"""WarpMimic: XMimic's training iteration (BlinkMimic / SuperMimic world-model motion tracking) with Warp for everything.

The simulator is MuJoCo Warp, called directly; the task, replay buffer, world model, policy, critic, optimizers and the
backpropagation through imagined rollouts are Warp kernels and ``warp_nn.linalg.gemm`` (cuBLASLt) GEMMs, differentiated with
``wp.Tape``. A collection step and a learner update are each captured once as a CUDA graph; the host only replays them.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import threading
import time

import numpy as np

import warp as wp

from . import data as D
from . import mdp, mdp_diff, mdp_return, nn, sampling

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))

from xmimic.config import Config  # noqa: E402
from xmimic.model import load_model  # noqa: E402

BF = wp.bfloat16
STAT_COLS = ["wm", "wm8", "pi", "v", "ir", "gn", "surv", "n_coll", "r", "n_done", "ep_len_sum", "ep_ret_norm_sum", "term_sum",
             "lr", "pi_lr", "decay_at", "sim_steps", "nonfinite"]  # fmt: skip


def widths(s):
    return [int(x) for x in s.split(",")]


# ---------------------------------------------------------------- small bookkeeping kernels
@wp.kernel
def k_tick(seed: wp.array(dtype=int)):
    seed[0] = seed[0] + 1


@wp.kernel
def k_lr(it: wp.array(dtype=int), decay_at: wp.array(dtype=int), lr0: float, decay_iters: float, mult: float, decay_len: float,
         lrs: wp.array(dtype=float)):  # fmt: skip
    i = float(it[0])
    lr = lr0 * 0.03
    if i < decay_iters:
        lr = lr0 * (0.03 + 0.97 * 0.5 * (1.0 + wp.cos(3.141592653589793 * i / decay_iters)))
    m = mult
    da = decay_at[0]
    if da >= 0:
        m = mult + (1.0 - mult) * wp.min(1.0, (i - float(da)) / decay_len)
    lrs[0] = lr
    lrs[1] = lr * m


@wp.kernel
def k_step_stats(step: wp.array(dtype=float), acc: wp.array(dtype=float), N: float):
    acc[0] = acc[0] + step[0] / N / 0.1
    for i in range(1, 5):
        acc[i] = acc[i] + step[i]
    acc[5] = acc[5] + 1.0
    acc[6] = acc[6] + N


@wp.kernel
def k_iter_end(it: wp.array(dtype=int), decay_at: wp.array(dtype=int), dec: wp.array(dtype=float), cst: wp.array(dtype=float),
               wm_l: wp.array(dtype=float), wm_s: wp.array(dtype=float), pi_l: wp.array(dtype=float),
               v_l: wp.array(dtype=float), im_s: wp.array(dtype=float), pi_n2: wp.array(dtype=float),
               lrs: wp.array(dtype=float), nonfinite: wp.array(dtype=int), log_every: int, decay_ret: float, decay_by: int,
               B: float, H: float, wm_window: float, out: wp.array2d(dtype=float)):  # fmt: skip
    """Per-iteration statistics into the log ring, the LR-decay trigger (XMimic decay_tick), and the iteration count."""
    i = it[0]
    row = i % log_every
    out[row, 0] = wm_l[0] / wm_window
    out[row, 1] = wm_s[0] / wp.max(wm_s[1], 1.0)
    out[row, 2] = pi_l[0]
    out[row, 3] = v_l[0]
    out[row, 4] = im_s[0] / H / 0.1 / B
    out[row, 5] = wp.sqrt(pi_n2[0])
    out[row, 6] = im_s[1] / B
    out[row, 7] = cst[5]
    out[row, 8] = cst[0]
    out[row, 9] = cst[1]
    out[row, 10] = cst[2]
    out[row, 11] = cst[3]
    out[row, 12] = cst[4]
    out[row, 13] = lrs[0]
    out[row, 14] = lrs[1]
    nd = dec[0] + cst[1]
    rs = dec[1] + cst[3]
    it1 = i + 1
    end = it1 % log_every == 0
    hit = (nd > 0.0 and rs / wp.max(nd, 1.0) >= decay_ret) or (decay_by > 0 and it1 >= decay_by)
    if end and decay_at[0] < 0 and hit and decay_ret > 0.0:
        decay_at[0] = it1
    if end:
        dec[0] = 0.0
        dec[1] = 0.0
    else:
        dec[0] = nd
        dec[1] = rs
    dec[2] = dec[2] + cst[6]
    out[row, 15] = float(decay_at[0])
    out[row, 16] = dec[2]
    out[row, 17] = float(nonfinite[0])
    for k in range(7):
        cst[k] = 0.0
    it[0] = it1


@wp.kernel
def k_inc(n: wp.array(dtype=int)):
    n[0] = n[0] + 1


# ---------------------------------------------------------------- the trainer
class WarpMimic:
    def __init__(self, cfg: Config, device="cuda:0", data_path=None, log=print):
        self.cfg = c = cfg
        self.dev = dev = wp.get_device(device)
        self.log = log
        t0 = time.time()
        mj, meta = load_model()
        meta["sim"]["njmax"] = c.njmax
        self.meta = meta
        data_path = data_path or os.path.join(ROOT, "data", "xmimic_g1.npz")
        self.mo, self.co, h = D.load(data_path, meta, dev)
        self.h = h
        N, B, H, T = c.num_envs, c.pi_batch, c.horizon, c.buffer_steps
        self.N, self.B, self.H, self.T = N, B, H, T
        nb = self.mo.num_bins
        self.nb = nb
        rng = np.random.default_rng(c.seed)
        self.rng = rng
        z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        zg = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=dev, requires_grad=True)  # noqa: E731

        # ---------------- simulator (MuJoCo Warp, per-world friction and torso CoM)
        import mujoco_warp as mjw

        self.mjw = mjw
        self.mx = mjw.put_model(mj)
        self.dx = mjw.make_data(mj, nworld=N, naconmax=N * meta["sim"]["nconmax"], njmax=c.njmax)
        lo, hi = meta["dr"]["friction_range"]
        fric = rng.uniform(lo, hi, (N, 1)).astype(np.float32)
        com_range = np.asarray(meta["com_range"], np.float32)
        com = rng.uniform(com_range[:, 0], com_range[:, 1], (N, 3)).astype(np.float32)
        gf = np.broadcast_to(self.mx.geom_friction.numpy()[0], (N, mj.ngeom, 3)).copy()
        gf[:, np.asarray(meta["robot_geom_ids"]), 0] = fric
        bi = np.broadcast_to(self.mx.body_ipos.numpy()[0], (N, mj.nbody, 3)).copy()
        bi[:, meta["com_body_id"]] += com
        self.mx.geom_friction = wp.array(gf, dtype=wp.vec3, device=dev)
        self.mx.body_ipos = wp.array(bi, dtype=wp.vec3, device=dev)
        xi = np.zeros((N, D.XI), np.float32)
        xi[:, 0:1], xi[:, 30:33] = fric, com
        dr = meta["dr"]
        self.reset_args = (wp.vec3(*dr["reset_pos"]), wp.vec3(*dr["reset_rot"]), wp.vec3(*dr["reset_lin_vel"]),
                           wp.vec3(*dr["reset_ang_vel"]), float(dr["reset_joint_pos"]))  # fmt: skip
        assert dr["reset_joint_vel"] == 0
        self.offset_half = wp.array(h["xi_offset_half"], dtype=float, device=dev)
        self.gmax = D.MAX_STEP_REWARD / (1 - c.gamma)

        # ---------------- environment state
        self.S0, self.F0, self.S1, self.F1 = z(N, D.SD), z(N, D.FD), z(N, D.SD), z(N, D.FD)
        self.a, self.ap, self.xi = z(N, D.J), z(N, D.J), wp.array(xi, dtype=float, device=dev)
        self.f, self.ep_step, self.start_bin = z(N, dt=int), z(N, dt=int), z(N, dt=int)
        self.ep_disc, self.ep_ret = z(N), z(N)
        self.done, self.term, self.f_prev = z(N, dt=int), z(N, dt=int), z(N, dt=int)
        self.hist, self.o, self.G = z(N, c.hist, D.OBS), z(N, D.OBS), z(N, D.GOAL)
        self.bin_G, self.bin_fail = z(nb), z(nb)
        self.w_avg = wp.full(nb, 1.0 / nb, dtype=float, device=dev)
        self.focus_q = wp.full(nb, 1.0 / nb, dtype=float, device=dev)
        self.focus_share = z(1)
        self.g_sum, self.g_cnt, self.f_sum, self.f_cnt = z(nb), z(nb), z(nb), z(nb)
        self.e_bins, self.fail_bins, self.probs, self.cdf, self.red = z(nb), z(nb), z(nb), z(nb), z(4)
        self.step_st, self.cst = z(5), z(8)
        self.wm_X, self.wm_T, self.wm_I = z(N, D.WM_IN), z(N, D.WM_OUT), z(N, D.WM_OUT)
        self.no_frames = z(1, dt=int)

        # ---------------- replay buffer (time, world)
        self.b_s, self.b_s1 = z(T, N, D.FD), z(T, N, D.FD)
        self.b_a, self.b_ap, self.b_xi = z(T, N, D.J), z(T, N, D.J), z(T, N, D.XI)
        self.b_f, self.b_ep, self.b_cut = z(T, N, dt=int), z(T, N, dt=int), z(T, N, dt=int)
        self.ptr, self.size = z(1, dt=int), z(1, dt=int)

        # ---------------- networks, normalizers, optimizers
        self.seed = wp.array([c.seed * 1000003 + 17], dtype=int, device=dev)
        self.seed_v = wp.array([c.seed * 1000003 + 29], dtype=int, device=dev)  # the critic fit's own stream of draws
        self.lrs = z(2)
        self.lrs_v = z(2)  # the learning rate the critic fit reads (copied after the policy update)
        self.P_pi, self.P_wm, self.P_v = nn.Params(dev), nn.Params(dev), nn.Params(dev)
        self.enc = nn.MLP(self.P_pi, "enc", [D.GOAL, *widths(c.enc_hidden), 32], "elu", rng=rng)
        self.dec = nn.MLP(self.P_pi, "dec", [32 + D.OBS * c.hist, *widths(c.dec_hidden), D.J], "elu", rng=rng, last_scale=0.01,
                          zero_last_bias=True)  # fmt: skip
        self.wm = nn.MLP(self.P_wm, "net", [D.WM_IN, *widths(c.wm_hidden), D.WM_OUT], "silu", layer_norm=True, rng=rng, zero_last=True)
        self.critic = nn.MLP(self.P_v, "net", [D.CRIT_IN, 256, 128, 1], "elu", rng=rng, muon=False)  # XMimic: Adam only
        self.P_pi.finalize({**self.enc.init, **self.dec.init})
        self.P_wm.finalize(self.wm.init)
        self.P_v.finalize(self.critic.init)
        for mlp in (self.enc, self.dec, self.wm, self.critic):
            mlp.bind()
        self.obs_norm, self.goal_norm = nn.RunningNorm(D.OBS, dev), nn.RunningNorm(D.GOAL, dev)
        self.in_norm, self.out_norm, self.inc_norm = nn.RunningNorm(D.WM_IN, dev), nn.RunningNorm(D.WM_OUT, dev), nn.RunningNorm(D.WM_OUT, dev)
        self.crit_norm = nn.RunningNorm(D.CRIT_IN, dev)
        self.opt_pi = nn.MuonAdam(self.P_pi, (c.pi_beta1, 0.95), self.lrs, 1, max_norm=1.0, clip_value=c.pi_clip_value,
                                  skip_nonfinite=True)  # fmt: skip
        self.opt_wm = nn.MuonAdam(self.P_wm, (0.9, 0.999), self.lrs, 0, max_norm=1.0)
        self.opt_v = nn.MuonAdam(self.P_v, (0.9, 0.999), self.lrs_v, 0, max_norm=1.0)
        self.avg = wp.clone(self.P_pi.flat)
        self.avg_obs, self.avg_goal = wp.clone(self.obs_norm.state), wp.clone(self.goal_norm.state)
        self.avg_n = z(1, dt=int)

        # ---------------- collection workspaces
        self.enc_c = nn.MLPRun(self.enc, N, grad=False)
        self.dec_c = nn.MLPRun(self.dec, N, grad=False)
        self.zc, self.out_c = z(N, 32), z(N, self.dec.sizes[-1])

        # ---------------- world-model update workspaces
        Bw, K = c.wm_batch, c.wm_window
        self.Bw, self.K = Bw, K
        self.n_mirror = int(Bw * c.wm_mirror)
        self.wm_run = nn.MLPRun(self.wm, K * Bw, steps=K, param_grads="defer")
        self.ws_S = zg(K + 1, Bw, D.SD)
        self.ws_Tg, self.ws_A, self.ws_XI, self.ws_mask = z(K, Bw, D.SD), z(K, Bw, D.J), z(K, Bw, D.XI), z(K, Bw)
        self.ws_X, self.ws_Y = zg(K, Bw, self.wm.sizes[0]), zg(K, Bw, self.wm.sizes[-1])
        self.wm_loss, self.wm_stat = zg(1), z(2)
        self.wm_erow = zg(K, Bw)

        # ---------------- imagination workspaces
        self.cand_age, self.cand_env, self.cand_ok, self.cand_scan = z(2 * B, dt=int), z(2 * B, dt=int), z(2 * B, dt=int), z(2 * B, dt=int)
        self.sel_age, self.sel_env = z(B, dt=int), z(B, dt=int)
        self.im_S = zg(H + 1, B, D.SD)
        self.im_A = zg(H + 1, B, D.J)
        self.im_xi, self.im_xin, self.im_f0 = z(B, D.XI), z(B, D.XI), z(B, dt=int)
        self.HS, self.HA, self.HX, self.HF = z(c.hist * B, D.SD), z(c.hist * B, D.J), z(c.hist * B, D.XI), z(c.hist * B, dt=int)
        self.ON = zg(H + c.hist, B, D.OBS)
        self.G_all = z((H + 1) * B, D.GOAL)
        self.GR = z(H * B, D.J)
        self.enc_i = nn.MLPRun(self.enc, H * B, param_grads="now")
        self.Zp, self.Z = zg(H * B, 32), zg(H * B, 32)
        self.dec_i = nn.MLPRun(self.dec, H * B, steps=H, param_grads="defer")
        self.wm_i = nn.MLPRun(self.wm, H * B, steps=H, param_grads=None)
        self.Xd = zg(H, B, self.dec.sizes[0])
        self.Yd = zg(H, B, self.dec.sizes[-1])
        self.Xw = zg(H, B, self.wm.sizes[0])
        self.Yw = zg(H, B, self.wm.sizes[-1])
        self.r_im, self.d_im = zg(H, B), zg(H, B)
        self.feat_b = zg(B, D.CRIT_FEAT)
        self.Xc_b = zg(B, self.critic.sizes[0])
        self.crit_i = nn.MLPRun(self.critic, B, param_grads=None)
        self.v_boot = zg(B, self.critic.sizes[-1])
        self.pi_loss, self.im_stat = zg(1), z(2)

        # ---------------- critic fit workspaces
        R1 = (H + 1) * B
        self.Xc_all = z(R1, D.CRIT_IN)
        self.crit_all = nn.MLPRun(self.critic, R1, grad=False)
        self.V_all = z(R1, self.critic.sizes[-1])
        self.Y_gae = z(H * B)
        n = H * B
        self.mb = n // c.critic_minibatches
        self.perm_k, self.perm_v = z(2 * n), z(2 * n, dt=int)
        self.perms = z(c.critic_epochs * n, dt=int)
        self.crit_mb = nn.MLPRun(self.critic, self.mb, param_grads="now")
        self.Ymb, self.Vmb = z(self.mb), zg(self.mb, self.critic.sizes[-1])
        self.v_loss = z(1)

        # ---------------- bookkeeping
        self.it_arr, self.decay_at = z(1, dt=int), wp.array([-1], dtype=int, device=dev)
        self.dec_acc = z(3)
        self.stats = z(c.log_every, len(STAT_COLS))
        self.graphs = {}
        self.probes = None
        if c.eprobe_share > 0:
            from .probes import Probes

            self.probes = Probes(self, mj, meta)
        # initial resets of every world (training randomization)
        self._bins_and_cdf(force_gate=False)
        wp.launch(_k_all, dim=N, inputs=[self.done], device=dev)
        self._reset(self.done, 101)
        self.log(f"setup {time.time() - t0:.1f} s | motion {self.mo.num_frames} frames, {nb} bins | worlds {N}"
                 f"{f' + {self.probes.P} probes' if self.probes else ''} | "
                 f"params pi {self.P_pi.size / 1e6:.2f} M, wm {self.P_wm.size / 1e6:.2f} M, critic {self.P_v.size / 1e6:.2f} M")  # fmt: skip

    # ================================================================ collection
    def _bins_and_cdf(self, force_gate=False):
        d, nb = self.dev, self.nb
        self.red.zero_()
        wp.launch(_k_fill, dim=1, inputs=[self.red, 0, -1.0e30], device=d)
        wp.launch(mdp.k_bins, dim=nb, inputs=[self.g_sum, self.g_cnt, self.f_sum, self.f_cnt, self.step_st, self.bin_G, self.bin_fail,
                                             self.gmax, self.red], device=d)  # fmt: skip
        self.fail_bins.zero_()
        wp.launch(mdp.k_soft, dim=nb, inputs=[self.bin_G, self.gmax, self.red, self.e_bins, self.bin_fail, self.mo.bin_prev,
                                             self.fail_bins], device=d)  # fmt: skip
        wp.launch(mdp.k_wavg, dim=nb, inputs=[self.e_bins, self.red, self.step_st, self.w_avg], device=d)
        wp.launch(mdp.k_probs, dim=nb, inputs=[self.e_bins, self.w_avg, self.fail_bins, self.red, self.cfg.fail_reset, self.focus_q,
                                              self.focus_share, nb, self.probs], device=d)  # fmt: skip
        wp.utils.array_scan(self.probs, self.cdf, inclusive=True)

    def _reset(self, mask, salt):
        rp, rr, rl, ra, rq = self.reset_args
        dx = self.dx
        wp.launch(mdp.k_reset, dim=self.N, inputs=[mask, self.cdf, self.mo, self.co, self.seed, salt, 1, 0, self.no_frames, rp, rr, rl, ra, rq,
                                                  self.offset_half, dx.qpos, dx.qvel, dx.ctrl, dx.qacc_warmstart, dx.time, self.xi,
                                                  self.f, self.ep_step, self.ap, self.start_bin, self.ep_disc, self.ep_ret], device=self.dev)  # fmt: skip

    def collect_step(self):
        """One control step of every world (XMimic collect_step)."""
        c, d, dx, N = self.cfg, self.dev, self.dx, self.N
        wp.launch(k_tick, dim=1, inputs=[self.seed], device=d)
        wp.launch(mdp.k_data_state, dim=N, inputs=[dx.qpos, dx.qvel, self.S0, self.F0], device=d)
        wp.launch(mdp.k_obs, dim=(N, D.OBS), inputs=[self.S0, self.ap, self.xi, self.f, self.mo, self.co, self.seed, 1, 1, self.o], device=d)
        wp.launch(mdp.k_hist_roll, dim=(N, D.OBS), inputs=[self.o, self.ep_step, self.hist], device=d)
        wp.launch(mdp.k_goal, dim=(N, D.GOAL), inputs=[self.f, self.mo, self.G], device=d)
        self.obs_norm.update(self.o)
        self.goal_norm.update(self.G)
        # policy: encoder(goal) -> z, decoder(z, history) -> action
        wp.launch(mdp.k_norm_bf16, dim=(N, D.GOAL), inputs=[self.G, self.goal_norm.state, 1.0e-2, self.enc_c.xb[0]], device=d)
        self.enc_c.forward(self.enc_c.xb[0], self.zc)
        wp.launch(mdp.k_dec_in, dim=(N, 32 + D.OBS * c.hist), inputs=[self.zc, self.hist, self.obs_norm.state, self.dec_c.xb[0]], device=d)
        self.dec_c.forward(self.dec_c.xb[0], self.out_c)
        wp.launch(mdp.k_act, dim=(N, D.J), inputs=[self.out_c, self.G, self.xi, self.co, self.seed, 2, c.action_noise, 1, self.a, dx.ctrl], device=d)
        for _ in range(4):
            self.mjw.step(self.mx, dx)
        wp.launch(mdp.k_data_state, dim=N, inputs=[dx.qpos, dx.qvel, self.S1, self.F1], device=d)
        self.step_st.zero_()
        wp.launch(mdp.k_transition, dim=N, inputs=[self.S0, self.F0, self.S1, self.F1, self.a, self.ap, self.xi, self.f, self.ep_step,
                                                  self.mo, self.co, c.gamma, 500, self.b_s, self.b_s1, self.b_a, self.b_ap, self.b_xi,
                                                  self.b_f, self.b_ep, self.b_cut, self.ptr, self.ep_disc, self.ep_ret, self.done,
                                                  self.term, self.f_prev, self.step_st], device=d)  # fmt: skip
        wp.launch(mdp.k_buf_advance, dim=1, inputs=[self.ptr, self.size, self.T], device=d)
        # world-model normalizers (inputs, targets, increments of the new transitions)
        wp.launch(mdp.k_wm_stats_inputs, dim=N, inputs=[self.S0, self.S1, self.a, self.xi, self.co, D.CONTROL_DT, self.wm_X, self.wm_T,
                                                       self.wm_I], device=d)  # fmt: skip
        self.in_norm.update(self.wm_X)
        self.out_norm.update(self.wm_T)
        self.inc_norm.update(self.wm_I)
        # episode ends: bin statistics, reset distribution, masked resets
        for a_ in (self.g_sum, self.g_cnt, self.f_sum, self.f_cnt):
            a_.zero_()
        wp.launch(mdp.k_tail_accum, dim=N, inputs=[self.done, self.term, self.f_prev, self.ep_step, self.ep_disc, self.ep_ret,
                                                  self.start_bin, self.mo, c.gamma, self.g_sum, self.g_cnt, self.f_sum, self.f_cnt,
                                                  self.step_st], device=d)  # fmt: skip
        self._bins_and_cdf()
        self._reset(self.done, 3)
        wp.launch(k_step_stats, dim=1, inputs=[self.step_st, self.cst, float(N)], device=d)

    # ================================================================ world model
    def wm_update(self, k):
        c, d, Bw, K = self.cfg, self.dev, self.Bw, self.K
        wp.launch(sampling.k_wm_windows, dim=(Bw, K), inputs=[self.seed, 200 + k, self.ptr, self.size, self.T, self.N, self.n_mirror,
                                                             self.b_s, self.b_s1, self.b_a, self.b_xi, self.b_cut, self.co,
                                                             self.ws_S[0], self.ws_Tg, self.ws_A, self.ws_XI, self.ws_mask], device=d)  # fmt: skip
        self.wm_loss_and_grads()
        self.opt_wm.step()

    def wm_loss_and_grads(self):
        """The world-model loss of the windows in ws_S[0], ws_Tg, ws_A, ws_XI, ws_mask and its gradient (P_wm.grad)."""
        c, d, Bw, K = self.cfg, self.dev, self.Bw, self.K
        self.P_wm.grad.zero_()
        self.wm_loss.zero_()
        self.wm_stat.zero_()
        # gradients accumulated by the adjoints (the MLP input gradients are overwritten by their GEMMs)
        self.wm_erow.zero_()
        for a_ in (self.ws_S.grad, self.ws_Y.grad, self.wm_loss.grad, self.wm_erow.grad):
            a_.zero_()
        tape = wp.Tape()
        with tape:
            self.wm_run.record_param_grads(tape)
            for j in range(K):
                wp.launch(mdp_diff.k_wm_in, dim=(Bw, D.WM_IN), inputs=[self.ws_S[j], self.ws_A[j], self.ws_XI[j], self.co, self.in_norm.state,
                                                            self.ws_X[j]], device=d)  # fmt: skip
                self.wm_run.forward(self.ws_X[j], self.ws_Y[j], t=j, tape=tape)
                wp.launch(mdp_diff.k_integrate, dim=(Bw, 1 + D.J), inputs=[self.ws_S[j], self.ws_Y[j], self.out_norm.state, D.CONTROL_DT,
                                                                self.ws_S[j + 1]], device=d)  # fmt: skip
                wp.launch(mdp_diff.k_wm_err, dim=(Bw, 1 + D.J), inputs=[self.ws_S[j + 1], self.ws_Tg[j], self.inc_norm.state, self.co,
                                                                    self.wm_erow[j]], device=d)  # fmt: skip
                wp.launch(mdp_diff.k_wm_rows, dim=Bw, inputs=[self.wm_erow[j], self.ws_mask[j], 1.0 / Bw, int(j == K - 1), self.wm_loss,
                                                              self.wm_stat], device=d)  # fmt: skip
        tape.backward(loss=self.wm_loss)

    # ================================================================ policy
    def policy_update(self):
        c, d = self.cfg, self.dev
        self.policy_sample()
        self.policy_loss_and_grads()
        self.opt_pi.step()
        wp.launch(nn._ema, dim=self.P_pi.size, inputs=[self.avg, self.P_pi.flat, c.pi_ema, self.avg_n], device=d)
        for avg, live in ((self.avg_obs, self.obs_norm.state), (self.avg_goal, self.goal_norm.state)):
            wp.launch(nn._ema, dim=avg.shape[0], inputs=[avg, live, c.pi_ema, self.avg_n], device=d)
        wp.launch(k_inc, dim=1, inputs=[self.avg_n], device=d)

    def policy_sample(self):
        """Imagination starts from the replay buffer and their noisy, normalized observation histories."""
        c, d, B, H, mo, co = self.cfg, self.dev, self.B, self.H, self.mo, self.co
        # starts: 2B candidates, the first B whose horizon stays inside the clip, and their observation histories
        wp.launch(sampling.k_pi_candidates, dim=2 * B, inputs=[self.seed, 300, self.ptr, self.size, self.T, self.N, H, self.b_f, mo,
                                                               self.cand_age, self.cand_env, self.cand_ok], device=d)  # fmt: skip
        wp.utils.array_scan(self.cand_ok, self.cand_scan, inclusive=False)
        wp.launch(sampling.k_pi_select, dim=2 * B, inputs=[self.cand_age, self.cand_env, self.cand_ok, self.cand_scan, B, self.sel_age,
                                                           self.sel_env], device=d)  # fmt: skip
        wp.launch(sampling.k_pi_start, dim=(B, c.hist), inputs=[self.sel_age, self.sel_env, self.ptr, self.size, self.T, c.hist, self.b_s,
                                                                self.b_ap, self.b_xi, self.b_f, self.b_ep, co, self.im_S[0], self.im_A[0],
                                                                self.im_xi, self.im_xin, self.im_f0, self.HS, self.HA, self.HX, self.HF],
                  device=d)  # fmt: skip
        ON0 = self.ON.reshape(((H + c.hist) * B, D.OBS))
        wp.launch(sampling.k_hist_obs, dim=(c.hist * B, D.OBS), inputs=[self.HS, self.HA, self.HX, self.HF, mo, co, self.obs_norm.state,
                                                                        self.seed, 301, ON0], device=d)  # fmt: skip

    def policy_loss_and_grads(self):
        """The imagined rollouts from the starts in im_S[0], im_A[0], im_xi, im_xin, im_f0 and the normalized histories in
        ON[0:hist]; the loss -mean(J) and its gradient with respect to the policy parameters (P_pi.grad)."""
        c, d, B, H, mo, co = self.cfg, self.dev, self.B, self.H, self.mo, self.co
        wp.launch(mdp.k_goal_steps, dim=((H + 1) * B, D.GOAL), inputs=[self.im_f0, B, mo, self.G_all], device=d)
        wp.launch(sampling.k_ref_skip, dim=(H * B, D.J), inputs=[self.G_all, co, self.GR], device=d)
        wp.launch(mdp.k_norm_bf16, dim=(H * B, D.GOAL), inputs=[self.G_all, self.goal_norm.state, 1.0e-2, self.enc_i.xb[0]], device=d)
        self.P_pi.grad.zero_()
        self.pi_loss.zero_()
        self.im_stat.zero_()
        for a_ in (self.im_S.grad, self.im_A.grad, self.ON.grad, self.Z.grad, self.Zp.grad, self.Yd.grad, self.Yw.grad, self.r_im.grad,
                   self.d_im.grad, self.feat_b.grad, self.v_boot.grad, self.pi_loss.grad):
            a_.zero_()
        S2 = self.im_S.reshape(((H + 1) * B, D.SD))
        A2 = self.im_A.reshape(((H + 1) * B, D.J))
        tape = wp.Tape()
        with tape:
            self.dec_i.record_param_grads(tape)
            self.enc_i.forward(self.enc_i.xb[0], self.Zp, tape=tape)
            wp.launch(mdp_diff.k_tanh, dim=(H * B, 32), inputs=[self.Zp, self.Z], device=d)
            for t in range(H):
                wp.launch(mdp_diff.k_im_dec_in, dim=(B, 32 + D.OBS * c.hist), inputs=[self.Z, self.ON, t, B, self.Xd[t]], device=d)
                self.dec_i.forward(self.Xd[t], self.Yd[t], t=t, tape=tape)
                wp.launch(mdp_diff.k_im_act, dim=(B, D.WM_IN), inputs=[self.Yd[t], self.GR[t * B : (t + 1) * B], self.im_S[t], self.im_xi, co,
                                                            self.in_norm.state, self.im_A[t + 1], self.Xw[t]], device=d)  # fmt: skip
                self.wm_i.forward(self.Xw[t], self.Yw[t], t=t, tape=tape)
                wp.launch(mdp_diff.k_integrate, dim=(B, 1 + D.J), inputs=[self.im_S[t], self.Yw[t], self.out_norm.state, D.CONTROL_DT, self.im_S[t + 1]],
                          device=d)  # fmt: skip
                if t < H - 1:
                    wp.launch(mdp_diff.k_im_obs, dim=(B, D.OBS), inputs=[self.im_S[t + 1], self.im_A[t + 1], self.im_xi, self.im_f0, t + 1, mo,
                                                                         co, self.obs_norm.state, self.seed, 400 + t, self.ON[t + c.hist]],
                              device=d)  # fmt: skip
            wp.launch(mdp_diff.k_im_reward, dim=(H, B), inputs=[S2, A2, self.im_f0, B, mo, co, c.contact_reward, self.r_im, self.d_im],
                      device=d)  # fmt: skip
            wp.launch(mdp_diff.k_boot_feat, dim=B, inputs=[S2, H * B, self.im_f0, H, self.im_xin, mo, co, self.feat_b], device=d)
            wp.launch(mdp_diff.k_critic_in, dim=(B, D.CRIT_IN), inputs=[self.feat_b, self.G_all, H * B, self.crit_norm.state, self.Xc_b],
                      device=d)  # fmt: skip
            self.crit_i.forward(self.Xc_b, self.v_boot, tape=tape)
            wp.launch(mdp_return.k_im_return, dim=B, inputs=[self.r_im, self.d_im, self.v_boot, c.gamma, 1.0 / B, self.pi_loss, self.im_stat],
                      device=d)  # fmt: skip
        tape.backward(loss=self.pi_loss)

    # ================================================================ critic
    def critic_fit(self):
        """The critic phase of the policy update: features of the imagined states, GAE targets, 5 epochs x 4 minibatches.
        Only the next policy update reads the critic, so it may run on a second stream beside the next collection and
        world-model updates (the same computation, no staleness)."""
        c, d, B, H = self.cfg, self.dev, self.B, self.H
        wp.launch(k_tick, dim=1, inputs=[self.seed_v], device=d)
        R1 = (H + 1) * B
        S2 = self.im_S.reshape((R1, D.SD))
        wp.launch(sampling.k_critic_rows, dim=R1, inputs=[S2, self.im_f0, B, self.im_xin, self.mo, self.co, self.Xc_all], device=d)
        wp.launch(sampling.k_critic_goal, dim=(R1, D.GOAL), inputs=[self.G_all, self.Xc_all], device=d)
        self.crit_norm.update(self.Xc_all)
        Xn = self.crit_all.xb[0]
        wp.launch(mdp.k_norm_bf16, dim=(R1, D.CRIT_IN), inputs=[self.Xc_all, self.crit_norm.state, 1.0e-2, Xn], device=d)
        self.crit_all.forward(Xn, self.V_all)
        wp.launch(sampling.k_gae, dim=B, inputs=[self.V_all, self.r_im, self.d_im, c.gamma, c.lam, self.Y_gae], device=d)
        n = H * B
        for e in range(c.critic_epochs):
            wp.launch(sampling.k_rand_keys, dim=n, inputs=[self.seed_v, 500 + e, self.perm_k, self.perm_v], device=d)
            wp.utils.radix_sort_pairs(self.perm_k, self.perm_v, n)
            wp.copy(self.perms, self.perm_v, dest_offset=e * n, src_offset=0, count=n)
        mb = self.mb
        nv = self.critic.sizes[0] // 8  # bf16 rows as 16-byte vectors
        Xv = wp.array(ptr=Xn.ptr, shape=(Xn.shape[0], nv), dtype=wp.vec4, device=d)
        Xo = wp.array(ptr=self.crit_mb.xb[0].ptr, shape=(mb, nv), dtype=wp.vec4, device=d)
        for k in range(c.critic_epochs * c.critic_minibatches):
            wp.launch(sampling.k_gather_rows, dim=(mb, nv), inputs=[Xv, self.perms, k * mb, self.Y_gae, Xo, self.Ymb], device=d)
            self.crit_mb.forward(self.crit_mb.xb[0], self.Vmb)
            self.v_loss.zero_()
            wp.launch(sampling.k_mse_grad, dim=mb, inputs=[self.Vmb, self.Ymb, 1.0 / mb, self.Vmb.grad, self.v_loss], device=d)
            self.P_v.grad.zero_()
            self.crit_mb.backward(self.crit_mb.xb[0], self.Vmb)
            self.opt_v.step()

    # ================================================================ one iteration
    def learn_wm(self):
        c, d = self.cfg, self.dev
        wp.launch(k_tick, dim=1, inputs=[self.seed], device=d)
        wp.launch(k_lr, dim=1, inputs=[self.it_arr, self.decay_at, c.lr, float(c.lr_decay_iters), c.pi_lr_mult, float(max(c.lr_decay_len, 1)),
                                       self.lrs], device=d)  # fmt: skip
        for k in range(c.wm_batches):
            self.wm_update(k)

    def learn_pol(self):
        c, d = self.cfg, self.dev
        self.policy_update()
        wp.launch(k_iter_end, dim=1, inputs=[self.it_arr, self.decay_at, self.dec_acc, self.cst, self.wm_loss, self.wm_stat, self.pi_loss,
                                             self.v_loss, self.im_stat, self.opt_pi.norm2, self.lrs, self.opt_pi.nonfinite, c.log_every,
                                             c.lr_decay_ret, c.lr_decay_by, float(self.B), float(self.H), float(self.K), self.stats],
                  device=d)  # fmt: skip
        wp.copy(self.lrs_v, self.lrs)

    def learn(self):
        self.learn_wm()
        self.learn_pol()
        self.critic_fit()

    def learner_state(self):
        """Every array a learner iteration changes (parameters, optimizer states, the policy average, the critic's
        normalizer, schedules and counters): saved and restored around the eager iteration that precedes the captures."""
        arrs = [self.P_pi.flat, self.P_wm.flat, self.P_v.flat, self.avg, self.avg_obs, self.avg_goal, self.avg_n, self.crit_norm.state,
                self.it_arr, self.decay_at, self.dec_acc, self.cst, self.lrs, self.lrs_v, self.stats]  # fmt: skip
        for o in (self.opt_pi, self.opt_wm, self.opt_v):
            arrs += [o.m, o.v, o.t, o.ok, o.nonfinite]
        return arrs

    def capture(self, name, fn):
        """Run ``fn`` once eagerly (module loads, cuBLASLt plans and autotuning), then capture it as a CUDA graph."""
        fn()
        with wp.ScopedCapture(device=self.dev, force_module_load=False) as cap:
            fn()
        self.graphs[name] = cap.graph
        return cap.graph


@wp.kernel
def _k_all(m: wp.array(dtype=int)):
    m[wp.tid()] = 1


@wp.kernel
def _k_fill(a: wp.array(dtype=float), i: int, v: float):
    a[i] = v


def export_policy(path, tr: WarpMimic, avg_host, obs_host, goal_host, meta_extra):
    """The averaged policy and its normalizers in XMimic's checkpoint format (runtime.export_policy), unpadded."""
    P = tr.P_pi
    vals = {name: avg_host[off : off + int(np.prod(shape))].reshape(shape) for name, shape, off, _ in P.entries}
    flat = {}
    for mlp in (tr.enc, tr.dec):
        n = len(mlp.sizes) - 1
        for i in range(n):
            ri, ro = mlp.real[i], mlp.real[i + 1]
            flat[f"{mlp.name}.{i}.w"] = vals[f"{mlp.name}.{i}.w"][:ri, :ro].astype(np.float32)
            flat[f"{mlp.name}.{i}.b"] = vals[f"{mlp.name}.{i}.b"][:ro].astype(np.float32)
    for name, st, Dm in (("obs_norm", obs_host, D.OBS), ("goal_norm", goal_host, D.GOAL)):
        flat[f"{name}.mean"], flat[f"{name}.var"], flat[f"{name}.count"] = st[:Dm], st[Dm : 2 * Dm], np.asarray(st[2 * Dm], np.float32)
    np.savez(path + ".tmp.npz", **flat, meta=json.dumps(meta_extra))
    os.replace(path + ".tmp.npz", path)
