"""Evaluation-guided resets (BlinkMimic --eprobe_*, XMimic eprobe_control / eprobe_steps): sweeps of a snapshot of the
averaged policy over tiles of every clip, under evaluation conditions, whose first failures become a focus distribution
for the training resets.

The sweep schedule depends only on the iteration and the random lead of each sweep, which the host draws, so the host
knows when a sweep starts, how many steps it runs per iteration (up to ``eprobe_async``) and when it finishes; each
piece is a CUDA graph. The sweep's steps read only the snapshot and the probe worlds, so they may run on their own
stream (the finish waits for them): the same computation off the critical path.
"""

from __future__ import annotations

import numpy as np

import warp as wp

from . import data as D
from . import mdp, nn
from ._kin_gen import fk_reward  # noqa: F401  (kept for parity of module dependencies)
from .data import Motion

wp.set_module_options({"enable_backward": False})


@wp.kernel
def k_probe_frames(tile: wp.array(dtype=int), lead: wp.array(dtype=int), m: Motion, span: int, f0: wp.array(dtype=int),
                   stop: wp.array(dtype=int), fcap: wp.array(dtype=int), fail_f: wp.array(dtype=int), done: wp.array(dtype=int),
                   mask: wp.array(dtype=int)):  # fmt: skip
    """Every probe restarts on the reference a random lead before its tile and stops at the tile's end."""
    i = wp.tid()
    cid = m.clip_id[tile[i]]
    f0[i] = wp.max(tile[i] - lead[0], m.clip_start[cid])
    st = wp.min(tile[i] + span, m.clip_end[cid])
    stop[i] = st
    fcap[i] = wp.min(st, m.clip_end[cid] - 1)
    fail_f[i] = -1
    done[i] = 0
    mask[i] = 1


@wp.kernel
def k_probe_post(S1: wp.array2d(dtype=float), a: wp.array2d(dtype=float), f: wp.array(dtype=int), ep_step: wp.array(dtype=int),
                 ap: wp.array2d(dtype=float), stop: wp.array(dtype=int), fcap: wp.array(dtype=int), m: Motion,
                 done: wp.array(dtype=int), fail_f: wp.array(dtype=int)):  # fmt: skip
    """After a probe step: record the first failure (training termination or a non-finite action) of each live probe;
    probes end at a termination, the clip's end or their stop frame, and never reset during a sweep."""
    i = wp.tid()
    fb = f[i]
    f1 = fb + 1
    term = mdp.termination(S1, i, m, f1)
    finite = int(1)
    for j in range(29):
        if not wp.isfinite(a[i, j]):
            finite = 0
        ap[i, j] = a[i, j]
    alive = done[i] == 0
    if alive and (term or finite == 0):
        fail_f[i] = fb
    timeout = f1 >= m.clip_end[m.clip_id[fb]]
    if term or timeout or f1 >= stop[i]:
        done[i] = 1
    f[i] = wp.min(f1, fcap[i])
    ep_step[i] = ep_step[i] + 1


@wp.kernel
def k_probe_fail(fail_f: wp.array(dtype=int), m: Motion, ep_fail: wp.array(dtype=float), n_fail: wp.array(dtype=int)):
    i = wp.tid()
    ff = fail_f[i]
    if ff >= 0:
        wp.atomic_add(ep_fail, m.frame_bin[ff], 1.0)
        wp.atomic_add(n_fail, 0, 1)


@wp.kernel
def k_decay(x: wp.array(dtype=float), d: float, sums: wp.array(dtype=float)):
    i = wp.tid()
    x[i] = x[i] * d
    if i == 0:
        sums[0] = 0.0
        sums[1] = 0.0


@wp.kernel
def k_spread(ep_fail: wp.array(dtype=float), nxt: wp.array(dtype=int), win: int, q: wp.array(dtype=float), sums: wp.array(dtype=float)):
    """q = failures spread over the ``win`` bins before each one (within its clip)."""
    i = wp.tid()
    v = ep_fail[i]
    acc = v
    j = i
    alive = float(1.0)
    for _ in range(win):
        nj = nxt[j]
        if nj == j:
            alive = 0.0
        acc += ep_fail[nj] * alive
        j = nj
    q[i] = acc
    wp.atomic_add(sums, 0, v)
    wp.atomic_add(sums, 1, acc)


@wp.kernel
def k_focus(q: wp.array(dtype=float), sums: wp.array(dtype=float), share: float, focus_q: wp.array(dtype=float),
            focus_share: wp.array(dtype=float)):  # fmt: skip
    i = wp.tid()
    if sums[0] > 0.0:
        focus_q[i] = q[i] / wp.max(sums[1], 1.0e-12)
        if i == 0:
            focus_share[0] = share


@wp.kernel
def k_eval_xi(xi: wp.array2d(dtype=float)):
    i = wp.tid()
    xi[i, 0] = 1.0


class Probes:
    """The probe worlds (evaluation-mode MuJoCo Warp data), the policy snapshot and the failure statistics."""

    def __init__(self, tr, mj, meta):
        c, dev, mo, h = tr.cfg, tr.dev, tr.mo, tr.h
        self.tr, self.cfg, self.dev = tr, c, dev
        cs, ce = h["motion_clip_start"], h["motion_clip_end"]
        tiles = np.concatenate([np.arange(cs[i], ce[i] - 1, c.eprobe_tile) for i in range(len(cs))]).astype(np.int32)
        self.P = P = int(tiles.shape[0])
        nb = mo.num_bins
        nxt = np.arange(nb) + 1
        bc = h["motion_bin_clip"]
        ep_next = np.where((nxt < nb) & (bc[np.minimum(nxt, nb - 1)] == bc), nxt, nxt - 1).astype(np.int32)
        z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        self.tiles, self.ep_next = wp.array(tiles, dtype=int, device=dev), wp.array(ep_next, dtype=int, device=dev)
        mjw = tr.mjw
        # evaluation model: robot friction 1.0, no CoM offset
        self.mx = mjw.put_model(mj)
        gf = self.mx.geom_friction.numpy().copy()
        gf[:, np.asarray(meta["robot_geom_ids"]), 0] = 1.0
        self.mx.geom_friction = wp.array(gf, dtype=wp.vec3, device=dev)
        self.dx = mjw.make_data(mj, nworld=P, naconmax=P * meta["sim"]["nconmax"], njmax=c.njmax)
        self.S, self.F, self.a, self.ap, self.xi = z(P, D.SD), z(P, D.FD), z(P, D.J), z(P, D.J), z(P, D.XI)
        wp.launch(k_eval_xi, dim=P, inputs=[self.xi], device=dev)
        self.f, self.ep_step, self.start_bin = z(P, dt=int), z(P, dt=int), z(P, dt=int)
        self.ep_disc, self.ep_ret = z(P), z(P)
        self.done, self.fail_f, self.stop, self.fcap, self.f0, self.mask = (z(P, dt=int) for _ in range(6))
        self.hist, self.o, self.G = z(P, c.hist, D.OBS), z(P, D.OBS), z(P, D.GOAL)
        self.lead = z(1, dt=int)
        self.lead_host = wp.zeros(1, dtype=int, device="cpu", pinned=True)
        self.ep_fail, self.q, self.sums, self.n_fail = z(nb), z(nb), z(2), z(1, dt=int)
        # snapshot of the averaged policy (its own flat buffers, the same layout as the live policy)
        self.Ps = nn.Params(dev)
        rng = np.random.default_rng(0)
        self.enc = nn.MLP(self.Ps, "enc", tr.enc.real, "elu", rng=rng)
        self.dec = nn.MLP(self.Ps, "dec", tr.dec.real, "elu", rng=rng)
        self.Ps.finalize({**self.enc.init, **self.dec.init})
        self.enc.bind()
        self.dec.bind()
        assert self.Ps.size == tr.P_pi.size
        self.obs_st, self.goal_st = wp.clone(tr.obs_norm.state), wp.clone(tr.goal_norm.state)
        self.enc_r, self.dec_r = nn.MLPRun(self.enc, P, grad=False), nn.MLPRun(self.dec, P, grad=False)
        self.zc, self.out = z(P, 32), z(P, self.dec.sizes[-1])

    def start(self):
        """A new sweep: snapshot of the averaged policy; every probe resets on the reference a random lead before its tile
        (``self.lead`` set by the host)."""
        tr, d, P, c = self.tr, self.dev, self.P, self.cfg
        wp.copy(self.Ps.flat, tr.avg)
        self.Ps.refresh_bf16()
        wp.copy(self.obs_st, tr.avg_obs)
        wp.copy(self.goal_st, tr.avg_goal)
        wp.launch(k_probe_frames, dim=P, inputs=[self.tiles, self.lead, tr.mo, c.eprobe_tile, self.f0, self.stop, self.fcap, self.fail_f,
                                                 self.done, self.mask], device=d)  # fmt: skip
        rp, rr, rl, ra, rq = tr.reset_args
        dx = self.dx
        wp.launch(mdp.k_reset, dim=P, inputs=[self.mask, tr.cdf, tr.mo, tr.co, tr.seed, 7, 0, 1, self.f0, rp, rr, rl, ra, rq,
                                             tr.offset_half, dx.qpos, dx.qvel, dx.ctrl, dx.qacc_warmstart, dx.time, self.xi, self.f,
                                             self.ep_step, self.ap, self.start_bin, self.ep_disc, self.ep_ret], device=d)  # fmt: skip

    def step(self):
        """One sweep step of every probe with the snapshot policy (no noise, no randomization)."""
        tr, d, P, c, dx = self.tr, self.dev, self.P, self.cfg, self.dx
        wp.launch(mdp.k_data_state, dim=P, inputs=[dx.qpos, dx.qvel, self.S, self.F], device=d)
        wp.launch(mdp.k_obs, dim=(P, D.OBS), inputs=[self.S, self.ap, self.xi, self.f, tr.mo, tr.co, tr.seed, 0, 0, self.o], device=d)
        wp.launch(mdp.k_hist_roll, dim=(P, D.OBS), inputs=[self.o, self.ep_step, self.hist], device=d)
        wp.launch(mdp.k_goal, dim=(P, D.GOAL), inputs=[self.f, tr.mo, self.G], device=d)
        wp.launch(mdp.k_norm_bf16, dim=(P, D.GOAL), inputs=[self.G, self.goal_st, 1.0e-2, self.enc_r.xb[0]], device=d)
        self.enc_r.forward(self.enc_r.xb[0], self.zc)
        wp.launch(mdp.k_dec_in, dim=(P, 32 + D.OBS * c.hist), inputs=[self.zc, self.hist, self.obs_st, self.dec_r.xb[0]], device=d)
        self.dec_r.forward(self.dec_r.xb[0], self.out)
        wp.launch(mdp.k_act, dim=(P, D.J), inputs=[self.out, self.G, self.xi, tr.co, tr.seed, 0, 0.0, 0, self.a, dx.ctrl], device=d)
        for _ in range(4):
            tr.mjw.step(self.mx, dx)
        wp.launch(mdp.k_data_state, dim=P, inputs=[dx.qpos, dx.qvel, self.S, self.F], device=d)
        wp.launch(k_probe_post, dim=P, inputs=[self.S, self.a, self.f, self.ep_step, self.ap, self.stop, self.fcap, tr.mo, self.done,
                                               self.fail_f], device=d)  # fmt: skip

    def finish(self):
        """A finished sweep: decayed first-failure counts per bin, spread backwards, become the reset focus."""
        tr, d, c, nb = self.tr, self.dev, self.cfg, self.tr.nb
        wp.launch(k_decay, dim=nb, inputs=[self.ep_fail, c.eprobe_decay, self.sums], device=d)
        self.n_fail.zero_()
        wp.launch(k_probe_fail, dim=self.P, inputs=[self.fail_f, tr.mo, self.ep_fail, self.n_fail], device=d)
        wp.launch(k_spread, dim=nb, inputs=[self.ep_fail, self.ep_next, c.eprobe_win, self.q, self.sums], device=d)
        wp.launch(k_focus, dim=nb, inputs=[self.q, self.sums, c.eprobe_share, tr.focus_q, tr.focus_share], device=d)
