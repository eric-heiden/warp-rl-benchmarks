"""Check the episode-end bin statistics and the reset distribution (XMimic sim.py step_tail and sample_frames, transcribed
to NumPy) against the Warp kernels, and the sampled frames' histogram against the probabilities."""

import json
import os
import sys

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
wp.config.quiet = True
from warpmimic import data as D  # noqa: E402
from warpmimic import mdp  # noqa: E402


def ema_w(stat, bins, x, wt, old):
    sums = np.zeros_like(stat)
    np.add.at(sums, bins, x * wt)
    cnt = np.zeros_like(stat)
    np.add.at(cnt, bins, wt)
    return np.where(cnt > 0, old * stat + (1 - old) * sums / np.maximum(cnt, 1), stat)


def main():
    wp.init()
    dev = "cuda:0"
    meta = json.load(open(os.path.join(ROOT, "third_party", "xmimic", "assets", "g1", "meta.json")))
    m, c, h = D.load(os.path.join(ROOT, "data", "xmimic_g1.npz"), meta, dev)
    nb, nf = m.num_bins, m.num_frames
    rng = np.random.default_rng(0)
    N, gamma, fail_reset = 4096, 0.99, 0.3
    bin_G = rng.uniform(0, 8, nb).astype(np.float32)
    bin_fail = (rng.uniform(0, 1, nb) * (rng.uniform(0, 1, nb) < 0.1)).astype(np.float32)
    w_avg = rng.dirichlet(np.ones(nb)).astype(np.float32)
    focus_q = rng.dirichlet(np.ones(nb)).astype(np.float32)
    focus_share = np.float32(0.15)
    done = (rng.uniform(0, 1, N) < 0.1).astype(np.int32)
    term = (done * (rng.uniform(0, 1, N) < 0.6)).astype(np.int32)
    f_prev = rng.integers(0, nf, N).astype(np.int32)
    ep_step = rng.integers(1, 500, N).astype(np.int32)
    ep_ret = (rng.uniform(0, 1, N) * ep_step * 0.1).astype(np.float32)
    ep_disc = (ep_ret * 0.5).astype(np.float32)
    start_bin = rng.integers(0, nb, N).astype(np.int32)
    # NumPy transcription of XMimic step_tail + sample_frames
    dw = done.astype(np.float32)
    T = ep_step.astype(np.float32)
    boot = np.where(term > 0, 0.0, gamma**T * (ep_ret / T) / (1 - gamma))
    G = ep_disc + boot
    ref_G = ema_w(bin_G, start_bin, G, dw, 0.8)
    fb = h["motion_frame_bin"][np.minimum(f_prev, nf - 1)]
    bf = np.where(done.any(), bin_fail * 0.999, bin_fail)
    ref_fail = ema_w(bf, fb, term.astype(np.float32), dw, 0.9)
    Gmax = D.MAX_STEP_REWARD / (1 - gamma)
    lg = -25.0 * ref_G / Gmax
    soft = np.exp(lg - lg.max())
    soft /= soft.sum()
    ref_w = np.where(done.any(), w_avg * 0.999 + 0.001 * soft, w_avg)
    probs = 0.5 / nb + 0.4 * soft + 0.1 * ref_w / ref_w.sum()
    fail = np.zeros(nb)
    np.add.at(fail, h["bin_prev"], ref_fail)
    fail = fail / max(fail.sum(), 1e-6)
    probs = (1 - fail_reset) * probs + fail_reset * np.where(fail.sum() > 0, fail, probs)
    ref_p = (1 - focus_share) * probs + focus_share * focus_q
    # Warp kernels
    a = lambda x, dt=float: wp.array(x, dtype=dt, device=dev)  # noqa: E731
    W = {k: a(v) for k, v in (("bin_G", bin_G), ("bin_fail", bin_fail), ("w_avg", w_avg), ("focus_q", focus_q))}
    st = wp.zeros(5, dtype=float, device=dev)
    g_sum, g_cnt, f_sum, f_cnt = (wp.zeros(nb, dtype=float, device=dev) for _ in range(4))
    wp.launch(mdp.k_tail_accum, dim=N, inputs=[a(done, int), a(term, int), a(f_prev, int), a(ep_step, int), a(ep_disc), a(ep_ret), a(start_bin, int),
                                               m, gamma, g_sum, g_cnt, f_sum, f_cnt, st], device=dev)  # fmt: skip
    red = wp.array([-1e30, 0, 0, 0], dtype=float, device=dev)
    wp.launch(mdp.k_bins, dim=nb, inputs=[g_sum, g_cnt, f_sum, f_cnt, st, W["bin_G"], W["bin_fail"], Gmax, red], device=dev)
    e, failb, probs_w, cdf = (wp.zeros(nb, dtype=float, device=dev) for _ in range(4))
    wp.launch(mdp.k_soft, dim=nb, inputs=[W["bin_G"], Gmax, red, e, W["bin_fail"], m.bin_prev, failb], device=dev)
    wp.launch(mdp.k_wavg, dim=nb, inputs=[e, red, st, W["w_avg"]], device=dev)
    wp.launch(mdp.k_probs, dim=nb, inputs=[e, W["w_avg"], failb, red, fail_reset, W["focus_q"], a(np.array([focus_share], np.float32)), nb, probs_w],
              device=dev)  # fmt: skip
    rel = lambda x, y: float(np.abs(x - y).max() / np.abs(y).max())  # noqa: E731
    print("bin_G", rel(W["bin_G"].numpy(), ref_G), "bin_fail", rel(W["bin_fail"].numpy(), ref_fail), "w_avg", rel(W["w_avg"].numpy(), ref_w),
          "probs", rel(probs_w.numpy() / probs_w.numpy().sum(), ref_p / ref_p.sum()))  # fmt: skip
    # sampled bins: histogram vs probabilities (many resets)
    wp.utils.array_scan(probs_w, cdf, inclusive=True)
    M = 1 << 20
    mask = wp.ones(M, dtype=int, device=dev)
    z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
    seed = a(np.array([3], np.int32), int)
    qpos, qvel, ctrl, qws, tm = z(M, 36), z(M, 35), z(M, 29), z(M, 35), z(M)
    xi, f, eps, ap, sb, ed, er = z(M, 33), z(M, dt=int), z(M, dt=int), z(M, 29), z(M, dt=int), z(M), z(M)
    wp.launch(mdp.k_reset, dim=M, inputs=[mask, cdf, m, c, seed, 3, 1, 0, z(1, dt=int), wp.vec3(0.05, 0.05, 0.01), wp.vec3(0.1, 0.1, 0.2),
                                         wp.vec3(0.5, 0.5, 0.2), wp.vec3(0.52, 0.52, 0.78), 0.1, a(h["xi_offset_half"]), qpos, qvel, ctrl, qws, tm,
                                         xi, f, eps, ap, sb, ed, er], device=dev)  # fmt: skip
    bins = sb.numpy()
    hist = np.bincount(bins, minlength=nb) / M
    p = ref_p / ref_p.sum()
    # frames inside their bins
    fr = f.numpy()
    ok_frames = np.all(h["motion_frame_bin"][fr] == bins)
    print(f"sampled bins: total variation distance to the probabilities {0.5 * np.abs(hist - p).sum():.4f} "
          f"(expected from sampling noise ~{0.5 * np.sqrt(2 / np.pi) * np.sqrt(p * (1 - p) / M).sum():.4f}); frames in their bins: {ok_frames}")
    # within-bin frame distribution: offsets uniform over the bin
    off = fr - h["motion_bin_start"][bins]
    print("frame offset in bin: mean", off.mean(), "(about 24.5 for full 50-frame bins)")
    # reset perturbation statistics
    xin = xi.numpy()[:, 1:30]
    print("joint offset std", xin.std(), "expected", 0.01 / np.sqrt(3))


if __name__ == "__main__":
    main()
