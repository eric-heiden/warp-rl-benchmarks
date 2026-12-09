"""Check the policy's start sampling (XMimic buffer.sample_starts + sample_valid_starts, transcribed to NumPy) given the
Warp kernel's own candidate draws: the stable partition, the start fields and the history rows."""

import json
import os
import sys

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
wp.config.quiet = True
from warpmimic import data as D  # noqa: E402
from warpmimic import sampling  # noqa: E402


def main():
    wp.init()
    dev = "cuda:0"
    meta = json.load(open(os.path.join(ROOT, "third_party", "xmimic", "assets", "g1", "meta.json")))
    m, c, h = D.load(os.path.join(ROOT, "data", "xmimic_g1.npz"), meta, dev)
    rng = np.random.default_rng(1)
    T, N, B, H, hist = 40, 16, 512, 32, 10
    size, ptr = 33, 7
    nf = m.num_frames
    b_f = rng.integers(0, nf, (T, N)).astype(np.int32)
    b_ep = rng.integers(0, 15, (T, N)).astype(np.int32)
    b_s = rng.normal(0, 1, (T, N, 71)).astype(np.float32)
    b_s[..., 3:7] /= np.linalg.norm(b_s[..., 3:7], axis=-1, keepdims=True)
    b_ap = rng.normal(0, 1, (T, N, 29)).astype(np.float32)
    b_xi = rng.normal(0, 1, (T, N, 33)).astype(np.float32)
    a = lambda x, dt=float: wp.array(x, dtype=dt, device=dev)  # noqa: E731
    z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
    seed, ptr_a, size_a = a(np.array([11], np.int32), int), a(np.array([ptr], np.int32), int), a(np.array([size], np.int32), int)
    age, env, ok, scan = z(2 * B, dt=int), z(2 * B, dt=int), z(2 * B, dt=int), z(2 * B, dt=int)
    wp.launch(sampling.k_pi_candidates, dim=2 * B, inputs=[seed, 300, ptr_a, size_a, T, N, H, a(b_f, int), m, age, env, ok], device=dev)
    wp.utils.array_scan(ok, scan, inclusive=False)
    sel_age, sel_env = z(B, dt=int), z(B, dt=int)
    wp.launch(sampling.k_pi_select, dim=2 * B, inputs=[age, env, ok, scan, B, sel_age, sel_env], device=dev)
    S0, A0, XI, XIN, f0 = z(B, 76), z(B, 29), z(B, 33), z(B, 33), z(B, dt=int)
    HS, HA, HX, HF = z(hist * B, 76), z(hist * B, 29), z(hist * B, 33), z(hist * B, dt=int)
    wp.launch(sampling.k_pi_start, dim=(B, hist), inputs=[sel_age, sel_env, ptr_a, size_a, T, hist, a(b_s), a(b_ap), a(b_xi), a(b_f, int),
                                                         a(b_ep, int), c, S0, A0, XI, XIN, f0, HS, HA, HX, HF], device=dev)  # fmt: skip
    ag, en, okk = age.numpy(), env.numpy(), ok.numpy()
    # XMimic: rows, validity, stable partition (argsort of ~ok, stable), first B
    row = (ptr - size + ag) % T
    f = b_f[row, en]
    clip_end = h["motion_clip_end"][h["motion_clip_id"][f]]
    ref_ok = f + H <= clip_end
    print("validity flags match:", np.array_equal(ref_ok.astype(np.int32), okk), "valid share", ref_ok.mean())
    idx = np.argsort((~ref_ok).astype(np.int32), kind="stable")[:B]
    print("selection matches:", np.array_equal(ag[idx], sel_age.numpy()) and np.array_equal(en[idx], sel_env.numpy()))
    sa, se = ag[idx], en[idx]
    r0 = (ptr - size + sa) % T
    print("start frames/actions/xi match:", np.array_equal(f0.numpy(), b_f[r0, se]), np.allclose(A0.numpy(), b_ap[r0, se]),
          np.allclose(XI.numpy(), b_xi[r0, se]))  # fmt: skip
    ep = b_ep[r0, se]
    back = np.arange(hist - 1, -1, -1)
    back = np.minimum(back[None, :], ep[:, None])
    back = np.minimum(back, sa[:, None])
    hrows = (ptr - size + sa[:, None] - back) % T
    hf_ref = b_f[hrows, se[:, None]]  # (B, hist)
    hf = HF.numpy().reshape(hist, B).T
    print("history frames match:", np.array_equal(hf, hf_ref), "| history a_prev match:",
          np.allclose(HA.numpy().reshape(hist, B, 29).transpose(1, 0, 2), b_ap[hrows, se[:, None]]))  # fmt: skip


if __name__ == "__main__":
    main()
