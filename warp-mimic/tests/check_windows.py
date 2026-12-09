"""Check the world-model window sampler (k_wm_windows): windows from the same rows, without and with the left-right mirror,
against XMimic's Mirror (algorithm.py) applied in NumPy; and the episode-cut mask."""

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


def mirror76(S, perm, sign):
    """XMimic Mirror.state on S76 rows: p M, M R M, v M, -(w M), joints permuted and signed."""
    M = np.array([1.0, -1.0, 1.0], np.float32)
    out = S.copy()
    out[..., 0:3] = S[..., 0:3] * M
    out[..., 3:12] = (S[..., 3:12].reshape(S.shape[:-1] + (3, 3)) * M[:, None] * M[None, :]).reshape(S.shape[:-1] + (9,))
    out[..., 12:15] = S[..., 12:15] * M
    out[..., 15:18] = -(S[..., 15:18] * M)
    out[..., 18:47] = S[..., 18:47][..., perm] * sign
    out[..., 47:76] = S[..., 47:76][..., perm] * sign
    return out


def main():
    wp.init()
    dev = "cuda:0"
    meta = json.load(open(os.path.join(ROOT, "third_party", "xmimic", "assets", "g1", "meta.json")))
    _, c, h = D.load(os.path.join(ROOT, "data", "xmimic_g1.npz"), meta, dev)
    perm, sign = h["mirror_perm"], h["mirror_sign"]
    rng = np.random.default_rng(0)
    T, N, B, K = 20, 3, 256, 8
    s = rng.normal(0, 1, (T, N, 71)).astype(np.float32)
    s[..., 3:7] /= np.linalg.norm(s[..., 3:7], axis=-1, keepdims=True)
    s1 = rng.normal(0, 1, (T, N, 71)).astype(np.float32)
    s1[..., 3:7] /= np.linalg.norm(s1[..., 3:7], axis=-1, keepdims=True)
    a_ = rng.normal(0, 1, (T, N, 29)).astype(np.float32)
    xi = rng.normal(0, 1, (T, N, 33)).astype(np.float32)
    cut = (rng.uniform(0, 1, (T, N)) < 0.2).astype(np.int32)
    arr = lambda x, dt=float: wp.array(x, dtype=dt, device=dev)  # noqa: E731
    bs, bs1, ba, bxi, bcut = arr(s), arr(s1), arr(a_), arr(xi), arr(cut, int)
    seed, ptr, size = arr(np.array([7], np.int32), int), arr(np.array([5], np.int32), int), arr(np.array([T], np.int32), int)
    outs = []
    for nm in (0, B):
        S0, Tg, A, XI, mask = (wp.zeros(x, dtype=float, device=dev) for x in ((B, 76), (K, B, 76), (K, B, 29), (K, B, 33), (K, B)))
        wp.launch(sampling.k_wm_windows, dim=(B, K), inputs=[seed, 3, ptr, size, T, N, nm, bs, bs1, ba, bxi, bcut, c, S0, Tg, A, XI, mask],
                  device=dev)  # fmt: skip
        outs.append([x.numpy() for x in (S0, Tg, A, XI, mask)])
    (S0, Tg, A, XI, m0), (S0m, Tgm, Am, XIm, m1) = outs
    print("start state mirror err", np.abs(S0m - mirror76(S0, perm, sign)).max())
    print("targets mirror err    ", np.abs(Tgm - mirror76(Tg, perm, sign)).max())
    print("actions mirror err    ", np.abs(Am - A[..., perm] * sign).max())
    xr = XI.copy()
    xr[..., 1:30] = XI[..., 1:30][..., perm] * sign
    xr[..., 31] = -XI[..., 31]
    print("xi mirror err         ", np.abs(XIm - xr).max())
    print("mask identical        ", np.array_equal(m0, m1), "mean", m0.mean())
    # the unmirrored windows against the buffer: S0 of window b is s[row(t0), env] for some (t0, env); find and check
    def to76(x):
        q = x[3:7] / np.linalg.norm(x[3:7])
        w_, x_, y_, z_ = q
        R = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)],
                      [2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)],
                      [2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)]])  # fmt: skip
        return np.concatenate([x[0:3], R.ravel(), x[7:13], x[13:42], x[42:71]])
    bad = 0
    for b in range(B):
        found = False
        for age in range(T - K + 1):
            for e in range(N):
                row = (5 - T + age) % T
                if np.allclose(to76(s[row, e]), S0[b], atol=1e-5):
                    rows = [(5 - T + age + j) % T for j in range(K)]
                    ok = all(np.allclose(to76(s1[rows[j], e]), Tg[j, b], atol=1e-5) for j in range(K))
                    ok &= all(np.allclose(a_[rows[j], e], A[j, b]) for j in range(K))
                    mk = np.cumprod(np.concatenate([[1.0], 1.0 - cut[rows[:-1], e]]))
                    ok &= np.allclose(mk, m0[:, b])
                    found = ok
        bad += not found
    print("windows not matching the buffer:", bad, "of", B)


if __name__ == "__main__":
    main()
