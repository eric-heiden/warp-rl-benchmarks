"""Differentiable kernels of the imagined rollouts and the world-model loss (Warp generates their adjoints)."""

from __future__ import annotations

import warp as wp

from ._kin_gen import fk_critic, fk_reward
from .data import Consts, Motion
from .mdp import DRIFT_W, TERM_HEIGHT, TERM_TILT, drift, obs_value, put_state, rn_apply, s_p, s_R, s_v, s_w, xi_norm
from .rot import sigmoid, so3_exp, so3_log, yaw_mat

# ---------------------------------------------------------------- imagination (differentiable)
@wp.func
def wm_in_value(S: wp.array2d(dtype=float), b: int, j: int, aval: float, xi: wp.array2d(dtype=float), c: Consts,
                in_st: wp.array(dtype=float)):  # fmt: skip
    """Normalized world-model input j of row b: [height, tilt 6D, body-frame v and w, q, qd, a, xi_n] (wm_inputs)."""
    v = float(0.0)
    if j == 0:
        v = S[b, 2]
    elif j < 7:
        R = s_R(S, b)
        T = wp.transpose(yaw_mat(R)) @ R
        k = j - 1
        v = T[k // 2, k % 2]
    elif j < 10:
        v = (wp.transpose(s_R(S, b)) @ s_v(S, b))[j - 7]
    elif j < 13:
        v = (wp.transpose(s_R(S, b)) @ s_w(S, b))[j - 10]
    elif j < 71:
        v = S[b, 5 + j]
    elif j < 100:
        v = aval
    else:
        v = xi_norm(xi, b, j - 100, c)
    return rn_apply(in_st, 133, j, v, 1.0e-2)


@wp.kernel
def k_im_act(dec: wp.array2d(dtype=float), GR: wp.array2d(dtype=float), S: wp.array2d(dtype=float), xi: wp.array2d(dtype=float),
             c: Consts, in_st: wp.array(dtype=float), A1: wp.array2d(dtype=float), X: wp.array2d(dtype=float)):  # fmt: skip
    """a = decoder output + reference skip; the world model's normalized inputs for (S, a). One thread per (row, input)."""
    b, j = wp.tid()
    aval = float(0.0)
    if j >= 71 and j < 100:
        aval = dec[b, j - 71] + GR[b, j - 71]
        A1[b, j - 71] = aval
    X[b, j] = wm_in_value(S, b, j, aval, xi, c, in_st)


@wp.kernel
def k_wm_in(S: wp.array2d(dtype=float), A: wp.array2d(dtype=float), xi: wp.array2d(dtype=float), c: Consts,
            in_st: wp.array(dtype=float), X: wp.array2d(dtype=float)):  # fmt: skip
    """The world model's normalized inputs for (S, a), a from data. One thread per (row, input)."""
    b, j = wp.tid()
    aval = float(0.0)
    if j >= 71 and j < 100:
        aval = A[b, j - 71]
    X[b, j] = wm_in_value(S, b, j, aval, xi, c, in_st)


@wp.func
def denorm(y: wp.array2d(dtype=float), b: int, k: int, st: wp.array(dtype=float)):
    return y[b, k] * wp.sqrt(st[70 + k] + 1.0e-8) + st[k]


@wp.kernel
def k_integrate(S: wp.array2d(dtype=float), y: wp.array2d(dtype=float), out_st: wp.array(dtype=float), dt: float,
                S1: wp.array2d(dtype=float)):  # fmt: skip
    """nets.wm_integrate(S, y * std + mean): thread (b, 0) integrates the root, thread (b, 1 + k) joint k."""
    b, j = wp.tid()
    if j == 0:
        p = s_p(S, b)
        R = s_R(S, b)
        v = s_v(S, b)
        w = s_w(S, b)
        dp = wp.vec3(denorm(y, b, 0, out_st), denorm(y, b, 1, out_st), denorm(y, b, 2, out_st))
        dth = wp.vec3(denorm(y, b, 3, out_st), denorm(y, b, 4, out_st), denorm(y, b, 5, out_st))
        dv = wp.vec3(denorm(y, b, 6, out_st), denorm(y, b, 7, out_st), denorm(y, b, 8, out_st))
        dw = wp.vec3(denorm(y, b, 9, out_st), denorm(y, b, 10, out_st), denorm(y, b, 11, out_st))
        v1 = v + R @ dv
        w1 = w + R @ dw
        gp, gth = drift(R, v, w, v1, w1, dt)
        put_state(S1, b, p + yaw_mat(R) @ (dp + gp), R @ so3_exp(dth + gth), v1, w1)
    else:
        k = j - 1
        qd = S[b, 47 + k]
        qd1 = qd + denorm(y, b, 41 + k, out_st)
        S1[b, 18 + k] = S[b, 18 + k] + denorm(y, b, 12 + k, out_st) + dt * (1.0 - DRIFT_W) * qd + dt * DRIFT_W * qd1
        S1[b, 47 + k] = qd1


@wp.func
def err_std(inc_st: wp.array(dtype=float), c: Consts, k: int):
    return wp.max(wp.sqrt(inc_st[70 + k] + 1.0e-8), c.err_floor[k])


@wp.kernel
def k_wm_err(Sh: wp.array2d(dtype=float), Tg: wp.array2d(dtype=float), inc_st: wp.array(dtype=float), c: Consts,
             erow: wp.array(dtype=float)):  # fmt: skip
    """Normalized squared prediction error (state_error / std)^2 averaged over the 70 dimensions, per row: thread (b, 0)
    adds the root's 12 terms, thread (b, 1 + k) joint k's two."""
    b, j = wp.tid()
    e = float(0.0)
    if j == 0:
        p = s_p(Tg, b)
        R = s_R(Tg, b)
        Rt = wp.transpose(R)
        ep = wp.transpose(yaw_mat(R)) @ (s_p(Sh, b) - p)
        er = so3_log(Rt @ s_R(Sh, b))
        ev = Rt @ (s_v(Sh, b) - s_v(Tg, b))
        ew = Rt @ (s_w(Sh, b) - s_w(Tg, b))
        for i in range(3):
            a0 = ep[i] / err_std(inc_st, c, i)
            a1 = er[i] / err_std(inc_st, c, 3 + i)
            a2 = ev[i] / err_std(inc_st, c, 6 + i)
            a3 = ew[i] / err_std(inc_st, c, 9 + i)
            e += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3
    else:
        k = j - 1
        a = (Sh[b, 18 + k] - Tg[b, 18 + k]) / err_std(inc_st, c, 12 + k)
        g = (Sh[b, 47 + k] - Tg[b, 47 + k]) / err_std(inc_st, c, 41 + k)
        e = a * a + g * g
    wp.atomic_add(erow, b, e / 70.0)


@wp.kernel
def k_wm_rows(erow: wp.array(dtype=float), mask: wp.array(dtype=float), inv_b: float, last: int, loss: wp.array(dtype=float),
              stats: wp.array(dtype=float)):  # fmt: skip
    """loss += sum_b e_b mask_b / B (masked after episode cuts); the last step's error for the statistics."""
    b = wp.tid()
    e = erow[b] * mask[b]
    wp.atomic_add(loss, 0, e * inv_b)
    if last != 0:
        wp.atomic_add(stats, 0, e)
        wp.atomic_add(stats, 1, mask[b])


@wp.kernel
def k_im_obs(S1: wp.array2d(dtype=float), A1: wp.array2d(dtype=float), xi: wp.array2d(dtype=float), f0: wp.array(dtype=int),
             t1: int, m: Motion, c: Consts, obs_st: wp.array(dtype=float), seed: wp.array(dtype=int), salt: int,
             ON: wp.array2d(dtype=float)):  # fmt: skip
    """Noisy observation of the imagined state at frame f0 + t1, normalized (the reference re-normalizes the history at
    every step; the fast learner normalizes each observation once, as here)."""
    b, d = wp.tid()
    v = obs_value(S1, b, A1, b, xi, b, m.root_R[f0[b] + t1], c, d)
    st = wp.rand_init(seed[0] * 7919 + salt, b * 99 + d)
    v += (2.0 * wp.randf(st) - 1.0) * c.obs_noise[d]
    ON[b, d] = rn_apply(obs_st, 99, d, v, 1.0e-2)


@wp.kernel
def k_im_dec_in(Z: wp.array2d(dtype=float), ON: wp.array3d(dtype=float), t: int, B: int, X: wp.array2d(dtype=float)):
    """Decoder input of imagined step t: [tanh(enc) of the step's goal, normalized observations t .. t+9]."""
    b, j = wp.tid()
    if j < 32:
        X[b, j] = Z[t * B + b, j]
    else:
        k = j - 32
        h = k // 99
        X[b, j] = ON[t + h, b, k - h * 99]


@wp.kernel
def k_tanh(x: wp.array2d(dtype=float), y: wp.array2d(dtype=float)):
    i, j = wp.tid()
    y[i, j] = wp.tanh(x[i, j])


@wp.kernel
def k_im_reward(S: wp.array2d(dtype=float), A: wp.array2d(dtype=float), f0: wp.array(dtype=int), B: int, m: Motion, c: Consts,
                w_contact: float, r: wp.array2d(dtype=float), d: wp.array2d(dtype=float)):  # fmt: skip
    """Rewards (with the contact term) and soft terminations of all imagined steps: row (t+1)*B + b of S and A."""
    t, b = wp.tid()
    row = (t + 1) * B + b
    f = f0[b] + t + 1
    r[t, b] = fk_reward(S, row, A, row, A, row - B, m, c, f, w_contact)
    e_z = wp.abs(m.root_p[f][2] - S[row, 2])
    e_tilt = wp.abs(m.root_R[f][2, 2] - S[row, 11])
    d[t, b] = 1.0 - (1.0 - sigmoid((e_z - TERM_HEIGHT) / 0.02)) * (1.0 - sigmoid((e_tilt - TERM_TILT) / 0.04))


@wp.kernel
def k_boot_feat(S: wp.array2d(dtype=float), row0: int, f0: wp.array(dtype=int), H: int, xin: wp.array2d(dtype=float),
                m: Motion, c: Consts, out: wp.array2d(dtype=float)):  # fmt: skip
    b = wp.tid()
    fk_critic(S, row0 + b, m, c, f0[b] + H, xin, b, out, b)


@wp.kernel
def k_critic_in(feat: wp.array2d(dtype=float), G: wp.array2d(dtype=float), grow0: int, st: wp.array(dtype=float),
                X: wp.array2d(dtype=float)):  # fmt: skip
    """Normalized critic input [features (184), goal (730)] (differentiable in the features)."""
    b, j = wp.tid()
    v = float(0.0)
    if j < 184:
        v = feat[b, j]
    else:
        v = G[grow0 + b, j - 184]
    X[b, j] = rn_apply(st, 914, j, v, 1.0e-2)


# ---------------------------------------------------------------- world-model loss
