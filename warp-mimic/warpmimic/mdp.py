"""Warp kernels of the tracking task: observations, goals, simulator transitions, resets, and the differentiable pieces
of the imagined rollouts and the world-model loss. Formulas follow XMimic's mdp.py, sim.py, nets.py and fast.py."""

from __future__ import annotations

import warp as wp

from ._kin_gen import fk_critic, fk_reward
from .data import BIN_FRAMES, GOAL_PER, MAX_STEP_REWARD, Consts, Motion
from .rot import mat_to_quat, quat_to_mat, so3_exp, so3_log, sigmoid, yaw_mat

wp.set_module_options({"enable_backward": False})

BF = wp.bfloat16
DRIFT_W = 0.625
TERM_HEIGHT = 0.25
TERM_TILT = 0.8


# ---------------------------------------------------------------- state rows
@wp.func
def s_p(S: wp.array2d(dtype=float), b: int):
    return wp.vec3(S[b, 0], S[b, 1], S[b, 2])


@wp.func
def s_R(S: wp.array2d(dtype=float), b: int):
    return wp.mat33(S[b, 3], S[b, 4], S[b, 5], S[b, 6], S[b, 7], S[b, 8], S[b, 9], S[b, 10], S[b, 11])


@wp.func
def s_v(S: wp.array2d(dtype=float), b: int):
    return wp.vec3(S[b, 12], S[b, 13], S[b, 14])


@wp.func
def s_w(S: wp.array2d(dtype=float), b: int):
    return wp.vec3(S[b, 15], S[b, 16], S[b, 17])


@wp.func
def put_state(S: wp.array2d(dtype=float), b: int, p: wp.vec3, R: wp.mat33, v: wp.vec3, w: wp.vec3):
    for i in range(3):
        S[b, i] = p[i]
        S[b, 12 + i] = v[i]
        S[b, 15 + i] = w[i]
        for j in range(3):
            S[b, 3 + 3 * i + j] = R[i, j]


@wp.func
def flat71_to_76(src: wp.array2d(dtype=float), sb: int, S: wp.array2d(dtype=float), b: int):
    """XMimic's unflatten_state: the quaternion becomes a rotation matrix."""
    R = quat_to_mat(src[sb, 3], src[sb, 4], src[sb, 5], src[sb, 6])
    put_state(S, b, wp.vec3(src[sb, 0], src[sb, 1], src[sb, 2]), R, wp.vec3(src[sb, 7], src[sb, 8], src[sb, 9]),
              wp.vec3(src[sb, 10], src[sb, 11], src[sb, 12]))  # fmt: skip
    for j in range(29):
        S[b, 18 + j] = src[sb, 13 + j]
        S[b, 47 + j] = src[sb, 42 + j]


@wp.func
def xi_norm(xi: wp.array2d(dtype=float), b: int, j: int, c: Consts):
    return (xi[b, j] - c.xi_center[j]) / c.xi_scale[j]


@wp.func
def rn_apply(st: wp.array(dtype=float), D: int, j: int, x: float, eps: float):
    return (x - st[j]) / wp.sqrt(st[D + j] + eps * eps)


# ---------------------------------------------------------------- observation and goal
@wp.func
def obs_value(S: wp.array2d(dtype=float), b: int, ap: wp.array2d(dtype=float), apb: int, xi: wp.array2d(dtype=float), xb: int,
              refR: wp.mat33, c: Consts, d: int):  # fmt: skip
    """Component d of mdp.obs: q - q0 - offset, qd, body angular velocity, projected gravity, a_prev, ref orientation 6D."""
    out = float(0.0)
    if d < 29:
        out = S[b, 18 + d] - c.default_q[d] - xi[xb, 1 + d]
    elif d < 58:
        out = S[b, 47 + d - 29]
    elif d < 64:
        R = s_R(S, b)
        if d < 61:
            out = (wp.transpose(R) @ s_w(S, b))[d - 58]
        else:
            out = -R[2, d - 61]
    elif d < 93:
        out = ap[apb, d - 64]
    else:
        k = d - 93
        M = wp.transpose(s_R(S, b)) @ refR
        out = M[k // 2, k % 2]
    return out


@wp.kernel
def k_obs(S: wp.array2d(dtype=float), ap: wp.array2d(dtype=float), xi: wp.array2d(dtype=float), f: wp.array(dtype=int),
          m: Motion, c: Consts, seed: wp.array(dtype=int), salt: int, noise: int, o: wp.array2d(dtype=float)):  # fmt: skip
    """Observation (with uniform noise if ``noise``) of every world, (N, 99)."""
    b, d = wp.tid()
    v = obs_value(S, b, ap, b, xi, b, m.root_R[f[b]], c, d)
    if noise != 0:
        st = wp.rand_init(seed[0] * 7919 + salt, b * 99 + d)
        v += (2.0 * wp.randf(st) - 1.0) * c.obs_noise[d]
    o[b, d] = v


@wp.kernel
def k_hist_roll(o: wp.array2d(dtype=float), ep_step: wp.array(dtype=int), hist: wp.array3d(dtype=float)):
    """Observation history (oldest first): the new observation is appended; a fresh episode repeats it."""
    b, d = wp.tid()
    v = o[b, d]
    if ep_step[b] == 0:
        for h in range(hist.shape[1]):
            hist[b, h, d] = v
    else:
        for h in range(hist.shape[1] - 1):
            hist[b, h, d] = hist[b, h + 1, d]
        hist[b, hist.shape[1] - 1, d] = v


@wp.func
def goal_value(m: Motion, f: int, k: int, d: int):
    """Component d of future frame k (0-based) of motion.goal(f)."""
    end = m.clip_end[m.clip_id[f]]
    fu = wp.min(f + k + 1, end)
    out = float(0.0)
    if d < 3:
        Ht = wp.transpose(yaw_mat(m.root_R[f]))
        out = (Ht @ (m.root_p[fu] - m.root_p[f]))[d]
    elif d < 9:
        Ht = wp.transpose(yaw_mat(m.root_R[f]))
        M = Ht @ m.root_R[fu]
        e = d - 3
        out = M[e // 2, e % 2]
    elif d < 12:
        out = m.root_v_local[fu][d - 9]
    elif d < 15:
        out = m.root_w_local[fu][d - 12]
    elif d < 44:
        out = m.q[fu, d - 15]
    else:
        out = m.qd[fu, d - 44] * 0.1
    return out


@wp.kernel
def k_goal(f: wp.array(dtype=int), m: Motion, G: wp.array2d(dtype=float)):
    """G (rows, 730): the goal of each row's frame."""
    b, j = wp.tid()
    G[b, j] = goal_value(m, f[b], j // GOAL_PER, j % GOAL_PER)


@wp.kernel
def k_goal_steps(f0: wp.array(dtype=int), B: int, m: Motion, G: wp.array2d(dtype=float)):
    """G ((H+1)*B, 730): the goals of frames f0 + t, t = 0..H (row t*B + b)."""
    r, j = wp.tid()
    t = r // B
    b = r - t * B
    G[r, j] = goal_value(m, f0[b] + t, j // GOAL_PER, j % GOAL_PER)


@wp.kernel
def k_norm_bf16(X: wp.array2d(dtype=float), st: wp.array(dtype=float), eps: float, Y: wp.array2d(dtype=BF)):
    b, j = wp.tid()
    Y[b, j] = BF(rn_apply(st, X.shape[1], j, X[b, j], eps))


@wp.kernel
def k_norm_f32(X: wp.array2d(dtype=float), st: wp.array(dtype=float), eps: float, Y: wp.array2d(dtype=float)):
    b, j = wp.tid()
    Y[b, j] = rn_apply(st, X.shape[1], j, X[b, j], eps)


@wp.kernel
def k_dec_in(Z: wp.array2d(dtype=float), hist: wp.array3d(dtype=float), st: wp.array(dtype=float), X: wp.array2d(dtype=BF)):
    """Decoder input of the collection policy: [z (32), normalized observation history (10 x 99)]."""
    b, j = wp.tid()
    if j < 32:
        X[b, j] = BF(wp.tanh(Z[b, j]))
    else:
        k = j - 32
        h = k // 99
        d = k - h * 99
        X[b, j] = BF(rn_apply(st, 99, d, hist[b, h, d], 1.0e-2))


@wp.kernel
def k_act(out: wp.array2d(dtype=float), G: wp.array2d(dtype=float), xi: wp.array2d(dtype=float), c: Consts,
          seed: wp.array(dtype=int), salt: int, noise_std: float, clip: int, a: wp.array2d(dtype=float),
          ctrl: wp.array2d(dtype=float)):  # fmt: skip
    """Action = decoder output + reference skip (+ Gaussian exploration noise, clipped), and the PD target."""
    b, j = wp.tid()
    v = out[b, j] + (G[b, 15 + j] - c.default_q[j]) / c.alpha[j]
    if noise_std > 0.0:
        st = wp.rand_init(seed[0] * 7919 + salt, b * 29 + j)
        v += noise_std * wp.randn(st)
    if clip != 0:
        v = wp.clamp(v, -20.0, 20.0)
    a[b, j] = v
    ctrl[b, j] = c.default_q[j] + xi[b, 1 + j] + c.alpha[j] * v


# ---------------------------------------------------------------- simulator state
@wp.kernel
def k_data_state(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), S: wp.array2d(dtype=float),
                 F: wp.array2d(dtype=float)):  # fmt: skip
    """MuJoCo state -> S76 and the buffer's S71 (quaternion re-extracted from the matrix, as flatten_state)."""
    b = wp.tid()
    R = quat_to_mat(qpos[b, 3], qpos[b, 4], qpos[b, 5], qpos[b, 6])
    p = wp.vec3(qpos[b, 0], qpos[b, 1], qpos[b, 2])
    v = wp.vec3(qvel[b, 0], qvel[b, 1], qvel[b, 2])
    w = R @ wp.vec3(qvel[b, 3], qvel[b, 4], qvel[b, 5])
    put_state(S, b, p, R, v, w)
    qt = mat_to_quat(R)
    for i in range(3):
        F[b, i] = p[i]
        F[b, 7 + i] = v[i]
        F[b, 10 + i] = w[i]
    for i in range(4):
        F[b, 3 + i] = qt[i]
    for j in range(29):
        S[b, 18 + j] = qpos[b, 7 + j]
        S[b, 47 + j] = qvel[b, 6 + j]
        F[b, 13 + j] = qpos[b, 7 + j]
        F[b, 42 + j] = qvel[b, 6 + j]


@wp.func
def termination(S: wp.array2d(dtype=float), b: int, m: Motion, f: int):
    e_z = wp.abs(m.root_p[f][2] - S[b, 2])
    e_tilt = wp.abs(m.root_R[f][2, 2] - S[b, 11])
    return e_z > TERM_HEIGHT or e_tilt > TERM_TILT


@wp.kernel
def k_transition(S0: wp.array2d(dtype=float), F0: wp.array2d(dtype=float), S1: wp.array2d(dtype=float),
                 F1: wp.array2d(dtype=float), a: wp.array2d(dtype=float), ap: wp.array2d(dtype=float),
                 xi: wp.array2d(dtype=float), f: wp.array(dtype=int), ep_step: wp.array(dtype=int), m: Motion, c: Consts,
                 gamma: float, max_ep: int,
                 # replay buffer (T, N, ...) and its head
                 b_s: wp.array3d(dtype=float), b_s1: wp.array3d(dtype=float), b_a: wp.array3d(dtype=float),
                 b_ap: wp.array3d(dtype=float), b_xi: wp.array3d(dtype=float), b_f: wp.array2d(dtype=int),
                 b_ep: wp.array2d(dtype=int), b_cut: wp.array2d(dtype=int), ptr: wp.array(dtype=int),
                 # episode state (updated) and per-step outputs
                 ep_disc: wp.array(dtype=float), ep_ret: wp.array(dtype=float), done: wp.array(dtype=int),
                 term_o: wp.array(dtype=int), f_prev: wp.array(dtype=int), stats: wp.array(dtype=float)):  # fmt: skip
    """Label the transition (reward, termination, timeout), write it to the replay buffer, advance the episode
    (Sim.step_core and buffer.add)."""
    b = wp.tid()
    fb = f[b]
    f1 = fb + 1
    r = fk_reward(S1, b, a, b, ap, b, m, c, f1, 0.0)
    term = termination(S1, b, m, f1)
    es = ep_step[b]
    timeout = f1 >= m.clip_end[m.clip_id[fb]] or es + 1 >= max_ep
    dn = term or timeout
    t = ptr[0]
    for i in range(71):
        b_s[t, b, i] = F0[b, i]
        b_s1[t, b, i] = F1[b, i]
    for j in range(29):
        b_a[t, b, j] = a[b, j]
        b_ap[t, b, j] = ap[b, j]
    for j in range(33):
        b_xi[t, b, j] = xi[b, j]
    b_f[t, b] = fb
    b_ep[t, b] = es
    b_cut[t, b] = int(dn)
    ep_disc[b] = ep_disc[b] + wp.pow(gamma, float(es)) * r
    ep_ret[b] = ep_ret[b] + r
    f_prev[b] = fb
    f[b] = f1
    ep_step[b] = es + 1
    for j in range(29):
        ap[b, j] = a[b, j]
    done[b] = int(dn)
    term_o[b] = int(term)
    wp.atomic_add(stats, 0, r)


@wp.kernel
def k_buf_advance(ptr: wp.array(dtype=int), size: wp.array(dtype=int), T: int):
    ptr[0] = (ptr[0] + 1) % T
    size[0] = wp.min(size[0] + 1, T)


@wp.func
def drift(R: wp.mat33, v: wp.vec3, w: wp.vec3, v1: wp.vec3, w1: wp.vec3, dt: float):
    a = dt * (1.0 - DRIFT_W)
    b = dt * DRIFT_W
    gp = wp.transpose(yaw_mat(R)) @ (a * v + b * v1)
    gth = wp.transpose(R) @ (a * w + b * w1)
    return gp, gth


@wp.func
def wm_inputs_row(S: wp.array2d(dtype=float), b: int, a: wp.array2d(dtype=float), xi: wp.array2d(dtype=float), c: Consts,
                  X: wp.array2d(dtype=float)):  # fmt: skip
    """wm_inputs(S, a, xi_n) = [invariant features (71), a (29), xi_n (33)] (raw, before the input normalizer)."""
    p = s_p(S, b)
    R = s_R(S, b)
    Rt = wp.transpose(R)
    T = wp.transpose(yaw_mat(R)) @ R
    bv = Rt @ s_v(S, b)
    bw = Rt @ s_w(S, b)
    X[b, 0] = p[2]
    X[b, 1] = T[0, 0]
    X[b, 2] = T[0, 1]
    X[b, 3] = T[1, 0]
    X[b, 4] = T[1, 1]
    X[b, 5] = T[2, 0]
    X[b, 6] = T[2, 1]
    for i in range(3):
        X[b, 7 + i] = bv[i]
        X[b, 10 + i] = bw[i]
    for j in range(29):
        X[b, 13 + j] = S[b, 18 + j]
        X[b, 42 + j] = S[b, 47 + j]
        X[b, 71 + j] = a[b, j]
    for j in range(33):
        X[b, 100 + j] = xi_norm(xi, b, j, c)


@wp.kernel
def k_wm_stats_inputs(S0: wp.array2d(dtype=float), S1: wp.array2d(dtype=float), a: wp.array2d(dtype=float),
                      xi: wp.array2d(dtype=float), c: Consts, dt: float, X: wp.array2d(dtype=float),
                      Tg: wp.array2d(dtype=float), Inc: wp.array2d(dtype=float)):  # fmt: skip
    """Rows for the world model's normalizers: wm_inputs(S0, a, xi_n), wm_targets(S0, S1), increments(S0, S1)."""
    b = wp.tid()
    wm_inputs_row(S0, b, a, xi, c, X)
    p = s_p(S0, b)
    R = s_R(S0, b)
    v = s_v(S0, b)
    w = s_w(S0, b)
    p1 = s_p(S1, b)
    R1 = s_R(S1, b)
    v1 = s_v(S1, b)
    w1 = s_w(S1, b)
    Rt = wp.transpose(R)
    dp = wp.transpose(yaw_mat(R)) @ (p1 - p)
    dth = so3_log(Rt @ R1)
    dv = Rt @ (v1 - v)
    dw = Rt @ (w1 - w)
    gp, gth = drift(R, v, w, v1, w1, dt)
    a_ = dt * (1.0 - DRIFT_W)
    b_ = dt * DRIFT_W
    for i in range(3):
        Inc[b, i] = dp[i]
        Inc[b, 3 + i] = dth[i]
        Inc[b, 6 + i] = dv[i]
        Inc[b, 9 + i] = dw[i]
        Tg[b, i] = dp[i] - gp[i]
        Tg[b, 3 + i] = dth[i] - gth[i]
        Tg[b, 6 + i] = dv[i]
        Tg[b, 9 + i] = dw[i]
    for j in range(29):
        dq = S1[b, 18 + j] - S0[b, 18 + j]
        dqd = S1[b, 47 + j] - S0[b, 47 + j]
        gq = a_ * S0[b, 47 + j] + b_ * S1[b, 47 + j]
        Inc[b, 12 + j] = dq
        Inc[b, 41 + j] = dqd
        Tg[b, 12 + j] = dq - gq
        Tg[b, 41 + j] = dqd


# ---------------------------------------------------------------- per-bin statistics, reset sampling, resets
@wp.kernel
def k_tail_accum(done: wp.array(dtype=int), term: wp.array(dtype=int), f_prev: wp.array(dtype=int),
                 ep_step: wp.array(dtype=int), ep_disc: wp.array(dtype=float), ep_ret: wp.array(dtype=float),
                 start_bin: wp.array(dtype=int), m: Motion, gamma: float, g_sum: wp.array(dtype=float),
                 g_cnt: wp.array(dtype=float), f_sum: wp.array(dtype=float), f_cnt: wp.array(dtype=float),
                 stats: wp.array(dtype=float)):  # fmt: skip
    """Episode returns of the ended episodes into per-bin sums (Sim.step_tail: _bin_ema_w inputs) and the stats."""
    b = wp.tid()
    tm = term[b]
    if tm != 0:
        wp.atomic_add(stats, 4, 1.0)
    if done[b] == 0:
        return
    T = float(ep_step[b])
    boot = float(0.0)
    if tm == 0:
        boot = wp.pow(gamma, T) * (ep_ret[b] / T) / (1.0 - gamma)
    G = ep_disc[b] + boot
    wp.atomic_add(g_sum, start_bin[b], G)
    wp.atomic_add(g_cnt, start_bin[b], 1.0)
    fb = m.frame_bin[wp.min(f_prev[b], m.num_frames - 1)]
    wp.atomic_add(f_sum, fb, float(tm))
    wp.atomic_add(f_cnt, fb, 1.0)
    wp.atomic_add(stats, 1, 1.0)
    wp.atomic_add(stats, 2, T)
    wp.atomic_add(stats, 3, ep_ret[b] / (T * MAX_STEP_REWARD))


@wp.kernel
def k_bins(g_sum: wp.array(dtype=float), g_cnt: wp.array(dtype=float), f_sum: wp.array(dtype=float),
           f_cnt: wp.array(dtype=float), stats: wp.array(dtype=float), bin_G: wp.array(dtype=float),
           bin_fail: wp.array(dtype=float), gmax: float, red: wp.array(dtype=float)):  # fmt: skip
    """_bin_ema_w of the bin returns (old 0.8) and failures (decay 0.999 if any episode ended, old 0.9); and the
    maximum of the softmax logits -25 G / G_max."""
    i = wp.tid()
    cn = g_cnt[i]
    G = bin_G[i]
    if cn > 0.0:
        G = 0.8 * G + 0.2 * g_sum[i] / wp.max(cn, 1.0)
        bin_G[i] = G
    bf = bin_fail[i]
    if stats[1] > 0.0:
        bf = bf * 0.999
    fc = f_cnt[i]
    if fc > 0.0:
        bf = 0.9 * bf + 0.1 * f_sum[i] / wp.max(fc, 1.0)
    bin_fail[i] = bf
    wp.atomic_max(red, 0, -25.0 * G / gmax)


@wp.kernel
def k_soft(bin_G: wp.array(dtype=float), gmax: float, red: wp.array(dtype=float), e: wp.array(dtype=float),
           bin_fail: wp.array(dtype=float), bin_prev: wp.array(dtype=int), fail: wp.array(dtype=float)):  # fmt: skip
    i = wp.tid()
    v = wp.exp(-25.0 * bin_G[i] / gmax - red[0])
    e[i] = v
    wp.atomic_add(red, 1, v)
    bf = bin_fail[i]
    wp.atomic_add(fail, bin_prev[i], bf)
    wp.atomic_add(red, 3, bf)


@wp.kernel
def k_wavg(e: wp.array(dtype=float), red: wp.array(dtype=float), stats: wp.array(dtype=float), w_avg: wp.array(dtype=float)):
    i = wp.tid()
    soft = e[i] / red[1]
    e[i] = soft
    w = w_avg[i]
    if stats[1] > 0.0:  # an episode ended in this step: masked resets happen (gate = mask.any())
        w = w * 0.999 + 0.001 * soft
        w_avg[i] = w
    wp.atomic_add(red, 2, w)


@wp.kernel
def k_probs(e: wp.array(dtype=float), w_avg: wp.array(dtype=float), fail: wp.array(dtype=float), red: wp.array(dtype=float),
            fail_reset: float, focus_q: wp.array(dtype=float), focus_share: wp.array(dtype=float), nb: int,
            probs: wp.array(dtype=float)):  # fmt: skip
    i = wp.tid()
    p = 0.5 / float(nb) + 0.4 * e[i] + 0.1 * w_avg[i] / red[2]
    if fail_reset > 0.0:
        fs = red[3]
        q = p
        if fs > 0.0:
            q = fail[i] / wp.max(fs, 1.0e-6)
        p = (1.0 - fail_reset) * p + fail_reset * q
    s = focus_share[0]
    p = (1.0 - s) * p + s * focus_q[i]
    probs[i] = wp.max(p, 1.0e-30)


@wp.func
def search(cdf: wp.array(dtype=float), u: float):
    lo = int(0)
    hi = cdf.shape[0] - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] > u:
            hi = mid
        else:
            lo = mid + 1
    return lo


@wp.kernel
def k_reset(mask: wp.array(dtype=int), cdf: wp.array(dtype=float), m: Motion, c: Consts, seed: wp.array(dtype=int), salt: int,
            train: int, use_frames: int, frames_in: wp.array(dtype=int), reset_pos: wp.vec3, reset_rot: wp.vec3, reset_lin: wp.vec3,
            reset_ang: wp.vec3, reset_q: float, offset_half: wp.array(dtype=float),
            qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), ctrl: wp.array2d(dtype=float),
            qacc_ws: wp.array2d(dtype=float), time: wp.array(dtype=float), xi: wp.array2d(dtype=float),
            f: wp.array(dtype=int), ep_step: wp.array(dtype=int), ap: wp.array2d(dtype=float), start_bin: wp.array(dtype=int),
            ep_disc: wp.array(dtype=float), ep_ret: wp.array(dtype=float)):  # fmt: skip
    """Sim.reset_masked: worlds with mask set restart on a reference frame (sampled from the reset distribution, or
    ``frames_in``), randomized in training mode."""
    b = wp.tid()
    if mask[b] == 0:
        return
    st = wp.rand_init(seed[0] * 7919 + salt, b * 128)
    fr = int(0)
    bn = int(0)
    if use_frames != 0:
        fr = frames_in[b]
        bn = m.frame_bin[fr]
    else:
        n = cdf.shape[0]
        bn = search(cdf, wp.randf(st) * cdf[n - 1])
        s0 = m.bin_start[bn]
        e0 = wp.min(s0 + BIN_FRAMES, m.clip_end[m.bin_clip[bn]])
        fr = s0 + int(wp.randf(st) * float(e0 - s0))
    p = m.root_p[fr]
    R = m.root_R[fr]
    v = m.root_v[fr]
    w = m.root_w[fr]
    if train != 0:
        p = p + wp.cw_mul(2.0 * wp.vec3(wp.randf(st), wp.randf(st), wp.randf(st)) - wp.vec3(1.0), reset_pos)
        R = so3_exp(wp.cw_mul(2.0 * wp.vec3(wp.randf(st), wp.randf(st), wp.randf(st)) - wp.vec3(1.0), reset_rot)) @ R
        v = v + wp.cw_mul(2.0 * wp.vec3(wp.randf(st), wp.randf(st), wp.randf(st)) - wp.vec3(1.0), reset_lin)
        w = w + wp.cw_mul(2.0 * wp.vec3(wp.randf(st), wp.randf(st), wp.randf(st)) - wp.vec3(1.0), reset_ang)
    qt = mat_to_quat(R)
    bw = wp.transpose(R) @ w
    for i in range(3):
        qpos[b, i] = p[i]
        qvel[b, i] = v[i]
        qvel[b, 3 + i] = bw[i]
    for i in range(4):
        qpos[b, 3 + i] = qt[i]
    for j in range(29):
        q = m.q[fr, j]
        if train != 0:
            q += (2.0 * wp.randf(st) - 1.0) * reset_q
        q = wp.clamp(q, c.q_lo[j], c.q_hi[j])
        qpos[b, 7 + j] = q
        qvel[b, 6 + j] = m.qd[fr, j]
        ctrl[b, j] = q
        ap[b, j] = 0.0
        if train != 0:
            xi[b, 1 + j] = (2.0 * wp.randf(st) - 1.0) * offset_half[j]
    for j in range(qacc_ws.shape[1]):
        qacc_ws[b, j] = 0.0
    time[b] = 0.0
    f[b] = fr
    ep_step[b] = 0
    start_bin[b] = bn
    ep_disc[b] = 0.0
    ep_ret[b] = 0.0


