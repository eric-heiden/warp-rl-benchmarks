"""Replay-buffer sampling kernels (XMimic buffer.py / fast.py): world-model windows with the left-right mirror, policy
start points with their observation histories, and the critic's inputs and GAE targets. The buffer's fill level and
write head live on the device; nothing synchronizes with the host."""

from __future__ import annotations

import warp as wp

from ._kin_gen import fk_critic
from .data import Consts, Motion
from .mdp import flat71_to_76, obs_value, put_state, rn_apply, s_p, s_R, s_v, s_w, xi_norm

wp.set_module_options({"enable_backward": False})


@wp.func
def buf_row(ptr: int, size: int, T: int, age: int):
    return ((ptr - size + age) % T + T) % T


@wp.func
def uniform_int(u: float, n: int):
    """An integer uniform in [0, n) from a uniform float u. (The random state is advanced by the caller: a Warp function
    receives a copy of the state, so drawing inside it would hand the caller's next draw the same number.)"""
    return wp.min(int(u * float(n)), n - 1)


@wp.func
def mirror_state(S: wp.array2d(dtype=float), b: int, c: Consts):
    """Sagittal mirror M = diag(1, -1, 1): p M, M R M, v M, -(w M), joints swapped left/right with roll/yaw negated."""
    p = s_p(S, b)
    R = s_R(S, b)
    v = s_v(S, b)
    w = s_w(S, b)
    M = wp.vec3(1.0, -1.0, 1.0)
    Rm = wp.mat33(0.0)
    for i in range(3):
        for j in range(3):
            Rm[i, j] = R[i, j] * M[i] * M[j]
    q = wp.vector(dtype=float, length=29)
    qd = wp.vector(dtype=float, length=29)
    for j in range(29):
        q[j] = S[b, 18 + c.mirror_perm[j]] * c.mirror_sign[j]
        qd[j] = S[b, 47 + c.mirror_perm[j]] * c.mirror_sign[j]
    put_state(S, b, wp.cw_mul(p, M), Rm, wp.cw_mul(v, M), -wp.cw_mul(w, M))
    for j in range(29):
        S[b, 18 + j] = q[j]
        S[b, 47 + j] = qd[j]


@wp.func
def quat_to_mat_row(src: wp.array3d(dtype=float), row: int, env: int):
    qw = src[row, env, 3]
    qx = src[row, env, 4]
    qy = src[row, env, 5]
    qz = src[row, env, 6]
    n = wp.max(wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0e-12)
    w = qw / n
    x = qx / n
    y = qy / n
    z = qz / n
    return wp.mat33(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
                    2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                    2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y))  # fmt: skip


@wp.func
def flat71_to_76_buf(src: wp.array3d(dtype=float), row: int, env: int, S: wp.array2d(dtype=float), b: int):
    R = quat_to_mat_row(src, row, env)
    put_state(S, b, wp.vec3(src[row, env, 0], src[row, env, 1], src[row, env, 2]), R,
              wp.vec3(src[row, env, 7], src[row, env, 8], src[row, env, 9]),
              wp.vec3(src[row, env, 10], src[row, env, 11], src[row, env, 12]))  # fmt: skip
    for j in range(29):
        S[b, 18 + j] = src[row, env, 13 + j]
        S[b, 47 + j] = src[row, env, 42 + j]


@wp.kernel
def k_wm_windows(seed: wp.array(dtype=int), salt: int, ptr: wp.array(dtype=int), size: wp.array(dtype=int), T: int, N: int,
                 n_mirror: int, b_s: wp.array3d(dtype=float), b_s1: wp.array3d(dtype=float), b_a: wp.array3d(dtype=float),
                 b_xi: wp.array3d(dtype=float), b_cut: wp.array2d(dtype=int), c: Consts,
                 S0: wp.array2d(dtype=float), Tg: wp.array3d(dtype=float), A: wp.array3d(dtype=float),
                 XI: wp.array3d(dtype=float), mask: wp.array2d(dtype=float)):  # fmt: skip
    """B windows of k consecutive steps: start state S0 (B, 76), targets Tg (k, B, 76), actions A (k, B, 29), sim context
    XI (k, B, 33) and the loss mask (k, B); the first n_mirror windows are mirrored."""
    b, j = wp.tid()
    k = Tg.shape[0]
    st = wp.rand_init(seed[0] * 7919 + salt, b)
    t0 = uniform_int(wp.randf(st), size[0] - k + 1)
    env = uniform_int(wp.randf(st), N)
    row = buf_row(ptr[0], size[0], T, t0 + j)
    mirror = b < n_mirror
    if j == 0:
        flat71_to_76_buf(b_s, row, env, S0, b)
        if mirror:
            mirror_state(S0, b, c)
    flat71_to_76_buf(b_s1, row, env, Tg[j], b)
    if mirror:
        mirror_state(Tg[j], b, c)
    for q in range(29):
        if mirror:
            A[j, b, q] = b_a[row, env, c.mirror_perm[q]] * c.mirror_sign[q]
        else:
            A[j, b, q] = b_a[row, env, q]
    for q in range(33):
        XI[j, b, q] = b_xi[row, env, q]
    if mirror:
        for q in range(29):
            XI[j, b, 1 + q] = b_xi[row, env, 1 + c.mirror_perm[q]] * c.mirror_sign[q]
        XI[j, b, 31] = -b_xi[row, env, 31]
    m = float(1.0)
    for i in range(j):
        if b_cut[buf_row(ptr[0], size[0], T, t0 + i), env] != 0:
            m = 0.0
    mask[j, b] = m


@wp.kernel
def k_pi_candidates(seed: wp.array(dtype=int), salt: int, ptr: wp.array(dtype=int), size: wp.array(dtype=int), T: int, N: int,
                    H: int, b_f: wp.array2d(dtype=int), m: Motion, age: wp.array(dtype=int), env: wp.array(dtype=int),
                    ok: wp.array(dtype=int)):  # fmt: skip
    """2B candidate imagination starts; ok when their H reference frames stay inside the clip."""
    i = wp.tid()
    st = wp.rand_init(seed[0] * 7919 + salt, i)
    a = uniform_int(wp.randf(st), size[0])
    e = uniform_int(wp.randf(st), N)
    f = b_f[buf_row(ptr[0], size[0], T, a), e]
    age[i] = a
    env[i] = e
    ok[i] = int(f + H <= m.clip_end[m.clip_id[f]])


@wp.kernel
def k_pi_select(age: wp.array(dtype=int), env: wp.array(dtype=int), ok: wp.array(dtype=int), scan: wp.array(dtype=int), B: int,
                sel_age: wp.array(dtype=int), sel_env: wp.array(dtype=int)):  # fmt: skip
    """Stable partition (valid candidates first, then the others) and the first B of it."""
    i = wp.tid()
    n = ok.shape[0]
    n_ok = scan[n - 1] + ok[n - 1]
    pos = int(0)
    if ok[i] != 0:
        pos = scan[i]
    else:
        pos = n_ok + i - scan[i]
    if pos < B:
        sel_age[pos] = age[i]
        sel_env[pos] = env[i]


@wp.kernel
def k_pi_start(sel_age: wp.array(dtype=int), sel_env: wp.array(dtype=int), ptr: wp.array(dtype=int), size: wp.array(dtype=int),
               T: int, hist: int, b_s: wp.array3d(dtype=float), b_ap: wp.array3d(dtype=float), b_xi: wp.array3d(dtype=float),
               b_f: wp.array2d(dtype=int), b_ep: wp.array2d(dtype=int), c: Consts,
               S0: wp.array2d(dtype=float), A0: wp.array2d(dtype=float), XI: wp.array2d(dtype=float),
               XIN: wp.array2d(dtype=float), f0: wp.array(dtype=int), HS: wp.array2d(dtype=float),
               HA: wp.array2d(dtype=float), HX: wp.array2d(dtype=float), HF: wp.array(dtype=int)):  # fmt: skip
    """Start states, previous actions, sim context and frames; the rows of the observation history (oldest first, within
    the start's episode and the buffer)."""
    b, h = wp.tid()
    B = S0.shape[0]
    a = sel_age[b]
    e = sel_env[b]
    row = buf_row(ptr[0], size[0], T, a)
    if h == 0:
        flat71_to_76_buf(b_s, row, e, S0, b)
        for j in range(29):
            A0[b, j] = b_ap[row, e, j]
        for j in range(33):
            XI[b, j] = b_xi[row, e, j]
            XIN[b, j] = xi_norm(XI, b, j, c)
        f0[b] = b_f[row, e]
    back = wp.min(wp.min(hist - 1 - h, b_ep[row, e]), a)
    hrow = buf_row(ptr[0], size[0], T, a - back)
    o = h * B + b
    flat71_to_76_buf(b_s, hrow, e, HS, o)
    for j in range(29):
        HA[o, j] = b_ap[hrow, e, j]
    for j in range(33):
        HX[o, j] = b_xi[hrow, e, j]
    HF[o] = b_f[hrow, e]


@wp.kernel
def k_hist_obs(HS: wp.array2d(dtype=float), HA: wp.array2d(dtype=float), HX: wp.array2d(dtype=float), HF: wp.array(dtype=int),
               m: Motion, c: Consts, obs_st: wp.array(dtype=float), seed: wp.array(dtype=int), salt: int,
               ON: wp.array2d(dtype=float)):  # fmt: skip
    """Noisy, normalized observations of the history rows (rows h * B + b of ON = ON[0..hist-1] flattened)."""
    r, d = wp.tid()
    v = obs_value(HS, r, HA, r, HX, r, m.root_R[HF[r]], c, d)
    st = wp.rand_init(seed[0] * 7919 + salt, r * 99 + d)
    v += (2.0 * wp.randf(st) - 1.0) * c.obs_noise[d]
    ON[r, d] = rn_apply(obs_st, 99, d, v, 1.0e-2)


@wp.kernel
def k_ref_skip(G: wp.array2d(dtype=float), c: Consts, GR: wp.array2d(dtype=float)):
    """The reference-skip term of the policy, (q_ref(f+1) - q0) / alpha, for every imagined step."""
    r, j = wp.tid()
    GR[r, j] = (G[r, 15 + j] - c.default_q[j]) / c.alpha[j]


@wp.kernel
def k_critic_rows(S: wp.array2d(dtype=float), f0: wp.array(dtype=int), B: int, XIN: wp.array2d(dtype=float), m: Motion,
                  c: Consts, out: wp.array2d(dtype=float)):  # fmt: skip
    """Critic state features of every imagined row t * B + b (frame f0 + t) into out[:, 0:184]."""
    r = wp.tid()
    t = r // B
    b = r - t * B
    fk_critic(S, r, m, c, f0[b] + t, XIN, b, out, r)


@wp.kernel
def k_critic_goal(G: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    r, j = wp.tid()
    out[r, 184 + j] = G[r, j]


@wp.kernel
def k_gae(V: wp.array2d(dtype=float), r: wp.array2d(dtype=float), d: wp.array2d(dtype=float), gamma: float, lam: float,
          Y: wp.array(dtype=float)):  # fmt: skip
    """GAE(lambda) targets over the imagined steps (V rows t * B + b, t = 0..H); Y row t * B + b."""
    b = wp.tid()
    H = r.shape[0]
    B = r.shape[1]
    R = V[H * B + b, 0]
    for k in range(H):
        t = H - 1 - k
        R = r[t, b] + gamma * (1.0 - d[t, b]) * ((1.0 - lam) * V[(t + 1) * B + b, 0] + lam * R)
        Y[t * B + b] = R


@wp.kernel
def k_rand_keys(seed: wp.array(dtype=int), salt: int, keys: wp.array(dtype=float), vals: wp.array(dtype=int)):
    i = wp.tid()
    st = wp.rand_init(seed[0] * 7919 + salt, i)
    keys[i] = wp.randf(st)
    vals[i] = i


@wp.kernel
def k_gather_rows(X: wp.array2d(dtype=wp.vec4), idx: wp.array(dtype=int), off: int, Y: wp.array(dtype=float),
                  Xo: wp.array2d(dtype=wp.vec4), Yo: wp.array(dtype=float)):  # fmt: skip
    """Minibatch rows (bf16 rows viewed as 16-byte vectors) and their targets."""
    i, j = wp.tid()
    r = idx[off + i]
    Xo[i, j] = X[r, j]
    if j == 0:
        Yo[i] = Y[r]


@wp.kernel
def k_mse_grad(V: wp.array2d(dtype=float), Y: wp.array(dtype=float), inv_n: float, dV: wp.array2d(dtype=float),
               loss: wp.array(dtype=float)):  # fmt: skip
    i = wp.tid()
    e = V[i, 0] - Y[i]
    dV[i, 0] = 2.0 * e * inv_n
    wp.atomic_add(loss, 0, e * e * inv_n)
