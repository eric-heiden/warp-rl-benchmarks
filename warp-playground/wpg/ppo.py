"""All-Warp PPO matching RSL-RL 5.4.2 semantics, with every step expressed as capturable GPU work.

Matches rsl_rl.algorithms.PPO for MLP actor/critic with a state-independent ("scalar") Gaussian std:
clipped surrogate + clipped value loss + entropy bonus, GAE, global advantage normalization, one random
permutation per update shared by all epochs, per-network gradient-norm clipping, Adam and the adaptive
KL learning-rate schedule. All scalars (learning rate, KL, Adam step, loss statistics) live on the device,
so a full training iteration (rollout + update) can be replayed as a single CUDA graph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import warp as wp

from wpg.nn import MLP, ParamSet
from wpg.fused import FusedMLP

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
STD_MIN, STD_MAX = 1.0e-6, 1.0e6

# indices into the device-side scalar statistics array
S_LR, S_KL, S_SURR, S_VLOSS, S_ENT, S_STEP, S_NORM_A, S_NORM_C, S_ADV_SUM, S_ADV_SQ, S_EP_RET, S_EP_CNT, S_EP_LEN, S_RNG = range(14)
N_STATS = 16

BLOCK = 256


@dataclass
class PPOConfig:
    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    clip_param: float = 0.2
    gamma: float = 0.99
    lam: float = 0.95
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.005
    learning_rate: float = 1.0e-3
    max_grad_norm: float = 1.0
    use_clipped_value_loss: bool = True
    schedule: str = "adaptive"
    desired_kl: float = 0.01
    init_std: float = 1.0
    actor_hidden: tuple = (128, 128, 128)
    critic_hidden: tuple = (128, 128, 128)
    obs_normalization: bool = False
    norm_eps: float = 1.0e-2
    fused: bool = False  # fused tile-kernel MLP (wpg.fused) instead of cuBLASLt GEMM + elementwise kernels
    tf32: bool = True  # MuJoCo Playground sets torch.set_float32_matmul_precision('high')


# ----------------------------------------------------------------------------------------------
# kernels


@wp.kernel
def k_normalize(x: wp.array2d[float], mean: wp.array[float], std: wp.array[float], eps: float, y: wp.array2d[float]):
    i, j = wp.tid()
    y[i, j] = (x[i, j] - mean[j]) / (std[j] + eps)


@wp.kernel
def k_obs_moments(x: wp.array2d[float], acc: wp.array[float]):
    # acc[0:D] = sum, acc[D:2D] = sum of squares (computed relative to running mean in a second pass)
    i, j = wp.tid()
    wp.atomic_add(acc, j, x[i, j])


@wp.kernel
def k_obs_centered(x: wp.array2d[float], acc: wp.array[float], n: float):
    i, j = wp.tid()
    D = x.shape[1]
    d = x[i, j] - acc[j] / n
    wp.atomic_add(acc, D + j, d * d)


@wp.kernel
def k_obs_norm_update(acc: wp.array[float], n: float, mean: wp.array[float], var: wp.array[float], std: wp.array[float], count: wp.array[float]):
    j = wp.tid()
    D = mean.shape[0]
    mean_x = acc[j] / n
    var_x = acc[D + j] / n
    c = count[0] + n
    rate = n / c
    delta = mean_x - mean[j]
    new_mean = mean[j] + rate * delta
    var[j] = var[j] + rate * (var_x - var[j] + delta * (mean_x - new_mean))
    mean[j] = new_mean
    std[j] = wp.sqrt(var[j])


@wp.kernel
def k_obs_norm_count(count: wp.array[float], n: float):
    count[0] = count[0] + n


@wp.kernel
def k_act(
    mu: wp.array2d[float],
    value: wp.array2d[float],
    std_param: wp.array[float],
    obs: wp.array2d[float],
    stats: wp.array[int],
    seed: int,
    t: int,
    # outputs
    actions: wp.array2d[float],
    buf_obs: wp.array2d[float],
    buf_act: wp.array2d[float],
    buf_mu: wp.array2d[float],
    buf_logp: wp.array[float],
    buf_val: wp.array[float],
):
    i = wp.tid()
    N = mu.shape[0]
    A = mu.shape[1]
    row = t * N + i
    rng = wp.rand_init(seed, stats[0] * N + i)
    lp = float(0.0)
    for j in range(A):
        s = wp.clamp(std_param[j], STD_MIN, STD_MAX)
        a = mu[i, j] + s * wp.randn(rng)
        actions[i, j] = a
        buf_act[row, j] = a
        buf_mu[row, j] = mu[i, j]
        d = a - mu[i, j]
        lp += -d * d / (2.0 * s * s) - wp.log(s) - LOG_SQRT_2PI
    buf_logp[row] = lp
    buf_val[row] = value[i, 0]


@wp.kernel
def k_inc(ctr: wp.array[int]):
    ctr[0] = ctr[0] + 1


@wp.kernel
def k_process_step(
    reward: wp.array[float],
    done: wp.array[int],
    timeout: wp.array[int],
    gamma: float,
    t: int,
    buf_val: wp.array[float],
    buf_rew: wp.array[float],
    buf_done: wp.array[float],
):
    i = wp.tid()
    N = reward.shape[0]
    row = t * N + i
    r = reward[i]
    if timeout[i] != 0:
        r += gamma * buf_val[row]
    buf_rew[row] = r
    buf_done[row] = float(done[i])


@wp.kernel
def k_gae(
    buf_rew: wp.array[float],
    buf_done: wp.array[float],
    buf_val: wp.array[float],
    last_val: wp.array2d[float],
    T: int,
    gamma: float,
    lam: float,
    buf_ret: wp.array[float],
    buf_adv: wp.array[float],
    stats: wp.array[float],
):
    i = wp.tid()
    N = last_val.shape[0]
    adv = float(0.0)
    s = float(0.0)
    for k in range(T):
        t = T - 1 - k
        row = t * N + i
        next_v = float(0.0)
        if t == T - 1:
            next_v = last_val[i, 0]
        else:
            next_v = buf_val[row + N]
        nt = 1.0 - buf_done[row]
        delta = buf_rew[row] + nt * gamma * next_v - buf_val[row]
        adv = delta + nt * gamma * lam * adv
        buf_ret[row] = adv + buf_val[row]
        buf_adv[row] = adv
        s += adv
    wp.atomic_add(stats, S_ADV_SUM, s)


@wp.kernel
def k_adv_var(buf_adv: wp.array[float], stats: wp.array[float], n: float):
    blk, t = wp.tid()
    i = blk * BLOCK + t
    v = float(0.0)
    if i < buf_adv.shape[0]:
        d = buf_adv[i] - stats[S_ADV_SUM] / n
        v = d * d
    s = wp.tile_sum(wp.tile(v))
    if t == 0:
        wp.atomic_add(stats, S_ADV_SQ, s[0])


@wp.kernel
def k_adv_normalize(buf_adv: wp.array[float], stats: wp.array[float], n: float):
    i = wp.tid()
    mean = stats[S_ADV_SUM] / n
    std = wp.sqrt(stats[S_ADV_SQ] / (n - 1.0))
    buf_adv[i] = (buf_adv[i] - mean) / (std + 1.0e-8)


@wp.kernel
def k_perm_keys(keys: wp.array[int], vals: wp.array[int], ctr: wp.array[int], seed: int):
    i = wp.tid()
    rng = wp.rand_init(seed + 7919, ctr[0] * keys.shape[0] + i)
    keys[i] = wp.int32(wp.randi(rng) & 0x7FFFFFFF)
    vals[i] = i


@wp.kernel
def k_gather(
    idx: wp.array[int],
    offset: int,
    norm_mean: wp.array[float],
    norm_std: wp.array[float],
    norm_eps: float,
    use_norm: int,
    buf_obs: wp.array2d[float],
    buf_act: wp.array2d[float],
    buf_mu: wp.array2d[float],
    buf_logp: wp.array[float],
    buf_val: wp.array[float],
    buf_ret: wp.array[float],
    buf_adv: wp.array[float],
    obs: wp.array2d[float],
    act: wp.array2d[float],
    mu: wp.array2d[float],
    logp: wp.array[float],
    val: wp.array[float],
    ret: wp.array[float],
    adv: wp.array[float],
):
    i = wp.tid()
    r = idx[offset + i]
    for k in range(buf_obs.shape[1]):
        x = buf_obs[r, k]
        if use_norm != 0:
            x = (x - norm_mean[k]) / (norm_std[k] + norm_eps)
        obs[i, k] = x
    for j in range(buf_act.shape[1]):
        act[i, j] = buf_act[r, j]
        mu[i, j] = buf_mu[r, j]
    logp[i] = buf_logp[r]
    val[i] = buf_val[r]
    ret[i] = buf_ret[r]
    adv[i] = buf_adv[r]


@wp.kernel
def k_gather_obs(
    idx: wp.array[int], offset: int, src: wp.array2d[float], mean: wp.array[float], std: wp.array[float], eps: float, use_norm: int,
    dst: wp.array2d[float],
):
    i, k = wp.tid()
    x = src[idx[offset + i], k]
    if use_norm != 0:
        x = (x - mean[k]) / (std[k] + eps)
    dst[i, k] = x


@wp.kernel
def k_store_rows(src: wp.array2d[float], t: int, dst: wp.array2d[float]):
    i, k = wp.tid()
    dst[t * src.shape[0] + i, k] = src[i, k]


class Normalizer:
    """RSL-RL EmpiricalNormalization (running mean/var over all samples, eps added to std)."""

    def __init__(self, dim, eps, enabled, device):
        z = lambda *s: wp.zeros(s, dtype=float, device=device)
        self.dim, self.eps, self.enabled, self.device = dim, eps, enabled, device
        self.mean, self.var, self.std, self.count, self.acc = z(dim), z(dim), z(dim), z(1), z(2 * dim)
        self.var.fill_(1.0)
        self.std.fill_(1.0)

    def update(self, x):
        if not self.enabled:
            return
        n = float(x.shape[0])
        wp.launch(k_zero, self.acc.size, [self.acc], device=self.device)
        wp.launch(k_obs_moments, x.shape, [x, self.acc], device=self.device)
        wp.launch(k_obs_centered, x.shape, [x, self.acc, n], device=self.device)
        wp.launch(k_obs_norm_count, 1, [self.count, n], device=self.device)
        wp.launch(k_obs_norm_update, self.dim, [self.acc, n, self.mean, self.var, self.std, self.count], device=self.device)

    def apply(self, x, out):
        if not self.enabled:
            return x
        wp.launch(k_normalize, x.shape, [x, self.mean, self.std, self.eps, out], device=self.device)
        return out


@wp.kernel
def k_loss(
    mu_new: wp.array2d[float],
    v_new: wp.array2d[float],
    std_param: wp.array[float],
    std_old: wp.array[float],
    act: wp.array2d[float],
    mu_old: wp.array2d[float],
    logp_old: wp.array[float],
    val_old: wp.array[float],
    ret: wp.array[float],
    adv: wp.array[float],
    clip: float,
    vcoef: float,
    clipped_value: int,
    inv_n: float,
    dmu: wp.array2d[float],
    dv: wp.array2d[float],
    dstd_acc: wp.array[float],
    stats: wp.array[float],
):
    blk, t = wp.tid()
    i = blk * BLOCK + t
    S = mu_new.shape[0]
    A = mu_new.shape[1]
    surr = float(0.0)
    vloss = float(0.0)
    kl = float(0.0)
    g_lp = float(0.0)
    if i < S:
        lp = float(0.0)
        for j in range(A):
            s = wp.clamp(std_param[j], STD_MIN, STD_MAX)
            so = std_old[j]
            d = act[i, j] - mu_new[i, j]
            lp += -d * d / (2.0 * s * s) - wp.log(s) - LOG_SQRT_2PI
            dm = mu_old[i, j] - mu_new[i, j]
            kl += wp.log(s / so) + (so * so + dm * dm) / (2.0 * s * s) - 0.5
        ratio = wp.exp(lp - logp_old[i])
        a = adv[i]
        s1 = -a * ratio
        s2 = -a * wp.clamp(ratio, 1.0 - clip, 1.0 + clip)
        if s1 >= s2:
            surr = s1
            g_lp = -a * ratio * inv_n
        else:
            surr = s2
        for j in range(A):
            s = wp.clamp(std_param[j], STD_MIN, STD_MAX)
            d = act[i, j] - mu_new[i, j]
            dmu[i, j] = g_lp * d / (s * s)
        v = v_new[i, 0]
        vo = val_old[i]
        R = ret[i]
        e1 = v - R
        if clipped_value != 0:
            dvv = wp.clamp(v - vo, -clip, clip)
            e2 = vo + dvv - R
            if e1 * e1 >= e2 * e2:
                vloss = e1 * e1
                dv[i, 0] = 2.0 * e1 * vcoef * inv_n
            else:
                vloss = e2 * e2
                g = float(0.0)
                if v - vo > -clip and v - vo < clip:
                    g = 2.0 * e2 * vcoef * inv_n
                dv[i, 0] = g
        else:
            vloss = e1 * e1
            dv[i, 0] = 2.0 * e1 * vcoef * inv_n
    ts = wp.tile_sum(wp.tile(surr))
    tv = wp.tile_sum(wp.tile(vloss))
    tk = wp.tile_sum(wp.tile(kl))
    if t == 0:
        wp.atomic_add(stats, S_SURR, ts[0] * inv_n)
        wp.atomic_add(stats, S_VLOSS, tv[0] * inv_n)
        wp.atomic_add(stats, S_KL, tk[0] * inv_n)
    # d loss / d std_j from the surrogate: g_lp * dlogp/dstd_j
    for j in range(A):
        gs = float(0.0)
        if i < S:
            s = wp.clamp(std_param[j], STD_MIN, STD_MAX)
            d = act[i, j] - mu_new[i, j]
            gs = g_lp * (d * d / (s * s * s) - 1.0 / s)
        tg = wp.tile_sum(wp.tile(gs))
        if t == 0:
            wp.atomic_add(dstd_acc, j, tg[0])


@wp.kernel
def k_zero(a: wp.array[float]):
    a[wp.tid()] = 0.0


@wp.kernel
def k_zero_except(a: wp.array[float], unused: int, keep_off: int, keep_n: int):
    # zero all gradients except the std-parameter gradient written earlier in the minibatch step
    i = wp.tid()
    if i >= keep_off and i < keep_off + keep_n:
        return
    a[i] = 0.0


@wp.kernel
def k_lr_and_std_grad(
    stats: wp.array[float],
    dstd_acc: wp.array[float],
    std_param: wp.array[float],
    std_grad: wp.array[float],
    ecoef: float,
    desired_kl: float,
    adaptive: int,
):
    j = wp.tid()
    s_raw = std_param[j]
    s = wp.clamp(s_raw, STD_MIN, STD_MAX)
    g = dstd_acc[j] - ecoef / s
    if s_raw < STD_MIN or s_raw > STD_MAX:
        g = 0.0
    std_grad[j] = g
    if j == 0:
        # entropy of the (state-independent) Gaussian, summed over action dims
        A = std_param.shape[0]
        ent = float(0.0)
        for k in range(A):
            ent += 0.5 + LOG_SQRT_2PI + wp.log(wp.clamp(std_param[k], STD_MIN, STD_MAX))
        stats[S_ENT] = stats[S_ENT] + ent
        if adaptive != 0:
            kl = stats[S_KL]
            lr = stats[S_LR]
            if kl > desired_kl * 2.0:
                lr = wp.max(1.0e-5, lr / 1.5)
            elif kl < desired_kl / 2.0 and kl > 0.0:
                lr = wp.min(1.0e-2, lr * 1.5)
            stats[S_LR] = lr


@wp.kernel
def k_grad_sq(g: wp.array[float], split: int, stats: wp.array[float]):
    blk, t = wp.tid()
    i = blk * BLOCK + t
    a = float(0.0)
    c = float(0.0)
    if i < g.shape[0]:
        v = g[i] * g[i]
        if i < split:
            a = v
        else:
            c = v
    ta = wp.tile_sum(wp.tile(a))
    tc = wp.tile_sum(wp.tile(c))
    if t == 0:
        wp.atomic_add(stats, S_NORM_A, ta[0])
        wp.atomic_add(stats, S_NORM_C, tc[0])


@wp.kernel
def k_adam(
    p: wp.array[float],
    g: wp.array[float],
    m: wp.array[float],
    v: wp.array[float],
    stats: wp.array[float],
    split: int,
    max_norm: float,
    b1: float,
    b2: float,
    eps: float,
):
    i = wp.tid()
    nrm = float(0.0)
    if i < split:
        nrm = wp.sqrt(stats[S_NORM_A])
    else:
        nrm = wp.sqrt(stats[S_NORM_C])
    coef = wp.min(max_norm / (nrm + 1.0e-6), 1.0)
    gi = g[i] * coef
    step = stats[S_STEP] + 1.0
    mi = b1 * m[i] + (1.0 - b1) * gi
    vi = b2 * v[i] + (1.0 - b2) * gi * gi
    m[i] = mi
    v[i] = vi
    bc1 = 1.0 - wp.pow(b1, step)
    bc2 = 1.0 - wp.pow(b2, step)
    denom = wp.sqrt(vi) / wp.sqrt(bc2) + eps
    p[i] = p[i] - stats[S_LR] / bc1 * mi / denom


@wp.kernel
def k_after_step(stats: wp.array[float]):
    stats[S_STEP] = stats[S_STEP] + 1.0
    stats[S_NORM_A] = 0.0
    stats[S_NORM_C] = 0.0
    stats[S_KL] = 0.0


@wp.kernel
def k_begin_iter(stats: wp.array[float]):
    stats[S_SURR] = 0.0
    stats[S_VLOSS] = 0.0
    stats[S_ENT] = 0.0
    stats[S_KL] = 0.0
    stats[S_NORM_A] = 0.0
    stats[S_NORM_C] = 0.0
    stats[S_ADV_SUM] = 0.0
    stats[S_ADV_SQ] = 0.0


@wp.kernel
def k_copy(src: wp.array[float], dst: wp.array[float]):
    i = wp.tid()
    dst[i] = src[i]


def _blocks(n):
    return (n + BLOCK - 1) // BLOCK


class PPO:
    def __init__(self, env, cfg: PPOConfig, seed: int = 0, device="cuda:0"):
        self.env, self.cfg, self.device, self.seed = env, cfg, device, seed
        N, T, O, A = env.num_envs, cfg.num_steps_per_env, env.obs_dim, env.act_dim
        # separate critic observation group (e.g. noise-free "critic" obs in MuJoCo Playground manipulation tasks)
        self.has_cobs = getattr(env, "critic_obs", None) is not None
        Oc = env.critic_obs.shape[1] if self.has_cobs else O
        self.N, self.T, self.O, self.Oc, self.A = N, T, O, Oc, A
        self.TN = T * N
        self.S = self.TN // cfg.num_mini_batches
        rng = np.random.default_rng(seed)

        ps = self.ps = ParamSet(device)
        Net = FusedMLP if cfg.fused else MLP
        ps.begin_group("actor")
        self.actor = Net(ps, [O, *cfg.actor_hidden, A], rng, tf32=cfg.tf32)
        self.std_idx = ps.add((A,), np.full(A, cfg.init_std, np.float32))
        ps.end_group()
        ps.begin_group("critic")
        self.critic = Net(ps, [Oc, *cfg.critic_hidden, 1], rng, tf32=cfg.tf32)
        ps.end_group()
        ps.finalize()
        self.split = ps.groups["actor"][1]
        self.std_off = (ps.p_views[self.std_idx].ptr - ps.p.ptr) // 4

        z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=device)
        self.stats = z(N_STATS)
        self.stats.fill_(0.0)
        st = self.stats.numpy()
        st[S_LR] = cfg.learning_rate
        self.stats.assign(st)
        self.rng_ctr = z(1, dt=int)

        # rollout storage (flattened over (step, env))
        self.buf_obs, self.buf_act, self.buf_mu = z(self.TN, O), z(self.TN, A), z(self.TN, A)
        self.buf_logp, self.buf_val, self.buf_rew, self.buf_done = z(self.TN), z(self.TN), z(self.TN), z(self.TN)
        self.buf_ret, self.buf_adv = z(self.TN), z(self.TN)
        self.buf_cobs = z(self.TN, Oc) if self.has_cobs else self.buf_obs
        self.std_old = z(A)

        # inference buffers
        self.actions = z(N, A)
        self.obs_in, self.cobs_in = z(N, O), z(N, Oc)
        self.act_bufs = self.actor.buffers(N, device)
        self.crit_bufs = self.critic.buffers(N, device)

        # minibatch buffers
        S = self.S
        self.mb = {k: z(S, O) if k == "obs" else z(S, A) if k in ("act", "mu") else z(S) for k in ("obs", "act", "mu", "logp", "val", "ret", "adv")}
        self.mb["cobs"] = z(S, Oc)
        self.mb_act_bufs = self.actor.buffers(S, device)
        self.mb_crit_bufs = self.critic.buffers(S, device)
        self.dmu, self.dv = z(S, A), z(S, 1)
        self.dstd_acc = z(A)

        # permutation
        self.perm_keys, self.perm_vals = z(2 * self.TN, dt=int), z(2 * self.TN, dt=int)

        # observation normalizers: one per model, as in RSL-RL (MLPModel.obs_normalizer)
        self.norm_a = Normalizer(O, cfg.norm_eps, cfg.obs_normalization, device)
        self.norm_c = Normalizer(Oc, cfg.norm_eps, cfg.obs_normalization, device)

    # -- helpers ------------------------------------------------------------------------------

    @property
    def _cobs_src(self):
        return self.env.critic_obs if self.has_cobs else self.env.obs

    # -- training iteration -------------------------------------------------------------------

    def rollout(self):
        cfg, env = self.cfg, self.env
        std = self.ps.p_views[self.std_idx]
        wp.launch(k_copy, self.A, [std, self.std_old], device=self.device)
        for t in range(self.T):
            x = self.norm_a.apply(env.obs, self.obs_in)
            xc = self.norm_c.apply(self._cobs_src, self.cobs_in)
            mu = self.actor.forward(x, self.act_bufs)
            val = self.critic.forward(xc, self.crit_bufs)
            if self.has_cobs:
                wp.launch(k_store_rows, env.critic_obs.shape, [env.critic_obs, t, self.buf_cobs], device=self.device)
            wp.launch(
                k_act, self.N,
                [mu, val, std, env.obs, self.rng_ctr, self.seed, t, self.actions, self.buf_obs, self.buf_act, self.buf_mu, self.buf_logp, self.buf_val],
                device=self.device,
            )
            wp.launch(k_store_rows, env.obs.shape, [env.obs, t, self.buf_obs], device=self.device)
            wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)
            env.step(self.actions)
            wp.launch(k_process_step, self.N, [env.reward, env.done, env.timeout, cfg.gamma, t, self.buf_val, self.buf_rew, self.buf_done], device=self.device)
            self.norm_a.update(env.obs)
            self.norm_c.update(self._cobs_src)

    def compute_returns(self):
        cfg = self.cfg
        xc = self.norm_c.apply(self._cobs_src, self.cobs_in)
        last = self.critic.forward(xc, self.crit_bufs)
        wp.launch(k_gae, self.N, [self.buf_rew, self.buf_done, self.buf_val, last, self.T, cfg.gamma, cfg.lam, self.buf_ret, self.buf_adv, self.stats], device=self.device)
        n = float(self.TN)
        wp.launch_tiled(k_adv_var, dim=[_blocks(self.TN)], inputs=[self.buf_adv, self.stats, n], block_dim=BLOCK, device=self.device)
        wp.launch(k_adv_normalize, self.TN, [self.buf_adv, self.stats, n], device=self.device)

    def update(self):
        cfg, ps = self.cfg, self.ps
        std = ps.p_views[self.std_idx]
        std_grad = ps.g_views[self.std_idx]
        wp.launch(k_perm_keys, self.TN, [self.perm_keys, self.perm_vals, self.rng_ctr, self.seed], device=self.device)
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)
        wp.utils.radix_sort_pairs(self.perm_keys, self.perm_vals, self.TN, end_bit=31)
        S = self.S
        mb = self.mb
        use_norm = 1 if cfg.obs_normalization else 0
        for _epoch in range(cfg.num_learning_epochs):
            for k in range(cfg.num_mini_batches):
                wp.launch(
                    k_gather, S,
                    [self.perm_vals, k * S, self.norm_a.mean, self.norm_a.std, cfg.norm_eps, use_norm,
                     self.buf_obs, self.buf_act, self.buf_mu, self.buf_logp, self.buf_val, self.buf_ret, self.buf_adv,
                     mb["obs"], mb["act"], mb["mu"], mb["logp"], mb["val"], mb["ret"], mb["adv"]],
                    device=self.device,
                )
                wp.launch(k_gather_obs, (S, self.Oc), [self.perm_vals, k * S, self.buf_cobs, self.norm_c.mean, self.norm_c.std, cfg.norm_eps, use_norm, mb["cobs"]], device=self.device)
                mu = self.actor.forward(mb["obs"], self.mb_act_bufs)
                v = self.critic.forward(mb["cobs"], self.mb_crit_bufs)
                wp.launch(k_zero, self.A, [self.dstd_acc], device=self.device)
                ps.g.zero_()  # bias gradients are accumulated atomically in backward()
                wp.launch_tiled(
                    k_loss, dim=[_blocks(S)],
                    inputs=[mu, v, std, self.std_old, mb["act"], mb["mu"], mb["logp"], mb["val"], mb["ret"], mb["adv"],
                            cfg.clip_param, cfg.value_loss_coef, int(cfg.use_clipped_value_loss), 1.0 / S,
                            self.dmu, self.dv, self.dstd_acc, self.stats],
                    block_dim=BLOCK, device=self.device,
                )
                wp.launch(
                    k_lr_and_std_grad, self.A,
                    [self.stats, self.dstd_acc, std, std_grad, cfg.entropy_coef, cfg.desired_kl, int(cfg.schedule == "adaptive" and cfg.desired_kl is not None)],
                    device=self.device,
                )
                self.actor.backward(mb["obs"], self.mb_act_bufs, self.dmu)
                self.critic.backward(mb["cobs"], self.mb_crit_bufs, self.dv)
                wp.launch_tiled(k_grad_sq, dim=[_blocks(ps.g.size)], inputs=[ps.g, self.split, self.stats], block_dim=BLOCK, device=self.device)
                wp.launch(k_adam, ps.p.size, [ps.p, ps.g, ps.m, ps.v, self.stats, self.split, cfg.max_grad_norm, 0.9, 0.999, 1.0e-8], device=self.device)
                wp.launch(k_after_step, 1, [self.stats], device=self.device)

    def iteration(self):
        wp.launch(k_begin_iter, 1, [self.stats], device=self.device)
        self.rollout()
        self.compute_returns()
        self.update()

    def read_stats(self):
        st = self.stats.numpy()
        nu = self.cfg.num_learning_epochs * self.cfg.num_mini_batches
        return {
            "lr": float(st[S_LR]),
            "surrogate": float(st[S_SURR] / nu),
            "value": float(st[S_VLOSS] / nu),
            "entropy": float(st[S_ENT] / nu),
            "std": self.ps.p_views[self.std_idx].numpy().tolist(),
        }
