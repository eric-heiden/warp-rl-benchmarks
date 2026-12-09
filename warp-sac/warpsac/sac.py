"""Soft Actor-Critic for massively parallel environments, entirely in Warp (one CUDA graph per iteration).

The recipe follows FastSAC/FastTD3 (Seo et al., 2025) at a smaller scale: twin Q-networks evaluated as one batched
ensemble, ``Linear -> LayerNorm -> SiLU`` layers, a tanh-squashed Gaussian policy with log-std in [-5, 0],
automatic entropy tuning, AdamW with betas (0.9, 0.95), per-env ring buffers, several updates per environment step
and Polyak-averaged target critics. The critic is the standard clipped double-Q critic (no distributional head).

Every iteration (policy step for all environments, environment step and buffer write, then ``updates`` critic
updates and an actor and temperature update every ``policy_frequency`` critic updates) is a single graph replay.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import warp as wp

from .nets import EnsembleMLP, ParamSet, adamw_step, polyak

LOG_STD_MIN, LOG_STD_MAX = -5.0, 0.0
HALF_LOG_2PI = 0.9189385332046727


@dataclasses.dataclass
class SACConfig:
    num_envs: int = 1024
    buffer_length: int = 1024  # per environment
    batch_size: int = 8192
    updates: int = 4  # critic updates per environment step
    policy_frequency: int = 2  # actor (and temperature) update every this many critic updates
    gamma: float = 0.99
    tau: float = 0.1
    critic_lr: float = 3e-4
    actor_lr: float = 3e-4
    alpha_lr: float = 3e-4
    weight_decay: float = 1e-3
    betas: tuple = (0.9, 0.95)
    alpha_init: float = 0.1
    target_entropy_scale: float = 1.0  # target entropy = -scale * action dim
    critic_hidden: tuple = (768, 384, 192)
    actor_hidden: tuple = (512, 256, 128)
    precision: str = "tf32"  # "fp32", "tf32" (float32 activations, TF32 GEMMs) or "bf16" (mixed precision)
    seed: int = 0


class ReplayBuffer:
    """Per-environment ring buffers ``(N, L, dim)`` with device-side write pointer and size."""

    def __init__(self, N, L, obs_dim, act_dim, device):
        z = lambda *s, dtype=float: wp.zeros(s, dtype=dtype, device=device)  # noqa: E731
        self.N, self.L = N, L
        self.obs, self.next_obs = z(N, L, obs_dim), z(N, L, obs_dim)
        self.act, self.rew = z(N, L, act_dim), z(N, L)
        self.ptr = z(1, dtype=int)
        self.size = z(1, dtype=int)


# ---------------------------------------------------------------------------------------------------------------------
# kernels


@wp.kernel
def _advance(seed: wp.array[int], ptr: wp.array[int], size: wp.array[int], L: int):
    seed[0] = seed[0] + 1
    ptr[0] = (ptr[0] + 1) % L
    size[0] = wp.min(size[0] + 1, L)


@wp.kernel
def _sample_batch(
    seed: wp.array[int],
    salt: int,
    size: wp.array[int],
    obs_buf: wp.array3d[float],
    act_buf: wp.array3d[float],
    rew_buf: wp.array2d[float],
    next_obs_buf: wp.array3d[float],
    obs: wp.array2d[float],
    act: wp.array2d[float],
    rew: wp.array[float],
    next_obs: wp.array2d[float],
):
    b = wp.tid()
    state = wp.rand_init(seed[0] * 977 + salt, b)
    n = wp.randi(state, 0, obs_buf.shape[0])
    t = wp.randi(state, 0, size[0])
    for j in range(obs.shape[1]):
        obs[b, j] = obs_buf[n, t, j]
        next_obs[b, j] = next_obs_buf[n, t, j]
    for j in range(act.shape[1]):
        act[b, j] = act_buf[n, t, j]
    rew[b] = rew_buf[n, t]


@wp.kernel
def _actor_sample(
    raw: wp.array3d[float],  # (1, B, 2A) actor output without bias
    bias: wp.array2d[float],  # (1, 2A)
    seed: wp.array[int],
    salt: int,
    random_actions: int,
    a_out: wp.array2d[float],  # (B, A) tanh-squashed action
    logp: wp.array[float],
    eps_out: wp.array2d[float],
    log_std_out: wp.array2d[float],
):
    b = wp.tid()
    A = a_out.shape[1]
    state = wp.rand_init(seed[0] * 977 + salt, b)
    total = float(0.0)
    for i in range(A):
        if random_actions != 0:
            a_out[b, i] = wp.randf(state, -1.0, 1.0)
            continue
        mean = raw[0, b, i] + bias[0, i]
        r = raw[0, b, A + i] + bias[0, A + i]
        ls = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (wp.tanh(r) + 1.0)
        e = wp.randn(state)
        a = wp.tanh(mean + wp.exp(ls) * e)
        total += -0.5 * e * e - ls - HALF_LOG_2PI - wp.log(1.0 - a * a + 1e-6)
        a_out[b, i] = a
        eps_out[b, i] = e
        log_std_out[b, i] = ls
    logp[b] = total


@wp.kernel
def _cast_2d(src: wp.array2d[float], dst: wp.array2d[Any]):
    i, j = wp.tid()
    dst[i, j] = dst.dtype(src[i, j])


@wp.kernel
def _critic_input(obs: wp.array2d[float], act: wp.array2d[float], X: wp.array3d[Any]):
    # X[e] = [obs, act] for both critics
    b, j = wp.tid()
    do = obs.shape[1]
    v = float(0.0)
    if j < do:
        v = obs[b, j]
    else:
        v = act[b, j - do]
    for e in range(X.shape[0]):
        X[e, b, j] = X.dtype(v)


@wp.kernel
def _critic_target(
    qt: wp.array3d[float],  # (2, B, 1) target critic outputs (without bias)
    bt: wp.array2d[float],  # (2, 1)
    logp_next: wp.array[float],
    rew: wp.array[float],
    log_alpha: wp.array[float],
    gamma: float,
    y: wp.array[float],
):
    b = wp.tid()
    q = wp.min(qt[0, b, 0] + bt[0, 0], qt[1, b, 0] + bt[1, 0])
    y[b] = rew[b] + gamma * (q - wp.exp(log_alpha[0]) * logp_next[b])


@wp.kernel
def _critic_loss_grad(
    q: wp.array3d[float], bq: wp.array2d[float], y: wp.array[float], inv_b: float, dq: wp.array3d[Any], loss: wp.array[float]
):
    e, b = wp.tid()
    d = q[e, b, 0] + bq[e, 0] - y[b]
    dq[e, b, 0] = dq.dtype(2.0 * d * inv_b)
    wp.atomic_add(loss, 0, d * d * inv_b)


@wp.kernel
def _actor_q_grad(q: wp.array3d[float], bq: wp.array2d[float], inv_b: float, dq: wp.array3d[Any]):
    # d(-min(Q1, Q2)) / dQ for the mean actor loss
    b = wp.tid()
    q0 = q[0, b, 0] + bq[0, 0]
    q1 = q[1, b, 0] + bq[1, 0]
    first = q0 <= q1
    dq[0, b, 0] = dq.dtype(wp.where(first, -inv_b, 0.0))
    dq[1, b, 0] = dq.dtype(wp.where(first, 0.0, -inv_b))


@wp.kernel
def _actor_out_grad(
    dX: wp.array3d[float],  # (2, B, obs + act) gradient of -min Q / B w.r.t. the critic inputs
    obs_dim: int,
    a: wp.array2d[float],
    eps: wp.array2d[float],
    log_std: wp.array2d[float],
    raw: wp.array3d[float],
    bias: wp.array2d[float],
    logp: wp.array[float],
    log_alpha: wp.array[float],
    inv_b: float,
    dout: wp.array3d[Any],  # (1, B, 2A)
    logp_sum: wp.array[float],
):
    # loss = mean(alpha * logp - min Q), with a = tanh(mean + std * eps) and the tanh log-prob correction
    b = wp.tid()
    A = a.shape[1]
    c = wp.exp(log_alpha[0]) * inv_b
    for i in range(A):
        dq_da = dX[0, b, obs_dim + i] + dX[1, b, obs_dim + i]
        av = a[b, i]
        one = 1.0 - av * av
        g_x = dq_da * one + c * 2.0 * av * one / (one + 1e-6)
        r = raw[0, b, A + i] + bias[0, A + i]
        th = wp.tanh(r)
        d_ls = g_x * wp.exp(log_std[b, i]) * eps[b, i] - c
        dout[0, b, i] = dout.dtype(g_x)
        dout[0, b, A + i] = dout.dtype(d_ls * 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (1.0 - th * th))
    wp.atomic_add(logp_sum, 0, logp[b])


@wp.kernel
def _alpha_update(
    logp_sum: wp.array[float],
    inv_b: float,
    target_entropy: float,
    lr: float,
    state: wp.array[float],  # [log_alpha, m, v, t]
    log_alpha: wp.array[float],
):
    g = -(logp_sum[0] * inv_b + target_entropy)
    t = state[3] + 1.0
    m = 0.9 * state[1] + 0.1 * g
    v = 0.999 * state[2] + 0.001 * g * g
    la = state[0] - lr * (m / (1.0 - wp.pow(0.9, t))) / (wp.sqrt(v / (1.0 - wp.pow(0.999, t))) + 1e-8)
    state[0] = la
    state[1] = m
    state[2] = v
    state[3] = t
    log_alpha[0] = la
    logp_sum[0] = 0.0


# ---------------------------------------------------------------------------------------------------------------------
# agent


class SAC:
    def __init__(self, env, cfg: SACConfig):
        self.env, self.cfg = env, cfg
        dev = env.device
        self.device = dev
        rng = np.random.default_rng(cfg.seed)
        do, A = env.obs_dim, env.act_dim
        tf32 = cfg.precision == "tf32"
        dtype = wp.bfloat16 if cfg.precision == "bf16" else wp.float32
        lowp = dtype if dtype != wp.float32 else None
        self.dtype = dtype
        self.obs_dim, self.act_dim = do, A
        B, N = cfg.batch_size, env.N
        # networks
        self.actor_ps = ParamSet(dev)
        self.actor = EnsembleMLP(self.actor_ps, 1, [do, *cfg.actor_hidden, 2 * A], rng, tf32, dtype)
        self.actor_ps.finalize(lowp)
        self.critic_ps = ParamSet(dev)
        self.critic = EnsembleMLP(self.critic_ps, 2, [do + A, *cfg.critic_hidden, 1], rng, tf32, dtype)
        self.critic_ps.finalize(lowp)
        self.target_ps = ParamSet(dev)
        self.target = EnsembleMLP(self.target_ps, 2, [do + A, *cfg.critic_hidden, 1], rng, tf32, dtype)
        self.target_ps.finalize(lowp)
        self.target_ps.copy_from(self.critic_ps)
        # buffers
        self.buffer = ReplayBuffer(N, cfg.buffer_length, do, A, dev)
        z = lambda *s, dtype=float: wp.zeros(s, dtype=dtype, device=dev)  # noqa: E731
        self.seed = wp.array([cfg.seed * 7919], dtype=int, device=dev)
        self.actor_rollout = self.actor.buffers(N)
        self.actor_batch = self.actor.buffers(B)
        self.critic_batch = self.critic.buffers(B)
        self.target_batch = self.target.buffers(B)
        self.env_actions = z(N, A)
        self.rollout_scratch = (z(N), z(N, A), z(N, A))  # logp, eps, log_std (unused)
        self.b_obs, self.b_act, self.b_rew, self.b_next = z(B, do), z(B, A), z(B), z(B, do)
        self.a_next, self.logp_next = z(B, A), z(B)
        self.a_pi, self.logp_pi, self.eps_pi, self.ls_pi = z(B, A), z(B), z(B, A), z(B, A)
        self.eps_next, self.ls_next = z(B, A), z(B, A)
        self.X = wp.zeros((2, B, do + A), dtype=dtype, device=dev)
        self.y = z(B)
        self.dq = wp.zeros((2, B, 1), dtype=dtype, device=dev)
        self.dout_actor = wp.zeros((1, B, 2 * A), dtype=dtype, device=dev)
        # actor inputs in the network dtype (mixed precision)
        self.obs_lowp = {
            n: (wp.zeros((n, do), dtype=dtype, device=dev) if dtype != wp.float32 else None) for n in (N, B)
        }
        self.critic_loss = z(1)
        self.logp_sum = z(1)
        self.log_alpha = wp.array([np.log(cfg.alpha_init)], dtype=float, device=dev)
        self.alpha_state = wp.array([np.log(cfg.alpha_init), 0.0, 0.0, 0.0], dtype=float, device=dev)
        self.target_entropy = -cfg.target_entropy_scale * A
        self.graphs = {}

    # -- pieces -------------------------------------------------------------------------------------------------------
    def _actor_input(self, obs):
        """``(1, rows, obs_dim)`` actor input in the network dtype."""
        x = self.obs_lowp.get(obs.shape[0]) if self.dtype != wp.float32 else obs
        if x is not obs:
            wp.launch(_cast_2d, dim=obs.shape, inputs=[obs], outputs=[x], device=self.device)
        return x.reshape((1, obs.shape[0], obs.shape[1]))

    def _policy(self, obs, buf, a_out, logp, eps, ls, salt, random_actions=0):
        out = self.actor.forward(self._actor_input(obs), buf)
        wp.launch(
            _actor_sample,
            dim=obs.shape[0],
            inputs=[out, self.actor.out_bias(), self.seed, salt, random_actions],
            outputs=[a_out, logp, eps, ls],
            device=self.device,
        )
        return out

    def _critic_update(self, salt):
        cfg, dev, B = self.cfg, self.device, self.cfg.batch_size
        buf = self.buffer
        wp.launch(
            _sample_batch,
            dim=B,
            inputs=[self.seed, salt, buf.size, buf.obs, buf.act, buf.rew, buf.next_obs],
            outputs=[self.b_obs, self.b_act, self.b_rew, self.b_next],
            device=dev,
        )
        # target: y = r + gamma * (min target Q(s', a') - alpha * log pi(a'|s'))
        self._policy(self.b_next, self.actor_batch, self.a_next, self.logp_next, self.eps_next, self.ls_next, salt + 1)
        wp.launch(_critic_input, dim=(B, self.obs_dim + self.act_dim), inputs=[self.b_next, self.a_next], outputs=[self.X], device=dev)
        qt = self.target.forward(self.X, self.target_batch)
        wp.launch(
            _critic_target,
            dim=B,
            inputs=[qt, self.target.out_bias(), self.logp_next, self.b_rew, self.log_alpha, cfg.gamma],
            outputs=[self.y],
            device=dev,
        )
        # critic loss sum_k mean (Q_k(s, a) - y)^2
        wp.launch(_critic_input, dim=(B, self.obs_dim + self.act_dim), inputs=[self.b_obs, self.b_act], outputs=[self.X], device=dev)
        q = self.critic.forward(self.X, self.critic_batch)
        wp.launch(
            _critic_loss_grad, dim=(2, B), inputs=[q, self.critic.out_bias(), self.y, 1.0 / B], outputs=[self.dq, self.critic_loss], device=dev
        )
        self.critic_ps.g.zero_()
        self.critic.backward(self.X, self.critic_batch, self.dq, param_grads=True)
        adamw_step(self.critic_ps, cfg.critic_lr, cfg.betas, weight_decay=cfg.weight_decay)
        polyak(self.target_ps, self.critic_ps, cfg.tau)

    def _actor_update(self, salt):
        cfg, dev, B = self.cfg, self.device, self.cfg.batch_size
        raw = self._policy(self.b_obs, self.actor_batch, self.a_pi, self.logp_pi, self.eps_pi, self.ls_pi, salt)
        wp.launch(_critic_input, dim=(B, self.obs_dim + self.act_dim), inputs=[self.b_obs, self.a_pi], outputs=[self.X], device=dev)
        q = self.critic.forward(self.X, self.critic_batch)
        wp.launch(_actor_q_grad, dim=B, inputs=[q, self.critic.out_bias(), 1.0 / B], outputs=[self.dq], device=dev)
        self.critic.backward(self.X, self.critic_batch, self.dq, param_grads=False, input_grad=True)
        wp.launch(
            _actor_out_grad,
            dim=B,
            inputs=[
                self.critic_batch["dX"],
                self.obs_dim,
                self.a_pi,
                self.eps_pi,
                self.ls_pi,
                raw,
                self.actor.out_bias(),
                self.logp_pi,
                self.log_alpha,
                1.0 / B,
            ],
            outputs=[self.dout_actor, self.logp_sum],
            device=dev,
        )
        self.actor_ps.g.zero_()
        x = self.b_obs.reshape((1, B, self.obs_dim)) if self.dtype == wp.float32 else self.obs_lowp[B].reshape((1, B, self.obs_dim))
        self.actor.backward(x, self.actor_batch, self.dout_actor, param_grads=True)
        adamw_step(self.actor_ps, cfg.actor_lr, cfg.betas, weight_decay=cfg.weight_decay)
        wp.launch(
            _alpha_update,
            dim=1,
            inputs=[self.logp_sum, 1.0 / B, self.target_entropy, cfg.alpha_lr, self.alpha_state],
            outputs=[self.log_alpha],
            device=dev,
        )

    def _env_step(self, random_actions):
        s = self.rollout_scratch
        self._policy(self.env.obs, self.actor_rollout, self.env_actions, s[0], s[1], s[2], 0, random_actions)
        self.env.step(self.env_actions, self.seed, self.buffer.ptr, self.buffer)
        wp.launch(_advance, dim=1, inputs=[self.seed, self.buffer.ptr, self.buffer.size, self.buffer.L], device=self.device)

    def iteration(self, train: bool = True, random_actions: bool = False):
        """One iteration: environment step for all the environments, then (if ``train``) the updates."""
        self._env_step(int(random_actions))
        if train:
            for u in range(self.cfg.updates):
                self._critic_update(salt=10 + 4 * u)
                if (u + 1) % self.cfg.policy_frequency == 0:
                    self._actor_update(salt=12 + 4 * u)

    # -- graphs -------------------------------------------------------------------------------------------------------
    def run(self, train: bool = True, random_actions: bool = False, graph: bool = True):
        key = (train, random_actions)
        if not graph or key not in self.graphs:
            # eager the first time: loads the kernels and creates the cuBLASLt plans outside of the capture
            self.iteration(train, random_actions)
            if graph:
                self.graphs[key] = None
            return
        if self.graphs[key] is None:
            with wp.ScopedCapture(device=self.device) as capture:
                self.iteration(train, random_actions)
            self.graphs[key] = capture.graph
        wp.capture_launch(self.graphs[key])
