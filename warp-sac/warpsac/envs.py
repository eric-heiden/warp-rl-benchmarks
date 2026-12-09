"""Vectorized multi-pendulum swing-up (Gym Pendulum-v1 dynamics), stepping and replay-buffer writes in one kernel.

Every environment holds ``k`` independent pendulums (observation ``3k``: cos, sin and angular velocity of each;
action ``k`` torques in ``[-1, 1]``, scaled by the maximum torque 2). The reward is the mean of the pendulum
rewards ``-(angle^2 + 0.1 * velocity^2 + 0.001 * torque^2)``. Episodes are truncated after ``T`` steps (no terminal
states, so targets always bootstrap) and reset with random angles in ``[-pi, pi]`` and velocities in ``[-1, 1]``.
"""

from __future__ import annotations

import math

import warp as wp

MAX_SPEED = 8.0
MAX_TORQUE = 2.0
DT = 0.05
G = 10.0


@wp.func
def angle_normalize(x: float):
    # ((x + pi) mod 2 pi) - pi with a non-negative modulo (like Python's %)
    y = wp.mod(x + wp.pi, 2.0 * wp.pi)
    if y < 0.0:
        y += 2.0 * wp.pi
    return y - wp.pi


@wp.kernel
def reset_kernel(seed: int, th: wp.array2d[float], thdot: wp.array2d[float], t: wp.array[int], obs: wp.array2d[float]):
    n = wp.tid()
    state = wp.rand_init(seed, n)
    for i in range(th.shape[1]):
        a = wp.randf(state, -wp.pi, wp.pi)
        w = wp.randf(state, -1.0, 1.0)
        th[n, i] = a
        thdot[n, i] = w
        obs[n, 3 * i] = wp.cos(a)
        obs[n, 3 * i + 1] = wp.sin(a)
        obs[n, 3 * i + 2] = w
    t[n] = 0


@wp.kernel
def step_kernel(
    th: wp.array2d[float],
    thdot: wp.array2d[float],
    t: wp.array[int],
    obs: wp.array2d[float],  # (N, 3k): current observation, replaced by the next (or reset) observation
    actions: wp.array2d[float],  # (N, k) in [-1, 1]
    seed: wp.array[int],
    horizon: int,
    ptr: wp.array[int],
    obs_buf: wp.array3d[float],  # (N, L, 3k)
    act_buf: wp.array3d[float],  # (N, L, k)
    rew_buf: wp.array2d[float],  # (N, L)
    next_obs_buf: wp.array3d[float],  # (N, L, 3k)
    episode_return: wp.array[float],
    stats: wp.array[float],  # [sum of finished episode returns, number of finished episodes]
):
    n = wp.tid()
    p = ptr[0]
    k = th.shape[1]
    reward = float(0.0)
    for i in range(k):
        u = MAX_TORQUE * wp.clamp(actions[n, i], -1.0, 1.0)
        a = th[n, i]
        w = thdot[n, i]
        an = angle_normalize(a)
        reward -= an * an + 0.1 * w * w + 0.001 * u * u
        w2 = wp.clamp(w + (3.0 * G / 2.0 * wp.sin(a) + 3.0 * u) * DT, -MAX_SPEED, MAX_SPEED)
        a2 = a + w2 * DT
        th[n, i] = a2
        thdot[n, i] = w2
        obs_buf[n, p, 3 * i] = obs[n, 3 * i]
        obs_buf[n, p, 3 * i + 1] = obs[n, 3 * i + 1]
        obs_buf[n, p, 3 * i + 2] = obs[n, 3 * i + 2]
        act_buf[n, p, i] = actions[n, i]
        next_obs_buf[n, p, 3 * i] = wp.cos(a2)
        next_obs_buf[n, p, 3 * i + 1] = wp.sin(a2)
        next_obs_buf[n, p, 3 * i + 2] = w2
    reward = reward / float(k)
    rew_buf[n, p] = reward
    ret = episode_return[n] + reward
    steps = t[n] + 1
    if steps >= horizon:
        wp.atomic_add(stats, 0, ret)
        wp.atomic_add(stats, 1, 1.0)
        ret = 0.0
        steps = 0
        state = wp.rand_init(seed[0] * 1000003 + 17, n)
        for i in range(k):
            th[n, i] = wp.randf(state, -wp.pi, wp.pi)
            thdot[n, i] = wp.randf(state, -1.0, 1.0)
    episode_return[n] = ret
    t[n] = steps
    for i in range(k):
        a = th[n, i]
        obs[n, 3 * i] = wp.cos(a)
        obs[n, 3 * i + 1] = wp.sin(a)
        obs[n, 3 * i + 2] = thdot[n, i]


class MultiPendulum:
    def __init__(self, num_envs: int, pendulums: int = 1, horizon: int = 200, seed: int = 0, device=None):
        self.N, self.k, self.T = num_envs, pendulums, horizon
        self.obs_dim, self.act_dim = 3 * pendulums, pendulums
        self.device = wp.get_device(device)
        z = lambda *s, dtype=float: wp.zeros(s, dtype=dtype, device=self.device)  # noqa: E731
        self.th, self.thdot = z(num_envs, pendulums), z(num_envs, pendulums)
        self.t = z(num_envs, dtype=int)
        self.obs = z(num_envs, self.obs_dim)
        self.episode_return = z(num_envs)
        self.stats = z(2)
        wp.launch(reset_kernel, dim=num_envs, inputs=[seed, self.th, self.thdot, self.t, self.obs], device=self.device)

    def step(self, actions, seed, ptr, buffer):
        wp.launch(
            step_kernel,
            dim=self.N,
            inputs=[self.th, self.thdot, self.t, self.obs, actions, seed, self.T, ptr],
            outputs=[buffer.obs, buffer.act, buffer.rew, buffer.next_obs, self.episode_return, self.stats],
            device=self.device,
        )

    def read_stats(self):
        """Mean return of the episodes finished since the last call (or NaN), resets the accumulators."""
        s = self.stats.numpy()
        self.stats.zero_()
        return float(s[0] / s[1]) if s[1] > 0 else math.nan
