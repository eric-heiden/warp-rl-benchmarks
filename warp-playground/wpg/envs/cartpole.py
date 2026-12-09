"""MuJoCo Playground CartpoleBalance / CartpoleSwingUp written entirely in Warp + MuJoCo Warp.

Semantics follow mujoco_playground/tasks/dm_control_suite/cartpole.py (reaf-sim torch version):
obs = [x, cos(theta), sin(theta), xdot, thetadot]; dense dm_control reward (weight 1/0.01 times dt 0.01);
truncation when data.time > 10 s; masked reset_data + randomized qpos/qvel; a full forward() after resets.
"""
from __future__ import annotations

import math
import importlib.util
import os

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from wpg.compat import capture_if_alloc


def _playground_dir() -> str:
    """MuJoCo Playground's package directory, found without importing it (it imports Linux-only modules)."""
    spec = importlib.util.find_spec("mujoco_playground")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("mujoco_playground is not installed; put ../mujoco_playground on PYTHONPATH")
    return spec.submodule_search_locations[0]


_XML = os.path.join(_playground_dir(), "tasks", "dm_control_suite", "assets", "cartpole.xml")
_GAUSS_SCALE = math.sqrt(-2.0 * math.log(0.1))  # tolerance(value_at_margin=0.1, sigmoid="gaussian")
_QUAD_SCALE = math.sqrt(1.0 - 0.0) + 1.0e-8  # tolerance(value_at_margin=0.0, sigmoid="quadratic")


@wp.func
def tol_gauss(x: float, margin: float):
    if x == 0.0:
        return 1.0
    d = wp.abs(x) / margin
    s = d * _GAUSS_SCALE
    return wp.exp(-0.5 * s * s)


@wp.func
def tol_quad(x: float, margin: float):
    if x == 0.0:
        return 1.0
    s = wp.abs(x) / margin * _QUAD_SCALE
    return wp.where(s < 1.0, 1.0 - s * s, 0.0)


@wp.kernel
def k_set_ctrl(actions: wp.array2d[float], ctrl: wp.array2d[float]):
    i = wp.tid()
    ctrl[i, 0] = actions[i, 0]


@wp.kernel
def k_post_step(
    qpos: wp.array2d[float],
    qvel: wp.array2d[float],
    ctrl: wp.array2d[float],
    time: wp.array[float],
    timeout_s: float,
    reward: wp.array[float],
    done: wp.array[int],
    timeout: wp.array[int],
    reset_mask: wp.array[bool],
    any_done: wp.array[int],
    ep_ret: wp.array[float],
    ep_len: wp.array[float],
    ep_stats: wp.array[float],
):
    i = wp.tid()
    cart = qpos[i, 0]
    pole_cos = wp.cos(qpos[i, 1])
    upright = (pole_cos + 1.0) * 0.5
    centered = (1.0 + tol_gauss(cart, 2.0)) * 0.5
    small_control = (4.0 + tol_quad(ctrl[i, 0], 1.0)) / 5.0
    small_velocity = (1.0 + tol_gauss(qvel[i, 1], 5.0)) * 0.5
    r = upright * centered * small_control * small_velocity * (1.0 / 0.01) * 0.01
    reward[i] = r
    to = time[i] > timeout_s
    done[i] = wp.where(to, 1, 0)
    timeout[i] = wp.where(to, 1, 0)
    reset_mask[i] = to
    er = ep_ret[i] + r
    el = ep_len[i] + 1.0
    if to:
        wp.atomic_add(ep_stats, 0, er)
        wp.atomic_add(ep_stats, 1, 1.0)
        wp.atomic_add(ep_stats, 2, el)
        any_done[0] = 1
        er = 0.0
        el = 0.0
    ep_ret[i] = er
    ep_len[i] = el


@wp.kernel
def k_reset_state(
    reset_mask: wp.array[bool], seed: int, ctr: wp.array[int], swing_up: int, qpos: wp.array2d[float], qvel: wp.array2d[float]
):
    i = wp.tid()
    if not reset_mask[i]:
        return
    rng = wp.rand_init(seed + 1234567, ctr[0] * qpos.shape[0] + i)
    if swing_up != 0:
        qpos[i, 0] = 0.01 * wp.randn(rng)
        qpos[i, 1] = wp.pi + 0.01 * wp.randn(rng)
    else:
        qpos[i, 0] = 0.2 * wp.randf(rng) - 0.1
        qpos[i, 1] = 0.068 * wp.randf(rng) - 0.034
    for k in range(qvel.shape[1]):
        qvel[i, k] = 0.01 * wp.randn(rng)


@wp.kernel
def k_obs(qpos: wp.array2d[float], qvel: wp.array2d[float], obs: wp.array2d[float]):
    i = wp.tid()
    obs[i, 0] = qpos[i, 0]
    obs[i, 1] = wp.cos(qpos[i, 1])
    obs[i, 2] = wp.sin(qpos[i, 1])
    obs[i, 3] = qvel[i, 0]
    obs[i, 4] = qvel[i, 1]


@wp.kernel
def k_clear_flag(f: wp.array[int]):
    f[0] = 0


@wp.kernel
def k_inc(ctr: wp.array[int]):
    ctr[0] = ctr[0] + 1


@wp.kernel
def k_random_time(time: wp.array[float], ep_len: wp.array[float], seed: int, max_len: int, dt: float):
    i = wp.tid()
    rng = wp.rand_init(seed + 99, i)
    k = wp.randi(rng, 0, max_len)
    time[i] = float(k) * dt
    ep_len[i] = float(k)


class CartpoleEnv:
    obs_dim = 5
    act_dim = 1

    def __init__(self, num_envs: int, swing_up: bool = False, seed: int = 0, device="cuda:0", reset_forward: str = "full"):
        self.num_envs, self.swing_up, self.seed, self.device = num_envs, swing_up, seed, device
        # "full": forward() after resets as reaf-sim does (parity); "none": skip it, since cartpole observations only
        # read qpos/qvel and the next mjw.step() recomputes all derived quantities
        assert reset_forward in ("full", "kinematics", "none")
        self.reset_forward = reset_forward
        self.mjm = mujoco.MjModel.from_xml_path(_XML)
        self.m = mjw.put_model(self.mjm)
        self.d = mjw.make_data(self.mjm, nworld=num_envs)
        self.dt = float(self.mjm.opt.timestep)
        self.timeout_s = 10.0
        self.max_episode_length = int(self.timeout_s / self.dt)
        z = lambda *s, dt=float: wp.zeros(s, dtype=dt, device=device)
        self.obs = z(num_envs, self.obs_dim)
        self.reward, self.done, self.timeout = z(num_envs), z(num_envs, dt=int), z(num_envs, dt=int)
        self.reset_mask = wp.zeros(num_envs, dtype=bool, device=device)
        self.any_done = z(1, dt=int)
        self.rng_ctr = z(1, dt=int)
        self.ep_ret, self.ep_len = z(num_envs), z(num_envs)
        self.ep_stats = z(4)  # sum return, count, sum length
        self.reset_all()

    def _do_forward(self):
        if self.reset_forward == "kinematics":
            mjw.kinematics(self.m, self.d)
        else:
            mjw.forward(self.m, self.d)

    def reset_all(self, random_episode_length: bool = True):
        self.reset_mask.fill_(True)
        mjw.reset_data(self.m, self.d, self.reset_mask)
        wp.launch(k_reset_state, self.num_envs, [self.reset_mask, self.seed, self.rng_ctr, int(self.swing_up), self.d.qpos, self.d.qvel], device=self.device)
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)
        mjw.forward(self.m, self.d)
        if random_episode_length:  # rsl_rl OnPolicyRunner.learn(init_at_random_ep_len=True)
            wp.launch(k_random_time, self.num_envs, [self.d.time, self.ep_len, self.seed, self.max_episode_length, self.dt], device=self.device)
        self.ep_len.zero_() if not random_episode_length else None
        wp.launch(k_obs, self.num_envs, [self.d.qpos, self.d.qvel, self.obs], device=self.device)

    def step(self, actions):
        """Capturable: apply actions, step physics, compute reward/termination, auto-reset done worlds."""
        n = self.num_envs
        wp.launch(k_set_ctrl, n, [actions, self.d.ctrl], device=self.device)
        mjw.step(self.m, self.d)
        wp.launch(k_clear_flag, 1, [self.any_done], device=self.device)
        wp.launch(
            k_post_step, n,
            [self.d.qpos, self.d.qvel, self.d.ctrl, self.d.time, self.timeout_s, self.reward, self.done, self.timeout,
             self.reset_mask, self.any_done, self.ep_ret, self.ep_len, self.ep_stats],
            device=self.device,
        )
        mjw.reset_data(self.m, self.d, self.reset_mask)
        wp.launch(k_reset_state, n, [self.reset_mask, self.seed, self.rng_ctr, int(self.swing_up), self.d.qpos, self.d.qvel], device=self.device)
        wp.launch(k_inc, 1, [self.rng_ctr], device=self.device)
        if self.reset_forward != "none":
            capture_if_alloc(self.any_done, on_true=self._do_forward)
        wp.launch(k_obs, n, [self.d.qpos, self.d.qvel, self.obs], device=self.device)
