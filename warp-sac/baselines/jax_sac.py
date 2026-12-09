"""JAX version of warpsac (same environment, algorithm, network shapes and hyperparameters).

The whole iteration (policy, environment step, buffer write, all updates) is one jitted function with the state
donated, so XLA compiles and fuses it into one executable per iteration.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import time

import jax
import jax.numpy as jnp
import optax

LOG_STD_MIN, LOG_STD_MAX = -5.0, 0.0
MAX_SPEED, MAX_TORQUE, DT, G = 8.0, 2.0, 0.05, 10.0


def init_ensemble(key, E, sizes):
    params = []
    L = len(sizes) - 1
    for l, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k1, k2 = jax.random.split(key, 3)
        bound = 1.0 / math.sqrt(i)
        p = {
            "W": jax.random.uniform(k1, (E, i, o), minval=-bound, maxval=bound),
            "b": jax.random.uniform(k2, (E, 1, o), minval=-bound, maxval=bound),
        }
        if l < L - 1:
            p["g"] = jnp.ones((E, 1, o))
            p["be"] = jnp.zeros((E, 1, o))
        params.append(p)
    return params


COMPUTE_DTYPE = jnp.float32  # matmul operand dtype (bfloat16 for mixed precision)


def mlp(params, x):  # x: (E, B, in)
    L = len(params)
    for l, p in enumerate(params):
        x = jnp.einsum(
            "ebi,eio->ebo", x.astype(COMPUTE_DTYPE), p["W"].astype(COMPUTE_DTYPE), preferred_element_type=jnp.float32
        ) + p["b"]
        if l < L - 1:
            mu = x.mean(-1, keepdims=True)
            var = ((x - mu) ** 2).mean(-1, keepdims=True)
            x = jax.nn.silu((x - mu) * jax.lax.rsqrt(var + 1e-5) * p["g"] + p["be"]).astype(COMPUTE_DTYPE)
    return x


def policy(actor, obs, key, A):
    out = mlp(actor, obs[None])[0]
    mean, raw = out[:, :A], out[:, A:]
    log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (jnp.tanh(raw) + 1.0)
    eps = jax.random.normal(key, mean.shape)
    a = jnp.tanh(mean + jnp.exp(log_std) * eps)
    logp = (-0.5 * eps**2 - log_std - 0.5 * math.log(2 * math.pi) - jnp.log(1 - a**2 + 1e-6)).sum(-1)
    return a, logp


def make(N, k, B=8192, L=1024, updates=4, policy_frequency=2, gamma=0.99, tau=0.1, lr=3e-4, wd=1e-3,
         alpha_init=0.1, critic_hidden=(768, 384, 192), actor_hidden=(512, 256, 128), T=200, seed=0):
    do, A = 3 * k, k
    opt = optax.adamw(lr, b1=0.9, b2=0.95, weight_decay=wd)
    alpha_opt = optax.adam(lr)
    target_entropy = -float(A)

    def env_obs(th, thdot):
        return jnp.stack([jnp.cos(th), jnp.sin(th), thdot], -1).reshape(N, -1)

    def init(key):
        key, k1, k2, k3, k4 = jax.random.split(key, 5)
        th = jax.random.uniform(k1, (N, k), minval=-math.pi, maxval=math.pi)
        thdot = jax.random.uniform(k2, (N, k), minval=-1.0, maxval=1.0)
        actor = init_ensemble(k3, 1, [do, *actor_hidden, 2 * A])
        critic = init_ensemble(k4, 2, [do + A, *critic_hidden, 1])
        log_alpha = jnp.array(math.log(alpha_init))
        return {
            "key": key,
            "env": {"th": th, "thdot": thdot, "t": jnp.zeros(N, jnp.int32), "obs": env_obs(th, thdot),
                    "ret": jnp.zeros(N), "stats": jnp.zeros(2)},
            "buf": {"obs": jnp.zeros((N, L, do)), "act": jnp.zeros((N, L, A)), "rew": jnp.zeros((N, L)),
                    "next_obs": jnp.zeros((N, L, do)), "ptr": jnp.array(0, jnp.int32), "size": jnp.array(0, jnp.int32)},
            "actor": actor, "critic": critic, "target": jax.tree.map(jnp.copy, critic),
            "actor_opt": opt.init(actor), "critic_opt": opt.init(critic),
            "log_alpha": log_alpha, "alpha_opt": alpha_opt.init(log_alpha),
            "critic_loss": jnp.array(0.0),
        }

    def env_step(s, actions, key):
        e, buf = s["env"], s["buf"]
        th, thdot = e["th"], e["thdot"]
        u = MAX_TORQUE * jnp.clip(actions, -1.0, 1.0)
        an = jnp.mod(th + math.pi, 2 * math.pi) - math.pi
        reward = -(an**2 + 0.1 * thdot**2 + 0.001 * u**2).mean(-1)
        w2 = jnp.clip(thdot + (3.0 * G / 2.0 * jnp.sin(th) + 3.0 * u) * DT, -MAX_SPEED, MAX_SPEED)
        a2 = th + w2 * DT
        next_obs = env_obs(a2, w2)
        p = buf["ptr"]
        buf = {
            "obs": buf["obs"].at[:, p].set(e["obs"]), "act": buf["act"].at[:, p].set(actions),
            "rew": buf["rew"].at[:, p].set(reward), "next_obs": buf["next_obs"].at[:, p].set(next_obs),
            "ptr": (p + 1) % L, "size": jnp.minimum(buf["size"] + 1, L),
        }
        ret = e["ret"] + reward
        steps = e["t"] + 1
        done = steps >= T
        stats = e["stats"] + jnp.array([jnp.where(done, ret, 0.0).sum(), done.sum()])
        k1, k2 = jax.random.split(key)
        new_th = jax.random.uniform(k1, a2.shape, minval=-math.pi, maxval=math.pi)
        new_w = jax.random.uniform(k2, w2.shape, minval=-1.0, maxval=1.0)
        th = jnp.where(done[:, None], new_th, a2)
        thdot = jnp.where(done[:, None], new_w, w2)
        env = {"th": th, "thdot": thdot, "t": jnp.where(done, 0, steps), "obs": env_obs(th, thdot),
               "ret": jnp.where(done, 0.0, ret), "stats": stats}
        return {**s, "env": env, "buf": buf}

    def sample(buf, key):
        k1, k2 = jax.random.split(key)
        n = jax.random.randint(k1, (B,), 0, N)
        t = jax.random.randint(k2, (B,), 0, buf["size"])
        return buf["obs"][n, t], buf["act"][n, t], buf["rew"][n, t], buf["next_obs"][n, t]

    def critic_update(s, key):
        k1, k2 = jax.random.split(key)
        obs, act, rew, next_obs = sample(s["buf"], k1)
        a2, logp2 = policy(s["actor"], next_obs, k2, A)
        x2 = jnp.broadcast_to(jnp.concatenate([next_obs, a2], -1), (2, B, do + A))
        qt = mlp(s["target"], x2)[..., 0].min(0)
        y = jax.lax.stop_gradient(rew + gamma * (qt - jnp.exp(s["log_alpha"]) * logp2))
        x = jnp.broadcast_to(jnp.concatenate([obs, act], -1), (2, B, do + A))

        def loss_fn(critic):
            q = mlp(critic, x)[..., 0]
            return ((q - y) ** 2).mean(-1).sum()

        loss, grads = jax.value_and_grad(loss_fn)(s["critic"])
        updates_, critic_opt = opt.update(grads, s["critic_opt"], s["critic"])
        critic = optax.apply_updates(s["critic"], updates_)
        target = jax.tree.map(lambda t_, c: (1 - tau) * t_ + tau * c, s["target"], critic)
        return {**s, "critic": critic, "critic_opt": critic_opt, "target": target,
                "critic_loss": s["critic_loss"] + loss}, obs

    def actor_update(s, obs, key):
        alpha = jnp.exp(s["log_alpha"])

        def loss_fn(actor):
            a, logp = policy(actor, obs, key, A)
            q = mlp(s["critic"], jnp.broadcast_to(jnp.concatenate([obs, a], -1), (2, B, do + A)))[..., 0].min(0)
            return (alpha * logp - q).mean(), logp

        (loss, logp), grads = jax.value_and_grad(loss_fn, has_aux=True)(s["actor"])
        updates_, actor_opt = opt.update(grads, s["actor_opt"], s["actor"])
        actor = optax.apply_updates(s["actor"], updates_)
        alpha_grad = -(jax.lax.stop_gradient(logp) + target_entropy).mean()
        a_up, alpha_opt_state = alpha_opt.update(alpha_grad, s["alpha_opt"], s["log_alpha"])
        log_alpha = optax.apply_updates(s["log_alpha"], a_up)
        return {**s, "actor": actor, "actor_opt": actor_opt, "log_alpha": log_alpha, "alpha_opt": alpha_opt_state}

    @functools.partial(jax.jit, static_argnames=("train", "random_actions"), donate_argnums=0)
    def iteration(s, train=True, random_actions=False):
        key, k_act, k_env, *k_up = jax.random.split(s["key"], 3 + 2 * updates)
        s = {**s, "key": key}
        if random_actions:
            a = jax.random.uniform(k_act, (N, A), minval=-1.0, maxval=1.0)
        else:
            a, _ = policy(s["actor"], s["env"]["obs"], k_act, A)
        s = env_step(s, a, k_env)
        if train:
            for u in range(updates):
                s, obs = critic_update(s, k_up[2 * u])
                if (u + 1) % policy_frequency == 0:
                    s = actor_update(s, obs, k_up[2 * u + 1])
        return s

    return init, iteration


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--pendulums", type=int, default=1)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="tf32")
    p.add_argument("--horizon", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=str, default=None)
    args = p.parse_args()
    global COMPUTE_DTYPE
    jax.config.update("jax_default_matmul_precision", "highest" if args.precision == "fp32" else "tensorfloat32")
    if args.precision == "bf16":
        COMPUTE_DTYPE = jnp.bfloat16
    init, iteration = make(args.envs, args.pendulums, B=args.batch, updates=args.updates, T=args.horizon, seed=args.seed)
    s = init(jax.random.PRNGKey(args.seed))
    for _ in range(args.warmup):
        s = iteration(s, train=False, random_actions=True)
    jax.block_until_ready(s)
    s = {**s, "env": {**s["env"], "stats": jnp.zeros(2)}}
    t_setup = time.perf_counter()
    s = iteration(s, train=True)  # compile
    jax.block_until_ready(s)
    t_setup = time.perf_counter() - t_setup
    log, t_train = [], 0.0
    t0 = time.perf_counter()
    for it in range(2, args.iterations + 1):
        s = iteration(s, train=True)
        if it % args.log_every == 0:
            jax.block_until_ready(s)
            t1 = time.perf_counter()
            t_train += t1 - t0
            st = s["env"]["stats"]
            ret = float(st[0] / st[1]) if float(st[1]) > 0 else math.nan
            n = args.log_every if it > args.log_every else args.log_every - 1
            loss = float(s["critic_loss"]) / (n * args.updates)
            alpha = float(jnp.exp(s["log_alpha"]))
            s = {**s, "critic_loss": jnp.array(0.0), "env": {**s["env"], "stats": jnp.zeros(2)}}
            print(f"iter {it:5d}  env steps {it * args.envs:9d}  return {ret:9.2f}  critic loss {loss:8.4f}  alpha {alpha:.4f}  "
                  f"{(t1 - t0) / n * 1e3:7.2f} ms/iter  ({t_train:6.1f} s)", flush=True)
            log.append({"iteration": it, "env_steps": it * args.envs, "return": ret, "critic_loss": loss, "alpha": alpha, "train_time": t_train})
            t0 = time.perf_counter()
    print(f"setup (jit compile) {t_setup:.1f} s")
    if args.json:
        json.dump({"args": vars(args), "setup_time": t_setup, "log": log}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
