"""PyTorch version of warpsac (same environment, algorithm, network shapes and hyperparameters).

Modes: eager, ``torch.compile`` (default mode) of the iteration, and either of them with the whole iteration
captured in one CUDA graph (``torch.cuda.graph``, like LeanRL's CudaGraphModule / FastTD3's reduce-overhead mode).
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -5.0, 0.0
MAX_SPEED, MAX_TORQUE, DT, G = 8.0, 2.0, 0.05, 10.0


class MultiPendulum:
    def __init__(self, N, k, horizon=200, seed=0, device="cuda"):
        g = torch.Generator(device=device).manual_seed(seed)
        self.N, self.k, self.T = N, k, horizon
        self.obs_dim, self.act_dim = 3 * k, k
        self.th = (torch.rand(N, k, device=device, generator=g) * 2 - 1) * math.pi
        self.thdot = torch.rand(N, k, device=device, generator=g) * 2 - 1
        self.t = torch.zeros(N, dtype=torch.int32, device=device)
        self.obs = self._obs()
        self.episode_return = torch.zeros(N, device=device)
        self.stats = torch.zeros(2, device=device)

    def _obs(self):
        return torch.stack([torch.cos(self.th), torch.sin(self.th), self.thdot], dim=-1).reshape(self.N, -1)

    def step(self, actions, buffer):
        u = MAX_TORQUE * actions.clamp(-1.0, 1.0)
        an = torch.remainder(self.th + math.pi, 2 * math.pi) - math.pi
        reward = -(an**2 + 0.1 * self.thdot**2 + 0.001 * u**2).mean(-1)
        w2 = (self.thdot + (3.0 * G / 2.0 * torch.sin(self.th) + 3.0 * u) * DT).clamp(-MAX_SPEED, MAX_SPEED)
        a2 = self.th + w2 * DT
        next_obs = torch.stack([torch.cos(a2), torch.sin(a2), w2], dim=-1).reshape(self.N, -1)
        buffer.add(self.obs, actions, reward, next_obs)
        ret = self.episode_return + reward
        steps = self.t + 1
        done = steps >= self.T
        self.stats[0] += torch.where(done, ret, 0.0).sum()
        self.stats[1] += done.float().sum()
        self.episode_return.copy_(torch.where(done, 0.0, ret))
        self.t.copy_(torch.where(done, 0, steps))
        new_th = (torch.rand_like(a2) * 2 - 1) * math.pi
        new_w = torch.rand_like(w2) * 2 - 1
        self.th.copy_(torch.where(done[:, None], new_th, a2))
        self.thdot.copy_(torch.where(done[:, None], new_w, w2))
        self.obs.copy_(self._obs())

    def read_stats(self):
        s = self.stats.cpu()
        self.stats.zero_()
        return (s[0] / s[1]).item() if s[1] > 0 else math.nan


class ReplayBuffer:
    def __init__(self, N, L, do, da, device):
        self.N, self.L = N, L
        self.obs = torch.zeros(N, L, do, device=device)
        self.next_obs = torch.zeros(N, L, do, device=device)
        self.act = torch.zeros(N, L, da, device=device)
        self.rew = torch.zeros(N, L, device=device)
        self.ptr = torch.zeros((), dtype=torch.long, device=device)
        self.size = torch.zeros((), dtype=torch.long, device=device)

    def add(self, obs, act, rew, next_obs):
        idx = self.ptr.view(1, 1, 1)
        self.obs.scatter_(1, idx.expand(self.N, 1, obs.shape[1]), obs[:, None])
        self.next_obs.scatter_(1, idx.expand(self.N, 1, obs.shape[1]), next_obs[:, None])
        self.act.scatter_(1, idx.expand(self.N, 1, act.shape[1]), act[:, None])
        self.rew.scatter_(1, self.ptr.view(1, 1).expand(self.N, 1), rew[:, None])
        self.ptr.copy_((self.ptr + 1) % self.L)
        self.size.copy_(torch.clamp(self.size + 1, max=self.L))

    def sample(self, B):
        n = torch.randint(0, self.N, (B,), device=self.obs.device)
        t = (torch.rand(B, device=self.obs.device) * self.size).long()
        return self.obs[n, t], self.act[n, t], self.rew[n, t], self.next_obs[n, t]


class EnsembleMLP(torch.nn.Module):
    """E MLPs with Linear -> LayerNorm -> SiLU hidden layers (batched over the ensemble with bmm)."""

    def __init__(self, E, sizes):
        super().__init__()
        self.E, self.sizes = E, sizes
        self.W, self.b = torch.nn.ParameterList(), torch.nn.ParameterList()
        self.g, self.be = torch.nn.ParameterList(), torch.nn.ParameterList()
        for l, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
            bound = 1.0 / math.sqrt(i)
            self.W.append(torch.nn.Parameter(torch.empty(E, i, o).uniform_(-bound, bound)))
            self.b.append(torch.nn.Parameter(torch.empty(E, 1, o).uniform_(-bound, bound)))
            if l < len(sizes) - 2:
                self.g.append(torch.nn.Parameter(torch.ones(E, 1, o)))
                self.be.append(torch.nn.Parameter(torch.zeros(E, 1, o)))

    def forward(self, x):  # x: (E, B, in)
        L = len(self.W)
        for l in range(L):
            x = torch.baddbmm(self.b[l], x, self.W[l])
            if l < L - 1:
                x = F.silu(F.layer_norm(x, (x.shape[-1],)) * self.g[l] + self.be[l])
        return x


class SAC:
    def __init__(self, env, N, B=8192, L=1024, updates=4, policy_frequency=2, gamma=0.99, tau=0.1, lr=3e-4,
                 wd=1e-3, alpha_init=0.1, critic_hidden=(768, 384, 192), actor_hidden=(512, 256, 128), seed=0,
                 device="cuda", bf16=False):
        self.bf16 = bf16
        torch.manual_seed(seed)
        self.env, self.B, self.updates, self.pf, self.gamma, self.tau = env, B, updates, policy_frequency, gamma, tau
        do, A = env.obs_dim, env.act_dim
        self.do, self.A = do, A
        self.actor = EnsembleMLP(1, [do, *actor_hidden, 2 * A]).to(device)
        self.critic = EnsembleMLP(2, [do + A, *critic_hidden, 1]).to(device)
        self.target = EnsembleMLP(2, [do + A, *critic_hidden, 1]).to(device)
        self.target.load_state_dict(self.critic.state_dict())
        self.buffer = ReplayBuffer(N, L, do, A, device)
        lr_t = torch.tensor(lr, device=device)
        kw = dict(lr=lr_t, betas=(0.9, 0.95), weight_decay=wd, fused=True, capturable=True)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), **kw)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), **kw)
        self.log_alpha = torch.tensor([math.log(alpha_init)], device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=torch.tensor(lr, device=device), fused=True, capturable=True)
        self.target_entropy = -float(A)
        self.critic_loss_sum = torch.zeros((), device=device)
        self.critic_params = list(self.critic.parameters())
        self.target_params = list(self.target.parameters())

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16)

    def policy(self, obs, random_actions=False):
        with self.autocast():
            out = self.actor(obs[None])[0].float()
        mean, raw = out[:, : self.A], out[:, self.A :]
        log_std = LOG_STD_MIN + 0.5 * (LOG_STD_MAX - LOG_STD_MIN) * (torch.tanh(raw) + 1.0)
        eps = torch.randn_like(mean)
        a = torch.tanh(mean + log_std.exp() * eps)
        logp = (-0.5 * eps**2 - log_std - 0.5 * math.log(2 * math.pi) - torch.log(1 - a**2 + 1e-6)).sum(-1)
        return a, logp

    def critic_update(self):
        obs, act, rew, next_obs = self.buffer.sample(self.B)
        with torch.no_grad():
            a2, logp2 = self.policy(next_obs)
            x2 = torch.cat([next_obs, a2], -1).expand(2, -1, -1)
            with self.autocast():
                qt = self.target(x2)[..., 0].float().min(0).values
            y = rew + self.gamma * (qt - self.log_alpha.exp() * logp2)
        with self.autocast():
            q = self.critic(torch.cat([obs, act], -1).expand(2, -1, -1))[..., 0].float()
        loss = ((q - y) ** 2).mean(-1).sum()
        self.critic_opt.zero_grad(set_to_none=False)
        loss.backward()
        self.critic_opt.step()
        self.critic_loss_sum += loss.detach()
        with torch.no_grad():
            torch._foreach_lerp_(self.target_params, self.critic_params, self.tau)
        return obs

    def actor_update(self, obs):
        a, logp = self.policy(obs)
        with self.autocast():
            q = self.critic(torch.cat([obs, a], -1).expand(2, -1, -1))[..., 0].float().min(0).values
        loss = (self.log_alpha.exp().detach() * logp - q).mean()
        self.actor_opt.zero_grad(set_to_none=False)
        loss.backward()
        self.actor_opt.step()
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy).mean()).sum()
        self.alpha_opt.zero_grad(set_to_none=False)
        alpha_loss.backward()
        self.alpha_opt.step()

    def iteration(self, train=True, random_actions=False):
        with torch.no_grad():
            if random_actions:
                a = torch.rand(self.env.N, self.A, device=self.env.obs.device) * 2 - 1
            else:
                a, _ = self.policy(self.env.obs)
            self.env.step(a, self.buffer)
        if train:
            for u in range(self.updates):
                obs = self.critic_update()
                if (u + 1) % self.pf == 0:
                    self.actor_update(obs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--pendulums", type=int, default=1)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--mode", choices=["eager", "compile", "graph", "compile+graph"], default="compile+graph")
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="tf32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=str, default=None)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = args.precision != "fp32"
    torch.backends.cudnn.allow_tf32 = args.precision != "fp32"
    dev = "cuda"
    env = MultiPendulum(args.envs, args.pendulums, seed=args.seed, device=dev)
    agent = SAC(env, args.envs, B=args.batch, updates=args.updates, seed=args.seed, device=dev, bf16=args.precision == "bf16")
    for _ in range(args.warmup):
        agent.iteration(train=False, random_actions=True)
    torch.cuda.synchronize()
    env.read_stats()
    step = agent.iteration
    if "compile" in args.mode:
        step = torch.compile(agent.iteration)
    t_compile = time.perf_counter()
    if "graph" in args.mode:
        # warm up on a side stream (optimizer state, compilation), then capture one iteration
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        run = graph.replay
        warm = 4
    else:
        run = step
        warm = 0
        if "compile" in args.mode:
            for _ in range(3):
                run()
            warm = 3
    torch.cuda.synchronize()
    t_compile = time.perf_counter() - t_compile
    log = []
    t_train = 0.0
    t0 = time.perf_counter()
    for it in range(1 + warm, args.iterations + 1):
        run()
        if it % args.log_every == 0:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            t_train += t1 - t0
            ret = env.read_stats()
            n = args.log_every if it > args.log_every else args.log_every - warm
            loss = (agent.critic_loss_sum / (n * args.updates)).item()
            agent.critic_loss_sum.zero_()
            alpha = agent.log_alpha.exp().item()
            print(f"iter {it:5d}  env steps {it * args.envs:9d}  return {ret:9.2f}  critic loss {loss:8.4f}  alpha {alpha:.4f}  "
                  f"{(t1 - t0) / n * 1e3:7.2f} ms/iter  ({t_train:6.1f} s)", flush=True)
            log.append({"iteration": it, "env_steps": it * args.envs, "return": ret, "critic_loss": loss, "alpha": alpha, "train_time": t_train})
            t0 = time.perf_counter()
    print(f"setup (compile/capture) {t_compile:.1f} s")
    if args.json:
        json.dump({"args": vars(args), "setup_time": t_compile, "log": log}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
