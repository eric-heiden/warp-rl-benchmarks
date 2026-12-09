"""Train SAC on the vectorized multi-pendulum, entirely in Warp (one CUDA graph per iteration)."""
import argparse, json, time
import numpy as np
import warp as wp

from warpsac.envs import MultiPendulum
from warpsac.sac import SAC, SACConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--pendulums", type=int, default=1)
    p.add_argument("--batch", type=int, default=8192)
    p.add_argument("--updates", type=int, default=4)
    p.add_argument("--iterations", type=int, default=600)
    p.add_argument("--warmup", type=int, default=10, help="iterations with random actions and no updates")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--precision", choices=["fp32", "tf32", "bf16"], default="tf32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", type=str, default=None)
    args = p.parse_args()
    wp.config.quiet = True
    wp.init()
    env = MultiPendulum(args.envs, args.pendulums, seed=args.seed)
    cfg = SACConfig(num_envs=args.envs, batch_size=args.batch, updates=args.updates, precision=args.precision, seed=args.seed)
    agent = SAC(env, cfg)
    graph = not args.no_graph
    log = []
    t_start = time.perf_counter()
    for it in range(args.warmup):
        agent.run(train=False, random_actions=True, graph=graph)
    wp.synchronize()
    env.read_stats()
    t0 = time.perf_counter()
    t_train = 0.0
    for it in range(1, args.iterations + 1):
        agent.run(train=True, graph=graph)
        if it % args.log_every == 0:
            wp.synchronize()
            t1 = time.perf_counter()
            t_train += t1 - t0
            ret = env.read_stats()
            loss = float(agent.critic_loss.numpy()[0]) / (args.log_every * args.updates)
            agent.critic_loss.zero_()
            alpha = float(np.exp(agent.log_alpha.numpy()[0]))
            steps = it * args.envs
            print(f"iter {it:5d}  env steps {steps:9d}  return {ret:9.2f}  critic loss {loss:8.4f}  alpha {alpha:.4f}  "
                  f"{(t1 - t0) / args.log_every * 1e3:7.2f} ms/iter  ({t_train:6.1f} s)", flush=True)
            log.append({"iteration": it, "env_steps": steps, "return": ret, "critic_loss": loss, "alpha": alpha, "train_time": t_train})
            t0 = time.perf_counter()
    if args.json:
        json.dump({"args": vars(args), "log": log}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
