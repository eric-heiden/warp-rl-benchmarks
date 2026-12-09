"""Train MuJoCo Playground tasks with all-Warp PPO; one CUDA graph per training iteration."""
from __future__ import annotations

import argparse
import os
import json
import time

import warp as wp

from wpg import compat
from wpg.ppo import PPO, PPOConfig


def make(env_name: str, num_envs: int, seed: int, reset_forward: str = "full"):
    if env_name in ("CartpoleBalance", "CartpoleSwingUp"):
        from wpg.envs.cartpole import CartpoleEnv

        env = CartpoleEnv(num_envs, swing_up=env_name == "CartpoleSwingUp", seed=seed, reset_forward=reset_forward)
        cfg = PPOConfig(entropy_coef=0.001)  # CartpoleRslRlOnPolicyRunnerCfg
        return env, cfg
    if env_name == "SO101PickCube":
        from wpg.envs.pick_cube import PickCubeEnv

        env = PickCubeEnv(num_envs, seed=seed, reset_forward=reset_forward if reset_forward != "none" else "kinematics")
        # PickCubeRslRlOnPolicyRunnerCfg
        cfg = PPOConfig(
            actor_hidden=(512, 256, 128), critic_hidden=(512, 256, 128), obs_normalization=True, entropy_coef=0.005,
            num_learning_epochs=8, num_mini_batches=4, learning_rate=1.0e-3, gamma=0.99, lam=0.95, desired_kl=0.01,
        )
        return env, cfg
    if env_name == "G1WholeBodyTracking":
        from wpg.envs.g1_tracking import G1TrackingEnv

        traj = os.environ.get("G1_TRAJECTORY", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data/lafan1_g1/dance1_subject2.npz"))
        env = G1TrackingEnv(num_envs, traj, seed=seed, reset_forward=reset_forward if reset_forward != "none" else "kinematics")
        # G1WholeBodyTrackingRslRlOnPolicyRunnerCfg
        cfg = PPOConfig(
            actor_hidden=(512, 256, 128), critic_hidden=(512, 256, 128), obs_normalization=True, entropy_coef=0.005,
            num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, gamma=0.99, lam=0.95, desired_kl=0.01,
        )
        return env, cfg
    raise ValueError(env_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartpoleBalance")
    ap.add_argument("--num_envs", type=int, default=None, help="defaults to the playground config (Cartpole 4096, PickCube 8192)")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_graph", action="store_true")
    ap.add_argument("--split_graphs", action="store_true", help="capture rollout and update separately to time them")
    ap.add_argument("--reset_forward", default="full", choices=["full", "kinematics", "none"],
                    help="work after auto-resets: full = set_const+forward as reaf-sim (parity); kinematics/none = only what the observations need")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--json", default=None)
    ap.add_argument("--pdl", action="store_true", help="programmatic dependent launch for Warp kernels (Warp builds with wp.config.enable_pdl)")
    ap.add_argument("--no_fused_epilogue", action="store_true")
    ap.add_argument("--profile_iters", type=int, default=0, help="after training, replay N iterations between cuProfilerStart/Stop (for nsys --capture-range=cudaProfilerApi)")
    args = ap.parse_args()

    wp.config.quiet = True
    args.pdl = compat.set_pdl(args.pdl)
    wp.init()
    if args.num_envs is None:
        args.num_envs = 8192 if args.env == "SO101PickCube" else 4096
    env, cfg = make(args.env, args.num_envs, args.seed, args.reset_forward)
    ppo = PPO(env, cfg, seed=args.seed)
    steps_per_iter = env.num_envs * cfg.num_steps_per_env

    t0 = time.perf_counter()
    ppo.iteration()  # warm-up: compiles kernels and creates cuBLASLt plans (+ autotuning) outside capture
    wp.synchronize()
    t_warm = time.perf_counter() - t0
    graphs = {}
    if not args.no_graph:
        t0 = time.perf_counter()
        if args.split_graphs:
            with compat.scoped_capture() as c1:
                wp.launch(__import__("wpg.ppo", fromlist=["k_begin_iter"]).k_begin_iter, 1, [ppo.stats])
                ppo.rollout()
            with compat.scoped_capture() as c2:
                ppo.compute_returns()
                ppo.update()
            graphs = {"rollout": c1.graph, "update": c2.graph}
        else:
            with compat.scoped_capture() as c:
                ppo.iteration()
            graphs = {"iteration": c.graph}
        wp.synchronize()
        t_cap = time.perf_counter() - t0
    else:
        t_cap = 0.0

    log = []
    ev = {k: (wp.Event(enable_timing=True), wp.Event(enable_timing=True)) for k in ("rollout", "update", "iteration")}
    times = []
    t_window, it_window = time.perf_counter(), 0
    for it in range(args.iterations):
        ts = time.perf_counter()
        if args.no_graph:
            ppo.iteration()
        elif args.split_graphs:
            wp.record_event(ev["rollout"][0]); wp.capture_launch(graphs["rollout"]); wp.record_event(ev["rollout"][1])
            wp.record_event(ev["update"][0]); wp.capture_launch(graphs["update"]); wp.record_event(ev["update"][1])
        else:
            wp.capture_launch(graphs["iteration"])
        if (it + 1) % args.log_every == 0 or it == args.iterations - 1:
            wp.synchronize()
            st = ppo.read_stats()
            es = env.ep_stats.numpy()
            mean_ret = es[0] / max(es[1], 1.0)
            mean_len = es[2] / max(es[1], 1.0)
            env.ep_stats.zero_()
            now = time.perf_counter()
            it_window = it + 1 - it_window
            rec = {"it": it + 1, "iter_ms": (now - t_window) * 1e3 / max(it_window, 1), "mean_episode_return": float(mean_ret),
                   "mean_episode_length": float(mean_len), "episodes": float(es[1]), **st}
            if args.split_graphs:
                rec["rollout_ms"] = wp.get_event_elapsed_time(*ev["rollout"])
                rec["update_ms"] = wp.get_event_elapsed_time(*ev["update"])
            log.append(rec)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            t_window, it_window = time.perf_counter(), it + 1
        times.append(time.perf_counter() - ts)
    wp.synchronize()
    # steady-state timing over the second half
    t0 = time.perf_counter()
    n_t = 20
    for _ in range(n_t):
        if args.no_graph:
            ppo.iteration()
        else:
            for g in graphs.values():
                wp.capture_launch(g)
    wp.synchronize()
    it_s = (time.perf_counter() - t0) / n_t
    if args.profile_iters:
        import ctypes  # noqa: PLC0415

        libcuda = ctypes.CDLL("libcuda.so.1")
        libcuda.cuProfilerStart()
        for _ in range(args.profile_iters):
            for g in graphs.values():
                wp.capture_launch(g)
        wp.synchronize()
        libcuda.cuProfilerStop()
    summary = {
        "env": args.env, "num_envs": env.num_envs, "warmup_s": t_warm, "capture_s": t_cap,
        "iteration_ms": it_s * 1e3, "steps_per_second": steps_per_iter / it_s, "graph": not args.no_graph,
    }
    print("SUMMARY", json.dumps(summary))
    if args.json:
        json.dump({"summary": summary, "log": log}, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
