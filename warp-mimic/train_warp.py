"""Train WarpMimic (XMimic's algorithm with Warp for everything).

    .venv-warp/bin/python train_warp.py --log_dir runs/warp1          # every option of xmimic/config.py is a flag

The training clock starts after the CUDA graphs are captured (XMimic likewise compiles before its clock starts). Each
iteration replays the collection graph floor(acc) times (2, 3, 2, 3, ...) and the learner graph once; the host never
waits for the GPU except to read a log interval's statistics one interval late. Checkpoints of the averaged policy are
written in XMimic's format, so ``python -m xmimic.evaluate <log_dir>`` scores them with XMimic's own evaluator.
"""

import dataclasses
import json
import os
import sys
import threading
import time

import numpy as np

import warp as wp

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))

from xmimic.config import parse_args  # noqa: E402


def main(argv=None):
    extra = {"--no_graph": False, "--overlap": 1}
    argv = list(sys.argv[1:] if argv is None else argv)
    for k in list(extra):
        if k in argv:
            i = argv.index(k)
            if k == "--no_graph":
                extra[k] = True
                argv.pop(i)
            else:
                extra[k] = int(argv[i + 1])
                del argv[i : i + 2]
    cfg = parse_args(argv)
    wp.config.quiet = True
    wp.init()
    from warpmimic.trainer import STAT_COLS, WarpMimic, export_policy

    os.makedirs(cfg.log_dir, exist_ok=True)
    meta = {**dataclasses.asdict(cfg), "gpus": 1, "impl": "warp"}
    with open(os.path.join(cfg.log_dir, "args.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    t_setup = time.time()
    tr = WarpMimic(cfg)
    dev = tr.dev
    # warm-up collection (eager the first time: module loads), then capture the two graphs
    t_c = time.time()
    use_graph = not extra["--no_graph"]
    if use_graph:
        g_collect = tr.capture("collect", tr.collect_step)
    else:
        tr.collect_step()
    wp.synchronize_device(dev)
    print(f"collection graph ready {time.time() - t_c:.1f} s", flush=True)
    t_c = time.time()
    # the learner graphs: one eager iteration (module loads, cuBLASLt plans and autotuning), then the captures of the
    # world-model updates, the policy update and the critic fit; the eager iteration's changes are undone
    overlap = bool(extra["--overlap"]) and use_graph
    if use_graph:
        saved = [wp.clone(a) for a in tr.learner_state()]
        tr.learn()
        gr = {}
        for name, fn in (("wm", tr.learn_wm), ("pol", tr.learn_pol), ("crit", tr.critic_fit)):
            with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                fn()
            gr[name] = cap.graph
        for a, b in zip(tr.learner_state(), saved):
            wp.copy(a, b)
        for P in (tr.P_pi, tr.P_wm, tr.P_v):
            P.refresh_bf16()
        del saved
    pr = tr.probes
    if pr is not None and use_graph:
        # probe graphs: start (snapshot + resets), one sweep step, finish (failures -> reset focus); start and step run
        # eagerly once (module loads) on probe state only, finish only loads its module
        pr.start()
        pr.step()
        import warpmimic.probes as probes_mod

        wp.load_module(probes_mod, device=dev)
        for name, fn in (("pstart", pr.start), ("pstep", pr.step), ("pfinish", pr.finish)):
            with wp.ScopedCapture(device=dev, force_module_load=False) as cap:
                fn()
            gr[name] = cap.graph
    s_main = wp.get_stream(dev)
    s_crit = wp.Stream(dev)
    s_probe = wp.Stream(dev)
    ev_iter, ev_probe = wp.Event(device=dev), wp.Event(device=dev)
    p_rng = np.random.default_rng(cfg.seed + 77)
    p_left, p_pending, n_sweeps = 0, False, 0
    ev_pol, ev_crit = wp.Event(device=dev), wp.Event(device=dev)
    s_crit.record_event(ev_crit)
    print(f"critic fit {'on a second stream, beside the next collection and world-model updates' if overlap else 'in sequence'}",
          flush=True)
    wp.synchronize_device(dev)
    compile_s = time.time() - t_c
    print(f"learner graphs ready {compile_s:.1f} s (setup {time.time() - t_setup:.1f} s; excluded from the training clock)", flush=True)

    # host loop
    log_every, ckpt_every = cfg.log_every, cfg.ckpt_every
    stats_host = wp.empty(tr.stats.shape, dtype=float, device="cpu", pinned=True)
    nfail_host = wp.zeros(1, dtype=int, device="cpu", pinned=True)
    ev_start = wp.Event(device=dev, enable_timing=True)
    wp.record_event(ev_start)
    t0 = time.time()  # the training clock, as XMimic's: it includes the warm-up collection
    t_w = time.time()
    for _ in range(cfg.warmup_steps - 1):  # the eager step before the capture was the first
        wp.capture_launch(g_collect) if use_graph else tr.collect_step()
    ev_warm = wp.Event(device=dev, enable_timing=True)
    wp.record_event(ev_warm)
    wp.synchronize_device(dev)
    print(f"warm-up: {cfg.warmup_steps} collection steps {time.time() - t_w:.1f} s", flush=True)
    f = open(os.path.join(cfg.log_dir, "train_log.csv"), "w")
    cols = ["iteration", "wall_min", "sim_steps", "wm", "wm8", "pi", "v", "ir", "gn", "surv", "sim_r", "ep_len", "ep_ret", "term_frac",
            "it_per_s", "lr", "pi_lr", "nonfinite"]  # fmt: skip
    f.write(",".join(cols) + "\n")
    pending, threads = None, []
    last_ev, last_it = ev_warm, 0  # it/s of the first interval from the end of the warm-up, as XMimic's
    acc = 0.0
    it = 0
    decay_seen = False

    def report(p):
        nonlocal decay_seen
        it_p, ev_p, ev_prev, it_prev = p
        wp.synchronize_event(ev_p)
        s = stats_host.numpy().copy()
        ms = wp.get_event_elapsed_time(ev_prev, ev_p)
        wall = wp.get_event_elapsed_time(ev_start, ev_p) / 60000.0
        n = it_p - it_prev
        s = s[:n] if n < log_every else s
        k = {c: s[:, i] for i, c in enumerate(STAT_COLS)}
        nd = k["n_done"].sum()
        ep_len = k["ep_len_sum"].sum() / max(nd, 1)
        ep_ret = k["ep_ret_norm_sum"].sum() / max(nd, 1) if nd > 0 else float("nan")
        ips = n / (ms / 1000.0)
        row = {"iteration": it_p, "wall_min": wall, "sim_steps": float(k["sim_steps"][-1]), "wm": k["wm"].mean(), "wm8": k["wm8"].mean(),
               "pi": k["pi"].mean(), "v": k["v"].mean(), "ir": k["ir"].mean(), "gn": k["gn"].mean(), "surv": k["surv"].mean(),
               "sim_r": k["r"].sum() / max(k["n_coll"].sum(), 1), "ep_len": ep_len, "ep_ret": ep_ret,
               "term_frac": k["term_sum"].sum() / max(nd, 1), "it_per_s": ips, "lr": float(k["lr"][-1]), "pi_lr": float(k["pi_lr"][-1]),
               "nonfinite": int(k["nonfinite"][-1])}  # fmt: skip
        f.write(",".join(f"{row[c]:.6g}" if isinstance(row[c], float) else str(row[c]) for c in cols) + "\n")
        f.flush()
        print(f"it {it_p} | {wall:.2f} min | wm {row['wm']:.4f} e8 {row['wm8']:.4f} | pi {row['pi']:.3f} v {row['v']:.4f} "
              f"imag_r {row['ir']:.3f} surv {row['surv']:.3f} | sim_r {row['sim_r']:.3f} ep_len {ep_len:.1f} ep_ret {ep_ret:.3f} "
              f"term {row['term_frac']:.2f} | {ips:.2f} it/s | pi_lr {row['pi_lr']:.2e}"
              f"{f' | probe fails {int(nfail_host.numpy()[0])}' if tr.probes is not None else ''}", flush=True)  # fmt: skip
        da = int(k["decay_at"].max())
        if da >= 0 and not decay_seen:
            decay_seen = True
            print(f"lr decay trigger at it {da} (ep_ret {ep_ret:.3f})", flush=True)
        return wall

    def ckpt(it_c, ev_c, host_avg, host_obs, host_goal):
        wp.synchronize_event(ev_c)
        wall = wp.get_event_elapsed_time(ev_start, ev_c) / 1000.0
        export_policy(os.path.join(cfg.log_dir, f"ckpt_{it_c:06d}.npz"), tr, host_avg.numpy(), host_obs.numpy(), host_goal.numpy(),
                      {"iteration": it_c, "wall_time": wall, "args": meta})  # fmt: skip

    stop = False
    while it < cfg.iterations and not stop:
        acc += 1.0 / cfg.utd
        n = int(np.floor(acc))
        acc -= n
        if not use_graph:
            for _ in range(n):
                tr.collect_step()
            tr.learn()
        else:
            if pr is not None:
                # evaluation-guided resets (XMimic eprobe_tick): finish a sweep, start one, advance the running one
                s_p = s_probe if overlap else s_main
                if p_pending and p_left == 0:
                    if overlap:
                        s_main.wait_event(ev_probe)
                    wp.capture_launch(gr["pfinish"], stream=s_main)
                    p_pending = False
                if it >= cfg.eprobe_start and it % cfg.eprobe_every == 0 and p_left == 0 and not p_pending:
                    lead = int(p_rng.integers(cfg.eprobe_lead_min, cfg.eprobe_lead_max + 1))
                    pr.lead_host.numpy()[0] = lead
                    wp.copy(pr.lead, pr.lead_host, stream=s_main)
                    if overlap:
                        s_main.record_event(ev_iter)
                        s_p.wait_event(ev_iter)
                    wp.capture_launch(gr["pstart"], stream=s_p)
                    p_left = lead + cfg.eprobe_tile
                    n_sweeps += 1
                k = min(cfg.eprobe_async, p_left)
                for _ in range(k):
                    wp.capture_launch(gr["pstep"], stream=s_p)
                p_left -= k
                if k > 0 and p_left == 0:
                    p_pending = True
                    if overlap:
                        s_p.record_event(ev_probe)
            for _ in range(n):
                wp.capture_launch(g_collect, stream=s_main)
            wp.capture_launch(gr["wm"], stream=s_main)
            if overlap:
                s_main.wait_event(ev_crit)  # the policy update reads the critic of the previous iteration
                wp.capture_launch(gr["pol"], stream=s_main)
                s_main.record_event(ev_pol)
                s_crit.wait_event(ev_pol)
                wp.capture_launch(gr["crit"], stream=s_crit)
                s_crit.record_event(ev_crit)
            else:
                wp.capture_launch(gr["pol"], stream=s_main)
                wp.capture_launch(gr["crit"], stream=s_main)
        it += 1
        if it % log_every == 0 or it == cfg.iterations:
            ev = wp.Event(device=dev, enable_timing=True)
            if pending is not None:
                wall = report(pending)
                if cfg.max_minutes > 0 and wall >= cfg.max_minutes:
                    print(f"time budget {cfg.max_minutes} min reached at it {pending[0]}", flush=True)
                    stop = True
            wp.copy(stats_host, tr.stats)
            if tr.probes is not None:
                wp.copy(nfail_host, tr.probes.n_fail)
            wp.record_event(ev)
            pending = (it, ev, last_ev, last_it)
            last_ev, last_it = ev, it
        if it % ckpt_every == 0 or it == cfg.iterations:
            hs = [wp.empty(x.shape, dtype=float, device="cpu", pinned=True) for x in (tr.avg, tr.avg_obs, tr.avg_goal)]
            for h, x in zip(hs, (tr.avg, tr.avg_obs, tr.avg_goal)):
                wp.copy(h, x)
            ev_c = wp.Event(device=dev, enable_timing=True)
            wp.record_event(ev_c)
            th = threading.Thread(target=ckpt, args=(it, ev_c, *hs))
            th.start()
            threads.append(th)
    s_main.wait_stream(s_crit)
    s_main.wait_stream(s_probe)
    if pending is not None:
        report(pending)
    for th in threads:
        th.join()
    wp.synchronize_device(dev)
    print(f"done: {it} iterations in {(time.time() - t0) / 60:.2f} min ({n_sweeps} probe sweeps)", flush=True)


if __name__ == "__main__":
    main()
