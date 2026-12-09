"""Time the pieces of a WarpMimic iteration, each captured as its own CUDA graph (GPU time from events, best of reps).

    .venv-warp/bin/python tools/profile_warp.py [--num_envs ...]
"""

import os
import sys
import tempfile
import time

import warp as wp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "third_party", "xmimic"))
from xmimic.config import parse_args  # noqa: E402


def timed(dev, graph, reps=10, inner=3):
    best = 1e9
    for _ in range(reps):
        e0, e1 = wp.Event(device=dev, enable_timing=True), wp.Event(device=dev, enable_timing=True)
        wp.record_event(e0)
        for _ in range(inner):
            wp.capture_launch(graph)
        wp.record_event(e1)
        wp.synchronize_event(e1)
        best = min(best, wp.get_event_elapsed_time(e0, e1) / inner)
    return best


def main():
    cfg = parse_args(sys.argv[1:] + ["--log_dir", tempfile.mkdtemp(prefix="warpmimic_")])
    wp.config.quiet = True
    wp.init()
    from warpmimic.trainer import WarpMimic

    tr = WarpMimic(cfg)
    dev = tr.dev
    g = tr.capture("collect", tr.collect_step)
    for _ in range(200):
        wp.capture_launch(g)
    tr.learn()
    wp.synchronize_device(dev)
    parts = {"collect step": tr.collect_step, "wm update (x1)": lambda: tr.wm_update(0), "policy update": tr.policy_update,
             "critic fit": tr.critic_fit, "learn (all)": tr.learn, "wm (5 updates)": tr.learn_wm}  # fmt: skip
    # sub-parts of a collection step
    import mujoco_warp as mjw

    parts["physics (4 substeps)"] = lambda: [mjw.step(tr.mx, tr.dx) for _ in range(4)]
    res = {}
    for name, fn in parts.items():
        gr = tr.capture(name, fn)
        res[name] = timed(dev, gr)
        print(f"{name:22s} {res[name]:8.2f} ms", flush=True)
    it = 2.5 * res["collect step"] + res["learn (all)"]
    print(f"iteration (2.5 collection steps + learn) {it:.1f} ms -> {1000 / it:.2f} it/s")


if __name__ == "__main__":
    main()
