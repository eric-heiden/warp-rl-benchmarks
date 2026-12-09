"""Warp FlashNeRD streaming-step benchmark (one CUDA graph per step); same JSON fields as torch_flashnerd.py."""

import argparse
import json
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wnerd.common import timed  # noqa: E402
from wnerd.config import FLASH  # noqa: E402
from wnerd.flash import WarpFlashNeRD, random_weights  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot", default="cartpole", choices=list(FLASH))
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    p.add_argument("--pdl", action="store_true", help="programmatic dependent launch (Warp builds with wp.config.enable_pdl, see ../warp)")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    wp.config.quiet = True
    if a.pdl:
        if not hasattr(wp.config, "enable_pdl"):
            raise SystemExit("--pdl needs a Warp build with programmatic dependent launch (see ../warp)")
        wp.config.enable_pdl = True
    wp.init()
    cfg = FLASH[a.robot]
    m = WarpFlashNeRD(cfg, random_weights(cfg), precision=a.precision).alloc(a.batch)
    x = wp.array(np.random.default_rng(0).standard_normal((a.batch, cfg.d_in)).astype(np.float32))
    t0 = time.perf_counter()
    m.step(x)
    wp.synchronize()
    with wp.ScopedCapture() as cap:
        m.step(x)
    graph = cap.graph
    run = lambda: wp.capture_launch(graph)  # noqa: E731
    run()
    wp.synchronize()
    setup = time.perf_counter() - t0
    for _ in range(10):
        run()
    ms, times = timed(run, a.iters)
    rec = {
        "framework": "warp",
        "model": "flashnerd",
        "task": "infer",
        "robot": a.robot,
        "batch": a.batch,
        "mode": "graph+pdl" if a.pdl else "graph",
        "precision": a.precision,
        "ms": ms,
        "times": times,
        "setup_s": setup,
        "transitions_per_s": a.batch / ms * 1e3,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "times"}))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
