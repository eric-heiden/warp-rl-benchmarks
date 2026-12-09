"""Warp NeRD benchmarks: training step / rollout step of the transformer, MLP and LSTM models, one CUDA graph each.

Same CLI and JSON fields as ``baselines/torch_nerd.py``.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from wnerd.common import timed  # noqa: E402
from wnerd.config import nerd_config  # noqa: E402


def make_data(kind, cfg, B, train, seed=0):
    rng = np.random.default_rng(seed + 7)
    if kind == "mlp":
        rows = B * cfg.T if train else B
    elif kind == "lstm" and not train:
        rows = B
    else:
        rows = B * cfg.T
    x = (rng.standard_normal((rows, cfg.d_in)) * 1.3 + 0.2).astype(np.float32)
    y = rng.standard_normal((rows, cfg.d_out)).astype(np.float32)
    return wp.array(x, dtype=float), wp.array(y, dtype=float)


def build(kind, cfg, precision):
    if kind == "gpt":
        from wnerd.gpt import WarpGPT

        return WarpGPT(cfg, precision=precision)
    if kind == "mlp":
        from wnerd.mlp import WarpMLP

        return WarpMLP(cfg, precision=precision)
    from wnerd.lstm import WarpLSTM

    return WarpLSTM(cfg, precision=precision)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gpt", "mlp", "lstm"], default="gpt")
    p.add_argument("--task", choices=["train", "infer"], default="train")
    p.add_argument("--robot", default="ant")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    p.add_argument("--opt", action="store_true", help="last-step-only transformer inference")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--json", default=None)
    a = p.parse_args()

    wp.config.quiet = True
    wp.init()
    cfg = nerd_config(a.robot)
    model = build(a.model, cfg, a.precision)
    train = a.task == "train"
    model.alloc(a.batch, train=train, last_only=a.opt)
    x, y = make_data(a.model, cfg, a.batch, train)
    if train:
        fn = lambda: model.train_step(x, y)  # noqa: E731
    else:
        fn = lambda: model.predict(x)  # noqa: E731
    t0 = time.perf_counter()
    fn()  # compile kernels, autotune GEMMs
    wp.synchronize()
    if a.no_graph:
        run = fn
    else:
        with wp.ScopedCapture() as cap:
            fn()
        graph = cap.graph
        run = lambda: wp.capture_launch(graph)  # noqa: E731
    run()
    wp.synchronize()
    setup = time.perf_counter() - t0
    for _ in range(5):
        run()
    ms, times = timed(run, a.iters)
    rows = a.batch * (cfg.T if train else 1)
    rec = {
        "framework": "warp",
        "model": a.model,
        "task": a.task,
        "robot": a.robot,
        "batch": a.batch,
        "mode": "eager" if a.no_graph else "graph",
        "precision": a.precision,
        "opt": a.opt,
        "ms": ms,
        "times": times,
        "setup_s": setup,
        "transitions_per_s": rows / ms * 1e3,
    }
    print(json.dumps({k: v for k, v in rec.items() if k != "times"}))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
