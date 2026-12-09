# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Time the FlashNeRD rolling step and training step of newton-neural: Warp against PyTorch.

One configuration per process; prints one JSON record (and appends it to ``--json``).

    python bench.py step --impl warp --worlds 4096 --dtype bf16
    python bench.py step --impl torch --mode compile+graph --worlds 4096 --dtype bf16
    python bench.py step --impl newton --mode compile+graph --worlds 4096 --dtype bf16
    python bench.py train --impl warp --windows 2048 --dtype bf16
    python bench.py train --impl torch --mode compile+graph --windows 2048 --dtype bf16

The model is newton-neural's default ``FlashNeRD`` (``BackboneFlash``: 8 heads of 64, SwiGLU of 1,024, four blocks
over 4 frames; readout of 256) on the quadruped of newton-neural's test fixtures (45 features, 36 outputs). Three
implementations:

* ``warp``: :mod:`warp_flashnerd`, each step one CUDA graph. It starts from the system's features (and labels).
* ``torch``: the same work with newton-neural's modules: ``FlashNeRDNetwork.step`` (normalize and clamp the
  features, step the network over its history, denormalize), and for training the network over windows, the masked
  error of ``LossOneStep``, backward, ``create_optimizer`` (Muon and AdamW) and ``CosineAnnealingLR``. 16-bit
  precisions run under ``torch.autocast`` with 16-bit linear weights for the step, as ``NeRDStepper``, and FP32 master
  weights for training. Modes: ``eager``, ``compile`` (``torch.compile(fullgraph=True, dynamic=False)``) and
  ``compile+graph`` (also replayed from a CUDA graph).
* ``newton``: newton-neural's own entry points, which also compute the system's features from the frames:
  ``NeRDStepper.predict`` (compiled; ``compile+graph`` replays it from a CUDA graph) and, for training,
  ``LossOneStep`` (``compile`` compiles it, as ``loss.compile()``) with ``create_optimizer``.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time

import torch
from newton_neural.data import TrajectoryBatch
from newton_neural.models import FlashNeRD, NeRDStepper
from newton_neural.tests.helpers import FRAME_DT, make_frames, make_system
from newton_neural.training import LossOneStep, create_optimizer

ROBOT = "quadruped"
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
LR, DECAY, SCHEDULE = 2e-3, 0.01, 20_000


def build(seed: int = 0) -> FlashNeRD:
    """The default FlashNeRD, its normalization fitted on random frames."""
    torch.manual_seed(seed)
    nerd = FlashNeRD(make_system(ROBOT))
    frames = make_frames(nerd, 256, 4, seed=seed)
    nerd.fit_normalization([TrajectoryBatch(frames, torch.zeros(256, dtype=torch.bool), FRAME_DT)])
    return nerd.cuda()


def timed(run, groups: int = 5, per: int = 50) -> tuple[float, list[float]]:
    """Median over ``groups`` of the mean time of ``per`` calls, in milliseconds (after a boost-clock warm-up)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        run()
        torch.cuda.synchronize()
    times = []
    for _ in range(groups):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(per):
            run()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) / per * 1e3)
    return statistics.median(times), times


def graphed(fn):
    """Warm up on a side stream, capture ``fn`` in a CUDA graph and return its replay."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay


def _with_linear_dtype(nerd: FlashNeRD, dtype: torch.dtype) -> FlashNeRD:
    """A copy of ``nerd`` with 16-bit linear weights, as ``NeRDStepper`` deploys 16-bit precisions."""
    deployed = copy.deepcopy(nerd)
    for module in deployed.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(dtype)
    return deployed


# -- rolling step ------------------------------------------------------------------------------------------------------


def step_frames(nerd: FlashNeRD, worlds: int):
    frames = make_frames(nerd, worlds, seed=1, device="cuda")
    return frames, nerd.system.features(frames).contiguous()


def step_torch(a) -> dict:
    nerd = build().eval()
    dtype = DTYPES[a.dtype]
    frames, features = step_frames(nerd, a.worlds)
    deployed = nerd if dtype == torch.float32 else _with_linear_dtype(nerd, dtype)
    history = nerd.history(a.worlds)
    pred = torch.empty(a.worlds, nerd.network.readout_out.out_features, device="cuda")

    def predict(features, history):
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            x = deployed.feature_normalizer.normalize(features, limit=10.0)
            return deployed.output_normalizer.denormalize(deployed.network.step(x, history))

    fn = torch.compile(predict, fullgraph=True, dynamic=False) if "compile" in a.mode else predict

    def run_once():
        with torch.inference_mode():
            pred.copy_(fn(features, history))

    t0 = time.perf_counter()
    run = graphed(run_once) if "graph" in a.mode else run_once
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    ms, times = timed(run)
    return {"ms": ms, "times": times, "setup_s": setup}


def step_newton(a) -> dict:
    nerd = build().eval()
    frames, _ = step_frames(nerd, a.worlds)
    stepper = NeRDStepper(nerd, a.worlds, precision=a.dtype, compile="compile" in a.mode)
    pred = torch.empty(a.worlds, nerd.network.readout_out.out_features, device="cuda")

    def run_once():
        pred.copy_(stepper.predict(frames))

    t0 = time.perf_counter()
    run_once()  # the first step checks the deployed model against eager FP32
    run = graphed(run_once) if "graph" in a.mode else run_once
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    ms, times = timed(run)
    return {"ms": ms, "times": times, "setup_s": setup}


def step_warp(a) -> dict:
    import warp as wp  # noqa: PLC0415

    from warp_flashnerd import WarpFlashNeRD  # noqa: PLC0415

    wp.config.quiet = True
    wp.init()
    nerd = build().eval()
    _, features = step_frames(nerd, a.worlds)
    t0 = time.perf_counter()
    stepper = WarpFlashNeRD(nerd, dtype=a.dtype, tf32=False).stepper(a.worlds)
    stepper.x.assign(wp.from_torch(features))
    for _ in range(3):
        stepper.step()
    wp.synchronize_device()
    setup = time.perf_counter() - t0
    ms, times = timed(stepper.step)
    return {"ms": ms, "times": times, "setup_s": setup, "graph": True}


# -- training step -----------------------------------------------------------------------------------------------------


def train_batch(nerd: FlashNeRD, a, seed: int = 0):
    """A batch of windows (5% of them start an episode), and its features and raw labels."""
    first = torch.rand(a.windows, generator=torch.Generator().manual_seed(seed)) < 0.05
    batch = TrajectoryBatch(make_frames(nerd, a.windows, a.frames + 1, seed=seed, device="cuda"), first.cuda(), FRAME_DT)
    current, following = nerd.training_frames(batch.frames)
    features = nerd.system.features(current).contiguous()
    labels = nerd.prediction.label(nerd.system, current, following).contiguous()
    assert features.shape[:2] == (a.windows, a.frames), features.shape
    return batch, features, labels


def _optimizer(nerd, a, graph: bool):
    # a captured torch.optim.AdamW keeps its step count on the GPU
    extra = {"capturable": True} if graph and a.optimizer == "adamw" else {}
    optimizer = create_optimizer(nerd, a.optimizer, lr=LR, weight_decay=DECAY, **extra)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, SCHEDULE, eta_min=1e-4)


def _train_loop(a, step, schedule) -> dict:
    t0 = time.perf_counter()
    if "graph" in a.mode:
        run = graphed(step)  # the host-side schedule stays out of the graph
    else:

        def run():
            step()
            schedule.step()

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    setup = time.perf_counter() - t0
    ms, times = timed(run, per=20)
    return {"ms": ms, "times": times, "setup_s": setup}


def train_torch(a) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True  # newton-neural's training loop: set_float32_matmul_precision("high")
    nerd = build()
    batch, features, labels = train_batch(nerd, a)
    episode_start = batch.episode_start
    dtype = DTYPES[a.dtype]
    network, field = nerd.network, nerd.receptive_field

    def window_loss(features, labels, episode_start):
        """``LossOneStep._window_loss`` on features and labels: masked mean absolute error, normalized."""
        x = nerd.feature_normalizer.normalize(features, limit=10.0)
        error = (network(x) - nerd.output_normalizer.normalize(labels)).abs().mean(dim=-1)
        complete = torch.arange(error.shape[1], device=error.device) >= field - 1
        counts = (complete | episode_start[:, None]).to(error.dtype)
        return (error * counts).sum() / counts.sum()

    loss_fn = torch.compile(window_loss) if "compile" in a.mode else window_loss
    optimizer, schedule = _optimizer(nerd, a, "graph" in a.mode)
    loss_out = torch.zeros((), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss = loss_fn(features, labels, episode_start)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_out.copy_(loss.detach())

    rec = _train_loop(a, step, schedule)
    rec["loss"] = loss_out.item()
    return rec


def train_newton(a) -> dict:
    torch.backends.cuda.matmul.allow_tf32 = True
    nerd = build()
    batch, _, _ = train_batch(nerd, a)
    dtype = DTYPES[a.dtype]
    loss_fn = LossOneStep()
    if "compile" in a.mode:
        loss_fn.compile()
    optimizer, schedule = _optimizer(nerd, a, "graph" in a.mode)
    loss_out = torch.zeros((), device="cuda")

    def step():
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss = loss_fn(nerd, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_out.copy_(loss.detach())

    rec = _train_loop(a, step, schedule)
    rec["loss"] = loss_out.item()
    return rec


def train_warp(a) -> dict:
    import warp as wp  # noqa: PLC0415

    from warp_flashnerd import WarpFlashNeRD  # noqa: PLC0415

    wp.config.quiet = True
    wp.init()
    nerd = build()
    batch, features, labels = train_batch(nerd, a)
    t0 = time.perf_counter()
    model = WarpFlashNeRD(nerd, dtype=a.dtype, tf32=True)
    trainer = model.trainer(
        a.windows, a.frames, optimizer=a.optimizer, lr=LR, weight_decay=DECAY, cosine=(SCHEDULE, 1e-4)
    )
    trainer.x.assign(wp.from_torch(features.reshape(-1, features.shape[-1])))
    trainer.y.assign(wp.from_torch(labels.reshape(-1, labels.shape[-1])))
    trainer.first.assign(wp.from_torch(batch.episode_start.int()))
    for _ in range(3):
        trainer.step()
    wp.synchronize_device()
    setup = time.perf_counter() - t0
    ms, times = timed(trainer.step, per=20)
    return {"ms": ms, "times": times, "setup_s": setup, "loss": float(trainer.loss.numpy()[0]), "graph": True}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("step", "train"))
    p.add_argument("--impl", choices=("warp", "torch", "newton"), default="warp")
    p.add_argument("--mode", default="compile+graph", help="PyTorch: eager, compile or compile+graph")
    p.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--windows", type=int, default=2048)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    run = {
        ("step", "torch"): step_torch,
        ("step", "newton"): step_newton,
        ("step", "warp"): step_warp,
        ("train", "torch"): train_torch,
        ("train", "newton"): train_newton,
        ("train", "warp"): train_warp,
    }
    rec = run[(a.task, a.impl)](a)
    rec.update(
        task=a.task,
        impl=a.impl,
        mode="graph" if a.impl == "warp" else a.mode,
        dtype=a.dtype,
        worlds=a.worlds if a.task == "step" else None,
        windows=a.windows if a.task == "train" else None,
        frames=a.frames if a.task == "train" else None,
        optimizer=a.optimizer if a.task == "train" else None,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    print(json.dumps({k: v for k, v in rec.items() if k != "times"}), flush=True)
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
