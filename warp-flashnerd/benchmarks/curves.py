# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Train the same FlashNeRD with Warp and with newton-neural (compiled ``LossOneStep``, ``create_optimizer``,
``CosineAnnealingLR``) from the same initialization on the same batches, and record both loss curves and the
held-out loss.

    python curves.py out.json [--steps 1000] [--windows 512] [--dtype bf16] [--optimizer muon]

The data are the driven, damped pendulum trajectories of newton-neural's tests (``pendulum_windows``) on the arm of its
fixtures (8 joints: 24 features, 16 outputs), with the default FlashNeRD.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from newton_neural.data import TrajectoryBatch
from newton_neural.models import FlashNeRD
from newton_neural.tests.helpers import FRAME_DT, make_system, pendulum_windows
from newton_neural.training import LossOneStep, create_optimizer

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--windows", type=int, default=512)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--log-every", type=int, default=20)
    a = p.parse_args()

    import warp as wp  # noqa: PLC0415

    from warp_flashnerd import WarpFlashNeRD  # noqa: PLC0415

    wp.config.quiet = True
    torch.backends.cuda.matmul.allow_tf32 = True  # as newton-neural's training loop
    system = make_system("arm")
    data = pendulum_windows(system, 4096, 96 + 1, device="cuda", seed=0)
    held = pendulum_windows(system, 256, a.frames + 1, device="cuda", seed=1)
    torch.manual_seed(0)
    nerd = FlashNeRD(system)
    nerd.fit_normalization([data.to("cpu")])
    nerd.cuda()
    model = WarpFlashNeRD(nerd, dtype=a.dtype, tf32=True)  # copies the initial parameters
    trainer = model.trainer(
        a.windows, a.frames, optimizer=a.optimizer, lr=2e-3, weight_decay=0.01, cosine=(a.steps, 1e-4)
    )
    held_trainer = model.trainer(256, a.frames)  # forward only, for the held-out loss
    dtype = DTYPES[a.dtype]
    loss_fn = LossOneStep()
    loss_fn.compile()
    optimizer = create_optimizer(nerd, a.optimizer, lr=2e-3, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps, eta_min=1e-4)
    g = torch.Generator("cuda").manual_seed(2)

    def window_batch(source: TrajectoryBatch, worlds: torch.Tensor, start: torch.Tensor) -> TrajectoryBatch:
        index = start[:, None] + torch.arange(a.frames + 1, device="cuda")
        frames = {name: value[worlds[:, None], index] for name, value in source.frames.items()}
        return TrajectoryBatch(frames, start == 0, FRAME_DT)

    def load(target, batch: TrajectoryBatch) -> None:
        current, following = nerd.training_frames(batch.frames)
        x = nerd.system.features(current)
        y = nerd.prediction.label(nerd.system, current, following)
        target.x.assign(wp.from_torch(x.reshape(-1, x.shape[-1]).contiguous()))
        target.y.assign(wp.from_torch(y.reshape(-1, y.shape[-1]).contiguous()))
        target.first.assign(wp.from_torch(batch.episode_start.int()))

    log, t_warp, t_torch = [], 0.0, 0.0
    frame_count = data.frames["joint_q"].shape[1]
    for step in range(1, a.steps + 1):
        worlds = torch.randint(0, 4096, (a.windows,), device="cuda", generator=g)
        start = torch.randint(0, frame_count - a.frames, (a.windows,), device="cuda", generator=g)
        batch = window_batch(data, worlds, start)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        load(trainer, batch)
        loss_warp = trainer.step()
        wp.synchronize_device()
        t1 = time.perf_counter()
        with torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            loss = loss_fn(nerd, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if step > 10:
            t_warp += t1 - t0
            t_torch += t2 - t1
        if step % a.log_every == 0 or step == 1:
            log.append({"step": step, "warp": float(loss_warp.numpy()[0]), "torch": loss.item()})
            print(log[-1], flush=True)
    load(held_trainer, held)  # shares the trained parameters of the model
    held_warp = float(held_trainer.forward_only().numpy()[0])
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
        held_torch = LossOneStep()(nerd, held).item()
    result = {
        "steps": a.steps,
        "windows": a.windows,
        "frames": a.frames,
        "dtype": a.dtype,
        "optimizer": a.optimizer,
        "gpu": torch.cuda.get_device_name(),
        "log": log,
        "held_out": {"warp": held_warp, "torch": held_torch},
        "ms_per_step_with_data": {"warp": t_warp / (a.steps - 10) * 1e3, "torch": t_torch / (a.steps - 10) * 1e3},
    }
    print(json.dumps({k: v for k, v in result.items() if k != "log"}))
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
