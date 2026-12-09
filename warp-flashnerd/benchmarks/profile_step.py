# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Per-kernel GPU times of one Warp FlashNeRD rolling step or training step (Warp's CUDA activity timing).

    python profile_step.py step --worlds 4096 --dtype bf16
    python profile_step.py train --windows 2048 --dtype bf16
"""

from __future__ import annotations

import argparse
import collections
import json

import torch
import warp as wp

from bench import build, step_frames, train_batch  # noqa: E402

from warp_flashnerd import WarpFlashNeRD


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=("step", "train"))
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--worlds", type=int, default=4096)
    p.add_argument("--windows", type=int, default=2048)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--optimizer", default="muon")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    wp.config.quiet = True
    wp.init()
    nerd = build()
    model = WarpFlashNeRD(nerd, dtype=a.dtype, tf32=True)
    if a.task == "step":
        _, features = step_frames(nerd.eval(), a.worlds)
        runner = model.stepper(a.worlds)
        runner.x.assign(wp.from_torch(features))
        record = runner._record
    else:
        batch, features, labels = train_batch(nerd, a)
        runner = model.trainer(a.windows, a.frames, optimizer=a.optimizer)
        runner.x.assign(wp.from_torch(features.reshape(-1, features.shape[-1])))
        runner.y.assign(wp.from_torch(labels.reshape(-1, labels.shape[-1])))
        runner.first.assign(wp.from_torch(batch.episode_start.int()))
        record = runner._record
    runner.run()  # compile and plan
    wp.synchronize_device()
    totals: dict[str, float] = collections.defaultdict(float)
    for _ in range(a.repeats):
        wp.timing_begin(cuda_filter=wp.TIMING_ALL)
        record()
        wp.synchronize_device()
        for r in wp.timing_end():
            totals[r.name] += r.elapsed / a.repeats
    total = sum(totals.values())
    rows = sorted(totals.items(), key=lambda kv: -kv[1])
    for name, ms in rows:
        print(f"{ms * 1e3:9.1f} us  {100 * ms / total:5.1f}%  {name}")
    print(f"{total * 1e3:9.1f} us  total GPU time ({torch.cuda.get_device_name()})")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"task": a.task, "dtype": a.dtype, "kernels_ms": dict(rows), "total_ms": total}, f, indent=1)


if __name__ == "__main__":
    main()
