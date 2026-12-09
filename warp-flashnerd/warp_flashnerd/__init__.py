# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""FlashNeRD of newton-neural in Warp: the rolling inference step and the whole training step, each one CUDA graph.

Runs with the released ``warp-lang`` package; the GEMMs are :func:`warp_nn.linalg.gemm` (cuBLASLt). A
:class:`WarpFlashNeRD` copies the parameters and normalization of a newton-neural :class:`FlashNeRD`, and back::

    import warp as wp
    from newton_neural.models import FlashNeRD
    from warp_flashnerd import WarpFlashNeRD

    nerd = FlashNeRD.load("robot.pt", device="cuda")
    model = WarpFlashNeRD(nerd, dtype="bf16")
    stepper = model.stepper(worlds=4096)
    stepper.x.assign(wp.from_torch(nerd.system.features(frames)))  # [worlds, features]
    prediction = stepper.step()  # [worlds, outputs], as nerd.predict(frames, history)

    trainer = model.trainer(windows=2048, frames=32, lr=2e-3)
    trainer.x.assign(...)  # [windows * frames, features]: nerd.system.features(current)
    trainer.y.assign(...)  # [windows * frames, outputs]: nerd.prediction.label(nerd.system, current, following)
    loss = trainer.step()
    model.store(nerd)
"""

from ._model import FlashConfig, FlashStepper, FlashTrainer, WarpFlashNeRD

__all__ = ["FlashConfig", "FlashStepper", "FlashTrainer", "WarpFlashNeRD"]
