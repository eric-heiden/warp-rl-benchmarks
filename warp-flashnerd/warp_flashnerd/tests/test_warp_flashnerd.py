# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""The Warp FlashNeRD against newton-neural's FlashNeRD: rolling steps and history, loss, gradients and optimizer
steps. Run with ``python -m unittest warp_flashnerd.tests.test_warp_flashnerd`` on a CUDA device."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import warp as wp
from newton_neural.backbones import BackboneFlash
from newton_neural.data import TrajectoryBatch
from newton_neural.tests.helpers import FRAME_DT, make_frames, make_nerd
from newton_neural.training import LossOneStep, create_optimizer

from warp_flashnerd import WarpFlashNeRD

# general kernels (heads of 8 features) and vectorized ones (heads of 64), with a span of one in between
CONFIGS = {
    "small": dict(head_count=2, head_dim=8, ffn_dim=16, spans=(3, 1, 4)),
    "wide": dict(head_count=4, head_dim=64, ffn_dim=96, spans=(4, 2)),
}
ROBOT = "quadruped"


def _nerd(config: str, readout: int = 16):
    nerd = make_nerd(ROBOT, "cuda", backbone=lambda: BackboneFlash(**CONFIGS[config]), readout_hidden_dim=readout)
    return nerd.eval()


def _features(nerd, frames) -> torch.Tensor:
    return nerd.system.features(frames).contiguous()


def _batch(nerd, windows: int, frames: int, seed: int, first: torch.Tensor):
    batch = TrajectoryBatch(make_frames(nerd, windows, frames, device="cuda", seed=seed), first, FRAME_DT)
    current, following = nerd.training_frames(batch.frames)
    x = _features(nerd, current)
    y = nerd.prediction.label(nerd.system, current, following)
    return batch, x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]).contiguous(), x.shape[1]


def _trainer(model, windows, frames, x, y, first, **options):
    trainer = model.trainer(windows, frames, **options)
    trainer.x.assign(wp.from_torch(x))
    trainer.y.assign(wp.from_torch(y))
    trainer.first.assign(wp.from_torch(first.int()))
    return trainer


@unittest.skipUnless(wp.is_cuda_available(), "needs a CUDA device")
class TestWarpFlashNeRD(unittest.TestCase):
    def setUp(self):
        self.tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    def tearDown(self):
        torch.backends.cuda.matmul.allow_tf32 = self.tf32

    def test_rolling_steps_and_history_match_predict_through_resets(self):
        for config in CONFIGS:
            with self.subTest(config=config):
                nerd = _nerd(config)
                worlds = 5
                stepper = WarpFlashNeRD(nerd, dtype="fp32").stepper(worlds)
                history = nerd.history(worlds)
                for t in range(12):
                    frames = make_frames(nerd, worlds, device="cuda", seed=t)
                    if t in (4, 9):
                        mask = torch.tensor([t == 4, False, True, False, t == 9], device="cuda")
                        nerd.reset_history(history, mask)
                        stepper.reset(wp.from_torch(mask))
                    with torch.no_grad():
                        expected = nerd.predict(frames, history)
                    stepper.x.assign(wp.from_torch(_features(nerd, frames)))
                    torch.testing.assert_close(wp.to_torch(stepper.step()), expected, rtol=2e-4, atol=2e-4)
                for name, value in stepper.history().items():
                    torch.testing.assert_close(value, history[name], rtol=1e-4, atol=1e-5, msg=name)

    def test_bf16_rolling_step_matches_eager_float32_within_the_stepper_tolerance(self):
        nerd = _nerd("wide", readout=64)
        worlds = 64
        stepper = WarpFlashNeRD(nerd, dtype="bf16").stepper(worlds)
        history = nerd.history(worlds)
        std = nerd.output_normalizer.std
        for t in range(6):
            frames = make_frames(nerd, worlds, device="cuda", seed=t)
            with torch.no_grad():
                expected = nerd.predict(frames, history) / std
            stepper.x.assign(wp.from_torch(_features(nerd, frames)))
            got = wp.to_torch(stepper.step()) / std
            error = ((got - expected).abs().max() / expected.abs().max().clamp_min(1.0)).item()
            self.assertLess(error, 1e-1)  # NeRDStepper's tolerance for bf16

    def test_loss_and_gradients_match_autograd(self):
        for config in CONFIGS:
            for error in ("absolute", "squared"):
                with self.subTest(config=config, error=error):
                    nerd = _nerd(config)
                    windows, frames = 6, 9
                    first = torch.tensor([True, False, False, True, False, False], device="cuda")
                    batch, x, y, frames = _batch(nerd, windows, frames, 0, first)
                    model = WarpFlashNeRD(nerd, dtype="fp32")
                    trainer = _trainer(model, windows, frames, x, y, first, absolute=error == "absolute")
                    grads = model.unpack(trainer.gradients_only())
                    nerd.zero_grad()
                    loss = LossOneStep(error=error)(nerd, batch)
                    loss.backward()
                    np.testing.assert_allclose(trainer.loss.numpy()[0], loss.item(), rtol=1e-5)
                    for name, param in nerd.network.named_parameters():
                        # a block of span one leaves its lag bias out of the graph: no gradient
                        expected = np.zeros(param.shape, np.float32) if param.grad is None else param.grad.cpu().numpy()
                        scale = max(np.abs(expected).max(), 1e-3)
                        np.testing.assert_allclose(grads[name] / scale, expected / scale, atol=5e-5, err_msg=name)

    def test_training_steps_match_create_optimizer(self):
        for config in CONFIGS:
            for name in ("muon", "adamw"):
                with self.subTest(config=config, optimizer=name):
                    nerd = _nerd(config)
                    windows, frames, lr = 48, 8, 3e-3  # more frames than any matrix has rows: full-rank gradients
                    first = torch.arange(windows, device="cuda") % 4 == 0
                    model = WarpFlashNeRD(nerd, dtype="fp32")
                    optimizer = create_optimizer(nerd, name, lr=lr, weight_decay=0.01)
                    trainer = None
                    for step in range(3):
                        batch, x, y, frames_ = _batch(nerd, windows, frames, step, first)
                        if trainer is None:
                            trainer = _trainer(model, windows, frames_, x, y, first, optimizer=name, lr=lr)
                        trainer.x.assign(wp.from_torch(x))
                        trainer.y.assign(wp.from_torch(y))
                        loss_warp = trainer.step().numpy()[0]
                        optimizer.zero_grad()
                        loss = LossOneStep()(nerd, batch)
                        loss.backward()
                        optimizer.step()
                        # Muon rounds its steps in bfloat16 differently on each side (see the accuracy test)
                        np.testing.assert_allclose(loss_warp, loss.item(), rtol=1e-4 if name == "adamw" else 3e-3)
                    if name == "muon":
                        continue
                    params = model.unpack()
                    for pname, param in nerd.network.named_parameters():
                        # AdamW scales each entry by its own gradient history, so near-zero gradients move by a
                        # sizable fraction of a step on summation-order differences: bound by 5% of three steps
                        np.testing.assert_allclose(
                            params[pname], param.detach().cpu().numpy(), atol=0.05 * lr * 3, err_msg=pname
                        )

    def test_muon_step_is_as_accurate_as_pytorch(self):
        """Muon's Newton-Schulz iteration runs in bfloat16, which leaves 5-50% of each step to rounding on both sides.
        From the same gradients, the Warp step must be as close to a float64 Muon step as PyTorch's is."""
        for config in CONFIGS:
            with self.subTest(config=config):
                nerd = _nerd(config)
                windows, frames, lr, decay = 48, 8, 3e-3, 0.01
                first = torch.zeros(windows, dtype=torch.bool, device="cuda")
                _, x, y, frames = _batch(nerd, windows, frames, 0, first)
                model = WarpFlashNeRD(nerd, dtype="fp32")
                trainer = _trainer(model, windows, frames, x, y, first, optimizer="muon", lr=lr, weight_decay=decay)
                net = nerd.network
                start = {n: p.detach().cpu().double().numpy() for n, p in net.named_parameters()}
                trainer.step()
                grads, stepped = model.unpack(trainer.g), model.unpack()
                for n, p in net.named_parameters():
                    p.grad = torch.from_numpy(grads[n]).cuda()
                create_optimizer(nerd, "muon", lr=lr, weight_decay=decay).step()
                a, b, c = 3.4445, -4.7750, 2.0315
                error_warp = error_torch = 0.0
                for param in net.hidden_weights():
                    pname = next(n for n, p in net.named_parameters() if p is param)
                    g = grads[pname].astype(np.float64)
                    ahead = g + 0.95 * (0.05 * g - g)  # Nesterov look-ahead of the first step
                    m = ahead.T if ahead.shape[0] > ahead.shape[1] else ahead
                    m = m / np.linalg.norm(m)
                    for _ in range(5):
                        gram = m @ m.T
                        m = a * m + (b * gram + c * gram @ gram) @ m
                    m = m.T if ahead.shape[0] > ahead.shape[1] else m
                    change = start[pname] * -lr * decay - lr * 0.2 * np.sqrt(max(ahead.shape)) * m
                    error_warp += np.square(stepped[pname] - start[pname] - change).sum()
                    error_torch += np.square(param.detach().cpu().double().numpy() - start[pname] - change).sum()
                self.assertLessEqual(np.sqrt(error_warp), 1.1 * np.sqrt(error_torch))

    def test_mixed_precision_loss_matches_autocast(self):
        nerd = _nerd("wide", readout=64)
        windows, frames = 8, 16
        first = torch.zeros(windows, dtype=torch.bool, device="cuda")
        batch, x, y, frames = _batch(nerd, windows, frames, 0, first)
        trainer = _trainer(WarpFlashNeRD(nerd, dtype="bf16"), windows, frames, x, y, first)
        with torch.autocast("cuda", torch.bfloat16):
            loss = LossOneStep()(nerd, batch)
        np.testing.assert_allclose(trainer.forward_only().numpy()[0], loss.item(), rtol=2e-2)

    def test_store_round_trips_the_parameters(self):
        nerd = _nerd("small")
        before = {n: p.detach().clone() for n, p in nerd.network.named_parameters()}
        model = WarpFlashNeRD(nerd, dtype="fp32")
        with torch.no_grad():
            for p in nerd.network.parameters():
                p.zero_()
        model.store(nerd)
        for name, param in nerd.network.named_parameters():
            torch.testing.assert_close(param, before[name], rtol=0, atol=0, msg=name)

    def test_contact_injection_is_rejected(self):
        from newton_neural.tests.extensions import ContactInputRootHeight  # noqa: PLC0415

        nerd = make_nerd(ROBOT, "cuda", contact_input=ContactInputRootHeight())
        with self.assertRaises(NotImplementedError):
            WarpFlashNeRD(nerd)


if __name__ == "__main__":
    unittest.main()
