# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused (single-kernel) softmax and log-softmax over the last dimension of float32 arrays.

Every block processes one row of a ``(rows, features)`` view: its threads read the row once (coalesced, each thread
keeping its elements in registers), compute the maximum and the sum of exponentials with block reductions and write
the outputs. The backward pass is a hand-written kernel recorded on the active ``wp.Tape``, which only reads the
outputs and their gradients.
"""

from __future__ import annotations

import os

import warp as wp

MAX_ELEMENTS_PER_THREAD = 16

_kernels: dict = {}


def _block_dim(features: int, forward: bool = False) -> int | None:
    if forward and features <= 256:
        return 32  # one warp per row (no inter-warp synchronization in the reductions)
    for block_dim in (32, 64, 128, 256):
        if features <= 4 * block_dim:
            return block_dim
    return 256 if features <= MAX_ELEMENTS_PER_THREAD * 256 else None


def usable(input: wp.array, features: int) -> bool:
    if os.environ.get("WARP_NN_FUSED_SOFTMAX", "1") == "0":
        return False
    return input.device.is_cuda and input.dtype == wp.float32 and _block_dim(features) is not None


def _create_kernels(features: int, log: bool, BD: int):
    key = (features, log, BD)
    if key in _kernels:
        return _kernels[key]
    K = (features + BD - 1) // BD
    F = features
    FULL = F % BD == 0

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": K + 1})
    def forward(x: wp.array2d[float], y: wp.array2d[float]):
        row, lane = wp.tid()
        v = wp.vector(dtype=float, length=wp.static(K))
        m = float(-3.0e38)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            v[k] = float(-3.0e38)
            if wp.static(FULL) or j < wp.static(F):
                v[k] = x[row, j]
            m = wp.max(m, v[k])
        m = wp.tile_extract(wp.tile_max(wp.tile(m)), 0)
        s = float(0.0)
        for k in range(wp.static(K)):
            v[k] = wp.exp(v[k] - m)
            s += v[k]
        s = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0)
        if wp.static(log):
            offset = m + wp.log(s)
            for k in range(wp.static(K)):
                j = lane + k * wp.static(BD)
                if wp.static(FULL) or j < wp.static(F):
                    y[row, j] = x[row, j] - offset
        else:
            inv = 1.0 / s
            for k in range(wp.static(K)):
                j = lane + k * wp.static(BD)
                if wp.static(FULL) or j < wp.static(F):
                    y[row, j] = v[k] * inv

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": K + 1})
    def backward(y: wp.array2d[float], dy: wp.array2d[float], dx: wp.array2d[float]):
        row, lane = wp.tid()
        yv = wp.vector(dtype=float, length=wp.static(K))
        gv = wp.vector(dtype=float, length=wp.static(K))
        s = float(0.0)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                yv[k] = y[row, j]
                gv[k] = dy[row, j]
                if wp.static(log):
                    s += gv[k]  # d logsoftmax: dx = dy - softmax * sum(dy)
                else:
                    s += gv[k] * yv[k]  # d softmax: dx = y * (dy - sum(dy * y))
        s = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                if wp.static(log):
                    d = gv[k] - wp.exp(yv[k]) * s
                else:
                    d = yv[k] * (gv[k] - s)
                dx[row, j] = dx[row, j] + d

    _kernels[key] = (forward, backward)
    return _kernels[key]


def softmax_rows(input: wp.array, output: wp.array, *, log: bool) -> None:
    """(Log-)softmax of the rows of the contiguous 2D ``input`` (recording the backward pass on the active tape)."""
    rows, features = input.shape
    if rows == 0:
        return
    device = input.device
    BD = _block_dim(features, forward=True)
    forward = _create_kernels(features, log, BD)[0]
    wp.launch_tiled(
        forward, dim=[rows], inputs=[input], outputs=[output], block_dim=BD, device=device, record_tape=False
    )
    BD = _block_dim(features)
    backward = _create_kernels(features, log, BD)[1]
    tape = wp._src.context.runtime.tape
    if tape is None or not input.requires_grad or input.grad is None or output.grad is None:
        return

    def adjoint():
        wp.launch_tiled(
            backward,
            dim=[rows],
            inputs=[output, output.grad],
            outputs=[input.grad],
            block_dim=BD,
            device=device,
            record_tape=False,
        )

    tape.record_func(adjoint, [input, output])
