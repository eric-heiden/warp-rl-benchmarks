# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mean of the rows of a ``(rows, features)`` float32 array (e.g. global average pooling over the spatial dimensions).

Every block reduces one row (coalesced reads, block reduction) instead of every thread reducing a row serially; the
backward pass (spreading the output gradients over the rows) is a hand-written kernel recorded on the active tape.
"""

from __future__ import annotations

import os

import warp as wp

_kernels: dict = {}


def _block_dim(features: int) -> int:
    for block_dim in (32, 64, 128):
        if features <= 4 * block_dim:
            return block_dim
    return 256


def usable(input: wp.array) -> bool:
    if os.environ.get("WARP_NN_FUSED_ROW_MEAN", "1") == "0":
        return False
    return input.device.is_cuda and input.dtype == wp.float32


def _create_kernels(block_dim: int):
    if block_dim in _kernels:
        return _kernels[block_dim]

    @wp.kernel(enable_backward=False, module="unique")
    def forward(x: wp.array2d[float], y: wp.array1d[float]):
        row, lane = wp.tid()
        s = float(0.0)
        for j in range(lane, x.shape[1], wp.static(block_dim)):
            s += x[row, j]
        total = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0)
        if lane == 0:
            y[row] = total / float(x.shape[1])

    @wp.kernel(enable_backward=False, module="unique")
    def backward(dy: wp.array1d[float], dx: wp.array2d[float]):
        row, lane = wp.tid()
        g = dy[row] / float(dx.shape[1])
        for j in range(lane, dx.shape[1], wp.static(block_dim)):
            dx[row, j] = dx[row, j] + g

    _kernels[block_dim] = (forward, backward)
    return _kernels[block_dim]


def row_mean(input: wp.array, output: wp.array) -> None:
    """``output[i] = mean(input[i, :])`` for the contiguous 2D ``input`` and 1D ``output`` (recorded on the tape)."""
    rows, features = input.shape
    if rows == 0:
        return
    block_dim = _block_dim(features)
    forward, backward = _create_kernels(block_dim)
    device = input.device
    wp.launch_tiled(
        forward, dim=[rows], inputs=[input], outputs=[output], block_dim=block_dim, device=device, record_tape=False
    )
    tape = wp._src.context.runtime.tape
    if tape is None or not input.requires_grad or input.grad is None or output.grad is None:
        return

    def adjoint():
        wp.launch_tiled(
            backward,
            dim=[rows],
            inputs=[output.grad],
            outputs=[input.grad],
            block_dim=block_dim,
            device=device,
            record_tape=False,
        )

    tape.record_func(adjoint, [input, output])
