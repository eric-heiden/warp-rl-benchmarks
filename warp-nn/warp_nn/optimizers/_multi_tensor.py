# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-tensor (fused) optimizer kernels.

Rather than launching one kernel per parameter array (and per gradient array for the gradient clipping), a single
kernel updates all the parameters: the arrays are described by a table of pointers, and every block processes a
chunk of one of the arrays (found with a binary search over the cumulative block counts).
"""

from __future__ import annotations

import os

import numpy as np
import warp as wp

BLOCK_DIM = 256
ELEMENTS_PER_THREAD = 4
ELEMENTS_PER_BLOCK = BLOCK_DIM * ELEMENTS_PER_THREAD


def usable(arrays: list[wp.array], device: wp.Device) -> bool:
    if os.environ.get("WARP_NN_FUSED_OPTIMIZER", "1") == "0":
        return False
    return (
        device.is_cuda
        and len(arrays) > 0
        and all(a.dtype == wp.float32 and a.is_contiguous and a.device == device for a in arrays)
    )


class TensorTable:
    """Pointers and sizes of groups of (1D, contiguous, float32) arrays, e.g. ``[parameters, gradients, m1, m2]``."""

    def __init__(self, groups: list[list[wp.array]], device: wp.Device):
        sizes = [a.size for a in groups[0]]
        blocks = [(s + ELEMENTS_PER_BLOCK - 1) // ELEMENTS_PER_BLOCK for s in sizes]
        starts = np.concatenate([[0], np.cumsum(blocks)]).astype(np.int32)
        self.total_blocks = int(starts[-1])
        self.block_start = wp.array(starts, dtype=wp.int32, device=device)
        self.sizes = wp.array(np.array(sizes, dtype=np.int32), dtype=wp.int32, device=device)
        ptrs = np.array([[a.ptr for a in group] for group in groups], dtype=np.uint64).T.copy()
        self.ptrs = wp.array(ptrs, dtype=wp.uint64, device=device)
        self._arrays = groups  # keep the arrays alive


@wp.func
def _find_tensor(block_start: wp.array1d[wp.int32], b: int) -> int:
    lo = int(0)
    hi = block_start.shape[0] - 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if block_start[mid] <= b:
            lo = mid
        else:
            hi = mid - 1
    return lo


@wp.kernel(enable_backward=False, module="unique")
def _prologue_kernel(timestep: wp.array1d[float], sum_squares: wp.array1d[float]):
    timestep[0] = timestep[0] + 1.0
    sum_squares[0] = 0.0


@wp.kernel(enable_backward=False, module="unique")
def _sum_squares_kernel(
    ptrs: wp.array2d[wp.uint64],
    sizes: wp.array1d[wp.int32],
    block_start: wp.array1d[wp.int32],
    column: int,
    sum_squares: wp.array1d[float],
):
    b, lane = wp.tid()
    t = _find_tensor(block_start, b)
    n = sizes[t]
    g = wp.array(ptr=ptrs[t, column], shape=(n,), dtype=float)
    base = (b - block_start[t]) * wp.static(ELEMENTS_PER_BLOCK)
    s = float(0.0)
    for k in range(wp.static(ELEMENTS_PER_THREAD)):
        i = base + k * wp.static(BLOCK_DIM) + lane
        if i < n:
            s += g[i] * g[i]
    total = wp.tile_sum(wp.tile(s))
    if lane == 0:
        wp.atomic_add(sum_squares, 0, wp.tile_extract(total, 0))


def create_adam_kernel(betas: tuple[float, float], eps: float):
    b1, b2 = float(betas[0]), float(betas[1])

    @wp.kernel(enable_backward=False, module="unique")
    def adam(
        ptrs: wp.array2d[wp.uint64],  # columns: parameters, gradients, m1, m2
        sizes: wp.array1d[wp.int32],
        block_start: wp.array1d[wp.int32],
        timestep: wp.array1d[float],
        lr: wp.array1d[float],
        sum_squares: wp.array1d[float],
        max_norm: float,
        clip: int,
    ):
        b, lane = wp.tid()
        t = _find_tensor(block_start, b)
        n = sizes[t]
        p = wp.array(ptr=ptrs[t, 0], shape=(n,), dtype=float)
        g = wp.array(ptr=ptrs[t, 1], shape=(n,), dtype=float)
        m1 = wp.array(ptr=ptrs[t, 2], shape=(n,), dtype=float)
        m2 = wp.array(ptr=ptrs[t, 3], shape=(n,), dtype=float)
        scale = float(1.0)
        if clip != 0:
            norm = wp.sqrt(sum_squares[0])
            if norm > max_norm:
                scale = max_norm / norm
        step = timestep[0]
        c1 = 1.0 / (1.0 - wp.pow(wp.static(b1), step))
        c2 = 1.0 / (1.0 - wp.pow(wp.static(b2), step))
        rate = lr[0]
        base = (b - block_start[t]) * wp.static(ELEMENTS_PER_BLOCK)
        for k in range(wp.static(ELEMENTS_PER_THREAD)):
            i = base + k * wp.static(BLOCK_DIM) + lane
            if i < n:
                gi = g[i]
                if clip != 0:
                    gi = gi * scale
                    g[i] = gi  # the gradients are clipped in-place
                v1 = wp.static(b1) * m1[i] + wp.static(1.0 - b1) * gi
                v2 = wp.static(b2) * m2[i] + wp.static(1.0 - b2) * gi * gi
                m1[i] = v1
                m2[i] = v2
                p[i] = p[i] - rate * (v1 * c1) / (wp.sqrt(v2 * c2) + wp.static(eps))

    return adam


def launch_adam(table: TensorTable, kernel, timestep, lr, sum_squares, max_norm: float | None, device) -> None:
    """Launch the fused gradient clipping (if ``max_norm`` is given) and Adam update of all the arrays."""
    wp.launch(_prologue_kernel, dim=1, inputs=[timestep, sum_squares], device=device, block_dim=1)
    if max_norm is not None:
        wp.launch_tiled(
            _sum_squares_kernel,
            dim=[table.total_blocks],
            inputs=[table.ptrs, table.sizes, table.block_start, 1, sum_squares],
            block_dim=BLOCK_DIM,
            device=device,
        )
    wp.launch_tiled(
        kernel,
        dim=[table.total_blocks],
        inputs=[
            table.ptrs,
            table.sizes,
            table.block_start,
            timestep,
            lr,
            sum_squares,
            float(max_norm or 0.0),
            int(max_norm is not None),
        ],
        block_dim=BLOCK_DIM,
        device=device,
    )
