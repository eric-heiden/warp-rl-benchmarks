# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch normalization of ``(batch, features)`` float32 inputs with batch statistics, in three kernels per pass.

Forward: per-feature (shifted) sums accumulated by blocks of 32 features x 8 row groups (coalesced reads, a few
atomic additions per block), a per-feature finalization (statistics, running estimates, scale and shift) and the
normalization. The backward pass mirrors it (sums of the output gradients and of their products with the centered
inputs, a per-feature finalization that also accumulates the weight and bias gradients, and the input gradients) and
is recorded on the active ``wp.Tape`` as a custom function.
"""

from __future__ import annotations

import os

import warp as wp

FEATURES_PER_BLOCK = 32
ROW_GROUPS = 8


def usable(input: wp.array) -> bool:
    if os.environ.get("WARP_NN_FUSED_BATCH_NORM", "1") == "0":
        return False
    return input.device.is_cuda and input.dtype == wp.float32 and input.ndim == 2


@wp.kernel(enable_backward=False, module="unique")
def _sums_kernel(
    x: wp.array2d[float],
    rows_per_block: int,
    sum1: wp.array1d[float],
    sum2: wp.array1d[float],
):
    # sums of (x - pivot) and (x - pivot)^2 per feature, with the first row as the pivot (shifted data algorithm)
    bc, br, lane = wp.tid()
    c = bc * wp.static(FEATURES_PER_BLOCK) + lane % wp.static(FEATURES_PER_BLOCK)
    if c >= x.shape[1]:
        return
    pivot = x[0, c]
    start = br * rows_per_block
    end = wp.min(start + rows_per_block, x.shape[0])
    s1 = float(0.0)
    s2 = float(0.0)
    for n in range(start + lane // wp.static(FEATURES_PER_BLOCK), end, wp.static(ROW_GROUPS)):
        d = x[n, c] - pivot
        s1 += d
        s2 += d * d
    wp.atomic_add(sum1, c, s1)
    wp.atomic_add(sum2, c, s2)


@wp.kernel(enable_backward=False, module="unique")
def _finalize_kernel(
    x: wp.array2d[float],
    weight: wp.array1d[float],
    bias: wp.array1d[float],
    eps: float,
    momentum: float,
    update_running: int,
    sum1: wp.array1d[float],
    sum2: wp.array1d[float],
    mean: wp.array1d[float],
    rstd: wp.array1d[float],
    scale: wp.array1d[float],
    shift: wp.array1d[float],
    running_mean: wp.array1d[float],
    running_var: wp.array1d[float],
):
    c = wp.tid()
    count = float(x.shape[0])
    m1 = sum1[c] / count
    var = wp.max(sum2[c] / count - m1 * m1, 0.0)
    mu = x[0, c] + m1
    r = 1.0 / wp.sqrt(var + eps)
    sum1[c] = 0.0  # ready for the next pass
    sum2[c] = 0.0
    mean[c] = mu
    rstd[c] = r
    a = r
    if weight:
        a = weight[c] * r
    b = -mu * a
    if bias:
        b = b + bias[c]
    scale[c] = a
    shift[c] = b
    if update_running != 0:
        running_mean[c] = (1.0 - momentum) * running_mean[c] + momentum * mu
        running_var[c] = (1.0 - momentum) * running_var[c] + momentum * var * count / (count - 1.0)


@wp.kernel(enable_backward=False, module="unique")
def _normalize_kernel(x: wp.array2d[float], scale: wp.array1d[float], shift: wp.array1d[float], y: wp.array2d[float]):
    n, c = wp.tid()
    y[n, c] = x[n, c] * scale[c] + shift[c]


@wp.kernel(enable_backward=False, module="unique")
def _grad_sums_kernel(
    x: wp.array2d[float],
    dy: wp.array2d[float],
    mean: wp.array1d[float],
    rows_per_block: int,
    sum1: wp.array1d[float],
    sum2: wp.array1d[float],
):
    bc, br, lane = wp.tid()
    c = bc * wp.static(FEATURES_PER_BLOCK) + lane % wp.static(FEATURES_PER_BLOCK)
    if c >= x.shape[1]:
        return
    mu = mean[c]
    start = br * rows_per_block
    end = wp.min(start + rows_per_block, x.shape[0])
    s1 = float(0.0)
    s2 = float(0.0)
    for n in range(start + lane // wp.static(FEATURES_PER_BLOCK), end, wp.static(ROW_GROUPS)):
        g = dy[n, c]
        s1 += g
        s2 += g * (x[n, c] - mu)
    wp.atomic_add(sum1, c, s1)
    wp.atomic_add(sum2, c, s2)


@wp.kernel(enable_backward=False, module="unique")
def _grad_finalize_kernel(
    weight: wp.array1d[float],
    count: float,
    rstd: wp.array1d[float],
    sum1: wp.array1d[float],
    sum2: wp.array1d[float],
    coefficients: wp.array2d[float],
    dweight: wp.array1d[float],
    dbias: wp.array1d[float],
):
    c = wp.tid()
    r = rstd[c]
    sg = sum1[c]  # sum of dy
    sgx = sum2[c] * r  # sum of dy * x_hat
    sum1[c] = 0.0
    sum2[c] = 0.0
    if dbias:
        dbias[c] = dbias[c] + sg
    if dweight:
        dweight[c] = dweight[c] + sgx
    a = r
    if weight:
        a = weight[c] * r
    coefficients[c, 0] = a
    coefficients[c, 1] = sg / count
    coefficients[c, 2] = sgx / count


@wp.kernel(enable_backward=False, module="unique")
def _input_grad_kernel(
    x: wp.array2d[float],
    dy: wp.array2d[float],
    mean: wp.array1d[float],
    rstd: wp.array1d[float],
    coefficients: wp.array2d[float],
    dx: wp.array2d[float],
):
    n, c = wp.tid()
    xh = (x[n, c] - mean[c]) * rstd[c]
    dx[n, c] = dx[n, c] + coefficients[c, 0] * (dy[n, c] - coefficients[c, 1] - xh * coefficients[c, 2])


class FusedBatchNorm:
    """Buffers and launches of the fused batch normalization of a given input shape."""

    def __init__(self, rows: int, features: int, device: wp.Device):
        self.sum1 = wp.zeros(features, dtype=wp.float32, device=device)
        self.sum2 = wp.zeros(features, dtype=wp.float32, device=device)
        self.mean = wp.empty(features, dtype=wp.float32, device=device)
        self.rstd = wp.empty(features, dtype=wp.float32, device=device)
        self.scale = wp.empty(features, dtype=wp.float32, device=device)
        self.shift = wp.empty(features, dtype=wp.float32, device=device)
        self.coefficients = wp.empty((features, 3), dtype=wp.float32, device=device)
        feature_blocks = (features + FEATURES_PER_BLOCK - 1) // FEATURES_PER_BLOCK
        row_blocks = max(1, min((rows + 63) // 64, (8 * device.sm_count + feature_blocks - 1) // feature_blocks))
        self.rows_per_block = (rows + row_blocks - 1) // row_blocks
        self.grid = [feature_blocks, (rows + self.rows_per_block - 1) // self.rows_per_block]
        self.device = device

    def __call__(self, input, weight, bias, eps, momentum, running_mean, running_var, output) -> None:
        device = self.device
        launch = {"device": device, "record_tape": False}
        wp.launch_tiled(
            _sums_kernel,
            dim=self.grid,
            inputs=[input, self.rows_per_block],
            outputs=[self.sum1, self.sum2],
            block_dim=FEATURES_PER_BLOCK * ROW_GROUPS,
            **launch,
        )
        update_running = running_mean is not None
        wp.launch(
            _finalize_kernel,
            dim=input.shape[1],
            inputs=[input, weight, bias, eps, momentum, int(update_running), self.sum1, self.sum2],
            outputs=[self.mean, self.rstd, self.scale, self.shift, running_mean, running_var],
            **launch,
        )
        wp.launch(_normalize_kernel, dim=input.shape, inputs=[input, self.scale, self.shift], outputs=[output], **launch)
        tape = wp._src.context.runtime.tape
        if tape is None or output.grad is None:
            return
        tracked = [a for a in (input, weight, bias) if a is not None and a.requires_grad and a.grad is not None]
        if not tracked:
            return
        dx = input.grad if input.requires_grad else None
        dweight = weight.grad if weight is not None and weight.requires_grad else None
        dbias = bias.grad if bias is not None and bias.requires_grad else None

        def adjoint():
            dy = output.grad
            wp.launch_tiled(
                _grad_sums_kernel,
                dim=self.grid,
                inputs=[input, dy, self.mean, self.rows_per_block],
                outputs=[self.sum1, self.sum2],
                block_dim=FEATURES_PER_BLOCK * ROW_GROUPS,
                **launch,
            )
            wp.launch(
                _grad_finalize_kernel,
                dim=input.shape[1],
                inputs=[weight, float(input.shape[0]), self.rstd, self.sum1, self.sum2],
                outputs=[self.coefficients, dweight, dbias],
                **launch,
            )
            if dx is not None:
                wp.launch(
                    _input_grad_kernel,
                    dim=input.shape,
                    inputs=[input, dy, self.mean, self.rstd, self.coefficients],
                    outputs=[dx],
                    **launch,
                )

        tape.record_func(adjoint, [*tracked, output])
