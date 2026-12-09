# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fused (single-kernel) row normalization for layer, RMS, group and instance normalization.

Every block normalizes one row of a ``(rows, features)`` view: its threads read the row once (coalesced, each thread
keeping its elements in registers), compute the statistics with block reductions and write the normalized row. The
backward pass is a hand-written kernel recorded on the active ``wp.Tape`` (rather than the adjoints of the generic
moments and normalization kernels): every block accumulates the gradients of the weight and bias over a range of
rows in registers and adds them to the parameter gradients once.

Rows can be groups of channels (group and instance normalization): with ``groups`` groups per sample (row
``n * groups + g`` holds the channels ``g * channels_per_group ...`` of sample ``n``, each with ``inner`` contiguous
elements), the affine parameters are indexed by channel instead of by feature.
"""

from __future__ import annotations

import os

import warp as wp

MAX_ELEMENTS_PER_THREAD = 16
"""Largest number of elements of a row held (in registers) by every thread."""

_kernels: dict = {}


def _block_dim(features: int, inner: int, forward: bool = False) -> int | None:
    candidates = [bd for bd in (32, 64, 128, 256) if inner == 1 or inner % bd == 0] or [32, 64, 128, 256]
    if forward and features <= 256 and candidates[0] == 32:
        return 32  # one warp per row (no inter-warp synchronization in the reductions)
    for block_dim in candidates:
        if features <= 4 * block_dim:
            return block_dim
    block_dim = candidates[-1]
    return block_dim if features <= MAX_ELEMENTS_PER_THREAD * block_dim else None


def usable(input: wp.array, features: int, inner: int = 1) -> bool:
    """Whether the fused kernels can normalize the rows of this (contiguous float32 CUDA) input."""
    if os.environ.get("WARP_NN_FUSED_NORM", "1") == "0":
        return False
    return input.device.is_cuda and input.dtype == wp.float32 and _block_dim(features, inner) is not None


def _create_kernels(features: int, centered: bool, use_weight: bool, use_bias: bool, groups: int, inner: int, BD: int):
    key = (features, centered, use_weight, use_bias, groups, inner, BD)
    if key in _kernels:
        return _kernels[key]
    K = (features + BD - 1) // BD
    F = features
    FULL = F % BD == 0
    G = groups
    INNER = inner
    CPG = features // inner  # channels per group (row)
    # the elements k of all the threads belong to the same channel: reduce the parameter gradients over the block
    UNIFORM = inner > 1 and inner % BD == 0
    inv_f = 1.0 / F

    @wp.func
    def channel(g: int, j: int):
        if wp.static(INNER == 1 and G == 1):
            return j
        return g * wp.static(CPG) + j // wp.static(INNER)

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": K + 1})
    def forward(
        x: wp.array2d[float],
        weight: wp.array1d[float],
        bias: wp.array1d[float],
        eps: float,
        y: wp.array2d[float],
        mean_out: wp.array1d[float],
        rstd_out: wp.array1d[float],
    ):
        row, lane = wp.tid()
        g = row % wp.static(G)
        v = wp.vector(dtype=float, length=wp.static(K))
        mean = float(0.0)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                v[k] = x[row, j]
        if wp.static(centered):
            s = float(0.0)
            for k in range(wp.static(K)):
                s += v[k]
            mean = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0) * wp.static(inv_f)
        q = float(0.0)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                d = v[k] - mean
                q += d * d
        var = wp.tile_extract(wp.tile_sum(wp.tile(q)), 0) * wp.static(inv_f)
        rstd = 1.0 / wp.sqrt(var + eps)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                o = (v[k] - mean) * rstd
                if wp.static(use_weight):
                    o = o * weight[channel(g, j)]
                if wp.static(use_bias):
                    o = o + bias[channel(g, j)]
                y[row, j] = o
        if lane == 0:
            if wp.static(centered):
                mean_out[row] = mean
            rstd_out[row] = rstd

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": K + 1})
    def backward(
        x: wp.array2d[float],
        weight: wp.array1d[float],
        mean_in: wp.array1d[float],
        rstd_in: wp.array1d[float],
        dy: wp.array2d[float],
        samples_per_block: int,
        flags: wp.vec3i,  # whether to accumulate dx, dweight, dbias
        dx: wp.array2d[float],
        dweight: wp.array1d[float],
        dbias: wp.array1d[float],
    ):
        blk, lane = wp.tid()
        # every block processes the rows of one group of a range of samples
        g = blk % wp.static(G)
        samples = x.shape[0] // wp.static(G)
        start = (blk // wp.static(G)) * samples_per_block
        end = wp.min(start + samples_per_block, samples)
        dw = wp.vector(dtype=float, length=wp.static(K))
        db = wp.vector(dtype=float, length=wp.static(K))
        w = wp.vector(dtype=float, length=wp.static(K))
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            w[k] = 1.0
            if wp.static(use_weight):
                if wp.static(FULL) or j < wp.static(F):
                    w[k] = weight[channel(g, j)]
        for n in range(start, end):
            row = n * wp.static(G) + g
            mean = float(0.0)
            if wp.static(centered):
                mean = mean_in[row]
            rstd = rstd_in[row]
            xh = wp.vector(dtype=float, length=wp.static(K))
            gr = wp.vector(dtype=float, length=wp.static(K))
            sg = float(0.0)
            sgx = float(0.0)
            for k in range(wp.static(K)):
                j = lane + k * wp.static(BD)
                if wp.static(FULL) or j < wp.static(F):
                    xh[k] = (x[row, j] - mean) * rstd
                    d = dy[row, j]
                    dw[k] += d * xh[k]
                    db[k] += d
                    gr[k] = d * w[k]
                    sg += gr[k]
                    sgx += gr[k] * xh[k]
            if wp.static(centered):
                sg = wp.tile_extract(wp.tile_sum(wp.tile(sg)), 0) * wp.static(inv_f)
            sgx = wp.tile_extract(wp.tile_sum(wp.tile(sgx)), 0) * wp.static(inv_f)
            if flags[0] != 0:
                for k in range(wp.static(K)):
                    j = lane + k * wp.static(BD)
                    if wp.static(FULL) or j < wp.static(F):
                        r = gr[k] - xh[k] * sgx
                        if wp.static(centered):
                            r = r - sg
                        dx[row, j] = dx[row, j] + rstd * r
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(UNIFORM):
                # all the threads' elements k belong to the same channel
                c = channel(g, k * wp.static(BD))
                if flags[1] != 0:
                    sw = wp.tile_extract(wp.tile_sum(wp.tile(dw[k])), 0)
                    if lane == 0:
                        wp.atomic_add(dweight, c, sw)
                if flags[2] != 0:
                    sb = wp.tile_extract(wp.tile_sum(wp.tile(db[k])), 0)
                    if lane == 0:
                        wp.atomic_add(dbias, c, sb)
            elif wp.static(FULL) or j < wp.static(F):
                if flags[1] != 0:
                    wp.atomic_add(dweight, channel(g, j), dw[k])
                if flags[2] != 0:
                    wp.atomic_add(dbias, channel(g, j), db[k])

    _kernels[key] = (forward, backward)
    return _kernels[key]


def normalize_rows(
    input: wp.array,
    output: wp.array,
    mean: wp.array | None,
    rstd: wp.array,
    *,
    weight: wp.array | None,
    bias: wp.array | None,
    eps: float,
    groups: int = 1,
    inner: int = 1,
) -> None:
    """Normalize the rows of the 2D ``input`` into ``output`` (recording the backward pass on the active tape).

    :param input: The (contiguous) ``(rows, features)`` input.
    :param output: The ``(rows, features)`` output.
    :param mean: The ``(rows,)`` array receiving the means (``None`` for RMS normalization: no centering).
    :param rstd: The ``(rows,)`` array receiving the reciprocal standard deviations.
    :param weight: The weights (per feature, or per channel if ``inner > 1`` or ``groups > 1``), or ``None``.
    :param bias: The biases (like the weights), or ``None``.
    :param eps: The value added to the variance.
    :param groups: The number of rows per sample (row ``n * groups + g`` is group ``g`` of sample ``n``).
    :param inner: The number of contiguous elements per channel.
    """
    rows, features = input.shape
    centered = mean is not None
    options = (features, centered, weight is not None, bias is not None, groups, inner)
    device = input.device
    if rows > 0:
        BD = _block_dim(features, inner, forward=True)
        forward = _create_kernels(*options, BD)[0]
        wp.launch_tiled(
            forward,
            dim=[rows],
            inputs=[input, weight, bias, eps],
            outputs=[output, mean, rstd],
            block_dim=BD,
            device=device,
            record_tape=False,
        )
    tape = wp._src.context.runtime.tape
    if tape is None or rows == 0:
        return
    tracked = [a for a in (input, weight, bias, output) if a is not None and a.requires_grad and a.grad is not None]
    if not any(a is not output for a in tracked) or output.grad is None:
        return
    samples = rows // groups
    chunks = max(1, min(samples, (16 * device.sm_count) // groups))
    samples_per_block = (samples + chunks - 1) // chunks
    blocks = groups * ((samples + samples_per_block - 1) // samples_per_block)
    grads = [a.grad if a is not None and a.requires_grad else None for a in (input, weight, bias)]
    flags = wp.vec3i(*(int(g is not None) for g in grads))
    BD = _block_dim(features, inner)
    backward = _create_kernels(*options, BD)[1]

    def adjoint():
        wp.launch_tiled(
            backward,
            dim=[blocks],
            inputs=[input, weight, mean, rstd, output.grad, samples_per_block, flags],
            outputs=grads,
            block_dim=BD,
            device=device,
            record_tape=False,
        )

    tape.record_func(adjoint, tracked)
