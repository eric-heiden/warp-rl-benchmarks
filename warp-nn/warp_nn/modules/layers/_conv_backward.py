# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hand-written backward pass of the (direct) 2D convolution (also used by the 1D convolution, as a 2D one).

The automatic adjoint of the forward kernel (one thread per output element) accumulates the weight gradients with
one atomic addition per output element and weight: millions of additions to the same few addresses. Instead:

- the input gradients are gathered (one thread per input element, no atomics), and
- the weight (and bias) gradients are reduced like an implicit GEMM: every thread accumulates a block of
  (output channels x reduction columns) products over its output positions in registers, then every block reduces
  them and adds them to the gradients once.
"""

from __future__ import annotations

import os

import warp as wp

BLOCK_DIM = 256
MAX_ACCUMULATORS = 64

_kernels: dict = {}


def usable(*arrays) -> bool:
    if os.environ.get("WARP_NN_CONV_BACKWARD", "1") == "0":
        return False
    return all(a.device.is_cuda and a.dtype == wp.float32 for a in arrays if a is not None)


def _create_kernels(weight_shape, groups, stride, padding, dilation):
    key = (tuple(weight_shape), groups, tuple(stride), tuple(padding), tuple(dilation))
    if key in _kernels:
        return _kernels[key]
    CO, CIG, KH, KW = weight_shape
    COG = CO // groups
    SH, SW = stride
    PH, PW = padding
    DH, DW = dilation
    R = CIG * KH * KW
    RB = min(R, 16)
    CB = min(COG, max(1, MAX_ACCUMULATORS // RB))
    while COG % CB:
        CB -= 1
    KHW = KH * KW

    @wp.kernel(enable_backward=False, module="unique")
    def input_grad(
        dy: wp.array4d[float], weight: wp.array4d[float], dx: wp.array4d[float]
    ):
        n, ci, h, w = wp.tid()
        g = ci // wp.static(CIG)
        cig = ci % wp.static(CIG)
        OH = dy.shape[2]
        OW = dy.shape[3]
        acc = float(0.0)
        for col in range(wp.static(COG)):
            co = g * wp.static(COG) + col
            for kh in range(wp.static(KH)):
                th = h + wp.static(PH) - kh * wp.static(DH)
                if th >= 0 and th % wp.static(SH) == 0:
                    oh = th // wp.static(SH)
                    if oh < OH:
                        for kw in range(wp.static(KW)):
                            tw = w + wp.static(PW) - kw * wp.static(DW)
                            if tw >= 0 and tw % wp.static(SW) == 0:
                                ow = tw // wp.static(SW)
                                if ow < OW:
                                    acc += dy[n, co, oh, ow] * weight[co, cig, kh, kw]
        dx[n, ci, h, w] = dx[n, ci, h, w] + acc

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": max(RB, CB) + 1})
    def weight_grad(
        x: wp.array4d[float],
        dy: wp.array4d[float],
        samples_per_block: int,
        r_chunks: int,
        flags: wp.vec2i,  # whether to accumulate dweight, dbias
        dweight: wp.array4d[float],
        dbias: wp.array2d[float],
    ):
        # grid: (output channel chunks * reduction column chunks, sample chunks)
        tile_index, sample_chunk, lane = wp.tid()
        co0 = (tile_index // r_chunks) * wp.static(CB)
        r0 = (tile_index % r_chunks) * wp.static(RB)
        g = co0 // wp.static(COG)
        H = x.shape[2]
        W = x.shape[3]
        OH = dy.shape[2]
        OW = dy.shape[3]
        positions = OH * OW
        n0 = sample_chunk * samples_per_block
        n1 = wp.min(n0 + samples_per_block, x.shape[0])
        acc = wp.vector(dtype=float, length=wp.static(CB * RB))
        bacc = wp.vector(dtype=float, length=wp.static(CB))
        # decompose the block's reduction columns into (input channel, kernel row, kernel column)
        rci = wp.vector(dtype=int, length=wp.static(RB))
        rkh = wp.vector(dtype=int, length=wp.static(RB))
        rkw = wp.vector(dtype=int, length=wp.static(RB))
        for rr in range(wp.static(RB)):
            r = wp.min(r0 + rr, wp.static(R - 1))
            rci[rr] = g * wp.static(CIG) + r // wp.static(KHW)
            rkh[rr] = (r // wp.static(KW)) % wp.static(KH)
            rkw[rr] = r % wp.static(KW)
        for n in range(n0, n1):
            for p in range(lane, positions, wp.static(BLOCK_DIM)):
                oh = p // OW
                ow = p - oh * OW
                d = wp.vector(dtype=float, length=wp.static(CB))
                for c in range(wp.static(CB)):
                    d[c] = dy[n, co0 + c, oh, ow]
                    bacc[c] += d[c]
                for rr in range(wp.static(RB)):
                    ih = oh * wp.static(SH) - wp.static(PH) + rkh[rr] * wp.static(DH)
                    iw = ow * wp.static(SW) - wp.static(PW) + rkw[rr] * wp.static(DW)
                    xv = float(0.0)
                    if ih >= 0 and ih < H and iw >= 0 and iw < W:
                        xv = x[n, rci[rr], ih, iw]
                    for c in range(wp.static(CB)):
                        acc[c * wp.static(RB) + rr] += d[c] * xv
        if flags[0] != 0:
            for c in range(wp.static(CB)):
                for rr in range(wp.static(RB)):
                    s = wp.tile_extract(wp.tile_sum(wp.tile(acc[c * wp.static(RB) + rr])), 0)
                    r = r0 + rr
                    if lane == 0 and r < wp.static(R):
                        cig = r // wp.static(KHW)
                        wp.atomic_add(dweight, co0 + c, cig, (r // wp.static(KW)) % wp.static(KH), r % wp.static(KW), s)
        if flags[1] != 0 and r0 == 0:
            for c in range(wp.static(CB)):
                s = wp.tile_extract(wp.tile_sum(wp.tile(bacc[c])), 0)
                if lane == 0:
                    wp.atomic_add(dbias, co0 + c, 0, s)

    _kernels[key] = (input_grad, weight_grad, CB, RB, R)
    return _kernels[key]


def record(input, weight, bias, output, *, groups, stride, padding, dilation) -> None:
    """Record the backward pass of ``output = conv2d(input, weight) + bias`` on the active tape (if any)."""
    tape = wp._src.context.runtime.tape
    if tape is None:
        return
    tracked = [a for a in (input, weight, bias, output) if a is not None and a.requires_grad and a.grad is not None]
    if output.grad is None or not any(a is not output for a in tracked):
        return
    input_grad, weight_grad, CB, RB, R = _create_kernels(tuple(weight.shape), groups, stride, padding, dilation)
    device = input.device
    co_chunks = weight.shape[0] // CB
    r_chunks = (R + RB - 1) // RB
    tiles = co_chunks * r_chunks
    samples = input.shape[0]
    sample_chunks = max(1, min(samples, (8 * device.sm_count + tiles - 1) // tiles))
    samples_per_block = (samples + sample_chunks - 1) // sample_chunks
    sample_chunks = (samples + samples_per_block - 1) // samples_per_block
    dweight = weight.grad if weight.requires_grad else None
    dbias = bias.grad if bias is not None and bias.requires_grad else None
    flags = wp.vec2i(int(dweight is not None), int(dbias is not None))

    def adjoint():
        dy = output.grad
        if input.requires_grad and input.grad is not None:
            wp.launch(input_grad, dim=input.shape, inputs=[dy, weight], outputs=[input.grad], device=device, record_tape=False)
        if dweight is not None or dbias is not None:
            wp.launch_tiled(
                weight_grad,
                dim=[tiles, sample_chunks],
                inputs=[input, dy, samples_per_block, r_chunks, flags],
                outputs=[dweight, dbias],
                block_dim=BLOCK_DIM,
                device=device,
                record_tape=False,
            )

    tape.record_func(adjoint, tracked)


_forward_kernels: dict = {}

MAX_OUTPUT_CHANNELS_PER_THREAD = 16


MIN_FORWARD_THREADS = 8192
"""The output channels per thread are reduced (down to 1) to keep at least this many threads (small batches)."""


def _output_channels_per_thread(weight_shape, groups, output_shape) -> int:
    COG = weight_shape[0] // groups
    N, CO, OH, OW = output_shape
    CB = min(COG, MAX_OUTPUT_CHANNELS_PER_THREAD)
    while CB > 1 and (COG % CB or N * (CO // CB) * OH * OW < MIN_FORWARD_THREADS):
        CB -= 1
    return CB


def _create_forward_kernel(weight_shape, groups, stride, padding, dilation, has_bias, CB):
    key = (tuple(weight_shape), groups, tuple(stride), tuple(padding), tuple(dilation), has_bias, CB)
    if key in _forward_kernels:
        return _forward_kernels[key]
    CO, CIG, KH, KW = weight_shape
    COG = CO // groups
    SH, SW = stride
    PH, PW = padding
    DH, DW = dilation

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": max(CB, KH, KW) + 1})
    def forward(
        x: wp.array4d[float], weight: wp.array4d[float], bias: wp.array2d[float], y: wp.array4d[float]
    ):
        # every thread computes CB output channels of one output position (reusing every input value CB times)
        n, cb, oh, ow = wp.tid()
        co0 = cb * wp.static(CB)
        g = co0 // wp.static(COG)
        H = x.shape[2]
        W = x.shape[3]
        acc = wp.vector(dtype=float, length=wp.static(CB))
        if wp.static(has_bias):
            for c in range(wp.static(CB)):
                acc[c] = bias[co0 + c, 0]
        for cig in range(wp.static(CIG)):
            ci = g * wp.static(CIG) + cig
            for kh in range(wp.static(KH)):
                ih = oh * wp.static(SH) - wp.static(PH) + kh * wp.static(DH)
                if ih >= 0 and ih < H:
                    for kw in range(wp.static(KW)):
                        iw = ow * wp.static(SW) - wp.static(PW) + kw * wp.static(DW)
                        if iw >= 0 and iw < W:
                            v = x[n, ci, ih, iw]
                            for c in range(wp.static(CB)):
                                acc[c] += v * weight[co0 + c, cig, kh, kw]
        for c in range(wp.static(CB)):
            y[n, co0 + c, oh, ow] = acc[c]

    _forward_kernels[key] = (forward, CB)
    return _forward_kernels[key]


def forward(input, weight, bias, output, *, groups, stride, padding, dilation) -> None:
    """Launch the channel-blocked direct convolution (not recorded on the tape, see :py:func:`record`)."""
    CB = _output_channels_per_thread(tuple(weight.shape), groups, tuple(output.shape))
    kernel, CB = _create_forward_kernel(tuple(weight.shape), groups, stride, padding, dilation, bias is not None, CB)
    N, CO, OH, OW = output.shape
    wp.launch(
        kernel,
        dim=(N, CO // CB, OH, OW),
        inputs=[input, weight, bias],
        outputs=[output],
        device=input.device,
        record_tape=False,
    )
