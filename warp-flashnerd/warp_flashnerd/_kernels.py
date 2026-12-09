# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Warp kernels of the FlashNeRD forward pass, backward pass, rolling step and optimizers.

Row kernels run one warp per row: lane ``l`` of the warp holds the columns ``l, l + 32, ...``, so loads and stores
are coalesced, and row sums are warp-shuffle reductions; a block holds ``ROW_BLOCK / 32`` rows. Kernels whose shape depends on the network are built by factories and cached per
shape. Arrays typed ``Any`` take the activation precision (``float32``, ``float16`` or ``bfloat16``) or, for the
residual stream, FP32; all arithmetic is in FP32.
"""

from __future__ import annotations

import math
from typing import Any

import warp as wp

LANES = 32
ROW_BLOCK = 256  # threads per block of the row kernels (four rows)
BLOCK = 256  # threads per block of the reduction kernels

_cache: dict[tuple, Any] = {}


def _cached(key: tuple, build):
    kernel = _cache.get(key)
    if kernel is None:
        kernel = _cache[key] = build()
    return kernel


_WARP_SUM = """
#if defined(__CUDA_ARCH__)
    float v = x;
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
#else
    return x;
#endif
"""


@wp.func_native(_WARP_SUM)
def _warp_sum(x: float) -> float:
    """Butterfly sum of ``x`` over the 32 lanes of a warp, with shuffles (all lanes must call it together)."""
    ...


@wp.func
def wsum(x: float):
    """Sum of ``x`` over a 32-thread row block (one warp), returned to every lane. Warp shuffles: the released Warp
    reduces tiles through shared memory, which is several times slower for one warp."""
    return _warp_sum(x)


@wp.func
def silu(x: float):
    return x / (1.0 + wp.exp(-x))


@wp.func
def sigmoid(x: float):
    return 1.0 / (1.0 + wp.exp(-x))


# -- inputs, normalization ---------------------------------------------------------------------------------------------


@wp.kernel
def normalize_inputs(
    x: wp.array2d[float],
    mean: wp.array[float],
    std: wp.array[float],
    features: int,
    xa: wp.array2d[Any],
    xb: wp.array2d[Any],
):
    """``xa = xb = clamp((x - mean) / std, -10, 10)``, zero in the padding columns."""
    i, j = wp.tid()
    v = float(0.0)
    if j < features:
        v = wp.clamp((x[i, j] - mean[j]) / std[j], -10.0, 10.0)
    xa[i, j] = xa.dtype(v)
    xb[i, j] = xb.dtype(v)


def rms_forward(width: int, eps: float):
    """RMSNorm of each row: ``y = w * x / rms(x)``. Optionally copies ``x`` to ``copy`` (the next residual
    buffer, which the block's output GEMM then accumulates into) and stores ``1 / rms(x)``."""

    def build():
        per = (width + LANES - 1) // LANES
        full = width % LANES == 0

        @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": per + 1})
        def kernel(
            x: wp.array2d[Any],
            w: wp.array[float],
            y: wp.array2d[Any],
            copy: wp.array2d[Any],
            do_copy: int,
            rstd: wp.array[float],
            store: int,
        ):
            row, lane = wp.tid()
            v = wp.vector(dtype=float, length=wp.static(per))
            s = float(0.0)
            for r in range(wp.static(per)):
                c = lane + r * 32
                if wp.static(full) or c < wp.static(width):
                    xv = float(x[row, c])
                    v[r] = xv
                    s += xv * xv
            rs = 1.0 / wp.sqrt(wsum(s) / wp.static(float(width)) + wp.static(eps))
            for r in range(wp.static(per)):
                c = lane + r * 32
                if wp.static(full) or c < wp.static(width):
                    y[row, c] = y.dtype(w[c] * v[r] * rs)
                    if do_copy != 0:
                        copy[row, c] = x[row, c]
            if store != 0 and lane == 0:
                rstd[row] = rs

        return kernel

    return _cached(("rms_fwd", width, eps), build)


def rms_backward(width: int):
    """Input gradient of RMSNorm, added to (or written into) ``dx`` (the FP32 residual gradient), and copied to
    ``dx16`` (its low-precision copy for the GEMMs) when ``write16`` is set."""

    def build():
        per = (width + LANES - 1) // LANES
        full = width % LANES == 0

        @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": per + 1})
        def kernel(
            x: wp.array2d[Any],
            rstd: wp.array[float],
            w: wp.array[float],
            dy: wp.array2d[Any],
            dx: wp.array2d[Any],
            accumulate: int,
            dx16: wp.array2d[Any],
            write16: int,
        ):
            row, lane = wp.tid()
            xs = wp.vector(dtype=float, length=wp.static(per))
            gs = wp.vector(dtype=float, length=wp.static(per))
            dot = float(0.0)
            for r in range(wp.static(per)):
                c = lane + r * 32
                if wp.static(full) or c < wp.static(width):
                    xv = float(x[row, c])
                    gv = float(dy[row, c]) * w[c]
                    xs[r] = xv
                    gs[r] = gv
                    dot += xv * gv
            rs = rstd[row]
            m = wsum(dot) * rs * rs / wp.static(float(width))  # mean(g * xhat) * rstd
            for r in range(wp.static(per)):
                c = lane + r * 32
                if wp.static(full) or c < wp.static(width):
                    d = rs * gs[r] - xs[r] * rs * m
                    if accumulate != 0:
                        d += float(dx[row, c])
                    dx[row, c] = dx.dtype(d)
                    if write16 != 0:
                        dx16[row, c] = dx16.dtype(d)

        return kernel

    return _cached(("rms_bwd", width), build)


@wp.kernel
def colsum_norm(
    dy: wp.array2d[Any], x: wp.array2d[Any], rstd: wp.array[float], rows: int, chunk: int, dw: wp.array[float]
):
    """``dw[c] += sum_r dy[r, c] * x[r, c] * rstd[r]``, the weight gradient of RMSNorm, one chunk of rows per thread."""
    k, c = wp.tid()
    s = float(0.0)
    r0 = k * chunk
    for r in range(r0, wp.min(r0 + chunk, rows)):
        s += float(dy[r, c]) * float(x[r, c]) * rstd[r]
    wp.atomic_add(dw, c, s)


@wp.kernel
def colsum(a: wp.array2d[float], rows: int, chunk: int, out: wp.array[float]):
    """``out[c] += sum_r a[r, c]``, one chunk of rows per thread."""
    k, c = wp.tid()
    s = float(0.0)
    r0 = k * chunk
    for r in range(r0, wp.min(r0 + chunk, rows)):
        s += a[r, c]
    wp.atomic_add(out, c, s)


@wp.kernel
def relu_backward(y: wp.array2d[Any], dy: wp.array2d[Any]):
    """``dy *= (y > 0)`` in place."""
    i, j = wp.tid()
    if float(y[i, j]) <= 0.0:
        dy[i, j] = dy.dtype(0.0)


# -- attention and SwiGLU --------------------------------------------------------------------------------------------


class Shape:
    """Column layout of a block: packed projection ``[q | k | v | gate | up]`` and merged ``[attention | SwiGLU]``."""

    def __init__(self, heads: int, head_dim: int, ffn: int, span: int):
        self.H, self.D, self.F, self.S = heads, head_dim, ffn, span
        self.C = heads * head_dim
        self.K0 = self.C  # key column
        self.V0 = self.C + head_dim  # value column
        self.G0 = self.C + 2 * head_dim  # gate column
        self.U0 = self.G0 + ffn  # up column
        self.packed = self.U0 + ffn
        self.merged = self.C + ffn
        self.per = (head_dim + LANES - 1) // LANES  # head features per lane
        self.full = head_dim % LANES == 0
        self.per_ffn = (ffn + LANES - 1) // LANES
        self.full_ffn = ffn % LANES == 0
        self.scale = 1.0 / math.sqrt(head_dim)

    def key(self) -> tuple:
        return (self.H, self.D, self.F, self.S)

    def unroll(self) -> dict:
        return {"max_unroll": max(2 * self.S * self.per, self.per_ffn, self.H, self.S) + 1}


def attention_forward(sh: Shape, frames: int):
    """Training forward of a block's mixing: span attention of every frame over its window, and SwiGLU.

    One warp per frame (row ``n`` of ``[windows * frames, packed]``). Stores the attention probabilities
    ``[rows, heads * span]`` for the backward pass.
    """

    def build():
        H, D, S, F, R = sh.H, sh.D, sh.S, sh.F, sh.per
        full, full_ffn = sh.full, sh.full_ffn

        @wp.kernel(enable_backward=False, module="unique", module_options=sh.unroll())
        def kernel(P: wp.array2d[Any], bias: wp.array[float], M: wp.array2d[Any], prob: wp.array2d[float]):
            n, lane = wp.tid()
            t = n % wp.static(frames)
            kv = wp.vector(dtype=float, length=wp.static(2 * S * R))
            for a in range(wp.static(S)):
                if a <= t:
                    for r in range(wp.static(R)):
                        d = lane + r * 32
                        if wp.static(full) or d < wp.static(D):
                            kv[a * wp.static(2 * R) + r] = float(P[n - a, wp.static(sh.K0) + d])
                            kv[a * wp.static(2 * R) + wp.static(R) + r] = float(P[n - a, wp.static(sh.V0) + d])
            for h in range(wp.static(H)):
                q = wp.vector(dtype=float, length=wp.static(R))
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    if wp.static(full) or d < wp.static(D):
                        q[r] = float(P[n, h * wp.static(D) + d])
                s = wp.vector(dtype=float, length=wp.static(S))
                m = float(-1.0e30)
                for a in range(wp.static(S)):
                    if a <= t:
                        part = float(0.0)
                        for r in range(wp.static(R)):
                            part += q[r] * kv[a * wp.static(2 * R) + r]
                        s[a] = wsum(part) * wp.static(sh.scale) + bias[h * wp.static(S) + a]
                        m = wp.max(m, s[a])
                total = float(0.0)
                acc = wp.vector(dtype=float, length=wp.static(R))
                for a in range(wp.static(S)):
                    if a <= t:
                        e = wp.exp(s[a] - m)
                        s[a] = e
                        total += e
                        for r in range(wp.static(R)):
                            acc[r] += e * kv[a * wp.static(2 * R) + wp.static(R) + r]
                inv = 1.0 / total
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    if wp.static(full) or d < wp.static(D):
                        M[n, h * wp.static(D) + d] = M.dtype(acc[r] * inv)
                for a in range(wp.static(S)):
                    if lane == a:
                        p = float(0.0)
                        if a <= t:
                            p = s[a] * inv
                        prob[n, h * wp.static(S) + a] = p
            for k in range(wp.static(sh.per_ffn)):
                j = lane + k * 32
                if wp.static(full_ffn) or j < wp.static(F):
                    g = float(P[n, wp.static(sh.G0) + j])
                    u = float(P[n, wp.static(sh.U0) + j])
                    M[n, wp.static(sh.C) + j] = M.dtype(silu(g) * u)

        return kernel

    return _cached(("attn_fwd", sh.key(), frames), build)


def attention_backward_query(sh: Shape, frames: int):
    """Backward of the mixing, per frame as a query: ``dq``, the score gradients ``ds`` and the SwiGLU gradients."""

    def build():
        H, D, S, F, R = sh.H, sh.D, sh.S, sh.F, sh.per
        full, full_ffn = sh.full, sh.full_ffn

        @wp.kernel(enable_backward=False, module="unique", module_options=sh.unroll())
        def kernel(
            P: wp.array2d[Any],
            dM: wp.array2d[Any],
            prob: wp.array2d[float],
            dP: wp.array2d[Any],
            ds_out: wp.array2d[float],
        ):
            n, lane = wp.tid()
            t = n % wp.static(frames)
            kv = wp.vector(dtype=float, length=wp.static(2 * S * R))
            for a in range(wp.static(S)):
                if a <= t:
                    for r in range(wp.static(R)):
                        d = lane + r * 32
                        if wp.static(full) or d < wp.static(D):
                            kv[a * wp.static(2 * R) + r] = float(P[n - a, wp.static(sh.K0) + d])
                            kv[a * wp.static(2 * R) + wp.static(R) + r] = float(P[n - a, wp.static(sh.V0) + d])
            for h in range(wp.static(H)):
                do = wp.vector(dtype=float, length=wp.static(R))
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    if wp.static(full) or d < wp.static(D):
                        do[r] = float(dM[n, h * wp.static(D) + d])
                p = wp.vector(dtype=float, length=wp.static(S))
                dp = wp.vector(dtype=float, length=wp.static(S))
                dot = float(0.0)
                for a in range(wp.static(S)):
                    if a <= t:
                        p[a] = prob[n, h * wp.static(S) + a]
                        part = float(0.0)
                        for r in range(wp.static(R)):
                            part += do[r] * kv[a * wp.static(2 * R) + wp.static(R) + r]
                        dp[a] = wsum(part)
                        dot += p[a] * dp[a]
                dq = wp.vector(dtype=float, length=wp.static(R))
                for a in range(wp.static(S)):
                    if a <= t:
                        dp[a] = p[a] * (dp[a] - dot)  # the score gradient
                        for r in range(wp.static(R)):
                            dq[r] += dp[a] * kv[a * wp.static(2 * R) + r]
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    if wp.static(full) or d < wp.static(D):
                        dP[n, h * wp.static(D) + d] = dP.dtype(dq[r] * wp.static(sh.scale))
                for a in range(wp.static(S)):
                    if lane == a:
                        g = float(0.0)
                        if a <= t:
                            g = dp[a]
                        ds_out[n, h * wp.static(S) + a] = g
            for k in range(wp.static(sh.per_ffn)):
                j = lane + k * 32
                if wp.static(full_ffn) or j < wp.static(F):
                    g = float(P[n, wp.static(sh.G0) + j])
                    u = float(P[n, wp.static(sh.U0) + j])
                    df = float(dM[n, wp.static(sh.C) + j])
                    sg = sigmoid(g)
                    dP[n, wp.static(sh.G0) + j] = dP.dtype(df * u * sg * (1.0 + g * (1.0 - sg)))
                    dP[n, wp.static(sh.U0) + j] = dP.dtype(df * g * sg)

        return kernel

    return _cached(("attn_bwd_q", sh.key(), frames), build)


def attention_backward_key(sh: Shape, frames: int):
    """Backward of the attention, per frame as a key and value: gathers ``dk`` and ``dv`` from the frames that
    attended to it, so no atomics are needed."""

    def build():
        H, D, S, R = sh.H, sh.D, sh.S, sh.per
        full = sh.full

        @wp.kernel(enable_backward=False, module="unique", module_options=sh.unroll())
        def kernel(
            P: wp.array2d[Any],
            dM: wp.array2d[Any],
            prob: wp.array2d[float],
            ds_in: wp.array2d[float],
            dP: wp.array2d[Any],
        ):
            j, lane = wp.tid()
            t = j % wp.static(frames)
            dk = wp.vector(dtype=float, length=wp.static(R))
            dv = wp.vector(dtype=float, length=wp.static(R))
            for a in range(wp.static(S)):
                if t + a < wp.static(frames):
                    n = j + a
                    for h in range(wp.static(H)):
                        g = ds_in[n, h * wp.static(S) + a]
                        p = prob[n, h * wp.static(S) + a]
                        for r in range(wp.static(R)):
                            d = lane + r * 32
                            if wp.static(full) or d < wp.static(D):
                                dk[r] += g * float(P[n, h * wp.static(D) + d])
                                dv[r] += p * float(dM[n, h * wp.static(D) + d])
            for r in range(wp.static(R)):
                d = lane + r * 32
                if wp.static(full) or d < wp.static(D):
                    dP[j, wp.static(sh.K0) + d] = dP.dtype(dk[r] * wp.static(sh.scale))
                    dP[j, wp.static(sh.V0) + d] = dP.dtype(dv[r])

        return kernel

    return _cached(("attn_bwd_k", sh.key(), frames), build)


def attention_step(sh: Shape):
    """Rolling step of a block's mixing for one new frame per world, as ``StreamingAttention.step`` of newton-neural.

    The ring ``[worlds, span, 2 * head_dim]`` (FP32) holds ``[key | value]`` of the last ``span`` frames: the step
    writes the new frame into slot ``step % span`` and attends over the frames of lag ``0 .. min(step, span - 1)``,
    the frame of lag ``a`` in slot ``(step - a) % span``.
    """

    def build():
        H, D, S, F, R = sh.H, sh.D, sh.S, sh.F, sh.per
        full, full_ffn = sh.full, sh.full_ffn

        @wp.kernel(enable_backward=False, module="unique", module_options=sh.unroll())
        def kernel(
            P: wp.array2d[Any],
            bias: wp.array[float],
            ring: wp.array3d[float],
            steps: wp.array[wp.int64],
            M: wp.array2d[Any],
        ):
            b, lane = wp.tid()
            seen = wp.int32(wp.min(steps[b], wp.int64(wp.static(S - 1))))  # the largest lag with history
            now = wp.int32(steps[b] % wp.int64(wp.static(S)))  # the slot of the new frame
            kv = wp.vector(dtype=float, length=wp.static(2 * S * R))
            for r in range(wp.static(R)):
                d = lane + r * 32
                if wp.static(full) or d < wp.static(D):
                    kk = float(P[b, wp.static(sh.K0) + d])
                    vv = float(P[b, wp.static(sh.V0) + d])
                    kv[r] = kk
                    kv[wp.static(R) + r] = vv
                    ring[b, now, d] = kk
                    ring[b, now, wp.static(D) + d] = vv
            for a in range(1, wp.static(S)):
                if a <= seen:
                    slot = (now - a + wp.static(S)) % wp.static(S)
                    for r in range(wp.static(R)):
                        d = lane + r * 32
                        if wp.static(full) or d < wp.static(D):
                            kv[a * wp.static(2 * R) + r] = ring[b, slot, d]
                            kv[a * wp.static(2 * R) + wp.static(R) + r] = ring[b, slot, wp.static(D) + d]
            for h in range(wp.static(H)):
                q = wp.vector(dtype=float, length=wp.static(R))
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    if wp.static(full) or d < wp.static(D):
                        q[r] = float(P[b, h * wp.static(D) + d])
                s = wp.vector(dtype=float, length=wp.static(S))
                m = float(-1.0e30)
                for a in range(wp.static(S)):
                    if a <= seen:
                        part = float(0.0)
                        for r in range(wp.static(R)):
                            part += q[r] * kv[a * wp.static(2 * R) + r]
                        s[a] = wsum(part) * wp.static(sh.scale) + bias[h * wp.static(S) + a]
                        m = wp.max(m, s[a])
                total = float(0.0)
                acc = wp.vector(dtype=float, length=wp.static(R))
                for a in range(wp.static(S)):
                    if a <= seen:
                        e = wp.exp(s[a] - m)
                        total += e
                        for r in range(wp.static(R)):
                            acc[r] += e * kv[a * wp.static(2 * R) + wp.static(R) + r]
                inv = 1.0 / total
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    if wp.static(full) or d < wp.static(D):
                        M[b, h * wp.static(D) + d] = M.dtype(acc[r] * inv)
            for k in range(wp.static(sh.per_ffn)):
                j = lane + k * 32
                if wp.static(full_ffn) or j < wp.static(F):
                    g = float(P[b, wp.static(sh.G0) + j])
                    u = float(P[b, wp.static(sh.U0) + j])
                    M[b, wp.static(sh.C) + j] = M.dtype(silu(g) * u)

        return kernel

    return _cached(("attn_step", sh.key()), build)


@wp.kernel
def denormalize_outputs(
    out: wp.array2d[float],
    std: wp.array[float],
    mean: wp.array[float],
    pred: wp.array2d[float],
    steps: wp.array[wp.int64],
):
    """``pred = out * std + mean``, and one more frame seen by every world."""
    b, j = wp.tid()
    pred[b, j] = out[b, j] * std[j] + mean[j]
    if j == 0:
        steps[b] = steps[b] + wp.int64(1)


@wp.kernel
def reset_worlds(mask: wp.array[wp.int32], steps: wp.array[wp.int64], ring: wp.array2d[float], last: int):
    """Forget the history of the worlds where ``mask`` is set: zero their ring rows and, with ``last`` (the last
    ring), their frame counts, as ``BackboneBase.reset_history``."""
    b, j = wp.tid()
    if mask[b] != 0:
        ring[b, j] = 0.0
        if j == 0 and last != 0:
            steps[b] = wp.int64(0)


# -- loss --------------------------------------------------------------------------------------------------------------


@wp.kernel
def mask_count(first: wp.array[wp.int32], windows: int, frames: int, field: int, count: wp.array[float]):
    """The number of frames that count: each frame whose history fills the receptive field, and every frame of the
    windows that start an episode."""
    _, lane = wp.tid()
    s = float(0.0)
    full = float(wp.max(frames - (field - 1), 0))
    b = lane
    while b < windows:
        if first[b] != 0:
            s += float(frames)
        else:
            s += full
        b += wp.static(BLOCK)
    total = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0)
    if lane == 0:
        count[0] = total


def window_loss(outputs: int, absolute: bool):
    """Mean error of the normalized predictions over the frames that count, and its gradient with respect to the
    network outputs. One thread per frame, one atomic add per block."""

    def build():
        @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": outputs + 1})
        def kernel(
            out: wp.array2d[float],
            y: wp.array2d[float],
            mean: wp.array[float],
            std: wp.array[float],
            first: wp.array[wp.int32],
            rows: int,
            frames: int,
            field: int,
            count: wp.array[float],
            dout: wp.array2d[Any],
            loss: wp.array[float],
        ):
            blk, lane = wp.tid()
            n = blk * wp.static(BLOCK) + lane
            contribution = float(0.0)
            if n < rows:
                t = n % frames
                mask = float(0.0)
                if t >= field - 1 or first[n // frames] != 0:
                    mask = float(1.0)
                scale = mask / (wp.static(float(outputs)) * wp.max(count[0], 1.0))
                err = float(0.0)
                for j in range(wp.static(outputs)):
                    diff = out[n, j] - (y[n, j] - mean[j]) / std[j]
                    g = float(0.0)
                    if wp.static(absolute):
                        err += wp.abs(diff)
                        if diff > 0.0:
                            g = scale
                        elif diff < 0.0:
                            g = -scale
                    else:
                        err += diff * diff
                        g = 2.0 * diff * scale
                    dout[n, j] = dout.dtype(g)
                contribution = err / wp.static(float(outputs)) * mask
            total = wp.tile_extract(wp.tile_sum(wp.tile(contribution)), 0)
            if lane == 0:
                wp.atomic_add(loss, 0, total / wp.max(count[0], 1.0))

        return kernel

    return _cached(("loss", outputs, absolute), build)


# -- optimizers --------------------------------------------------------------------------------------------------------


@wp.kernel
def sum_squares(a: wp.array[float], lo: int, hi: int, stride: int, out: wp.array[float], slot: int):
    """``out[slot] += sum(a[lo:hi] ** 2)``: grid-stride loop, one atomic add per block."""
    blk, lane = wp.tid()
    s = float(0.0)
    i = lo + blk * wp.static(BLOCK) + lane
    while i < hi:
        s += a[i] * a[i]
        i += stride
    total = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0)
    if lane == 0:
        wp.atomic_add(out, slot, total)


@wp.func
def clip_factor(sumsq: wp.array[float], max_norm: float):
    clip = float(1.0)
    if max_norm > 0.0:
        clip = wp.min(1.0, max_norm / (wp.sqrt(sumsq[0]) + 1.0e-6))
    return clip


@wp.kernel
def advance_schedule(
    step: wp.array[float], lr: wp.array[float], base: float, minimum: float, period: float, cosine: int
):
    """Count one more optimizer step and set its learning rate (constant or cosine-annealed)."""
    t = step[0]
    if cosine != 0:
        lr[0] = minimum + (base - minimum) * 0.5 * (1.0 + wp.cos(wp.pi * wp.min(t, period) / period))
    else:
        lr[0] = base
    step[0] = t + 1.0


@wp.kernel
def adamw(
    p: wp.array[float],
    g: wp.array[float],
    m: wp.array[float],
    v: wp.array[float],
    p16: wp.array[Any],
    write16: int,
    lo: int,
    step: wp.array[float],
    lr: wp.array[float],
    sumsq: wp.array[float],
    max_norm: float,
    decay: float,
    beta1: float,
    beta2: float,
    eps: float,
):
    """AdamW with decoupled weight decay, on the clipped gradient, as the AdamW of newton-neural's OptimizerMuon."""
    i = wp.tid() + lo
    t = step[0]
    rate = lr[0]
    gi = g[i] * clip_factor(sumsq, max_norm)
    mi = m[i] + (1.0 - beta1) * (gi - m[i])
    vi = beta2 * v[i] + (1.0 - beta2) * gi * gi
    m[i] = mi
    v[i] = vi
    denom = wp.sqrt(vi) / wp.sqrt(1.0 - wp.pow(beta2, t)) + eps
    pi = p[i] * (1.0 - rate * decay) - rate / (1.0 - wp.pow(beta1, t)) * mi / denom
    p[i] = pi
    if write16 != 0:
        p16[i] = p16.dtype(pi)


@wp.kernel
def muon_momentum(
    g: wp.array[float],
    buf: wp.array[float],
    ahead: wp.array[float],
    lo: int,
    sumsq: wp.array[float],
    max_norm: float,
    momentum: float,
):
    """Muon's momentum and its Nesterov look-ahead, on the clipped gradient."""
    i = wp.tid() + lo
    gi = g[i] * clip_factor(sumsq, max_norm)
    b = buf[i] + (1.0 - momentum) * (gi - buf[i])
    buf[i] = b
    ahead[i] = gi + momentum * (b - gi)


@wp.kernel
def muon_normalize(ahead: wp.array[float], lo: int, size: int, norms: wp.array[float], x: wp.array[wp.bfloat16]):
    """The look-ahead of each matrix scaled to unit Frobenius norm, in bfloat16."""
    i = wp.tid()
    scale = 1.0 / wp.max(wp.sqrt(norms[i // size]), 1.0e-7)
    x[i] = wp.bfloat16(ahead[lo + i] * scale)


@wp.kernel
def muon_update(
    p: wp.array[float],
    x: wp.array[wp.bfloat16],
    p16: wp.array[Any],
    write16: int,
    lo: int,
    lr: wp.array[float],
    decay: float,
    scale: float,
):
    """``p = p * (1 - lr * decay) - lr * scale * x``, with ``x`` the orthogonalized look-ahead."""
    i = wp.tid()
    rate = lr[0]
    pi = p[lo + i] * (1.0 - rate * decay) - rate * scale * float(x[i])
    p[lo + i] = pi
    if write16 != 0:
        p16[lo + i] = p16.dtype(pi)


@wp.kernel
def cast_range(src: wp.array[float], dst: wp.array[Any], lo: int):
    i = wp.tid() + lo
    dst[i] = dst.dtype(src[i])


@wp.kernel
def add_vectors(a: wp.array[float], b: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    out[i] = a[i] + b[i]


@wp.kernel
def copy_vector(src: wp.array[float], dst: wp.array[float]):
    i = wp.tid()
    dst[i] = src[i]
