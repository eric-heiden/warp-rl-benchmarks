"""Fused residual-add + LayerNorm / RMSNorm (weight only) forward and backward kernels.

Forward: ``h = a[row * a_stride + a_off] (+ b[row] | + pos[row % T])`` (the new residual stream, written when
something is added), ``z = norm(h) * w`` in the dtype of ``z`` (FP32 or the GEMM operand dtype), plus the row
mean / reciprocal standard deviation for the backward pass. ``h`` may alias ``a`` (in-place residual add).

Backward: ``dh (+)= norm_backward(dz)`` (accumulates into the residual-stream gradient), optionally a low-precision
copy of ``dh`` for the next GEMMs, and ``dw`` accumulated per block of rows with one atomic per column.
"""

from __future__ import annotations

from typing import Any

import warp as wp

_cache: dict = {}

ADD_NONE, ADD_ROWS, ADD_POS = 0, 1, 2


def block_dim(F: int, which: str) -> int:
    if which == "forward":
        return 32 if F <= 256 else 128
    bd = 32  # backward: largest power of two <= F / 2 (two block reductions per row)
    while bd * 2 <= F // 2 and bd < 256:
        bd *= 2
    return bd


def kernels(F: int, rms: bool, add: int):
    key = (F, rms, add)
    if key in _cache:
        return _cache[key]
    BDf = block_dim(F, "forward")
    BDb = block_dim(F, "backward")
    Kf = (F + BDf - 1) // BDf
    Kb = (F + BDb - 1) // BDb
    FULLf = F % BDf == 0
    FULLb = F % BDb == 0
    inv_f = 1.0 / F

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": Kf + 1})
    def forward(
        a: wp.array2d[Any],
        a_stride: int,
        a_off: int,
        b: wp.array2d[Any],
        T: int,
        w: wp.array[float],
        eps: float,
        h: wp.array2d[float],
        z: wp.array2d[Any],
        mean: wp.array[float],
        rstd: wp.array[float],
    ):
        row, lane = wp.tid()
        ra = row * a_stride + a_off
        v = wp.vector(dtype=float, length=wp.static(Kf))
        s = float(0.0)
        for k in range(wp.static(Kf)):
            j = lane + k * wp.static(BDf)
            if wp.static(FULLf) or j < wp.static(F):
                x = float(a[ra, j])
                if wp.static(add == ADD_ROWS):
                    x += float(b[row, j])
                if wp.static(add == ADD_POS):
                    x += float(b[row % T, j])
                v[k] = x
                s += x
                if wp.static(add != ADD_NONE):
                    h[row, j] = x
        mu = float(0.0)
        if wp.static(not rms):
            mu = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0) * wp.static(inv_f)
        q = float(0.0)
        for k in range(wp.static(Kf)):
            j = lane + k * wp.static(BDf)
            if wp.static(FULLf) or j < wp.static(F):
                d = v[k] - mu
                q += d * d
        var = wp.tile_extract(wp.tile_sum(wp.tile(q)), 0) * wp.static(inv_f)
        r = 1.0 / wp.sqrt(var + eps)
        for k in range(wp.static(Kf)):
            j = lane + k * wp.static(BDf)
            if wp.static(FULLf) or j < wp.static(F):
                z[row, j] = z.dtype((v[k] - mu) * r * w[j])
        if lane == 0:
            mean[row] = mu
            rstd[row] = r

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": Kb + 1})
    def backward(
        dz: wp.array2d[Any],
        h: wp.array2d[Any],
        mean: wp.array[float],
        rstd: wp.array[float],
        w: wp.array[float],
        rows_per_block: int,
        accumulate: int,
        dh: wp.array2d[float],
        dh_lowp: wp.array2d[Any],
        dw: wp.array[float],
    ):
        blk, lane = wp.tid()
        start = blk * rows_per_block
        end = wp.min(start + rows_per_block, dz.shape[0])
        wv = wp.vector(dtype=float, length=wp.static(Kb))
        acc = wp.vector(dtype=float, length=wp.static(Kb))
        for k in range(wp.static(Kb)):
            j = lane + k * wp.static(BDb)
            if wp.static(FULLb) or j < wp.static(F):
                wv[k] = w[j]
        has_lowp = dh_lowp.shape[0] > 0
        for row in range(start, end):
            mu = mean[row]
            r = rstd[row]
            xh = wp.vector(dtype=float, length=wp.static(Kb))
            dx = wp.vector(dtype=float, length=wp.static(Kb))
            s1 = float(0.0)
            s2 = float(0.0)
            for k in range(wp.static(Kb)):
                j = lane + k * wp.static(BDb)
                if wp.static(FULLb) or j < wp.static(F):
                    xh[k] = (float(h[row, j]) - mu) * r
                    g = float(dz[row, j])
                    acc[k] += g * xh[k]
                    dx[k] = g * wv[k]
                    s1 += dx[k]
                    s2 += dx[k] * xh[k]
            if wp.static(not rms):
                s1 = wp.tile_extract(wp.tile_sum(wp.tile(s1)), 0) * wp.static(inv_f)
            s2 = wp.tile_extract(wp.tile_sum(wp.tile(s2)), 0) * wp.static(inv_f)
            for k in range(wp.static(Kb)):
                j = lane + k * wp.static(BDb)
                if wp.static(FULLb) or j < wp.static(F):
                    d = float(0.0)
                    if wp.static(rms):
                        d = r * (dx[k] - xh[k] * s2)
                    else:
                        d = r * (dx[k] - s1 - xh[k] * s2)
                    if accumulate != 0:
                        d += dh[row, j]
                    dh[row, j] = d
                    if has_lowp:
                        dh_lowp[row, j] = dh_lowp.dtype(d)
        for k in range(wp.static(Kb)):
            j = lane + k * wp.static(BDb)
            if wp.static(FULLb) or j < wp.static(F):
                wp.atomic_add(dw, j, acc[k])

    _cache[key] = (forward, backward, BDf, BDb)
    return _cache[key]


_EMPTY: dict = {}


def _empty(device, dtype=float):
    key = (str(device), dtype)
    if key not in _EMPTY:
        _EMPTY[key] = wp.empty((0, 0), dtype=dtype, device=device)
    return _EMPTY[key]


def norm_forward(a, w, z, mean, rstd, *, h=None, b=None, add=ADD_NONE, T=1, a_stride=1, a_off=0, eps=1e-5, rms=False):
    rows, F = z.shape
    fwd, _, BD, _ = kernels(F, rms, add)
    dev = z.device
    wp.launch_tiled(
        fwd,
        dim=[rows],
        inputs=[a, a_stride, a_off, b if b is not None else _empty(dev), T, w, eps],
        outputs=[h if h is not None else _empty(dev), z, mean, rstd],
        block_dim=BD,
        device=dev,
    )


def rows_per_block(rows: int, device) -> int:
    sms = wp.get_device(device).sm_count if wp.get_device(device).is_cuda else 1
    return max(1, min(32, rows // (8 * sms)))


def norm_backward(dz, h, mean, rstd, w, dh, dw, *, dh_lowp=None, accumulate=True, rms=False):
    rows, F = dz.shape
    _, bwd, _, BD = kernels(F, rms, ADD_NONE)
    dev = dz.device
    rpb = rows_per_block(rows, dev)
    nblk = (rows + rpb - 1) // rpb
    wp.launch_tiled(
        bwd,
        dim=[nblk],
        inputs=[dz, h, mean, rstd, w, rpb, int(accumulate)],
        outputs=[dh, dh_lowp if dh_lowp is not None else _empty(dev), dw],
        block_dim=BD,
        device=dev,
    )
