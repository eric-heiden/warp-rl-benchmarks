"""Fused multi-head attention for short windows (robot histories, T of about 4 to 16), forward and backward.

Layout: the fused QKV projection ``qkv`` is a ``(B * T, 3 C)`` array (rows ordered by batch, then time; columns
``[q | k | v]`` with heads of ``D = C / H`` contiguous features), the output ``o`` a ``(B * T, C)`` array.

One warp (or, for ``D <= 16``, one segment of ``D`` rounded up to a power of two lanes) handles one (batch, head)
pair: lane ``d`` holds feature ``d`` (and ``d + 32``, ... for ``D > 32``) of every query, key and value row of the
window, so all global loads and stores are coalesced rows and the whole window stays in registers. Each warp is a
32-thread tile block and dot products are ``wp.tile_sum`` reductions, which Warp runs with warp shuffles in
single-warp blocks. The forward pass optionally stores the attention probabilities ``P`` (``B * H * T * T`` floats, tiny for
short windows) so the backward pass needs no recomputation: one warp computes dQ, dK and dV of its pair at once
(no atomics), with ``ds = P * (dO . V - rowsum(dO * O))``.
"""

from __future__ import annotations

import math
from typing import Any

import warp as wp

_cache: dict = {}
LANES = 32


@wp.func
def wsum(x: float):
    """Sum of ``x`` over a 32-thread tile block (``wp.launch_tiled(..., block_dim=32)``), returned to every thread.

    In single-warp CUDA blocks Warp reduces this with warp shuffles and no shared memory or barriers."""
    return wp.tile_extract(wp.tile_sum(wp.tile(x)), 0)


def _lanes_per_head(D: int, H: int) -> int:
    """Lanes per (batch, head) pair: the smallest power of two >= D (<= 32); for small D several heads share a warp."""
    lph = 1
    while lph < min(D, LANES):
        lph *= 2
    while H % (LANES // lph):
        lph *= 2
    return lph


def _kernels(T: int, H: int, D: int, causal: bool):
    key = (T, H, D, causal)
    if key in _cache:
        return _cache[key]
    C = H * D
    LPH = _lanes_per_head(D, H)
    HPW = LANES // LPH  # heads per warp
    R = (D + LPH - 1) // LPH  # features per lane
    FULL = D % LPH == 0
    scale = 1.0 / math.sqrt(D)
    TR = T * R
    unroll = {"max_unroll": max(T, R, TR) + 1}

    @wp.func
    def hsum(x: float, sub: int):
        # sum over the lanes of head `sub` of the warp: one block reduction per head sharing the warp
        if wp.static(HPW == 1):
            return wsum(x)
        out = float(0.0)
        for g in range(wp.static(HPW)):
            y = float(0.0)
            if sub == g:
                y = x
            r = wsum(y)
            if sub == g:
                out = r
        return out

    @wp.func
    def ids(blk: int, lane32: int):
        # (batch * H + head, head slot in the warp, lane within the head)
        sub = lane32 // wp.static(LPH)
        return blk * wp.static(HPW) + sub, sub, lane32 % wp.static(LPH)

    @wp.kernel(enable_backward=False, module="unique", module_options=unroll)
    def forward(qkv: wp.array2d[Any], o: wp.array2d[Any], P: wp.array[float], store_p: int):
        blk, lane32 = wp.tid()
        bh, sub, lane = ids(blk, lane32)
        h = bh % wp.static(H)
        b = bh // wp.static(H)
        r0 = b * wp.static(T)
        qc = h * wp.static(D)
        kc = wp.static(C) + qc
        vc = wp.static(2 * C) + qc
        k = wp.vector(dtype=float, length=wp.static(TR))
        v = wp.vector(dtype=float, length=wp.static(TR))
        for j in range(wp.static(T)):
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    k[j * wp.static(R) + r] = float(qkv[r0 + j, kc + d])
                    v[j * wp.static(R) + r] = float(qkv[r0 + j, vc + d])
        for i in range(wp.static(T)):
            q = wp.vector(dtype=float, length=wp.static(R))
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    q[r] = float(qkv[r0 + i, qc + d]) * wp.static(scale)
            s = wp.vector(dtype=float, length=wp.static(T))
            m = float(-1.0e30)
            for j in range(wp.static(T)):
                if wp.static(not causal) or j <= i:
                    part = float(0.0)
                    for r in range(wp.static(R)):
                        part += q[r] * k[j * wp.static(R) + r]
                    s[j] = hsum(part, sub)
                    m = wp.max(m, s[j])
            l = float(0.0)
            acc = wp.vector(dtype=float, length=wp.static(R))
            for j in range(wp.static(T)):
                if wp.static(not causal) or j <= i:
                    e = wp.exp(s[j] - m)
                    s[j] = e
                    l += e
                    for r in range(wp.static(R)):
                        acc[r] += e * v[j * wp.static(R) + r]
            inv = 1.0 / l
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    o[r0 + i, qc + d] = o.dtype(acc[r] * inv)
            if store_p != 0 and lane == 0:
                base = (bh * wp.static(T) + i) * wp.static(T)
                for j in range(wp.static(T)):
                    if wp.static(not causal) or j <= i:
                        P[base + j] = s[j] * inv

    @wp.kernel(enable_backward=False, module="unique", module_options=unroll)
    def backward(
        qkv: wp.array2d[Any], o: wp.array2d[Any], do: wp.array2d[Any], P: wp.array[float], dqkv: wp.array2d[Any]
    ):
        blk, lane32 = wp.tid()
        bh, sub, lane = ids(blk, lane32)
        h = bh % wp.static(H)
        b = bh // wp.static(H)
        r0 = b * wp.static(T)
        qc = h * wp.static(D)
        kc = wp.static(C) + qc
        vc = wp.static(2 * C) + qc
        q = wp.vector(dtype=float, length=wp.static(TR))
        k = wp.vector(dtype=float, length=wp.static(TR))
        v = wp.vector(dtype=float, length=wp.static(TR))
        g = wp.vector(dtype=float, length=wp.static(TR))
        delta = wp.vector(dtype=float, length=wp.static(T))
        for i in range(wp.static(T)):
            part = float(0.0)
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    x = i * wp.static(R) + r
                    q[x] = float(qkv[r0 + i, qc + d])
                    k[x] = float(qkv[r0 + i, kc + d])
                    v[x] = float(qkv[r0 + i, vc + d])
                    g[x] = float(do[r0 + i, qc + d])
                    part += g[x] * float(o[r0 + i, qc + d])
            delta[i] = hsum(part, sub)
        dq = wp.vector(dtype=float, length=wp.static(TR))
        dk = wp.vector(dtype=float, length=wp.static(TR))
        dv = wp.vector(dtype=float, length=wp.static(TR))
        for i in range(wp.static(T)):
            base = (bh * wp.static(T) + i) * wp.static(T)
            for j in range(wp.static(T)):
                if wp.static(not causal) or j <= i:
                    p = P[base + j]
                    part = float(0.0)
                    for r in range(wp.static(R)):
                        part += g[i * wp.static(R) + r] * v[j * wp.static(R) + r]
                    ds = p * (hsum(part, sub) - delta[i]) * wp.static(scale)
                    for r in range(wp.static(R)):
                        dq[i * wp.static(R) + r] += ds * k[j * wp.static(R) + r]
                        dk[j * wp.static(R) + r] += ds * q[i * wp.static(R) + r]
                        dv[j * wp.static(R) + r] += p * g[i * wp.static(R) + r]
        for i in range(wp.static(T)):
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    x = i * wp.static(R) + r
                    dqkv[r0 + i, qc + d] = dqkv.dtype(dq[x])
                    dqkv[r0 + i, kc + d] = dqkv.dtype(dk[x])
                    dqkv[r0 + i, vc + d] = dqkv.dtype(dv[x])

    @wp.kernel(enable_backward=False, module="unique", module_options=unroll)
    def forward_last(qkv: wp.array2d[Any], o: wp.array2d[Any]):
        # inference: only the last query of each window (attends to every key); o is (B, C)
        blk, lane32 = wp.tid()
        bh, sub, lane = ids(blk, lane32)
        h = bh % wp.static(H)
        b = bh // wp.static(H)
        r0 = b * wp.static(T)
        qc = h * wp.static(D)
        kc = wp.static(C) + qc
        vc = wp.static(2 * C) + qc
        q = wp.vector(dtype=float, length=wp.static(R))
        for r in range(wp.static(R)):
            d = lane + r * wp.static(LPH)
            if wp.static(FULL) or d < wp.static(D):
                q[r] = float(qkv[r0 + wp.static(T - 1), qc + d]) * wp.static(scale)
        s = wp.vector(dtype=float, length=wp.static(T))
        m = float(-1.0e30)
        for j in range(wp.static(T)):
            part = float(0.0)
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    part += q[r] * float(qkv[r0 + j, kc + d])
            s[j] = hsum(part, sub)
            m = wp.max(m, s[j])
        l = float(0.0)
        acc = wp.vector(dtype=float, length=wp.static(R))
        for j in range(wp.static(T)):
            e = wp.exp(s[j] - m)
            l += e
            for r in range(wp.static(R)):
                d = lane + r * wp.static(LPH)
                if wp.static(FULL) or d < wp.static(D):
                    acc[r] += e * float(qkv[r0 + j, vc + d])
        inv = 1.0 / l
        for r in range(wp.static(R)):
            d = lane + r * wp.static(LPH)
            if wp.static(FULL) or d < wp.static(D):
                o[b, qc + d] = o.dtype(acc[r] * inv)

    _cache[key] = (forward, backward, forward_last)
    return _cache[key]


_EMPTY: dict = {}


def _empty(device):
    if str(device) not in _EMPTY:
        _EMPTY[str(device)] = wp.empty(0, dtype=float, device=device)
    return _EMPTY[str(device)]


def _launch(kernel, pairs, H, D, args, device):
    hpw = LANES // _lanes_per_head(D, H)
    wp.launch_tiled(kernel, dim=[pairs // hpw], inputs=args, block_dim=LANES, device=device)


def attention_forward(qkv, o, P, B: int, T: int, H: int, D: int, causal: bool = True):
    """``o = softmax(q k^T / sqrt(D) + mask) v`` per head; ``P`` (``B * H * T * T`` floats, or ``None`` for
    inference) receives the probabilities for :func:`attention_backward`."""
    fwd = _kernels(T, H, D, causal)[0]
    store = P is not None
    _launch(fwd, B * H, H, D, [qkv, o, P if store else _empty(qkv.device), int(store)], qkv.device)


def attention_backward(qkv, o, do, P, dqkv, B: int, T: int, H: int, D: int, causal: bool = True):
    """Write ``d loss / d qkv`` into ``dqkv`` (overwritten) given ``do = d loss / d o``."""
    bwd = _kernels(T, H, D, causal)[1]
    _launch(bwd, B * H, H, D, [qkv, o, do, P, dqkv], qkv.device)


def attention_forward_last(qkv, o, B: int, T: int, H: int, D: int):
    """Inference: attention output of the last query of each window only, ``o`` is ``(B, C)``."""
    fl = _kernels(T, H, D, True)[2]
    _launch(fl, B * H, H, D, [qkv, o], qkv.device)
