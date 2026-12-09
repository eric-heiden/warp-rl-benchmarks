# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""Vectorized variants of the row kernels, for heads of a multiple of 64 features and widths of a multiple of 16
bytes: each lane loads head features in pairs (128 bytes per warp instruction), SwiGLU rows in 16-byte vectors
(512 bytes per warp instruction) and norm rows in 4-vectors (16 bytes of the FP32 residual stream). Same results as
the kernels of ``_kernels``."""

from __future__ import annotations

from typing import Any

import warp as wp

from ._kernels import Shape, _cached, sigmoid, silu, wsum


def width(dtype) -> int:
    """Elements per 16-byte vector."""
    return 16 // wp.types.type_size_in_bytes(dtype)


def fits(sh: Shape, dtype) -> bool:
    vw = width(dtype)
    return sh.D % 64 == 0 and sh.F % vw == 0 and sh.C % vw == 0 and sh.C % NORM_VW == 0


def view(a: wp.array, n: int) -> wp.array:
    """A 2D or 3D array with contiguous rows as an array of ``n``-vectors along its last dimension."""
    size = wp.types.type_size_in_bytes(a.dtype)
    if a.shape[-1] % n or a.ptr % (n * size) or any(s % (n * size) for s in a.strides[:-1]) or a.strides[-1] != size:
        raise ValueError("array cannot be viewed as vectors")
    return wp.array(
        ptr=a.ptr,
        shape=(*a.shape[:-1], a.shape[-1] // n),
        strides=(*a.strides[:-1], n * size),
        dtype=wp.types.vector(n, a.dtype),
        device=a.device,
    )


def _consts(sh: Shape, dtype):
    vw = width(dtype)
    nf = sh.F // vw
    return dict(
        R=sh.D // 64,  # pairs per lane per head
        HD2=sh.D // 2,
        K2=sh.K0 // 2,
        V2=sh.V0 // 2,
        VW=vw,
        GF=sh.G0 // vw,
        UF=sh.U0 // vw,
        CF=sh.C // vw,
        NF=nf,
        PF=(nf + 31) // 32,
        FULLF=nf % 32 == 0,
    )


def _unroll(sh: Shape, k: dict) -> dict:
    return {"max_unroll": max(4 * sh.S * k["R"], k["PF"], k["VW"], sh.H, sh.S) + 1}


def attention_forward(sh: Shape, frames: int, dtype, swiglu: bool = True):
    def build():
        H, S = sh.H, sh.S
        k = _consts(sh, dtype)
        R, VW = k["R"], k["VW"]
        T = dtype
        P2 = wp.types.vector(2, T)
        PV = wp.types.vector(VW, T)

        @wp.kernel(enable_backward=False, module="unique", module_options=_unroll(sh, k))
        def kernel(
            Pp: wp.array2d[P2],
            Pv: wp.array2d[PV],
            bias: wp.array[float],
            Mp: wp.array2d[P2],
            Mv: wp.array2d[PV],
            prob: wp.array2d[float],
        ):
            n, lane = wp.tid()
            t = n % wp.static(frames)
            kv = wp.vector(dtype=float, length=wp.static(4 * S * R))
            for a in range(wp.static(S)):
                if a <= t:
                    for r in range(wp.static(R)):
                        kk = Pp[n - a, wp.static(k["K2"]) + lane + r * 32]
                        vv = Pp[n - a, wp.static(k["V2"]) + lane + r * 32]
                        base = (a * wp.static(R) + r) * 4
                        kv[base] = float(kk[0])
                        kv[base + 1] = float(kk[1])
                        kv[base + 2] = float(vv[0])
                        kv[base + 3] = float(vv[1])
            for h in range(wp.static(H)):
                q = wp.vector(dtype=float, length=wp.static(2 * R))
                for r in range(wp.static(R)):
                    qq = Pp[n, h * wp.static(k["HD2"]) + lane + r * 32]
                    q[2 * r] = float(qq[0]) * wp.static(sh.scale)
                    q[2 * r + 1] = float(qq[1]) * wp.static(sh.scale)
                s = wp.vector(dtype=float, length=wp.static(S))
                m = float(-1.0e30)
                for a in range(wp.static(S)):
                    if a <= t:
                        part = float(0.0)
                        for r in range(wp.static(R)):
                            base = (a * wp.static(R) + r) * 4
                            part += q[2 * r] * kv[base] + q[2 * r + 1] * kv[base + 1]
                        s[a] = wsum(part) + bias[h * wp.static(S) + a]
                        m = wp.max(m, s[a])
                total = float(0.0)
                acc = wp.vector(dtype=float, length=wp.static(2 * R))
                for a in range(wp.static(S)):
                    if a <= t:
                        ex = wp.exp(s[a] - m)
                        s[a] = ex
                        total += ex
                        for r in range(wp.static(R)):
                            base = (a * wp.static(R) + r) * 4
                            acc[2 * r] += ex * kv[base + 2]
                            acc[2 * r + 1] += ex * kv[base + 3]
                inv = 1.0 / total
                for r in range(wp.static(R)):
                    Mp[n, h * wp.static(k["HD2"]) + lane + r * 32] = P2(T(acc[2 * r] * inv), T(acc[2 * r + 1] * inv))
                for a in range(wp.static(S)):
                    if lane == a:
                        p = float(0.0)
                        if a <= t:
                            p = s[a] * inv
                        prob[n, h * wp.static(S) + a] = p
            if wp.static(swiglu):
                for c in range(wp.static(k["PF"])):
                    j = lane + c * 32
                    if wp.static(k["FULLF"]) or j < wp.static(k["NF"]):
                        g = Pv[n, wp.static(k["GF"]) + j]
                        u = Pv[n, wp.static(k["UF"]) + j]
                        o = PV()
                        for e in range(wp.static(VW)):
                            o[e] = T(silu(float(g[e])) * float(u[e]))
                        Mv[n, wp.static(k["CF"]) + j] = o

        return kernel

    return _cached(("fast_attn_fwd", sh.key(), frames, dtype, swiglu), build)


def attention_backward_query(sh: Shape, frames: int, dtype, swiglu: bool = True):
    def build():
        H, S = sh.H, sh.S
        k = _consts(sh, dtype)
        R, VW = k["R"], k["VW"]
        T = dtype
        P2 = wp.types.vector(2, T)
        PV = wp.types.vector(VW, T)

        @wp.kernel(enable_backward=False, module="unique", module_options=_unroll(sh, k))
        def kernel(
            Pp: wp.array2d[P2],
            Pv: wp.array2d[PV],
            dMp: wp.array2d[P2],
            dMv: wp.array2d[PV],
            prob: wp.array2d[float],
            dPp: wp.array2d[P2],
            dPv: wp.array2d[PV],
            ds_out: wp.array2d[float],
        ):
            n, lane = wp.tid()
            t = n % wp.static(frames)
            kv = wp.vector(dtype=float, length=wp.static(4 * S * R))
            for a in range(wp.static(S)):
                if a <= t:
                    for r in range(wp.static(R)):
                        kk = Pp[n - a, wp.static(k["K2"]) + lane + r * 32]
                        vv = Pp[n - a, wp.static(k["V2"]) + lane + r * 32]
                        base = (a * wp.static(R) + r) * 4
                        kv[base] = float(kk[0])
                        kv[base + 1] = float(kk[1])
                        kv[base + 2] = float(vv[0])
                        kv[base + 3] = float(vv[1])
            for h in range(wp.static(H)):
                do = wp.vector(dtype=float, length=wp.static(2 * R))
                for r in range(wp.static(R)):
                    dd = dMp[n, h * wp.static(k["HD2"]) + lane + r * 32]
                    do[2 * r] = float(dd[0])
                    do[2 * r + 1] = float(dd[1])
                p = wp.vector(dtype=float, length=wp.static(S))
                dp = wp.vector(dtype=float, length=wp.static(S))
                dot = float(0.0)
                for a in range(wp.static(S)):
                    if a <= t:
                        p[a] = prob[n, h * wp.static(S) + a]
                        part = float(0.0)
                        for r in range(wp.static(R)):
                            base = (a * wp.static(R) + r) * 4
                            part += do[2 * r] * kv[base + 2] + do[2 * r + 1] * kv[base + 3]
                        dp[a] = wsum(part)
                        dot += p[a] * dp[a]
                dq = wp.vector(dtype=float, length=wp.static(2 * R))
                for a in range(wp.static(S)):
                    if a <= t:
                        dp[a] = p[a] * (dp[a] - dot)
                        for r in range(wp.static(R)):
                            base = (a * wp.static(R) + r) * 4
                            dq[2 * r] += dp[a] * kv[base]
                            dq[2 * r + 1] += dp[a] * kv[base + 1]
                for r in range(wp.static(R)):
                    dPp[n, h * wp.static(k["HD2"]) + lane + r * 32] = P2(
                        T(dq[2 * r] * wp.static(sh.scale)), T(dq[2 * r + 1] * wp.static(sh.scale))
                    )
                for a in range(wp.static(S)):
                    if lane == a:
                        dsv = float(0.0)
                        if a <= t:
                            dsv = dp[a]
                        ds_out[n, h * wp.static(S) + a] = dsv
            if wp.static(swiglu):
                for c in range(wp.static(k["PF"])):
                    j = lane + c * 32
                    if wp.static(k["FULLF"]) or j < wp.static(k["NF"]):
                        g = Pv[n, wp.static(k["GF"]) + j]
                        u = Pv[n, wp.static(k["UF"]) + j]
                        df = dMv[n, wp.static(k["CF"]) + j]
                        dg = PV()
                        du = PV()
                        for e in range(wp.static(VW)):
                            gv = float(g[e])
                            sg = sigmoid(gv)
                            d = float(df[e])
                            dg[e] = T(d * float(u[e]) * sg * (1.0 + gv * (1.0 - sg)))
                            du[e] = T(d * gv * sg)
                        dPv[n, wp.static(k["GF"]) + j] = dg
                        dPv[n, wp.static(k["UF"]) + j] = du

        return kernel

    return _cached(("fast_attn_bwd_q", sh.key(), frames, dtype, swiglu), build)


def attention_backward_key(sh: Shape, frames: int, dtype):
    def build():
        H, S = sh.H, sh.S
        k = _consts(sh, dtype)
        R = k["R"]
        T = dtype
        P2 = wp.types.vector(2, T)

        @wp.kernel(enable_backward=False, module="unique", module_options=_unroll(sh, k))
        def kernel(
            Pp: wp.array2d[P2],
            dMp: wp.array2d[P2],
            prob: wp.array2d[float],
            ds_in: wp.array2d[float],
            dPp: wp.array2d[P2],
        ):
            j, lane = wp.tid()
            t = j % wp.static(frames)
            dk = wp.vector(dtype=float, length=wp.static(2 * R))
            dv = wp.vector(dtype=float, length=wp.static(2 * R))
            for a in range(wp.static(S)):
                if t + a < wp.static(frames):
                    n = j + a
                    for h in range(wp.static(H)):
                        g = ds_in[n, h * wp.static(S) + a]
                        p = prob[n, h * wp.static(S) + a]
                        for r in range(wp.static(R)):
                            qq = Pp[n, h * wp.static(k["HD2"]) + lane + r * 32]
                            dd = dMp[n, h * wp.static(k["HD2"]) + lane + r * 32]
                            dk[2 * r] += g * float(qq[0])
                            dk[2 * r + 1] += g * float(qq[1])
                            dv[2 * r] += p * float(dd[0])
                            dv[2 * r + 1] += p * float(dd[1])
            for r in range(wp.static(R)):
                dPp[j, wp.static(k["K2"]) + lane + r * 32] = P2(
                    T(dk[2 * r] * wp.static(sh.scale)), T(dk[2 * r + 1] * wp.static(sh.scale))
                )
                dPp[j, wp.static(k["V2"]) + lane + r * 32] = P2(T(dv[2 * r]), T(dv[2 * r + 1]))

        return kernel

    return _cached(("fast_attn_bwd_k", sh.key(), frames, dtype), build)


def attention_step(sh: Shape, dtype, swiglu: bool = True):
    """The rolling step of ``_kernels.attention_step`` with head features in pairs; the ring is FP32."""

    def build():
        H, S = sh.H, sh.S
        k = _consts(sh, dtype)
        R, VW = k["R"], k["VW"]
        T = dtype
        P2 = wp.types.vector(2, T)
        PV = wp.types.vector(VW, T)
        F2 = wp.types.vector(2, float)

        @wp.kernel(enable_backward=False, module="unique", module_options=_unroll(sh, k))
        def kernel(
            Pp: wp.array2d[P2],
            Pv: wp.array2d[PV],
            bias: wp.array[float],
            ring: wp.array3d[F2],
            steps: wp.array[wp.int64],
            Mp: wp.array2d[P2],
            Mv: wp.array2d[PV],
        ):
            b, lane = wp.tid()
            seen = wp.int32(wp.min(steps[b], wp.int64(wp.static(S - 1))))
            now = wp.int32(steps[b] % wp.int64(wp.static(S)))
            kv = wp.vector(dtype=float, length=wp.static(4 * S * R))
            for r in range(wp.static(R)):
                kk = Pp[b, wp.static(k["K2"]) + lane + r * 32]
                vv = Pp[b, wp.static(k["V2"]) + lane + r * 32]
                kf = F2(float(kk[0]), float(kk[1]))
                vf = F2(float(vv[0]), float(vv[1]))
                kv[4 * r] = kf[0]
                kv[4 * r + 1] = kf[1]
                kv[4 * r + 2] = vf[0]
                kv[4 * r + 3] = vf[1]
                ring[b, now, lane + r * 32] = kf
                ring[b, now, wp.static(k["HD2"]) + lane + r * 32] = vf
            for a in range(1, wp.static(S)):
                if a <= seen:
                    slot = (now - a + wp.static(S)) % wp.static(S)
                    for r in range(wp.static(R)):
                        rk = ring[b, slot, lane + r * 32]
                        rv = ring[b, slot, wp.static(k["HD2"]) + lane + r * 32]
                        base = (a * wp.static(R) + r) * 4
                        kv[base] = rk[0]
                        kv[base + 1] = rk[1]
                        kv[base + 2] = rv[0]
                        kv[base + 3] = rv[1]
            for h in range(wp.static(H)):
                q = wp.vector(dtype=float, length=wp.static(2 * R))
                for r in range(wp.static(R)):
                    qq = Pp[b, h * wp.static(k["HD2"]) + lane + r * 32]
                    q[2 * r] = float(qq[0]) * wp.static(sh.scale)
                    q[2 * r + 1] = float(qq[1]) * wp.static(sh.scale)
                s = wp.vector(dtype=float, length=wp.static(S))
                m = float(-1.0e30)
                for a in range(wp.static(S)):
                    if a <= seen:
                        part = float(0.0)
                        for r in range(wp.static(R)):
                            base = (a * wp.static(R) + r) * 4
                            part += q[2 * r] * kv[base] + q[2 * r + 1] * kv[base + 1]
                        s[a] = wsum(part) + bias[h * wp.static(S) + a]
                        m = wp.max(m, s[a])
                total = float(0.0)
                acc = wp.vector(dtype=float, length=wp.static(2 * R))
                for a in range(wp.static(S)):
                    if a <= seen:
                        ex = wp.exp(s[a] - m)
                        total += ex
                        for r in range(wp.static(R)):
                            base = (a * wp.static(R) + r) * 4
                            acc[2 * r] += ex * kv[base + 2]
                            acc[2 * r + 1] += ex * kv[base + 3]
                inv = 1.0 / total
                for r in range(wp.static(R)):
                    Mp[b, h * wp.static(k["HD2"]) + lane + r * 32] = P2(T(acc[2 * r] * inv), T(acc[2 * r + 1] * inv))
            if wp.static(swiglu):
                for c in range(wp.static(k["PF"])):
                    j = lane + c * 32
                    if wp.static(k["FULLF"]) or j < wp.static(k["NF"]):
                        g = Pv[b, wp.static(k["GF"]) + j]
                        u = Pv[b, wp.static(k["UF"]) + j]
                        o = PV()
                        for e in range(wp.static(VW)):
                            o[e] = T(silu(float(g[e])) * float(u[e]))
                        Mv[b, wp.static(k["CF"]) + j] = o

        return kernel

    return _cached(("fast_attn_step", sh.key(), dtype, swiglu), build)


def attention_step_heads(sh: Shape, dtype):
    """The attention of the rolling step with one warp per world and head (``dim = (worlds * heads, 32)``), for more
    parallelism than a warp per world; the warps of head 0 write the ring. SwiGLU runs in ``swiglu_forward``."""

    def build():
        H, S = sh.H, sh.S
        k = _consts(sh, dtype)
        R = k["R"]
        T = dtype
        P2 = wp.types.vector(2, T)
        F2 = wp.types.vector(2, float)

        @wp.kernel(enable_backward=False, module="unique", module_options=_unroll(sh, k))
        def kernel(
            Pp: wp.array2d[P2],
            bias: wp.array[float],
            ring: wp.array3d[F2],
            steps: wp.array[wp.int64],
            Mp: wp.array2d[P2],
        ):
            row, lane = wp.tid()
            b = row // wp.static(H)
            h = row - b * wp.static(H)
            seen = wp.int32(wp.min(steps[b], wp.int64(wp.static(S - 1))))
            now = wp.int32(steps[b] % wp.int64(wp.static(S)))
            kv = wp.vector(dtype=float, length=wp.static(4 * S * R))
            for r in range(wp.static(R)):
                kk = Pp[b, wp.static(k["K2"]) + lane + r * 32]
                vv = Pp[b, wp.static(k["V2"]) + lane + r * 32]
                kf = F2(float(kk[0]), float(kk[1]))
                vf = F2(float(vv[0]), float(vv[1]))
                kv[4 * r] = kf[0]
                kv[4 * r + 1] = kf[1]
                kv[4 * r + 2] = vf[0]
                kv[4 * r + 3] = vf[1]
                if h == 0:
                    ring[b, now, lane + r * 32] = kf
                    ring[b, now, wp.static(k["HD2"]) + lane + r * 32] = vf
            for a in range(1, wp.static(S)):
                if a <= seen:
                    slot = (now - a + wp.static(S)) % wp.static(S)
                    for r in range(wp.static(R)):
                        rk = ring[b, slot, lane + r * 32]
                        rv = ring[b, slot, wp.static(k["HD2"]) + lane + r * 32]
                        base = (a * wp.static(R) + r) * 4
                        kv[base] = rk[0]
                        kv[base + 1] = rk[1]
                        kv[base + 2] = rv[0]
                        kv[base + 3] = rv[1]
            q = wp.vector(dtype=float, length=wp.static(2 * R))
            for r in range(wp.static(R)):
                qq = Pp[b, h * wp.static(k["HD2"]) + lane + r * 32]
                q[2 * r] = float(qq[0]) * wp.static(sh.scale)
                q[2 * r + 1] = float(qq[1]) * wp.static(sh.scale)
            s = wp.vector(dtype=float, length=wp.static(S))
            m = float(-1.0e30)
            for a in range(wp.static(S)):
                if a <= seen:
                    part = float(0.0)
                    for r in range(wp.static(R)):
                        base = (a * wp.static(R) + r) * 4
                        part += q[2 * r] * kv[base] + q[2 * r + 1] * kv[base + 1]
                    s[a] = wsum(part) + bias[h * wp.static(S) + a]
                    m = wp.max(m, s[a])
            total = float(0.0)
            acc = wp.vector(dtype=float, length=wp.static(2 * R))
            for a in range(wp.static(S)):
                if a <= seen:
                    ex = wp.exp(s[a] - m)
                    total += ex
                    for r in range(wp.static(R)):
                        base = (a * wp.static(R) + r) * 4
                        acc[2 * r] += ex * kv[base + 2]
                        acc[2 * r + 1] += ex * kv[base + 3]
            inv = 1.0 / total
            for r in range(wp.static(R)):
                Mp[b, h * wp.static(k["HD2"]) + lane + r * 32] = P2(T(acc[2 * r] * inv), T(acc[2 * r + 1] * inv))

        return kernel

    return _cached(("fast_attn_step_heads", sh.key(), dtype), build)


# Warp's vector types are aligned to their scalar, so an 8-vector of bfloat16 loads as 8 two-byte loads. SwiGLU of
# the rolling step is memory-bound: for bfloat16 it loads and stores 16 bytes at a time in native code.
_SWIGLU_BF16 = """
#if defined(__CUDA_ARCH__)
    const char* row = reinterpret_cast<const char*>(P.data) + size_t(n) * P.strides[0];
    const uint4 g = *reinterpret_cast<const uint4*>(row + size_t(g0 + 8 * j) * 2);
    const uint4 u = *reinterpret_cast<const uint4*>(row + size_t(u0 + 8 * j) * 2);
    const unsigned int gw[4] = {g.x, g.y, g.z, g.w};
    const unsigned int uw[4] = {u.x, u.y, u.z, u.w};
    unsigned int ow[4];
    for (int e = 0; e < 4; ++e) {
        unsigned int packed = 0;
        for (int half = 0; half < 2; ++half) {
            const float gv = __uint_as_float(((gw[e] >> (16 * half)) & 0xffffu) << 16);
            const float uv = __uint_as_float(((uw[e] >> (16 * half)) & 0xffffu) << 16);
            const float y = gv / (1.0f + __expf(-gv)) * uv;
            unsigned int bits = __float_as_uint(y);
            bits += 0x7fffu + ((bits >> 16) & 1u);  // round to nearest even
            packed |= (bits >> 16) << (16 * half);
        }
        ow[e] = packed;
    }
    char* out = reinterpret_cast<char*>(M.data) + size_t(n) * M.strides[0];
    *reinterpret_cast<uint4*>(out + size_t(c0 + 8 * j) * 2) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
#endif
"""


@wp.func_native(_SWIGLU_BF16)
def _swiglu_bf16(P: wp.array2d[wp.bfloat16], M: wp.array2d[wp.bfloat16], n: int, j: int, g0: int, u0: int, c0: int):
    """``M[n, c0 + 8j : +8] = silu(P[n, g0 + 8j : +8]) * P[n, u0 + 8j : +8]`` with 16-byte loads and stores."""
    ...


def swiglu_forward_bf16(sh: Shape):
    """``silu(gate) * up`` of every row for bfloat16 activations, one thread per 8 features (16-byte accesses)."""

    def build():
        @wp.kernel(enable_backward=False, module="unique")
        def kernel(P: wp.array2d[wp.bfloat16], M: wp.array2d[wp.bfloat16]):
            n, j = wp.tid()
            _swiglu_bf16(P, M, n, j, wp.static(sh.G0), wp.static(sh.U0), wp.static(sh.C))

        return kernel

    return _cached(("fast_swiglu_fwd_bf16", sh.key()), build)


NORM_VW = 4
"""Elements per vector of the norm kernels: 16 bytes of the FP32 residual stream."""


def rms_forward(width_: int, eps: float, xtype, ytype):
    """RMSNorm of the rows of ``x`` (``xtype``, the residual stream) into ``y`` (``ytype``), in 4-vectors."""

    def build():
        VW = NORM_VW
        nv = width_ // VW
        per = (nv + 31) // 32
        full = nv % 32 == 0
        XV = wp.types.vector(VW, xtype)
        YV = wp.types.vector(VW, ytype)

        @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": per * VW + 1})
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
            v = wp.vector(dtype=float, length=wp.static(per * VW))
            s = float(0.0)
            for r in range(wp.static(per)):
                j = lane + r * 32
                if wp.static(full) or j < wp.static(nv):
                    xv = x[row, j]
                    if do_copy != 0:
                        copy[row, j] = xv
                    for e in range(wp.static(VW)):
                        f = float(xv[e])
                        v[r * wp.static(VW) + e] = f
                        s += f * f
            rs = 1.0 / wp.sqrt(wsum(s) / wp.static(float(width_)) + wp.static(eps))
            for r in range(wp.static(per)):
                j = lane + r * 32
                if wp.static(full) or j < wp.static(nv):
                    o = YV()
                    for e in range(wp.static(VW)):
                        o[e] = ytype(w[j * wp.static(VW) + e] * v[r * wp.static(VW) + e] * rs)
                    y[row, j] = o
            if store != 0 and lane == 0:
                rstd[row] = rs

        return kernel

    return _cached(("fast_rms_fwd", width_, eps, xtype, ytype), build)


def rms_backward(width_: int, xtype, ytype):
    """Input gradient of RMSNorm into ``dx`` (``xtype``) and, with ``write16``, its copy ``dx16`` (``ytype``)."""

    def build():
        VW = NORM_VW
        nv = width_ // VW
        per = (nv + 31) // 32
        full = nv % 32 == 0
        XV = wp.types.vector(VW, xtype)
        YV = wp.types.vector(VW, ytype)

        @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": per * VW + 1})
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
            xs = wp.vector(dtype=float, length=wp.static(per * VW))
            gs = wp.vector(dtype=float, length=wp.static(per * VW))
            dot = float(0.0)
            for r in range(wp.static(per)):
                j = lane + r * 32
                if wp.static(full) or j < wp.static(nv):
                    xv = x[row, j]
                    dv = dy[row, j]
                    for e in range(wp.static(VW)):
                        i = r * wp.static(VW) + e
                        xs[i] = float(xv[e])
                        gs[i] = float(dv[e]) * w[j * wp.static(VW) + e]
                        dot += xs[i] * gs[i]
            rs = rstd[row]
            m = wsum(dot) * rs * rs / wp.static(float(width_))
            for r in range(wp.static(per)):
                j = lane + r * 32
                if wp.static(full) or j < wp.static(nv):
                    old = XV()
                    if accumulate != 0:
                        old = dx[row, j]
                    o = XV()
                    o16 = YV()
                    for e in range(wp.static(VW)):
                        i = r * wp.static(VW) + e
                        d = rs * gs[i] - xs[i] * rs * m
                        if accumulate != 0:
                            d += float(old[e])
                        o[e] = xtype(d)
                        o16[e] = ytype(d)
                    dx[row, j] = o
                    if write16 != 0:
                        dx16[row, j] = o16

        return kernel

    return _cached(("fast_rms_bwd", width_, xtype, ytype), build)


@wp.kernel
def colsum_norm(
    dy: wp.array2d[Any], x: wp.array2d[Any], rstd: wp.array[float], rows: int, chunk: int, dw: wp.array[float]
):
    """``dw[c] += sum_r dy[r, c] * x[r, c] * rstd[r]`` over 2-vector columns, one chunk of rows per thread."""
    k, c = wp.tid()
    s0 = float(0.0)
    s1 = float(0.0)
    r0 = k * chunk
    for r in range(r0, wp.min(r0 + chunk, rows)):
        d = dy[r, c]
        v = x[r, c]
        s0 += float(d[0]) * float(v[0]) * rstd[r]
        s1 += float(d[1]) * float(v[1]) * rstd[r]
    wp.atomic_add(dw, 2 * c, s0)
    wp.atomic_add(dw, 2 * c + 1, s1)


def swiglu_forward(sh: Shape, dtype):
    """``silu(gate) * up`` of every frame, one thread per 16-byte vector."""

    def build():
        k = _consts(sh, dtype)
        VW, T = k["VW"], dtype
        PV = wp.types.vector(VW, T)

        @wp.kernel(enable_backward=False, module="unique")
        def kernel(Pv: wp.array2d[PV], Mv: wp.array2d[PV]):
            n, j = wp.tid()
            g = Pv[n, wp.static(k["GF"]) + j]
            u = Pv[n, wp.static(k["UF"]) + j]
            o = PV()
            for e in range(wp.static(VW)):
                o[e] = T(silu(float(g[e])) * float(u[e]))
            Mv[n, wp.static(k["CF"]) + j] = o

        return kernel

    return _cached(("fast_swiglu_fwd", sh.key(), dtype), build)


def swiglu_backward(sh: Shape, dtype):
    """Gradients of ``silu(gate) * up``, one thread per 16-byte vector."""

    def build():
        k = _consts(sh, dtype)
        VW, T = k["VW"], dtype
        PV = wp.types.vector(VW, T)

        @wp.kernel(enable_backward=False, module="unique")
        def kernel(Pv: wp.array2d[PV], dMv: wp.array2d[PV], dPv: wp.array2d[PV]):
            n, j = wp.tid()
            g = Pv[n, wp.static(k["GF"]) + j]
            u = Pv[n, wp.static(k["UF"]) + j]
            df = dMv[n, wp.static(k["CF"]) + j]
            dg = PV()
            du = PV()
            for e in range(wp.static(VW)):
                gv = float(g[e])
                sg = sigmoid(gv)
                d = float(df[e])
                dg[e] = T(d * float(u[e]) * sg * (1.0 + gv * (1.0 - sg)))
                du[e] = T(d * gv * sg)
            dPv[n, wp.static(k["GF"]) + j] = dg
            dPv[n, wp.static(k["UF"]) + j] = du

        return kernel

    return _cached(("fast_swiglu_bwd", sh.key(), dtype), build)
