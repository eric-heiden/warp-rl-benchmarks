# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""FP64 matrix multiplication on INT8 tensor cores with the Ozaki scheme II (Chinese remainder theorem), as in
GEMMul8 (Uchino, Ozaki, Imamura) and the INT8 member of the family in Mazumder, Calotoiu and Hoefler,
"FP64 Is All You Want, INT8 Is All You Need, FP4/6/8 Is All You Have" (arXiv:2609.37693).

1. Scale each row of A and each column of B by a power of two and truncate to integers ``A'``, ``B'`` of at most
   ``bA`` and ``bB`` bits, with ``K 2^(bA + bB) <= P / 4`` for ``P``, the product of the moduli.
2. For each modulus ``m`` (pairwise coprime, at most 256): balanced residues of ``A'`` and ``B'`` in INT8, one
   INT8 x INT8 -> INT32 GEMM (exact for K < 2^17), the residue of ``A' B'``.
3. Chinese remainder theorem: ``S = sum_l c_l W_l`` with the CRT weights ``W_l`` as compile-time constants, summed
   exactly in 16-bit limbs held in INT32; then ``X = S - round(S / P) P`` in limbs, converted to FP64 and unscaled.

Everything except the final conversion is integer arithmetic, which matters on GPUs whose FP64 rate is 1/64 of FP32
(GeForce, L4, L40, RTX PRO). The number of moduli trades speed for accuracy: ``bA + bB`` grows by about 8 bits per
modulus. Moduli are processed in chunks (one batched INT8 GEMM per chunk) sized to the free memory.
"""

from __future__ import annotations

import math
from functools import reduce

import numpy as np
import torch
import warp as wp

from . import lt

MODULI = (256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193, 191, 181, 179, 173, 167, 163)
assert all(math.gcd(a, b) == 1 for i, a in enumerate(MODULI) for b in MODULI[i + 1 :])
LIMB = 16
MAX_BITS = 61  # |A'| < 2^62, split into 31-bit halves for the residues


def _limbs(x: int, count: int) -> list[int]:
    return [(x >> (LIMB * t)) & ((1 << LIMB) - 1) for t in range(count)]


_cache: dict = {}


def _residue_kernels(mods: tuple[int, ...]):
    key = ("res", mods)
    if key in _cache:
        return _cache[key]
    g = len(mods)
    r31 = [(1 << 31) % m for m in mods]

    @wp.func
    def _residue(v: wp.float64, m: int, r: int):
        # balanced residue of the integer v (|v| < 2^62) modulo m, with 32-bit integer arithmetic
        av = wp.abs(v)
        hi_d = wp.floor(av * wp.float64(4.656612873077393e-10))  # 2^-31
        lo_d = av - hi_d * wp.float64(2147483648.0)
        hi = wp.int32(hi_d)
        lo = wp.int32(lo_d)
        x = ((hi % m) * r + lo % m) % m
        if v < wp.float64(0.0):
            x = (m - x) % m
        if x >= (m + 1) // 2:
            x -= m
        return x

    @wp.kernel(enable_backward=False, module="unique")
    def rows(x: wp.array2d[wp.float64], scale: wp.array[wp.float64], out: wp.array3d[wp.int8]):
        # x (R, K) scaled per row -> out (g, R, K)
        i, k = wp.tid()
        v = wp.trunc(x[i, k] * scale[i])
        for l in range(wp.static(g)):
            out[l, i, k] = wp.int8(_residue(v, wp.static(mods[l]), wp.static(r31[l])))

    @wp.kernel(enable_backward=False, module="unique")
    def cols(x: wp.array2d[wp.float64], scale: wp.array[wp.float64], out: wp.array3d[wp.int8]):
        # x (K, N) scaled per column -> out (g, N, K) (K contiguous, for the TN INT8 GEMM)
        j, k = wp.tid()
        v = wp.trunc(x[k, j] * scale[j])
        for l in range(wp.static(g)):
            out[l, j, k] = wp.int8(_residue(v, wp.static(mods[l]), wp.static(r31[l])))

    _cache[key] = (rows, cols)
    return _cache[key]


def _accumulate_kernel(mods: tuple[int, ...], weights: tuple[tuple[int, ...], ...], nlimbs: int, first: bool):
    """acc[t] (+)= sum_l balanced(c_l mod m_l) * limb_t(W_l), with the weights' limbs as constants."""
    key = ("acc", mods, weights, nlimbs, first)
    if key in _cache:
        return _cache[key]
    g = len(mods)

    @wp.kernel(enable_backward=False, module="unique")
    def accumulate(c: wp.array3d[wp.int32], acc: wp.array3d[wp.int32]):
        i, j = wp.tid()
        a = wp.vector(dtype=wp.int32, length=wp.static(nlimbs))
        if wp.static(not first):
            for t in range(wp.static(nlimbs)):
                a[t] = acc[t, i, j]
        for l in range(wp.static(g)):
            m = wp.static(mods[l])
            r = c[l, i, j] % m
            if r >= wp.static((mods[l] + 1) // 2):
                r -= m
            elif r < wp.static(-(mods[l] // 2)):
                r += m
            for t in range(wp.static(nlimbs)):
                a[t] += r * wp.static(weights[l][t])
        for t in range(wp.static(nlimbs)):
            acc[t, i, j] = a[t]

    _cache[key] = accumulate
    return accumulate


def _finish_kernel(p_limbs: tuple[int, ...], p_value: float):
    key = ("fin", p_limbs)
    if key in _cache:
        return _cache[key]
    L = len(p_limbs)
    base = float(1 << LIMB)

    @wp.kernel(enable_backward=False, module="unique")
    def finish(
        acc: wp.array3d[wp.int32], inv_a: wp.array[wp.float64], inv_b: wp.array[wp.float64], c: wp.array2d[wp.float64]
    ):
        i, j = wp.tid()
        a = wp.vector(dtype=wp.int32, length=wp.static(L))
        for t in range(wp.static(L)):
            a[t] = acc[t, i, j]
        # carries: limbs 0 .. L-2 in [0, 2^16), the top limb holds the sign
        for t in range(wp.static(L - 1)):
            low = a[t] & 65535
            a[t + 1] += (a[t] - low) >> 16
            a[t] = low
        x = wp.float64(a[wp.static(L - 1)])
        for s in range(wp.static(L - 1)):
            x = x * wp.float64(wp.static(base)) + wp.float64(a[wp.static(L - 2 - s)])
        # X = S - q P, the balanced representative (|X| <= P / 4 by the choice of bits)
        q = wp.int32(wp.round(x * wp.float64(wp.static(1.0 / p_value))))
        for t in range(wp.static(L)):
            a[t] -= q * wp.static(p_limbs[t])
        for t in range(wp.static(L - 1)):
            low = a[t] & 65535
            a[t + 1] += (a[t] - low) >> 16
            a[t] = low
        x = wp.float64(a[wp.static(L - 1)])
        for s in range(wp.static(L - 1)):
            x = x * wp.float64(wp.static(base)) + wp.float64(a[wp.static(L - 2 - s)])
        c[i, j] = x * inv_a[i] * inv_b[j]

    _cache[key] = finish
    return finish


CHUNK_ROWS = 64


@wp.kernel(enable_backward=False)
def _row_max(x: wp.array2d[wp.float64], out: wp.array[wp.float64]):
    i, c = wp.tid()
    k0 = c * CHUNK_ROWS
    m = wp.float64(0.0)
    for k in range(k0, wp.min(k0 + CHUNK_ROWS, x.shape[1])):
        m = wp.max(m, wp.abs(x[i, k]))
    wp.atomic_max(out, i, m)


@wp.kernel(enable_backward=False)
def _col_max(x: wp.array2d[wp.float64], out: wp.array[wp.float64]):
    c, j = wp.tid()
    k0 = c * CHUNK_ROWS
    m = wp.float64(0.0)
    for k in range(k0, wp.min(k0 + CHUNK_ROWS, x.shape[0])):
        m = wp.max(m, wp.abs(x[k, j]))
    wp.atomic_max(out, j, m)


@wp.kernel(enable_backward=False)
def _scales(amax: wp.array[wp.float64], bits: int, scale: wp.array[wp.float64], inv: wp.array[wp.float64]):
    # scale = 2^(bits - e) with amax < 2^e, so that |x| scale <= 2^bits
    i = wp.tid()
    a = amax[i]
    s = wp.float64(1.0)
    if a > wp.float64(0.0):
        e = wp.int32(wp.floor(wp.log2(a))) + 1
        s = wp.pow(wp.float64(2.0), wp.float64(bits - e))
    scale[i] = s
    inv[i] = wp.float64(1.0) / s


class OzakiGemm:
    """``c = a @ b`` for FP64 PyTorch tensors ``a`` (M, K), ``b`` (K, N), ``c`` (M, N) with ``moduli`` INT8 GEMMs.
    ``chunk``: moduli per batched INT8 GEMM (default: as many as fit in half the free memory)."""

    def __init__(self, a, b, c, moduli: int = 16, chunk: int | None = None):
        self.a, self.b, self.c = a, b, c
        m, k = a.shape
        _, n = b.shape
        assert k < 2**17, "INT32 accumulation is exact for K < 2^17"
        self.mods = MODULI[:moduli]
        P = reduce(lambda x, y: x * y, self.mods)
        budget = P.bit_length() - 1 - 2 - math.ceil(math.log2(max(k, 2)))
        self.bits_a = min(budget // 2, MAX_BITS)
        self.bits_b = min(budget - budget // 2, MAX_BITS)
        L = math.ceil((P.bit_length() + 14) / LIMB) + 1
        self.nlimbs = L
        weights = []
        for mod in self.mods:
            q = P // mod
            weights.append(tuple(_limbs((q * pow(q, -1, mod)) % P, L)))
        self.weights = tuple(weights)
        self.p_limbs = tuple(_limbs(P, L))
        self.p_value = float(P)
        dev = a.device
        z = lambda *s, dt: torch.empty(s, dtype=dt, device=dev)  # noqa: E731
        self.acc = z(L, m, n, dt=torch.int32)
        if chunk is None:
            free = torch.cuda.mem_get_info()[0]
            per = (m + n) * k + 4 * m * n
            chunk = max(1, min(len(self.mods), int(0.5 * free // per)))
        self.chunks = [self.mods[i : i + chunk] for i in range(0, len(self.mods), chunk)]
        g = max(len(ch) for ch in self.chunks)
        self.a8 = z(g, m, k, dt=torch.int8)
        self.b8 = z(g, n, k, dt=torch.int8)
        self.c32 = z(g, m, n, dt=torch.int32)
        self.amax, self.bmax = z(m, dt=torch.float64), z(n, dt=torch.float64)
        self.sa, self.ia, self.sb, self.ib = (z(m, dt=torch.float64), z(m, dt=torch.float64),
                                              z(n, dt=torch.float64), z(n, dt=torch.float64))
        self.gemms = {}
        for ch in self.chunks:
            gg = len(ch)
            if gg not in self.gemms:
                self.gemms[gg] = lt.LtGemm(self.a8[:gg], self.b8[:gg], self.c32[:gg], trans_b=True)
        W = wp.from_torch
        self.wa, self.wb, self.wc = W(a), W(b), W(c)
        self.wamax, self.wbmax = W(self.amax), W(self.bmax)
        self.wsa, self.wia, self.wsb, self.wib = W(self.sa), W(self.ia), W(self.sb), W(self.ib)
        self.wa8, self.wb8, self.wc32, self.wacc = W(self.a8), W(self.b8), W(self.c32), W(self.acc)
        self.shape = (m, n, k)
        self.plan = []
        start = 0
        for idx, ch in enumerate(self.chunks):
            rows, cols = _residue_kernels(ch)
            accumulate = _accumulate_kernel(ch, self.weights[start : start + len(ch)], L, idx == 0)
            self.plan.append((ch, rows, cols, accumulate))
            start += len(ch)
        self.finish = _finish_kernel(self.p_limbs, self.p_value)

    def run(self) -> None:
        m, n, k = self.shape
        chunks_k = (k + CHUNK_ROWS - 1) // CHUNK_ROWS
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream()), sync_enter=False, sync_exit=False):
            self.amax.zero_()
            self.bmax.zero_()
            wp.launch(_row_max, (m, chunks_k), [self.wa, self.wamax])
            wp.launch(_col_max, (chunks_k, n), [self.wb, self.wbmax])
            wp.launch(_scales, m, [self.wamax, self.bits_a, self.wsa, self.wia])
            wp.launch(_scales, n, [self.wbmax, self.bits_b, self.wsb, self.wib])
            for ch, rows, cols, accumulate in self.plan:
                g = len(ch)
                wp.launch(rows, (m, k), [self.wa, self.wsa, self.wa8])
                wp.launch(cols, (n, k), [self.wb, self.wsb, self.wb8])
                self.gemms[g].run()
                wp.launch(accumulate, (m, n), [self.wc32, self.wacc])
            wp.launch(self.finish, (m, n), [self.wacc, self.wia, self.wib, self.wc])

    def describe(self) -> dict:
        return {"moduli": len(self.mods), "bits_a": self.bits_a, "bits_b": self.bits_b, "chunks": len(self.chunks)}


def self_test(n: int = 256, k: int = 1000, moduli: int = 16) -> float:
    """Max error relative to (|A||B|) on a small random problem (for a quick sanity check)."""
    rng = np.random.default_rng(0)
    a = torch.tensor(rng.standard_normal((n, k)), device="cuda")
    b = torch.tensor(rng.standard_normal((k, n)), device="cuda")
    c = torch.empty((n, n), dtype=torch.float64, device="cuda")
    OzakiGemm(a, b, c, moduli).run()
    ref = (a.cpu().numpy() @ b.cpu().numpy())
    scale = np.abs(a.cpu().numpy()) @ np.abs(b.cpu().numpy())
    return float((np.abs(c.cpu().numpy() - ref) / scale).max())
