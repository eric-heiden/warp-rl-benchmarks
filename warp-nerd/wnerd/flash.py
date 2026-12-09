"""FlashNeRD (``ParallelNeRD``) streaming rollout in Warp: one CUDA graph per step, bounded per-block KV caches.

Per step and block: RMSNorm kernel -> packed projection GEMM ``[q | k | v | gate | r]`` -> one fused kernel that
computes the multi-query attention of the new frame over its ring-buffer cache (lag bias, per-environment age mask,
FP32 scores), the SwiGLU branch, and stores the new key/value pair -> merged output GEMM accumulated into the FP32
residual stream (``beta = 1``). The readout concatenations ``[RMSNorm(h), x]`` and ``[ReLU(p), x]`` are never
materialized by copies: the normalization kernels and GEMM epilogues write straight into column ranges of shared
row buffers, and the direct affine path is folded into the output GEMM by stacking ``[W_o; W_p]``.

Precision: GEMM operands in ``fp16`` (default, as in the paper), ``bf16`` or ``fp32`` (TF32); parameters, residual
stream, normalization and attention scores in FP32.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp

from .attention import wsum
from .common import mm, pad_to
from .config import FlashConfig
from .norm import norm_forward

_cache: dict = {}
LANES = 32
PAIRS = True  # vectorized attention kernel (64-wide heads)


@wp.func
def _silu(x: float):
    if x < 0.0:
        e = wp.exp(x)
        return x * e / (1.0 + e)
    return x / (1.0 + wp.exp(-x))


def _attn_kernel(H: int, D: int, K: int, S: int, F: int, C: int):
    key = (H, D, K, S, F, C)
    if key in _cache:
        return _cache[key]
    assert D == K and D % LANES == 0, "multi-query attention needs head_dim == kv_dim (multiple of 32)"
    R = D // LANES
    scale = 1.0 / math.sqrt(D)
    G0 = C + 2 * K  # gate columns
    R0 = G0 + F  # SwiGLU "r" columns

    KF = (F + LANES - 1) // LANES  # SwiGLU features per lane

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": max(2 * S * R, KF, H) + 1})
    def attn(
        Pk: wp.array2d[Any],  # (B, packed)
        cache: wp.array3d[Any],  # (B, S, 2 K) ring buffer
        bias: wp.array[float],  # (H * S) lag bias
        step: wp.array[int],
        age: wp.array[int],
        M: wp.array2d[Any],  # (B, C + F) = [attention | SwiGLU]
    ):
        # one warp per environment: the shared key/value head and the cache are read once for all query heads
        b, lane = wp.tid()
        st = step[0]
        ag = age[b]
        kv = wp.vector(dtype=float, length=wp.static(2 * S * R))  # lag-major [k | v] per lag
        for r in range(wp.static(R)):
            d = lane + r * 32
            kv[r] = float(Pk[b, wp.static(C) + d])
            kv[wp.static(R) + r] = float(Pk[b, wp.static(C + K) + d])
        for lag in range(1, wp.static(S)):
            if lag <= ag:
                slot = (st + wp.static(S) - lag) % wp.static(S)
                for r in range(wp.static(R)):
                    d = lane + r * 32
                    kv[lag * wp.static(2 * R) + r] = float(cache[b, slot, d])
                    kv[lag * wp.static(2 * R) + wp.static(R) + r] = float(cache[b, slot, wp.static(K) + d])
        slot0 = st % wp.static(S)  # the new pair replaces lag S (outside the span)
        for r in range(wp.static(R)):
            d = lane + r * 32
            cache[b, slot0, d] = cache.dtype(kv[r])
            cache[b, slot0, wp.static(K) + d] = cache.dtype(kv[wp.static(R) + r])
        for n in range(wp.static(H)):
            q = wp.vector(dtype=float, length=wp.static(R))
            for r in range(wp.static(R)):
                q[r] = float(Pk[b, n * wp.static(D) + lane + r * 32]) * wp.static(scale)
            s = wp.vector(dtype=float, length=wp.static(S))
            m = float(-1.0e30)
            for lag in range(wp.static(S)):
                if lag <= ag:
                    part = float(0.0)
                    for r in range(wp.static(R)):
                        part += q[r] * kv[lag * wp.static(2 * R) + r]
                    s[lag] = wsum(part) + bias[n * wp.static(S) + lag]
                    m = wp.max(m, s[lag])
            l = float(0.0)
            acc = wp.vector(dtype=float, length=wp.static(R))
            for lag in range(wp.static(S)):
                if lag <= ag:
                    e = wp.exp(s[lag] - m)
                    l += e
                    for r in range(wp.static(R)):
                        acc[r] += e * kv[lag * wp.static(2 * R) + wp.static(R) + r]
            inv = 1.0 / l
            for r in range(wp.static(R)):
                M[b, n * wp.static(D) + lane + r * 32] = M.dtype(acc[r] * inv)
        for kk in range(wp.static(KF)):
            j = kk * 32 + lane
            if wp.static(F % 32 == 0) or j < wp.static(F):
                g = float(Pk[b, wp.static(G0) + j])
                rr = float(Pk[b, wp.static(R0) + j])
                M[b, wp.static(C) + j] = M.dtype(_silu(g) * rr)

    _cache[key] = attn
    return attn


def _attn_kernel_pairs(H: int, S: int, F: int, C: int, T):
    """Vectorized variant for 64-wide heads: lane ``l`` owns features ``2 l, 2 l + 1`` (one 4-byte load per lane for
    16-bit types, a full 128-byte line per warp instruction); arrays are passed as views of 2-vectors."""
    key = ("pairs", H, S, F, C, T)
    if key in _cache:
        return _cache[key]
    V = wp.types.vector(2, T)
    scale = 1.0 / math.sqrt(64.0)
    K2 = C // 2  # column (in pairs) of k
    G2 = (C + 128) // 2  # gate
    R2 = G2 + F // 2  # SwiGLU "r"
    KF = (F // 2 + LANES - 1) // LANES  # pairs per lane

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": max(2 * S, KF, H) + 1})
    def attn(
        Pk: wp.array2d[V],  # (B, packed / 2)
        cache: wp.array3d[V],  # (B, S, 64): [k pairs | v pairs]
        bias: wp.array[float],
        step: wp.array[int],
        age: wp.array[int],
        M: wp.array2d[V],  # (B, (C + F) / 2)
    ):
        b, lane = wp.tid()
        st = step[0]
        ag = age[b]
        kv = wp.vector(dtype=float, length=wp.static(4 * S))  # per lag: k0 k1 v0 v1
        kc = Pk[b, wp.static(K2) + lane]
        vc = Pk[b, wp.static(K2 + 32) + lane]
        kv[0] = float(kc[0])
        kv[1] = float(kc[1])
        kv[2] = float(vc[0])
        kv[3] = float(vc[1])
        for lag in range(1, wp.static(S)):
            if lag <= ag:
                slot = (st + wp.static(S) - lag) % wp.static(S)
                kk = cache[b, slot, lane]
                vv = cache[b, slot, 32 + lane]
                kv[4 * lag] = float(kk[0])
                kv[4 * lag + 1] = float(kk[1])
                kv[4 * lag + 2] = float(vv[0])
                kv[4 * lag + 3] = float(vv[1])
        slot0 = st % wp.static(S)
        cache[b, slot0, lane] = kc
        cache[b, slot0, 32 + lane] = vc
        for n in range(wp.static(H)):
            qq = Pk[b, n * 32 + lane]
            q0 = float(qq[0]) * wp.static(scale)
            q1 = float(qq[1]) * wp.static(scale)
            s = wp.vector(dtype=float, length=wp.static(S))
            m = float(-1.0e30)
            for lag in range(wp.static(S)):
                if lag <= ag:
                    s[lag] = wsum(q0 * kv[4 * lag] + q1 * kv[4 * lag + 1]) + bias[n * wp.static(S) + lag]
                    m = wp.max(m, s[lag])
            l = float(0.0)
            a0 = float(0.0)
            a1 = float(0.0)
            for lag in range(wp.static(S)):
                if lag <= ag:
                    e = wp.exp(s[lag] - m)
                    l += e
                    a0 += e * kv[4 * lag + 2]
                    a1 += e * kv[4 * lag + 3]
            inv = 1.0 / l
            M[b, n * 32 + lane] = V(T(a0 * inv), T(a1 * inv))
        for kk in range(wp.static(KF)):
            j = kk * 32 + lane
            if wp.static((F // 2) % 32 == 0) or j < wp.static(F // 2):
                g = Pk[b, wp.static(G2) + j]
                r = Pk[b, wp.static(R2) + j]
                M[b, wp.static(C // 2) + j] = V(T(_silu(float(g[0])) * float(r[0])), T(_silu(float(g[1])) * float(r[1])))

    _cache[key] = attn
    return attn


def pairs(a):
    """View of a 2D/3D array with contiguous last dimension as an array of 2-vectors (half as many columns)."""
    V = wp.types.vector(2, a.dtype)
    size = wp.types.type_size_in_bytes(a.dtype)
    shape = (*a.shape[:-1], a.shape[-1] // 2)
    strides = (*a.strides[:-1], 2 * size)
    return wp.array(ptr=a.ptr, shape=shape, strides=strides, dtype=V, device=a.device)


@wp.kernel
def _flash_input(
    x: wp.array2d[float],
    mean: wp.array[float],
    std: wp.array[float],
    n_in: int,
    xa: wp.array2d[Any],
    xb: wp.array2d[Any],
):
    i, j = wp.tid()
    v = float(0.0)
    if j < n_in:
        v = (x[i, j] - mean[j]) / std[j]
    xa[i, j] = xa.dtype(v)
    xb[i, j] = xb.dtype(v)


@wp.kernel
def _flash_output(
    out: wp.array2d[float],
    std: wp.array[float],
    mean: wp.array[float],
    pred: wp.array2d[float],
    step: wp.array[int],
    age: wp.array[int],
):
    b, j = wp.tid()
    pred[b, j] = out[b, j] * std[j] + mean[j]
    if j == 0:
        age[b] = wp.min(age[b] + 1, 1 << 30)
        if b == 0:
            step[0] = step[0] + 1


class WarpFlashNeRD:
    def __init__(self, cfg: FlashConfig, weights: dict, precision="fp16", device="cuda:0"):
        self.cfg, self.device = cfg, device
        self.AT = {"fp16": wp.float16, "bf16": wp.bfloat16, "fp32": wp.float32}[precision]
        self.tf32 = True
        C, R = cfg.hidden, cfg.readout
        self.din_p = pad_to(cfg.d_in, 8)
        self.dout_p = pad_to(cfg.d_out, 8)
        w = {k: np.asarray(v, np.float32) for k, v in weights.items()}
        AT, dev = self.AT, device
        lp = lambda a: wp.array(np.ascontiguousarray(a), dtype=AT, device=dev)  # noqa: E731
        f32 = lambda a: wp.array(np.ascontiguousarray(a), dtype=float, device=dev)  # noqa: E731
        We = np.zeros((self.din_p, C), np.float32)
        We[: cfg.d_in] = w["embed.weight"].T
        self.W_e, self.b_e = lp(We), f32(w["embed.bias"])
        self.blocks = []
        for l, S in enumerate(cfg.spans):
            p = f"blocks.{l}."
            self.blocks.append(
                dict(
                    S=S,
                    norm=f32(w[p + "norm.weight"]),
                    W_in=lp(w[p + "w_in.weight"].T),
                    W_out=lp(w[p + "w_out.weight"].T),
                    bias=f32(w[p + "lag_bias"].ravel()),
                    kernel=_attn_kernel_pairs(cfg.n_head, S, cfg.ffn, C, self.AT)
                    if PAIRS and cfg.head_dim == cfg.kv_dim == 64
                    else _attn_kernel(cfg.n_head, cfg.head_dim, cfg.kv_dim, S, cfg.ffn, C),
                )
            )
        self.norm_f = f32(w["norm_f.weight"])
        Wh = np.zeros((C + self.din_p, R), np.float32)
        Wh[:C] = w["w_h.weight"][:, :C].T
        Wh[C : C + cfg.d_in] = w["w_h.weight"][:, C:].T
        self.W_h = lp(Wh)
        self.b_h = lp(w["w_h.bias"])
        Wop = np.zeros((R + self.din_p, self.dout_p), np.float32)
        Wop[:R, : cfg.d_out] = w["w_o.weight"].T
        Wop[R : R + cfg.d_in, : cfg.d_out] = w["w_p.weight"].T
        bop = np.zeros(self.dout_p, np.float32)
        bop[: cfg.d_out] = w["w_o.bias"] + w["w_p.bias"]
        self.W_op, self.b_op = lp(Wop), f32(bop)
        self.in_mean, self.in_std = f32(w["in_mean"]), f32(w["in_std"])
        self.out_mean, self.out_std = f32(w["out_mean"]), f32(w["out_std"])

    def alloc(self, B: int):
        cfg, dev, AT = self.cfg, self.device, self.AT
        C, R = cfg.hidden, cfg.readout
        z = lambda *s, dt=AT: wp.zeros(s, dtype=dt, device=dev)  # noqa: E731
        self.B = B
        self.RD = z(B, C + self.din_p)  # [RMSNorm(h_L) | x]
        self.RO = z(B, R + self.din_p)  # [ReLU(p) | x]
        self.h = z(B, C, dt=float)
        self.zb = z(B, C)
        self.Pk = z(B, cfg.packed)
        self.M = z(B, cfg.merged)
        self.mean, self.rstd = z(B, dt=float), z(B, dt=float)
        self.caches = [z(B, S, 2 * cfg.kv_dim) for S in cfg.spans]
        self.out = z(B, self.dout_p, dt=float)
        self.pred = z(B, cfg.d_out, dt=float)
        self.step_ctr = wp.zeros(1, dtype=int, device=dev)
        self.age = wp.zeros(B, dtype=int, device=dev)
        vec = PAIRS and cfg.head_dim == cfg.kv_dim == 64
        conv = pairs if vec else (lambda a: a)
        self._attn_args = [(conv(self.Pk), conv(c), conv(self.M)) for c in self.caches]
        return self

    def reset(self):
        self.step_ctr.zero_()
        self.age.zero_()

    def step(self, x):
        """One streaming step: raw ``x`` (B, d_in) -> ``self.pred`` (B, d_out) un-normalized increments."""
        cfg, dev, B, tf = self.cfg, self.device, self.B, self.tf32
        C, R = cfg.hidden, cfg.readout
        xa, xb = self.RD[:, C:], self.RO[:, R:]
        wp.launch(_flash_input, dim=(B, self.din_p), inputs=[x, self.in_mean, self.in_std, cfg.d_in], outputs=[xa, xb], device=dev)
        mm(xa, self.W_e, self.h, bias=self.b_e, tf32=tf)
        for blk, cache, args in zip(self.blocks, self.caches, self._attn_args):
            norm_forward(self.h, blk["norm"], self.zb, self.mean, self.rstd, eps=cfg.rms_eps, rms=True)
            mm(self.zb, blk["W_in"], self.Pk, tf32=tf)
            wp.launch_tiled(blk["kernel"], dim=[B], inputs=[args[0], args[1], blk["bias"], self.step_ctr, self.age, args[2]], block_dim=LANES, device=dev)
            mm(self.M, blk["W_out"], self.h, beta=1.0, tf32=tf)
        norm_forward(self.h, self.norm_f, self.RD[:, :C], self.mean, self.rstd, eps=cfg.rms_eps, rms=True)
        mm(self.RD, self.W_h, self.RO[:, :R], bias=self.b_h, act="relu", tf32=tf)
        mm(self.RO, self.W_op, self.out, bias=self.b_op, tf32=tf)
        wp.launch(_flash_output, dim=(B, cfg.d_out), inputs=[self.out, self.out_std, self.out_mean], outputs=[self.pred, self.step_ctr, self.age], device=dev)
        return self.pred


def random_weights(cfg: FlashConfig, seed=0) -> dict:
    """Random weights with the PyTorch ``state_dict`` names of ``baselines/torch_flashnerd.FlashNeRD``."""
    rng = np.random.default_rng(seed)
    C, R = cfg.hidden, cfg.readout
    n = lambda *s, std=0.02: (rng.standard_normal(s) * std).astype(np.float32)  # noqa: E731
    w = {"embed.weight": n(C, cfg.d_in, std=0.2), "embed.bias": np.zeros(C, np.float32)}
    for l, S in enumerate(cfg.spans):
        p = f"blocks.{l}."
        w[p + "norm.weight"] = np.ones(C, np.float32)
        w[p + "w_in.weight"] = n(cfg.packed, C)
        w[p + "w_out.weight"] = n(C, cfg.merged)
        w[p + "lag_bias"] = n(cfg.n_head, S, std=0.5)
    w["norm_f.weight"] = np.ones(C, np.float32)
    w["w_h.weight"] = n(R, C + cfg.d_in, std=0.05)
    w["w_h.bias"] = np.zeros(R, np.float32)
    w["w_o.weight"] = n(cfg.d_out, R, std=0.05)
    w["w_o.bias"] = np.zeros(cfg.d_out, np.float32)
    w["w_p.weight"] = np.zeros((cfg.d_out, cfg.d_in), np.float32)
    w["w_p.bias"] = np.zeros(cfg.d_out, np.float32)
    w["in_mean"], w["in_std"] = np.zeros(cfg.d_in, np.float32), np.ones(cfg.d_in, np.float32)
    w["out_mean"], w["out_std"] = np.zeros(cfg.d_out, np.float32), np.ones(cfg.d_out, np.float32)
    return w
