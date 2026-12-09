"""Shared Warp building blocks: flat parameter storage, Adam with global-norm clipping, GEMM helper, small kernels."""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
from warp_nn import linalg

from .attention import wsum

# ---------------------------------------------------------------------------------------------------------------------
# Parameters


class ParamSet:
    """Named parameters in one flat FP32 buffer (plus gradients, Adam moments and an optional low-precision copy).

    Every parameter starts at a 256-byte boundary, so the views are valid GEMM operands. Parameters added with
    ``atomic=True`` are stored first and contiguously: their gradients are accumulated with atomics and cleared by
    one memset per step (:meth:`zero_atomic_grads`); all other gradients are overwritten by their GEMMs.
    """

    PAD = 64  # floats

    def __init__(self, device):
        self.device = device
        self.specs: list[tuple[str, tuple, np.ndarray, bool]] = []

    @staticmethod
    def _padded(count: int) -> int:
        return (count + ParamSet.PAD - 1) // ParamSet.PAD * ParamSet.PAD

    def add(self, name, shape, init, atomic=False):
        self.specs.append((name, tuple(shape), np.asarray(init, np.float32).reshape(shape), atomic))

    def finalize(self, lowp_dtype=None):
        specs = [s for s in self.specs if s[3]] + [s for s in self.specs if not s[3]]
        self.specs = specs
        offsets, off = {}, 0
        for name, shape, _, _ in specs:
            offsets[name] = off
            off += self._padded(int(np.prod(shape)))
        self.n_atomic = sum(self._padded(int(np.prod(s[1]))) for s in specs if s[3])
        flat = np.zeros(off, np.float32)
        for name, shape, a, _ in specs:
            flat[offsets[name] : offsets[name] + a.size] = a.ravel()
        dev = self.device
        self.p = wp.array(flat, dtype=float, device=dev)
        self.g = wp.zeros_like(self.p)
        self.m = wp.zeros_like(self.p)
        self.v = wp.zeros_like(self.p)
        self.step = wp.zeros(1, dtype=float, device=dev)
        self.sumsq = wp.zeros(1, dtype=float, device=dev)
        self.offsets = offsets
        self.shapes = {name: shape for name, shape, _, _ in specs}

        def view(base, name, dtype):
            size = wp.types.type_size_in_bytes(dtype)
            return wp.array(ptr=base.ptr + size * offsets[name], shape=self.shapes[name], dtype=dtype, device=dev)

        self.P = {n: view(self.p, n, float) for n in offsets}
        self.G = {n: view(self.g, n, float) for n in offsets}
        self.lowp = lowp_dtype
        self.p16 = None
        self.P16 = self.P
        if lowp_dtype is not None:
            self.p16 = wp.empty(self.p.shape[0], dtype=lowp_dtype, device=dev)
            wp.launch(cast_kernel, dim=self.p.shape[0], inputs=[self.p], outputs=[self.p16], device=dev)
            self.P16 = {n: view(self.p16, n, lowp_dtype) for n in offsets}
        self._atomic_grads = wp.array(ptr=self.g.ptr, shape=(max(self.n_atomic, 1),), dtype=float, device=dev)
        return self

    @property
    def count(self) -> int:
        return sum(int(np.prod(s[1])) for s in self.specs)

    def zero_atomic_grads(self):
        if self.n_atomic:
            self._atomic_grads.zero_()

    def numpy(self, name):
        return self.P[name].numpy()

    def grad_numpy(self, name):
        return self.G[name].numpy()


@wp.kernel
def cast_kernel(src: wp.array[float], dst: wp.array[Any]):
    i = wp.tid()
    dst[i] = dst.dtype(src[i])


@wp.kernel
def _increment(step: wp.array[float]):
    step[0] = step[0] + 1.0


SUMSQ_BD = 256


@wp.kernel
def _sumsq_kernel(g: wp.array[float], n: int, stride: int, out: wp.array[float]):
    blk, lane = wp.tid()
    s = float(0.0)
    i = blk * SUMSQ_BD + lane
    while i < n:
        s += g[i] * g[i]
        i += stride
    t = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0)
    if lane == 0:
        wp.atomic_add(out, 0, t)


@wp.kernel
def _adam_kernel(
    p: wp.array[float],
    g: wp.array[float],
    m: wp.array[float],
    v: wp.array[float],
    step: wp.array[float],
    sumsq: wp.array[float],
    max_norm: float,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    p16: wp.array[Any],
):
    i = wp.tid()
    t = step[0]
    clip = float(1.0)
    if max_norm > 0.0:
        clip = wp.min(1.0, max_norm / (wp.sqrt(sumsq[0]) + 1.0e-6))
    gi = g[i] * clip
    mi = beta1 * m[i] + (1.0 - beta1) * gi
    vi = beta2 * v[i] + (1.0 - beta2) * gi * gi
    m[i] = mi
    v[i] = vi
    bc1 = 1.0 - wp.pow(beta1, t)
    bc2 = 1.0 - wp.pow(beta2, t)
    pi = p[i] - lr / bc1 * mi / (wp.sqrt(vi) / wp.sqrt(bc2) + eps)
    p[i] = pi
    if p16:
        p16[i] = p16.dtype(pi)


def adam_step(ps: ParamSet, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, max_norm=1.0):
    """PyTorch ``Adam`` after ``clip_grad_norm_(max_norm)`` on all the parameters of ``ps`` (device-side step)."""
    dev = ps.device
    wp.launch(_increment, dim=1, inputs=[ps.step], device=dev)
    n = ps.p.shape[0]
    if max_norm > 0.0:
        ps.sumsq.zero_()
        sms = wp.get_device(dev).sm_count
        nblk = min(4 * sms, (n + SUMSQ_BD - 1) // SUMSQ_BD)
        wp.launch_tiled(
            _sumsq_kernel, dim=[nblk], inputs=[ps.g, n, nblk * SUMSQ_BD, ps.sumsq], block_dim=SUMSQ_BD, device=dev
        )
    p16 = ps.p16 if ps.p16 is not None else wp.empty(0, dtype=float, device=dev)
    wp.launch(
        _adam_kernel,
        dim=n,
        inputs=[ps.p, ps.g, ps.m, ps.v, ps.step, ps.sumsq, max_norm, lr, betas[0], betas[1], eps, p16],
        device=dev,
    )


# ---------------------------------------------------------------------------------------------------------------------
# GEMM



def mm(a, b, out, *, trans_a=False, trans_b=False, bias=None, act=None, beta=0.0, bias_grad=None, tf32=True):
    """``out = act(op(a) @ op(b) + bias) + beta * out`` (weights are stored ``(in, out)``: ``y = x @ W``)."""
    linalg.gemm(
        a,
        b,
        out,
        trans_a=trans_a,
        trans_b=trans_b,
        bias=bias,
        activation=act,
        beta=beta,
        bias_grad=bias_grad,
        tf32=tf32,
        record_tape=False,
    )
    return out


def pad_to(n: int, m: int = 8) -> int:
    return (n + m - 1) // m * m


# ---------------------------------------------------------------------------------------------------------------------
# Small kernels


@wp.kernel
def normalize_input(
    x: wp.array2d[float], mean: wp.array[float], std: wp.array[float], n_in: int, xn: wp.array2d[Any]
):
    """``xn[:, :n_in] = (x - mean) / std``, zero padding columns."""
    i, j = wp.tid()
    v = float(0.0)
    if j < n_in:
        v = (x[i, j] - mean[j]) / std[j]
    xn[i, j] = xn.dtype(v)


@wp.kernel
def unnormalize_rows(
    y: wp.array2d[float],
    row_stride: int,
    row_offset: int,
    std: wp.array[float],
    mean: wp.array[float],
    out: wp.array2d[float],
):
    """``out[b] = y[b * row_stride + row_offset, :n_out] * std + mean``."""
    b, j = wp.tid()
    out[b, j] = y[b * row_stride + row_offset, j] * std[j] + mean[j]


@wp.kernel
def _mse_grad_warp(
    pred: wp.array2d[float],
    target: wp.array2d[float],
    n_out: int,
    B: int,
    T: int,
    time_major: int,
    scale: float,
    dpred: wp.array2d[Any],
    loss: wp.array[float],
):
    # one 32-thread tile block per row: coalesced loads, a single-warp tile reduction and one atomic per row
    r, lane = wp.tid()
    tr = r
    if time_major != 0:  # pred rows t * B + b, target rows b * T + t
        tt = r // B
        tr = (r - tt * B) * T + tt
    s = float(0.0)
    for j in range(lane, dpred.shape[1], 32):
        d = float(0.0)
        if j < n_out:
            d = pred[r, j] - target[tr, j]
            s += d * d
        dpred[r, j] = dpred.dtype(scale * d)
    s = wsum(s)
    if lane == 0:
        wp.atomic_add(loss, 0, s * scale * 0.5)


def mse_loss_grad(pred, target, n_out, dpred, loss, B=0, T=0, time_major=False):
    """``dpred = d MSE / d pred`` (zero for padding columns) and ``loss += MSE``; ``time_major``: pred rows are
    ``t * B + b`` while target rows are ``b * T + t``."""
    rows = pred.shape[0]
    wp.launch_tiled(
        _mse_grad_warp, dim=[rows],
        inputs=[pred, target, n_out, B, T, int(time_major), 2.0 / (rows * n_out)],
        outputs=[dpred, loss], block_dim=32, device=pred.device,
    )


@wp.kernel
def relu_backward(dy: wp.array[Any], y: wp.array[Any]):
    """``dy *= (y > 0)`` (in place; ``y`` is the ReLU output)."""
    i = wp.tid()
    if float(y[i]) <= 0.0:
        dy[i] = dy.dtype(0.0)


_SQRT1_2 = 0.7071067811865476
_INV_SQRT_2PI = 0.3989422804014327


@wp.kernel
def gelu_forward(u: wp.array[Any], g: wp.array[Any]):
    """Exact (erf) GELU, like ``torch.nn.GELU()``."""
    i = wp.tid()
    x = float(u[i])
    g[i] = g.dtype(0.5 * x * (1.0 + wp.erf(x * _SQRT1_2)))


@wp.kernel
def gelu_backward(dg: wp.array[Any], u: wp.array[Any]):
    """``dg *= gelu'(u)`` (in place)."""
    i = wp.tid()
    x = float(u[i])
    d = 0.5 * (1.0 + wp.erf(x * _SQRT1_2)) + x * wp.exp(-0.5 * x * x) * _INV_SQRT_2PI
    dg[i] = dg.dtype(float(dg[i]) * d)


@wp.kernel
def time_colsum(d: wp.array2d[Any], T: int, rows_per_chunk: int, B: int, out: wp.array2d[float]):
    """``out[t, j] += sum_b d[b * T + t, j]`` (position-embedding gradient; chunks of batch rows, atomics)."""
    c, t, j = wp.tid()
    s = float(0.0)
    b0 = c * rows_per_chunk
    b1 = wp.min(b0 + rows_per_chunk, B)
    for b in range(b0, b1):
        s += float(d[b * T + t, j])
    wp.atomic_add(out, t, j, s)


def flat(a):
    return a.flatten()


def nrm(x):
    return float(np.linalg.norm(x))


def rel_err(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def timed(run, iters, repeats=5, device=None):
    """Median ms per call over ``repeats`` groups of ``iters`` calls (CUDA events)."""
    times = []
    for _ in range(repeats):
        e0 = wp.Event(device=device, enable_timing=True)
        e1 = wp.Event(device=device, enable_timing=True)
        wp.record_event(e0)
        for _ in range(iters):
            run()
        wp.record_event(e1)
        wp.synchronize_event(e1)
        times.append(wp.get_event_elapsed_time(e0, e1) / iters)
    return float(np.median(times)), times

