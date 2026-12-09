"""Ensemble MLPs on ``warp_nn.linalg.gemm`` with hand-written backward passes, flat parameter storage and fused optimizers.

An ``EnsembleMLP`` holds ``E`` independent networks of the same shape (e.g. the two Q-networks of SAC) whose layers
are evaluated together as batched GEMMs: activations are ``(E, B, features)`` arrays and weights ``(E, in, out)``
arrays (``y = x @ W``). Hidden layers are ``Linear -> LayerNorm -> SiLU`` (as in FastTD3/FastSAC); the output
layer is linear and its bias is added by the consumer of the output (the loss kernels).

All the parameters of a ``ParamSet`` (and their gradients and Adam moments) live in single flat arrays, so a
whole network is updated by one AdamW kernel and a target network by one Polyak kernel.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import warp as wp
from warp_nn import linalg

# ---------------------------------------------------------------------------------------------------------------------
# Parameter storage and optimizers


class ParamSet:
    """Flat parameter / gradient / AdamW-moment storage with typed (256-byte aligned) views."""

    PAD = 64  # floats

    def __init__(self, device):
        self.device = device
        self.specs: list[tuple[tuple[int, ...], np.ndarray]] = []

    @staticmethod
    def _padded(count: int) -> int:
        return (count + ParamSet.PAD - 1) // ParamSet.PAD * ParamSet.PAD

    @property
    def size(self) -> int:
        return sum(self._padded(int(np.prod(s))) for s, _ in self.specs)

    def add(self, shape, init) -> int:
        self.specs.append((tuple(shape), np.asarray(init, np.float32).reshape(shape)))
        return len(self.specs) - 1

    def finalize(self, lowp_dtype=None):
        """Allocate the storage; ``lowp_dtype`` (e.g. ``wp.bfloat16``) adds a low-precision copy of the parameters
        (``p16``), kept up to date by :func:`adamw_step` and :func:`polyak`, for mixed-precision GEMMs."""
        flat = np.zeros(self.size, np.float32)
        offset = 0
        for _, a in self.specs:
            flat[offset : offset + a.size] = a.ravel()
            offset += self._padded(a.size)
        self.p = wp.array(flat, dtype=float, device=self.device)
        self.g = wp.zeros_like(self.p)
        self.m = wp.zeros_like(self.p)
        self.v = wp.zeros_like(self.p)
        self.step = wp.zeros(1, dtype=float, device=self.device)
        self.p_views, self.g_views = [], []
        offset = 0
        for shape, _ in self.specs:
            self.p_views.append(wp.array(ptr=self.p.ptr + 4 * offset, shape=shape, dtype=float, device=self.device))
            self.g_views.append(wp.array(ptr=self.g.ptr + 4 * offset, shape=shape, dtype=float, device=self.device))
            offset += self._padded(int(np.prod(shape)))
        self.p16, self.p16_views = None, None
        if lowp_dtype is not None:
            self.p16 = wp.empty(self.p.shape[0], dtype=lowp_dtype, device=self.device)
            wp.launch(_cast_kernel, dim=self.p.shape[0], inputs=[self.p], outputs=[self.p16], device=self.device)
            size = wp.types.type_size_in_bytes(lowp_dtype)
            self.p16_views = []
            offset = 0
            for shape, _ in self.specs:
                ptr = self.p16.ptr + size * offset
                self.p16_views.append(wp.array(ptr=ptr, shape=shape, dtype=lowp_dtype, device=self.device))
                offset += self._padded(int(np.prod(shape)))
        return self

    def copy_from(self, other: ParamSet):
        wp.copy(self.p, other.p)
        if self.p16 is not None:
            wp.launch(_cast_kernel, dim=self.p.shape[0], inputs=[self.p], outputs=[self.p16], device=self.device)


@wp.kernel
def _cast_kernel(src: wp.array[float], dst: wp.array[Any]):
    i = wp.tid()
    dst[i] = dst.dtype(src[i])


@wp.kernel
def _increment(step: wp.array[float]):
    step[0] = step[0] + 1.0


@wp.kernel
def _adamw_kernel(
    p: wp.array[float],
    g: wp.array[float],
    m: wp.array[float],
    v: wp.array[float],
    step: wp.array[float],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
):
    i = wp.tid()
    t = step[0]
    gi = g[i]
    mi = beta1 * m[i] + (1.0 - beta1) * gi
    vi = beta2 * v[i] + (1.0 - beta2) * gi * gi
    m[i] = mi
    v[i] = vi
    m_hat = mi / (1.0 - wp.pow(beta1, t))
    v_hat = vi / (1.0 - wp.pow(beta2, t))
    p[i] = p[i] * (1.0 - lr * weight_decay) - lr * m_hat / (wp.sqrt(v_hat) + eps)


@wp.kernel
def _adamw_lowp_kernel(
    p: wp.array[float],
    g: wp.array[float],
    m: wp.array[float],
    v: wp.array[float],
    step: wp.array[float],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    p16: wp.array[Any],
):
    i = wp.tid()
    t = step[0]
    gi = g[i]
    mi = beta1 * m[i] + (1.0 - beta1) * gi
    vi = beta2 * v[i] + (1.0 - beta2) * gi * gi
    m[i] = mi
    v[i] = vi
    m_hat = mi / (1.0 - wp.pow(beta1, t))
    v_hat = vi / (1.0 - wp.pow(beta2, t))
    pi = p[i] * (1.0 - lr * weight_decay) - lr * m_hat / (wp.sqrt(v_hat) + eps)
    p[i] = pi
    p16[i] = p16.dtype(pi)


def adamw_step(ps: ParamSet, lr: float, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 1e-3):
    """One (decoupled weight decay) AdamW step on all the parameters of ``ps`` (bias-corrected, device step)."""
    wp.launch(_increment, dim=1, inputs=[ps.step], device=ps.device)
    args = [ps.p, ps.g, ps.m, ps.v, ps.step, lr, betas[0], betas[1], eps, weight_decay]
    if ps.p16 is None:
        wp.launch(_adamw_kernel, dim=ps.p.shape[0], inputs=args, device=ps.device)
    else:
        wp.launch(_adamw_lowp_kernel, dim=ps.p.shape[0], inputs=[*args, ps.p16], device=ps.device)


@wp.kernel
def _polyak_kernel(target: wp.array[float], online: wp.array[float], tau: float):
    i = wp.tid()
    target[i] = (1.0 - tau) * target[i] + tau * online[i]


@wp.kernel
def _polyak_lowp_kernel(target: wp.array[float], online: wp.array[float], tau: float, target16: wp.array[Any]):
    i = wp.tid()
    t = (1.0 - tau) * target[i] + tau * online[i]
    target[i] = t
    target16[i] = target16.dtype(t)


def polyak(target: ParamSet, online: ParamSet, tau: float):
    if target.p16 is None:
        wp.launch(_polyak_kernel, dim=target.p.shape[0], inputs=[target.p, online.p, tau], device=target.device)
    else:
        wp.launch(
            _polyak_lowp_kernel, dim=target.p.shape[0], inputs=[target.p, online.p, tau, target.p16], device=target.device
        )


# ---------------------------------------------------------------------------------------------------------------------
# Fused LayerNorm + SiLU (row kernels)

LN_EPS = 1e-5


@wp.func
def _sigmoid(x: float):
    if x < 0.0:
        e = wp.exp(x)
        return e / (1.0 + e)
    return 1.0 / (1.0 + wp.exp(-x))


_ln_cache: dict = {}


LN_BLOCK_DIM = {"forward": None, "backward": None}  # threads per row (None: by width), for experiments


def _ln_block_dim(F: int, which: str) -> int:
    if LN_BLOCK_DIM[which] is not None:
        return LN_BLOCK_DIM[which]
    if which == "forward":
        return 32 if F <= 256 else 128  # one warp per row for narrow layers, else 4 warps
    # backward (two block reductions per row): the largest power of two <= F / 2 (measured on F = 128 ... 768)
    bd = 32
    while bd * 2 <= F // 2 and bd < 256:
        bd *= 2
    return bd


def _ln_silu_kernels(F: int, BD: int | None = None):
    """Forward and backward kernels of ``h = silu(LayerNorm(z + bias) * gamma + beta)`` for rows of ``F`` features."""
    BD = BD or _ln_block_dim(F, "forward")
    if (F, BD) in _ln_cache:
        return _ln_cache[(F, BD)]
    K = (F + BD - 1) // BD
    FULL = F % BD == 0
    inv_f = 1.0 / F

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": K + 1})
    def forward(
        z: wp.array2d[Any],  # (E * B, F) GEMM outputs (without bias), float32 or low precision
        bias: wp.array2d[float],  # (E, F)
        gamma: wp.array2d[float],
        beta: wp.array2d[float],
        rows_per_member: int,
        h: wp.array2d[Any],
        mean: wp.array[float],
        rstd: wp.array[float],
    ):
        row, lane = wp.tid()
        e = row // rows_per_member
        v = wp.vector(dtype=float, length=wp.static(K))
        s = float(0.0)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                v[k] = float(z[row, j]) + bias[e, j]
                s += v[k]
        mu = wp.tile_extract(wp.tile_sum(wp.tile(s)), 0) * wp.static(inv_f)
        q = float(0.0)
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                d = v[k] - mu
                q += d * d
        var = wp.tile_extract(wp.tile_sum(wp.tile(q)), 0) * wp.static(inv_f)
        r = 1.0 / wp.sqrt(var + wp.static(LN_EPS))
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                u = (v[k] - mu) * r * gamma[e, j] + beta[e, j]
                h[row, j] = h.dtype(u * _sigmoid(u))
        if lane == 0:
            mean[row] = mu
            rstd[row] = r

    @wp.kernel(enable_backward=False, module="unique", module_options={"max_unroll": K + 1})
    def backward(
        z: wp.array2d[Any],
        bias: wp.array2d[float],
        gamma: wp.array2d[float],
        beta: wp.array2d[float],
        mean: wp.array[float],
        rstd: wp.array[float],
        rows_per_member: int,
        rows_per_block: int,
        param_grads: int,
        dh: wp.array2d[Any],  # in: d loss / d h, out: d loss / d z (in place)
        dbias: wp.array2d[float],
        dgamma: wp.array2d[float],
        dbeta: wp.array2d[float],
    ):
        blk, lane = wp.tid()
        start = blk * rows_per_block
        end = wp.min(start + rows_per_block, z.shape[0])
        e = start // rows_per_member  # blocks never straddle ensemble members (rows_per_block divides B)
        g = wp.vector(dtype=float, length=wp.static(K))
        bt = wp.vector(dtype=float, length=wp.static(K))
        bs = wp.vector(dtype=float, length=wp.static(K))
        acc_g = wp.vector(dtype=float, length=wp.static(K))
        acc_b = wp.vector(dtype=float, length=wp.static(K))
        acc_z = wp.vector(dtype=float, length=wp.static(K))
        for k in range(wp.static(K)):
            j = lane + k * wp.static(BD)
            if wp.static(FULL) or j < wp.static(F):
                g[k] = gamma[e, j]
                bt[k] = beta[e, j]
                bs[k] = bias[e, j]
        for row in range(start, end):
            mu = mean[row]
            r = rstd[row]
            xh = wp.vector(dtype=float, length=wp.static(K))
            dx = wp.vector(dtype=float, length=wp.static(K))
            s1 = float(0.0)
            s2 = float(0.0)
            for k in range(wp.static(K)):
                j = lane + k * wp.static(BD)
                if wp.static(FULL) or j < wp.static(F):
                    xh[k] = (float(z[row, j]) + bs[k] - mu) * r
                    u = xh[k] * g[k] + bt[k]
                    sg = _sigmoid(u)
                    du = float(dh[row, j]) * sg * (1.0 + u * (1.0 - sg))
                    acc_g[k] += du * xh[k]
                    acc_b[k] += du
                    dx[k] = du * g[k]
                    s1 += dx[k]
                    s2 += dx[k] * xh[k]
            s1 = wp.tile_extract(wp.tile_sum(wp.tile(s1)), 0) * wp.static(inv_f)
            s2 = wp.tile_extract(wp.tile_sum(wp.tile(s2)), 0) * wp.static(inv_f)
            for k in range(wp.static(K)):
                j = lane + k * wp.static(BD)
                if wp.static(FULL) or j < wp.static(F):
                    dz = r * (dx[k] - s1 - xh[k] * s2)
                    dh[row, j] = dh.dtype(dz)
                    acc_z[k] += dz
        if param_grads != 0:
            for k in range(wp.static(K)):
                j = lane + k * wp.static(BD)
                if wp.static(FULL) or j < wp.static(F):
                    wp.atomic_add(dgamma, e, j, acc_g[k])
                    wp.atomic_add(dbeta, e, j, acc_b[k])
                    wp.atomic_add(dbias, e, j, acc_z[k])

    _ln_cache[(F, BD)] = (forward, backward, BD)
    return _ln_cache[(F, BD)]


@wp.kernel
def _member_colsum(d: wp.array3d[Any], rows_per_thread: int, g: wp.array2d[float]):
    # g[e, j] += sum over the batch rows of d[e, :, j]
    e, chunk, j = wp.tid()
    start = chunk * rows_per_thread
    end = wp.min(start + rows_per_thread, d.shape[1])
    s = float(0.0)
    for b in range(start, end):
        s += float(d[e, b, j])
    wp.atomic_add(g, e, j, s)


def _rows_per_block(batch: int, target: int = 32) -> int:
    for r in range(min(target, batch), 0, -1):
        if batch % r == 0:
            return r
    return 1


def _backward_rows_per_block(rows: int, batch: int, device) -> int:
    """Rows per block of the LayerNorm backward: enough blocks to fill the GPU (about 8 per SM), few atomics."""
    sms = wp.get_device(device).sm_count if wp.get_device(device).is_cuda else 1
    return _rows_per_block(batch, max(1, min(32, rows // (8 * sms))))


# ---------------------------------------------------------------------------------------------------------------------
# Ensemble MLP


class EnsembleMLP:
    """``E`` MLPs ``sizes = [in, h1, ..., out]`` with ``Linear -> LayerNorm -> SiLU`` hidden layers."""

    def __init__(self, ps: ParamSet, E: int, sizes, rng: np.random.Generator, tf32: bool = True, dtype=wp.float32):
        """``dtype``: GEMM operand and activation dtype (``wp.float32``, or ``wp.bfloat16`` / ``wp.float16`` for
        mixed precision: the parameter set then needs a low-precision copy, see :meth:`ParamSet.finalize`)."""
        self.ps, self.E, self.sizes, self.tf32, self.dtype = ps, E, list(sizes), tf32, dtype
        self.L = len(sizes) - 1
        self.W, self.b, self.gamma, self.beta = [], [], [], []
        for l, (i, o) in enumerate(zip(sizes[:-1], sizes[1:])):
            bound = 1.0 / math.sqrt(i)  # torch.nn.Linear default initialization
            self.W.append(ps.add((E, i, o), rng.uniform(-bound, bound, (E, i, o))))
            self.b.append(ps.add((E, o), rng.uniform(-bound, bound, (E, o))))
            if l < self.L - 1:
                self.gamma.append(ps.add((E, o), np.ones((E, o))))
                self.beta.append(ps.add((E, o), np.zeros((E, o))))

    # parameter and gradient views
    def p(self, index):
        return self.ps.p_views[index]

    def g(self, index):
        return self.ps.g_views[index]

    def out_bias(self):
        return self.p(self.b[-1])

    def w(self, l):
        """Weights of layer ``l`` in the GEMM operand dtype."""
        return self.p(self.W[l]) if self.dtype == wp.float32 else self.ps.p16_views[self.W[l]]

    def buffers(self, B: int):
        dev = self.ps.device
        E = self.E
        hidden = self.sizes[1:-1]
        return {
            "B": B,
            # hidden pre-activations in the operand dtype, outputs in float32
            "Z": [wp.zeros((E, B, o), dtype=self.dtype, device=dev) for o in hidden]
            + [wp.zeros((E, B, self.sizes[-1]), dtype=float, device=dev)],
            "H": [wp.zeros((E, B, o), dtype=self.dtype, device=dev) for o in hidden],
            "mean": [wp.zeros(E * B, dtype=float, device=dev) for _ in hidden],
            "rstd": [wp.zeros(E * B, dtype=float, device=dev) for _ in hidden],
            "dX": wp.zeros((E, B, self.sizes[0]), dtype=float, device=dev),
        }

    def forward(self, X, buf):
        """``X``: ``(E, B, in)``. Returns the output ``(E, B, out)`` without the output bias."""
        B = buf["B"]
        h = X
        for l in range(self.L):
            Z = buf["Z"][l]
            linalg.gemm(h, self.w(l), Z, tf32=self.tf32)
            if l < self.L - 1:
                F = self.sizes[l + 1]
                fwd, _, BD = _ln_silu_kernels(F, _ln_block_dim(F, "forward"))
                rows = self.E * B
                wp.launch_tiled(
                    fwd,
                    dim=[rows],
                    inputs=[
                        Z.reshape((rows, F)),
                        self.p(self.b[l]),
                        self.p(self.gamma[l]),
                        self.p(self.beta[l]),
                        B,
                    ],
                    outputs=[buf["H"][l].reshape((rows, F)), buf["mean"][l], buf["rstd"][l]],
                    block_dim=BD,
                    device=self.ps.device,
                )
                h = buf["H"][l]
        return buf["Z"][-1]

    def backward(self, X, buf, dout, param_grads: bool = True, input_grad: bool = False):
        """Backpropagate ``dout = d loss / d output`` (``(E, B, out)``, consumed as scratch).

        Accumulates the parameter gradients into the ``ParamSet`` gradients (weights are overwritten, biases and
        LayerNorm parameters accumulated: zero the gradients before) and, with ``input_grad``, writes
        ``d loss / d X`` into ``buf["dX"]``. Overwrites ``buf["H"]`` (call after :meth:`forward`).
        """
        B = buf["B"]
        E = self.E
        dev = self.ps.device
        dz = dout
        if param_grads:
            rows_per_thread = 64
            out = self.sizes[-1]
            wp.launch(
                _member_colsum,
                dim=(E, (B + rows_per_thread - 1) // rows_per_thread, out),
                inputs=[dz, rows_per_thread],
                outputs=[self.g(self.b[-1])],
                device=dev,
            )
        for l in range(self.L - 1, -1, -1):
            hin = X if l == 0 else buf["H"][l - 1]
            if param_grads:
                linalg.gemm(hin, dz, self.g(self.W[l]), trans_a=True, tf32=self.tf32)
            if l > 0:
                dh = buf["H"][l - 1]  # H[l-1] was consumed by the weight gradient above
                linalg.gemm(dz, self.w(l), dh, trans_b=True, tf32=self.tf32)
                F = self.sizes[l]
                _, bwd, BD = _ln_silu_kernels(F, _ln_block_dim(F, "backward"))
                rows = E * B
                rpb = _backward_rows_per_block(rows, B, dev)
                wp.launch_tiled(
                    bwd,
                    dim=[rows // rpb],
                    inputs=[
                        buf["Z"][l - 1].reshape((rows, F)),
                        self.p(self.b[l - 1]),
                        self.p(self.gamma[l - 1]),
                        self.p(self.beta[l - 1]),
                        buf["mean"][l - 1],
                        buf["rstd"][l - 1],
                        B,
                        rpb,
                        int(param_grads),
                    ],
                    outputs=[
                        dh.reshape((rows, F)),
                        self.g(self.b[l - 1]),
                        self.g(self.gamma[l - 1]),
                        self.g(self.beta[l - 1]),
                    ],
                    block_dim=BD,
                    device=dev,
                )
                dz = dh
            elif input_grad:
                linalg.gemm(dz, self.w(0), buf["dX"], trans_b=True, tf32=self.tf32)
