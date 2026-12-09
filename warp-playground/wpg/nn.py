"""Minimal graph-capturable MLP built on warp_nn.linalg.gemm (cuBLASLt) and fused elementwise kernels."""
from __future__ import annotations

import math

import numpy as np
import warp as wp
from warp_nn import linalg


@wp.func
def elu(x: float):
    return wp.where(x > 0.0, x, wp.exp(x) - 1.0)


@wp.func
def elu_grad(z: float):
    return wp.where(z > 0.0, 1.0, wp.exp(z))


@wp.kernel
def k_elu(z: wp.array[float], h: wp.array[float]):
    i = wp.tid()
    h[i] = elu(z[i])


@wp.kernel
def k_elu_bwd(dh: wp.array[float], z: wp.array[float]):
    i = wp.tid()
    dh[i] = dh[i] * elu_grad(z[i])


@wp.kernel
def k_elu4(z: wp.array[wp.vec4], h: wp.array[wp.vec4]):
    i = wp.tid()
    v = z[i]
    h[i] = wp.vec4(elu(v[0]), elu(v[1]), elu(v[2]), elu(v[3]))


@wp.kernel
def k_elu_bwd4(dh: wp.array[wp.vec4], z: wp.array[wp.vec4]):
    i = wp.tid()
    g = dh[i]
    v = z[i]
    dh[i] = wp.vec4(g[0] * elu_grad(v[0]), g[1] * elu_grad(v[1]), g[2] * elu_grad(v[2]), g[3] * elu_grad(v[3]))


ELU_BWD_ROWS = 32


@wp.kernel
def k_elu_bwd_bias(dh: wp.array2d[float], z: wp.array2d[float], gb: wp.array[float]):
    # dh <- dh * elu'(z) in place, and gb[c] += column sums of the result (bias gradient of this layer)
    r, c = wp.tid()
    s = float(0.0)
    row0 = r * ELU_BWD_ROWS
    for k in range(ELU_BWD_ROWS):
        i = row0 + k
        if i < dh.shape[0]:
            g = dh[i, c] * elu_grad(z[i, c])
            dh[i, c] = g
            s += g
    wp.atomic_add(gb, c, s)


@wp.kernel
def k_colsum(dz: wp.array2d[float], gb: wp.array[float]):
    r, c = wp.tid()
    s = float(0.0)
    row0 = r * ELU_BWD_ROWS
    for k in range(ELU_BWD_ROWS):
        i = row0 + k
        if i < dz.shape[0]:
            s += dz[i, c]
    wp.atomic_add(gb, c, s)


def as_vec4(a):
    """Reinterpret a contiguous float array (size multiple of 4) as vec4."""
    return wp.array(ptr=a.ptr, shape=(a.size // 4,), dtype=wp.vec4, device=a.device)


def launch_elu(z, h):
    if z.size % 4 == 0:
        wp.launch(k_elu4, z.size // 4, [as_vec4(z), as_vec4(h)], device=z.device)
    else:
        wp.launch(k_elu, z.size, [z.flatten(), h.flatten()], device=z.device)


def launch_elu_bwd(dh, z):
    if dh.size % 4 == 0:
        wp.launch(k_elu_bwd4, dh.size // 4, [as_vec4(dh), as_vec4(z)], device=dh.device)
    else:
        wp.launch(k_elu_bwd, dh.size, [dh.flatten(), z.flatten()], device=dh.device)


class ParamSet:
    """Flat parameter / gradient / Adam-moment storage with typed views."""

    def __init__(self, device):
        self.device = device
        self.specs: list[tuple[tuple[int, ...], np.ndarray]] = []
        self.groups: dict[str, tuple[int, int]] = {}
        self._group_start = None

    def begin_group(self, name):
        self._group_name, self._group_start = name, self.size

    def end_group(self):
        self.groups[self._group_name] = (self._group_start, self.size)

    PAD = 64  # floats: keep every tensor view 256-byte aligned (cuBLASLt fast paths need aligned operands)

    @staticmethod
    def _padded(cnt):
        return (cnt + ParamSet.PAD - 1) // ParamSet.PAD * ParamSet.PAD

    @property
    def size(self):
        return sum(self._padded(int(np.prod(s))) for s, _ in self.specs)

    def add(self, shape, init) -> int:
        self.specs.append((tuple(shape), np.asarray(init, np.float32).reshape(shape)))
        return len(self.specs) - 1

    def finalize(self):
        n = self.size
        flat = np.zeros(n, np.float32)
        off = 0
        for _, a in self.specs:
            flat[off : off + a.size] = a.ravel()
            off += self._padded(a.size)
        self.p = wp.array(flat, dtype=float, device=self.device)
        self.g = wp.zeros(n, dtype=float, device=self.device)
        self.m = wp.zeros(n, dtype=float, device=self.device)
        self.v = wp.zeros(n, dtype=float, device=self.device)
        self.p_views, self.g_views = [], []
        off = 0
        for shape, _ in self.specs:
            cnt = int(np.prod(shape))
            self.p_views.append(wp.array(ptr=self.p.ptr + 4 * off, shape=shape, dtype=float, device=self.device))
            self.g_views.append(wp.array(ptr=self.g.ptr + 4 * off, shape=shape, dtype=float, device=self.device))
            off += self._padded(cnt)


class MLP:
    """``sizes = [in, h1, ..., out]`` with ELU hidden activations; weights stored as (in, out) so y = x @ W + b.

    ``tf32=True`` matches MuJoCo Playground's ``torch.set_float32_matmul_precision("high")``.
    """

    def __init__(self, pset: ParamSet, sizes, rng: np.random.Generator, tf32: bool = True):
        self.tf32 = tf32
        self.sizes = list(sizes)
        self.L = len(sizes) - 1
        self.pset = pset
        self.wi, self.bi = [], []
        for i, o in zip(sizes[:-1], sizes[1:]):
            bound = 1.0 / math.sqrt(i)  # torch.nn.Linear default init
            self.wi.append(pset.add((i, o), rng.uniform(-bound, bound, (i, o))))
            self.bi.append(pset.add((o,), rng.uniform(-bound, bound, (o,))))

    def W(self, l):
        return self.pset.p_views[self.wi[l]]

    def b(self, l):
        return self.pset.p_views[self.bi[l]]

    def gW(self, l):
        return self.pset.g_views[self.wi[l]]

    def gb(self, l):
        return self.pset.g_views[self.bi[l]]

    def buffers(self, batch, device):
        z = lambda *s: wp.zeros(s, dtype=float, device=device)
        return {
            "Z": [z(batch, o) for o in self.sizes[1:-1]],
            "H": [z(batch, o) for o in self.sizes[1:-1]],
            "out": z(batch, self.sizes[-1]),
            "batch": batch,
        }

    def forward(self, x, buf):
        h = x
        for l in range(self.L):
            if l < self.L - 1:
                linalg.gemm(h, self.W(l), buf["Z"][l], bias=self.b(l), tf32=self.tf32)
                launch_elu(buf["Z"][l], buf["H"][l])
                h = buf["H"][l]
            else:
                linalg.gemm(h, self.W(l), buf["out"], bias=self.b(l), tf32=self.tf32)
        return buf["out"]

    def backward(self, x, buf, dout):
        """Write parameter gradients for ``dL/d out = dout``.

        Weight gradients are overwritten; bias gradients are accumulated with atomics, so the caller zeroes the
        gradient buffer first. Reuses buf["H"] as scratch for hidden-layer gradients (call after forward()).
        """
        dz = dout
        B = dout.shape[0]
        nrb = (B + ELU_BWD_ROWS - 1) // ELU_BWD_ROWS
        wp.launch(k_colsum, (nrb, dout.shape[1]), [dout, self.gb(self.L - 1)], device=x.device)
        for l in range(self.L - 1, -1, -1):
            hin = x if l == 0 else buf["H"][l - 1]
            linalg.gemm(hin, dz, self.gW(l), trans_a=True, tf32=self.tf32)
            if l > 0:
                # dH = dz @ W^T, then dZ = dH * elu'(Z): write dH into H (activations no longer needed) then scale
                dh = buf["H"][l - 1]
                z = buf["Z"][l - 1]
                # NB: H[l-1] is the input of layer l and was consumed by the weight-gradient GEMM above
                linalg.gemm(dz, self.W(l), dh, trans_b=True, tf32=self.tf32)
                wp.launch(k_elu_bwd_bias, (nrb, dh.shape[1]), [dh, z, self.gb(l - 1)], device=x.device)
                dz = dh
