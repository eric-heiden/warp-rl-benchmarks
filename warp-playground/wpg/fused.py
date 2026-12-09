"""Fused tile-kernel MLP (linear + bias + ELU) with TF32 cuBLASDx matmuls; weight gradients via warp_nn.linalg.gemm.

Compared to wpg.nn.MLP (cuBLASLt GEMM + separate ELU kernels) this removes the elementwise passes and the
separate bias-gradient kernels:

* forward:  H = elu(X @ W + b) in one kernel (only H is stored; elu'(z) is recomputed from h)
* backward: dH_prev = (dZ @ W^T) * elu'(H_prev) in one kernel, which also accumulates the bias gradient of the
  previous layer (column sums of dH_prev) with block-level reductions and atomics
* weight gradients: gW = H_prev^T @ dZ with cuBLASLt (split-K over the batch)
"""
from __future__ import annotations

import warp as wp
from warp_nn import linalg

from wpg.nn import MLP, ParamSet

_cache: dict = {}


@wp.func
def elu(x: float):
    return wp.where(x > 0.0, x, wp.exp(x) - 1.0)


@wp.func
def mul_elu_grad_from_h(g: float, h: float):
    # elu'(z) = 1 for z > 0, exp(z) = h + 1 otherwise (h = elu(z))
    return g * wp.where(h > 0.0, 1.0, h + 1.0)


def _linear_fwd(K, N, TM, TN, act, tf32):
    key = ("fwd", K, N, TM, TN, act, tf32)
    if key in _cache:
        return _cache[key]
    prec = "tf32" if tf32 else "default"

    if prec == "tf32":

        @wp.kernel(module="unique", enable_backward=False)
        def k(x: wp.array2d[float], w: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
            i, j = wp.tid()
            xt = wp.tile_load(x, shape=(TM, K), offset=(i * TM, 0))
            wt = wp.tile_load(w, shape=(K, TN), offset=(0, j * TN))
            acc = wp.tile_broadcast(wp.tile_load(b, shape=(1, TN), offset=(0, j * TN)), shape=(TM, TN))
            acc = wp.tile_zeros(shape=(TM, TN), dtype=float) + acc
            wp.tile_matmul(xt, wt, acc, precision="tf32")
            if wp.static(act):
                acc = wp.tile_map(elu, acc)
            wp.tile_store(out, acc, offset=(i * TM, j * TN))

    else:

        @wp.kernel(module="unique", enable_backward=False)
        def k(x: wp.array2d[float], w: wp.array2d[float], b: wp.array2d[float], out: wp.array2d[float]):
            i, j = wp.tid()
            xt = wp.tile_load(x, shape=(TM, K), offset=(i * TM, 0))
            wt = wp.tile_load(w, shape=(K, TN), offset=(0, j * TN))
            acc = wp.tile_broadcast(wp.tile_load(b, shape=(1, TN), offset=(0, j * TN)), shape=(TM, TN))
            acc = wp.tile_zeros(shape=(TM, TN), dtype=float) + acc
            wp.tile_matmul(xt, wt, acc)
            if wp.static(act):
                acc = wp.tile_map(elu, acc)
            wp.tile_store(out, acc, offset=(i * TM, j * TN))

    _cache[key] = k
    return k


def _linear_bwd_dh(N, K, TM, TK, tf32):
    """dh[B, K] = (dz[B, N] @ w[K, N]^T) * elu'(h_prev[B, K]); gb_prev[K] += column sums of dh."""
    key = ("bwd", N, K, TM, TK, tf32)
    if key in _cache:
        return _cache[key]

    if tf32:

        @wp.kernel(module="unique", enable_backward=False)
        def k(dz: wp.array2d[float], w: wp.array2d[float], h_prev: wp.array2d[float], dh: wp.array2d[float], gb_prev: wp.array[float]):
            i, j = wp.tid()
            dzt = wp.tile_load(dz, shape=(TM, N), offset=(i * TM, 0))
            wt = wp.tile_load(w, shape=(TK, N), offset=(j * TK, 0))
            acc = wp.tile_zeros(shape=(TM, TK), dtype=float)
            wp.tile_matmul(dzt, wp.tile_transpose(wt), acc, precision="tf32")
            hp = wp.tile_load(h_prev, shape=(TM, TK), offset=(i * TM, j * TK))
            g = wp.tile_map(mul_elu_grad_from_h, acc, hp)
            wp.tile_store(dh, g, offset=(i * TM, j * TK))
            wp.tile_atomic_add(gb_prev, wp.tile_sum(g, axis=0), offset=(j * TK,))

    else:

        @wp.kernel(module="unique", enable_backward=False)
        def k(dz: wp.array2d[float], w: wp.array2d[float], h_prev: wp.array2d[float], dh: wp.array2d[float], gb_prev: wp.array[float]):
            i, j = wp.tid()
            dzt = wp.tile_load(dz, shape=(TM, N), offset=(i * TM, 0))
            wt = wp.tile_load(w, shape=(TK, N), offset=(j * TK, 0))
            acc = wp.tile_zeros(shape=(TM, TK), dtype=float)
            wp.tile_matmul(dzt, wp.tile_transpose(wt), acc)
            hp = wp.tile_load(h_prev, shape=(TM, TK), offset=(i * TM, j * TK))
            g = wp.tile_map(mul_elu_grad_from_h, acc, hp)
            wp.tile_store(dh, g, offset=(i * TM, j * TK))
            wp.tile_atomic_add(gb_prev, wp.tile_sum(g, axis=0), offset=(j * TK,))

    _cache[key] = k
    return k


@wp.kernel(enable_backward=False)
def k_colsum_atomic(dz: wp.array2d[float], gb: wp.array[float]):
    # bias gradient of the output layer (few columns): one block per 256 rows
    blk, t = wp.tid()
    i = blk * 256 + t
    for j in range(dz.shape[1]):
        v = float(0.0)
        if i < dz.shape[0]:
            v = dz[i, j]
        s = wp.tile_sum(wp.tile(v))
        if t == 0:
            wp.atomic_add(gb, j, s[0])


class FusedMLP(MLP):
    """Same parameters/layout as wpg.nn.MLP, fused kernels for the forward and input-gradient passes."""

    TM = 64

    def __init__(self, pset: ParamSet, sizes, rng, tf32: bool = True):
        super().__init__(pset, sizes, rng, tf32=tf32)

    def _tn(self, n):
        return 64 if n % 64 == 0 else n

    def b2d(self, l):
        b = self.b(l)
        return wp.array(ptr=b.ptr, shape=(1, b.shape[0]), dtype=float, device=b.device)

    def buffers(self, batch, device):
        z = lambda *s: wp.zeros(s, dtype=float, device=device)
        assert batch % self.TM == 0, f"batch {batch} must be a multiple of {self.TM}"
        return {
            "H": [z(batch, o) for o in self.sizes[1:-1]],
            "out": z(batch, self.sizes[-1]),
            "dH": [z(batch, o) for o in self.sizes[1:-1]],
            "batch": batch,
            "b2d": [self.b2d(l) for l in range(self.L)],
        }

    def forward(self, x, buf):
        h = x
        B = buf["batch"]
        for l in range(self.L):
            K, N = self.sizes[l], self.sizes[l + 1]
            act = l < self.L - 1
            TN = self._tn(N)
            k = _linear_fwd(K, N, self.TM, TN, act, self.tf32)
            out = buf["H"][l] if act else buf["out"]
            wp.launch_tiled(k, dim=[B // self.TM, N // TN], inputs=[h, self.W(l), buf["b2d"][l], out], block_dim=128, device=x.device)
            h = out
        return buf["out"]

    def backward(self, x, buf, dout):
        """Overwrite parameter gradients for dL/d out = dout.

        Bias gradients of hidden layers are accumulated atomically, so the caller must zero the gradient buffer
        (``pset.g``) before calling backward().
        """
        B = buf["batch"]
        dz = dout
        L = self.L
        wp.launch_tiled(k_colsum_atomic, dim=[(B + 255) // 256], inputs=[dout, self.gb(L - 1)], block_dim=256, device=x.device)
        for l in range(L - 1, -1, -1):
            hin = x if l == 0 else buf["H"][l - 1]
            linalg.gemm(hin, dz, self.gW(l), trans_a=True, tf32=self.tf32)
            if l > 0:
                N, K = self.sizes[l + 1], self.sizes[l]
                TK = self._tn(K)
                k = _linear_bwd_dh(N, K, self.TM, TK, self.tf32)
                wp.launch_tiled(
                    k, dim=[B // self.TM, K // TK], inputs=[dz, self.W(l), buf["H"][l - 1], buf["dH"][l - 1], self.gb(l - 1)],
                    block_dim=128, device=x.device,
                )
                dz = buf["dH"][l - 1]
