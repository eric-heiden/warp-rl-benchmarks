"""Neural-network pieces of the Warp trainer, built on ``warp_nn.linalg.gemm`` (cuBLASLt) and Warp kernels.

- Parameters of a network live in one flat float32 buffer (``Params``), with a flat bf16 copy for the GEMMs: global norms,
  clipping, the weight average and the optimizers are single kernels over the whole buffer.
- ``MLP`` holds the layers (views into the flat buffer); ``MLPRun`` is the workspace of one call site. Its forward pass
  is bf16 GEMMs with float32 accumulation (torch autocast / XMimic's fast learner); ELU layers apply the ELU in place
  right after the GEMM (``_elu_bf16``; cuBLASLt has no ELU epilogue). The backward pass is recorded on a ``wp.Tape`` with ``record_func``:
  every input gradient is one GEMM per layer, and the weight gradients of a layer applied at many steps are deferred
  into one GEMM over all steps (``defer``), with the bias gradient from the same GEMM's ``bias_grad`` epilogue.
- ``MuonAdam``: torch.optim.Muon (Newton-Schulz in bf16 with batched GEMMs) on the hidden weight matrices and Adam on
  the rest, as XMimic's ``fast_nets.optim_step``.
"""

from __future__ import annotations

import math

import numpy as np

import warp as wp
from warp_nn import linalg

BF = wp.bfloat16
ALIGN = 64  # elements: every tensor in a flat buffer starts on a 256-byte boundary (float32)


# ---------------------------------------------------------------- activations
@wp.func
def elu(x: float):
    return wp.where(x > 0.0, x, wp.exp(x) - 1.0)


@wp.func
def silu(x: float):
    return x / (1.0 + wp.exp(-x))


ELU_PER_THREAD = 8


@wp.kernel
def _elu_bf16(x: wp.array(dtype=BF), n: int, stride: int):
    """x = elu(x) in place, in float32, over a flat contiguous array; each thread handles 8 elements ``stride`` apart."""
    t = wp.tid()
    for v in range(ELU_PER_THREAD):
        i = t + v * stride
        if i < n:
            x[i] = BF(elu(float(x[i])))


def elu_inplace(x):
    """ELU in place on a contiguous bf16 array (the output of a GEMM)."""
    flat = x.flatten()
    stride = (flat.size + ELU_PER_THREAD - 1) // ELU_PER_THREAD
    wp.launch(_elu_bf16, dim=stride, inputs=[flat, flat.size, stride], device=x.device, record_tape=False)


@wp.kernel
def _cast_bf16(src: wp.array(dtype=float), dst: wp.array(dtype=BF)):
    i = wp.tid()
    dst[i] = BF(src[i])


@wp.kernel
def _cast_bf16_2d(src: wp.array2d(dtype=float), dst: wp.array2d(dtype=BF)):
    i, j = wp.tid()
    dst[i, j] = BF(src[i, j])


@wp.kernel
def _elu_bwd(h: wp.array2d(dtype=BF), dh: wp.array2d(dtype=BF), dpre: wp.array2d(dtype=BF)):
    """dpre = dh * elu'(pre), with elu'(pre) = 1 for h > 0 and h + 1 = exp(pre) otherwise."""
    i, j = wp.tid()
    hv = float(h[i, j])
    g = float(dh[i, j])
    dpre[i, j] = BF(wp.where(hv > 0.0, g, g * (hv + 1.0)))


@wp.kernel
def _elu_bwd_f32(h: wp.array2d(dtype=BF), dh: wp.array2d(dtype=float), dpre: wp.array2d(dtype=BF)):
    i, j = wp.tid()
    hv = float(h[i, j])
    g = dh[i, j]
    dpre[i, j] = BF(wp.where(hv > 0.0, g, g * (hv + 1.0)))


def _ln_kernels(n: int, rows: int, param_grads: bool):
    """LayerNorm (eps 1e-5) + SiLU over rows of width n (``rows`` rows per tile block, looped), from the bf16
    pre-activation; the backward pass recomputes the normalized values from it and the stored row statistics, and with
    ``param_grads`` accumulates the LayerNorm parameter gradients of its rows in registers (one atomic add per block)."""

    @wp.kernel
    def fwd(pre: wp.array2d(dtype=BF), lb: wp.array(dtype=float), g: wp.array(dtype=float), b: wp.array(dtype=float),
            mu_o: wp.array(dtype=float), rs_o: wp.array(dtype=float), out: wp.array2d(dtype=BF)):  # fmt: skip
        blk = wp.tid()
        gt = wp.tile_load(g, shape=n)
        bt = wp.tile_load(b, shape=n)
        lbt = wp.tile_load(lb, shape=n)
        for k in range(rows):
            r = blk * rows + k
            x = wp.tile_astype(wp.tile_load(pre[r], shape=n), float) + lbt
            mu = wp.tile_extract(wp.tile_sum(x), 0) / float(n)
            xc = x - wp.tile_broadcast(wp.tile_full(shape=1, value=mu, dtype=float), shape=(n,))
            var = wp.tile_extract(wp.tile_sum(xc * xc), 0) / float(n)
            rs = 1.0 / wp.sqrt(var + 1.0e-5)
            y = xc * rs * gt + bt
            wp.tile_store(out[r], wp.tile_astype(wp.tile_map(silu, y), BF))
            mu_o[r] = mu
            rs_o[r] = rs

    @wp.kernel
    def bwd(dh: wp.array2d(dtype=BF), pre: wp.array2d(dtype=BF), lb: wp.array(dtype=float), mu_i: wp.array(dtype=float),
            rs_i: wp.array(dtype=float), g: wp.array(dtype=float), b: wp.array(dtype=float), dpre: wp.array2d(dtype=BF),
            gg: wp.array(dtype=float), gb: wp.array(dtype=float)):  # fmt: skip
        blk = wp.tid()
        gt = wp.tile_load(g, shape=n)
        bt = wp.tile_load(b, shape=n)
        lbt = wp.tile_load(lb, shape=n)
        acc_g = wp.tile_zeros(shape=n, dtype=float)
        acc_b = wp.tile_zeros(shape=n, dtype=float)
        for k in range(rows):
            r = blk * rows + k
            x = wp.tile_astype(wp.tile_load(pre[r], shape=n), float) + lbt
            rs = rs_i[r]
            xh = (x - wp.tile_broadcast(wp.tile_full(shape=1, value=mu_i[r], dtype=float), shape=(n,))) * rs
            y = xh * gt + bt
            dy = wp.tile_map(_silu_grad, y, wp.tile_astype(wp.tile_load(dh[r], shape=n), float))
            dxh = dy * gt
            m1 = wp.tile_extract(wp.tile_sum(dxh), 0) / float(n)
            m2 = wp.tile_extract(wp.tile_sum(dxh * xh), 0) / float(n)
            dx = (dxh - wp.tile_broadcast(wp.tile_full(shape=1, value=m1, dtype=float), shape=(n,)) - xh * m2) * rs
            wp.tile_store(dpre[r], wp.tile_astype(dx, BF))
            if wp.static(param_grads):
                acc_g = acc_g + dy * xh
                acc_b = acc_b + dy
        if wp.static(param_grads):
            wp.tile_atomic_add(gg, acc_g)
            wp.tile_atomic_add(gb, acc_b)

    return fwd, bwd


@wp.func
def _silu_grad(y: float, d: float):
    s = 1.0 / (1.0 + wp.exp(-y))
    return d * s * (1.0 + y * (1.0 - s))


_LN_CACHE = {}


def ln_kernels(n, rows=1, param_grads=False):
    key = (n, rows, param_grads)
    if key not in _LN_CACHE:
        _LN_CACHE[key] = _ln_kernels(n, rows, param_grads)
    return _LN_CACHE[key]


# ---------------------------------------------------------------- flat parameter buffers
class Params:
    """A flat float32 buffer of all parameters of one optimizer group, its gradient, and a flat bf16 copy."""

    def __init__(self, device):
        self.device = device
        self.entries = []  # (name, shape, offset, muon)
        self.size = 0

    def add(self, name, shape, muon=False):
        n = int(np.prod(shape))
        self.entries.append((name, tuple(shape), self.size, muon))
        self.size += (n + ALIGN - 1) // ALIGN * ALIGN
        return len(self.entries) - 1

    def finalize(self, init_values):
        """Allocate and fill from ``init_values`` (name -> numpy array)."""
        host = np.zeros(self.size, np.float32)
        for name, shape, off, _ in self.entries:
            host[off : off + int(np.prod(shape))] = np.asarray(init_values[name], np.float32).ravel()
        d = self.device
        self.flat = wp.array(host, dtype=float, device=d)
        self.grad = wp.zeros(self.size, dtype=float, device=d)
        self.bf = wp.zeros(self.size, dtype=BF, device=d)
        self.refresh_bf16()

    def view(self, buf, idx):
        name, shape, off, _ = self.entries[idx]
        dt = buf.dtype
        return wp.array(ptr=buf.ptr + off * wp.types.type_size_in_bytes(dt), shape=shape, dtype=dt, device=self.device,
                        capacity=int(np.prod(shape)) * wp.types.type_size_in_bytes(dt))  # fmt: skip

    def refresh_bf16(self):
        wp.launch(_cast_bf16, dim=self.size, inputs=[self.flat, self.bf], device=self.device)

    def numpy(self, buf=None):
        host = (buf if buf is not None else self.flat).numpy()
        return {name: host[off : off + int(np.prod(shape))].reshape(shape) for name, shape, off, _ in self.entries}


class MLP:
    """Linear layers (weights stored (in, out), torch.nn.Linear's default init) with an activation between them and an
    optional LayerNorm before it (the world model)."""

    def __init__(self, params: Params, name: str, sizes, act: str, layer_norm=False, rng=None, zero_last=False,
                 last_scale=1.0, zero_last_bias=False, muon=True):  # fmt: skip
        # cuBLASLt has no bf16 GEMM with a float32 output for odd leading dimensions: the input and output widths are
        # padded to multiples of 8 with zero weights (the padded inputs are zero and the padded outputs unused, so their
        # weights get zero gradients and stay zero)
        real = list(sizes)
        sizes = list(sizes)
        sizes[0], sizes[-1] = -(-sizes[0] // 8) * 8, -(-sizes[-1] // 8) * 8
        self.P, self.name, self.sizes, self.real, self.act, self.layer_norm = params, name, sizes, real, act, layer_norm
        self.layers = []
        self.init = {}
        n = len(sizes) - 1
        for i, (fi, fo) in enumerate(zip(sizes[:-1], sizes[1:])):
            ri, ro = real[i], real[i + 1]
            bound = 1.0 / math.sqrt(ri)
            w = np.zeros((fi, fo), np.float32)
            b = np.zeros((fo,), np.float32)
            w[:ri, :ro] = rng.uniform(-bound, bound, (ri, ro))
            b[:ro] = rng.uniform(-bound, bound, (ro,))
            if i == n - 1:
                if zero_last:
                    w[:], b[:] = 0, 0
                w *= last_scale
                if zero_last_bias:
                    b[:] = 0
            # Muon on the hidden weight matrices (blinkmimic.optim.MuonAdam), unless the network uses Adam throughout
            L = {"w": params.add(f"{name}.{i}.w", (fi, fo), muon=muon and 0 < i < n - 1), "b": params.add(f"{name}.{i}.b", (fo,))}
            self.init[f"{name}.{i}.w"], self.init[f"{name}.{i}.b"] = w, b
            if layer_norm and i < n - 1:
                L["g"], L["beta"] = params.add(f"{name}.{i}.ln_g", (fo,)), params.add(f"{name}.{i}.ln_b", (fo,))
                self.init[f"{name}.{i}.ln_g"], self.init[f"{name}.{i}.ln_b"] = np.ones(fo, np.float32), np.zeros(fo, np.float32)
            self.layers.append(L)

    def bind(self):
        """Create the views once the flat buffers exist."""
        P = self.P
        for L in self.layers:
            L["W"], L["Wb"], L["gW"] = P.view(P.flat, L["w"]), P.view(P.bf, L["w"]), P.view(P.grad, L["w"])
            L["B"], L["Bb"], L["gB"] = P.view(P.flat, L["b"]), P.view(P.bf, L["b"]), P.view(P.grad, L["b"])
            if "g" in L:
                L["G"], L["gG"] = P.view(P.flat, L["g"]), P.view(P.grad, L["g"])
                L["Be"], L["gBe"] = P.view(P.flat, L["beta"]), P.view(P.grad, L["beta"])


class MLPRun:
    """Workspace of one call site of an MLP: ``rows`` rows in total, applied ``steps`` times on ``rows // steps`` rows
    each (row blocks of the same arrays). ``param_grads``: None (input gradients only), "now" (weight gradients in each
    backward call) or "defer" (one GEMM per layer over all steps, see ``record_param_grads``)."""

    def __init__(self, mlp: MLP, rows: int, steps: int = 1, param_grads=None, grad=True):
        self.m, self.rows, self.steps, self.B = mlp, rows, steps, rows // steps
        self.param_grads = param_grads
        d = mlp.P.device
        sz = mlp.sizes
        n = len(sz) - 1
        self.xb = [wp.zeros((rows, sz[i]), dtype=BF, device=d) for i in range(n)]  # bf16 input of every layer
        # LayerNorm tile blocks: 128 threads, 4 rows each (tools/bench_ln.py)
        self.ln_rows = 4 if self.B % 4 == 0 else 1
        self.ln = []
        for i in range(n - 1):
            if mlp.layer_norm:
                self.ln.append({"pre": wp.empty((rows, sz[i + 1]), dtype=BF, device=d),
                                "mu": wp.empty(rows, dtype=float, device=d), "rstd": wp.empty(rows, dtype=float, device=d)})  # fmt: skip
        if grad:
            self.dpre = [wp.empty((rows, sz[i + 1]), dtype=BF, device=d) for i in range(n)]
            self.dh = [wp.empty((self.B, sz[i]), dtype=BF, device=d) for i in range(1, n)]  # dX of layer i (i >= 1)

    def _rows(self, a, t):
        return a if self.steps == 1 else a[t * self.B : (t + 1) * self.B]

    def forward(self, x, out, t=0, tape=None):
        """out (B, out) float32 = MLP(x); x is float32 (cast here) or bf16 (B, in). Records the backward pass on ``tape``."""
        m, L, n = self.m, self.m.layers, len(self.m.layers)
        dev = m.P.device
        x0 = self._rows(self.xb[0], t)
        if x.dtype == BF:
            if x.ptr != x0.ptr:
                wp.copy(x0, x)
        else:
            wp.launch(_cast_bf16_2d, dim=x.shape, inputs=[x, x0], device=dev, record_tape=False)
        for i in range(n):
            xi = self._rows(self.xb[i], t)
            if i == n - 1:
                linalg.gemm(xi, L[i]["Wb"], out, bias=L[i]["B"], record_tape=False)
            elif m.layer_norm:
                ln = self.ln[i]
                pre, mu, rs = self._rows(ln["pre"], t), self._rows(ln["mu"], t), self._rows(ln["rstd"], t)
                # bf16 GEMM output without the bias, which the LayerNorm kernel adds in float32 (as XMimic's fast learner): with
                # large biases, rounding x W + b to bf16 would lose the input-dependent part that LayerNorm then rescales
                linalg.gemm(xi, L[i]["Wb"], pre, record_tape=False)
                fwd, _ = ln_kernels(m.sizes[i + 1], self.ln_rows, False)
                wp.launch_tiled(fwd, dim=[self.B // self.ln_rows], inputs=[pre, L[i]["B"], L[i]["G"], L[i]["Be"], mu, rs,
                                self._rows(self.xb[i + 1], t)], block_dim=128, device=dev, record_tape=False)  # fmt: skip
            else:
                h = self._rows(self.xb[i + 1], t)
                linalg.gemm(xi, L[i]["Wb"], h, bias=L[i]["Bb"], record_tape=False)
                elu_inplace(h)
        if tape is not None:
            arrays = [a for a in (x, out) if a.requires_grad]
            tape.record_func(lambda: self.backward(x, out, t), arrays)
        return out

    def backward(self, x, out, t=0):
        """Input gradient into x.grad (overwritten), and the weight gradients unless deferred or disabled."""
        m, L, n = self.m, self.m.layers, len(self.m.layers)
        dev = m.P.device
        now = self.param_grads == "now"
        g = self._rows(self.dpre[n - 1], t)
        wp.launch(_cast_bf16_2d, dim=out.shape, inputs=[out.grad, g], device=dev, record_tape=False)
        for i in range(n - 1, -1, -1):
            dpre = self._rows(self.dpre[i], t)
            xi = self._rows(self.xb[i], t)
            if now:
                linalg.gemm(xi, dpre, L[i]["gW"], trans_a=True, bias_grad=L[i]["gB"], record_tape=False)
            if i == 0:
                if x.requires_grad and x.grad is not None:
                    linalg.gemm(dpre, L[0]["Wb"], x.grad, trans_b=True, record_tape=False)
                break
            dh = self.dh[i - 1]
            linalg.gemm(dpre, L[i]["Wb"], dh, trans_b=True, record_tape=False)
            dprev = self._rows(self.dpre[i - 1], t)
            if m.layer_norm:
                ln = self.ln[i - 1]
                pg = self.param_grads is not None
                _, bwd = ln_kernels(m.sizes[i], self.ln_rows, pg)
                wp.launch_tiled(bwd, dim=[self.B // self.ln_rows], inputs=[dh, self._rows(ln["pre"], t), L[i - 1]["B"], self._rows(ln["mu"], t),
                                self._rows(ln["rstd"], t), L[i - 1]["G"], L[i - 1]["Be"], dprev, L[i - 1]["gG"], L[i - 1]["gBe"]],
                                block_dim=128, device=dev, record_tape=False)  # fmt: skip
            else:
                wp.launch(_elu_bwd, dim=dh.shape, inputs=[self._rows(self.xb[i], t), dh, dprev], device=dev, record_tape=False)

    def param_grad_pass(self):
        """The deferred weight gradients over all rows: one GEMM per layer (bias gradient fused), accumulated into the
        gradient buffer."""
        m, L = self.m, self.m.layers
        for i in range(len(L)):
            # gW = xb^T dpre over all rows, gB = column sums of dpre (the GEMM's bias-gradient epilogue)
            linalg.gemm(self.xb[i], self.dpre[i], L[i]["gW"], trans_a=True, bias_grad=L[i]["gB"], record_tape=False)

    def record_param_grads(self, tape):
        """Record the deferred weight-gradient pass; record it before the forward calls so that it runs last."""
        tape.record_func(self.param_grad_pass, [])


@wp.kernel
def _colsum_bf(x: wp.array2d(dtype=BF), rows_per: int, out: wp.array(dtype=float)):
    c, j = wp.tid()
    r0 = c * rows_per
    r1 = wp.min(r0 + rows_per, x.shape[0])
    s = float(0.0)
    for r in range(r0, r1):
        s += float(x[r, j])
    wp.atomic_add(out, j, s)


def _colsum_into(x, out, rows_per=256):
    chunks = (x.shape[0] + rows_per - 1) // rows_per
    wp.launch(_colsum_bf, dim=(chunks, x.shape[1]), inputs=[x, rows_per, out], device=x.device, record_tape=False)


# ---------------------------------------------------------------- reductions over flat buffers
SUMSQ_TILE = 2048


@wp.kernel
def _sumsq(x: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    t = wp.tile_load(x, shape=SUMSQ_TILE, offset=i * SUMSQ_TILE)
    wp.tile_atomic_add(out, wp.tile_sum(t * t))


def sumsq(x, out):
    """out[0] += sum(x^2) (out zeroed by the caller): one tile reduction per block, one atomic add per block."""
    wp.launch_tiled(_sumsq, dim=[(x.shape[0] + SUMSQ_TILE - 1) // SUMSQ_TILE], inputs=[x, out], block_dim=256, device=x.device)


# ---------------------------------------------------------------- optimizers
NS = (3.4445, -4.775, 2.0315)


@wp.kernel
def _adam(p: wp.array(dtype=float), g: wp.array(dtype=float), m: wp.array(dtype=float), v: wp.array(dtype=float),
          mask: wp.array(dtype=wp.uint8), norm2: wp.array(dtype=float), lr_arr: wp.array(dtype=float), lr_idx: int,
          t_arr: wp.array(dtype=int), b1: float, b2: float, eps: float, max_norm: float, clip_value: float,
          ok_arr: wp.array(dtype=int)):  # fmt: skip
    """Adam on the entries where mask == 0, after global-norm clipping (and an optional elementwise clip); skipped when
    the update is flagged non-finite."""
    i = wp.tid()
    if mask[i] != wp.uint8(0) or ok_arr[0] == 0:
        return
    nrm = wp.sqrt(norm2[0])
    coef = wp.min(max_norm / (nrm + 1.0e-6), 1.0)
    gi = g[i] * coef
    if clip_value > 0.0:
        gi = wp.clamp(gi, -clip_value, clip_value)
    t = float(t_arr[0] + 1)
    bc1 = 1.0 - wp.pow(b1, t)
    bc2 = 1.0 - wp.pow(b2, t)
    mm = b1 * m[i] + (1.0 - b1) * gi
    vv = b2 * v[i] + (1.0 - b2) * gi * gi
    m[i] = mm
    v[i] = vv
    lr = lr_arr[lr_idx]
    p[i] = p[i] - (lr / bc1) * mm / (wp.sqrt(vv) / wp.sqrt(bc2) + eps)


@wp.kernel
def _finite_flag(norm2: wp.array(dtype=float), ok: wp.array(dtype=int), nonfinite: wp.array(dtype=int)):
    n = norm2[0]
    f = int(1)
    if not wp.isfinite(n):
        f = 0
        nonfinite[0] = nonfinite[0] + 1
    ok[0] = f


@wp.kernel
def _tick(t: wp.array(dtype=int), ok: wp.array(dtype=int)):
    if ok[0] != 0:
        t[0] = t[0] + 1


@wp.kernel
def _muon_in(g: wp.array2d(dtype=float), buf: wp.array2d(dtype=float), norm2: wp.array(dtype=float), max_norm: float,
             clip_value: float, momentum: float, ok_arr: wp.array(dtype=int), tall: int, X: wp.array2d(dtype=float)):  # fmt: skip
    """Momentum update and Nesterov input of Muon (float32), transposed to the wide orientation."""
    i, j = wp.tid()
    nrm = wp.sqrt(norm2[0])
    coef = wp.min(max_norm / (nrm + 1.0e-6), 1.0)
    gi = g[i, j] * coef
    if clip_value > 0.0:
        gi = wp.clamp(gi, -clip_value, clip_value)
    if ok_arr[0] == 0:
        gi = 0.0
    b = buf[i, j]
    nb = momentum * b + (1.0 - momentum) * gi
    if ok_arr[0] != 0:
        buf[i, j] = nb
    val = gi + momentum * (nb - gi)
    if tall != 0:
        X[j, i] = val
    else:
        X[i, j] = val


@wp.kernel
def _fro_scale(X: wp.array3d(dtype=float), n2: wp.array(dtype=float), Y: wp.array3d(dtype=BF)):
    k, i, j = wp.tid()
    s = wp.max(wp.sqrt(n2[k]), 1.0e-7)
    # bf16(X) / bf16(norm) as in the reference: both operands rounded to bf16 first
    Y[k, i, j] = BF(float(BF(X[k, i, j])) / float(BF(s)))


@wp.kernel
def _fro_sumsq(X: wp.array3d(dtype=float), rows_per: int, out: wp.array(dtype=float)):
    k, c, j = wp.tid()
    r0 = c * rows_per
    r1 = wp.min(r0 + rows_per, X.shape[1])
    s = float(0.0)
    for r in range(r0, r1):
        v = float(BF(X[k, r, j]))
        s += v * v
    wp.atomic_add(out, k, s)


@wp.kernel
def _muon_apply(p: wp.array2d(dtype=float), X: wp.array2d(dtype=BF), tall: int, lr_arr: wp.array(dtype=float), lr_idx: int,
                ratio: float, ok_arr: wp.array(dtype=int)):  # fmt: skip
    i, j = wp.tid()
    if ok_arr[0] == 0:
        return
    if tall != 0:
        u = float(X[j, i])
    else:
        u = float(X[i, j])
    p[i, j] = p[i, j] - lr_arr[lr_idx] * ratio * u


class MuonAdam:
    """MuonAdam over a ``Params`` group (Muon on its ``muon`` entries, Adam on the rest), with global-norm clipping to
    ``max_norm``, an optional elementwise clip and, with ``skip_nonfinite``, BlinkMimic's skip of a non-finite update.
    The learning rate is read on the device from ``lr_arr[lr_idx]``."""

    def __init__(self, P: Params, betas, lr_arr, lr_idx, max_norm=1.0, clip_value=0.0, momentum=0.95, eps=1e-8,
                 skip_nonfinite=False):  # fmt: skip
        d = P.device
        self.P, self.b1, self.b2, self.lr_arr, self.lr_idx = P, betas[0], betas[1], lr_arr, lr_idx
        self.max_norm, self.clip_value, self.momentum, self.eps = max_norm, clip_value, momentum, eps
        self.skip_nonfinite = skip_nonfinite
        self.m = wp.zeros(P.size, dtype=float, device=d)
        self.v = wp.zeros(P.size, dtype=float, device=d)
        mask = np.zeros(P.size, np.uint8)
        groups = {}
        for idx, (name, shape, off, muon) in enumerate(P.entries):
            if muon:
                mask[off : off + int(np.prod(shape))] = 1
                groups.setdefault(shape, []).append(idx)
        self.mask = wp.array(mask, dtype=wp.uint8, device=d)
        self.norm2 = wp.zeros(1, dtype=float, device=d)
        self.t = wp.zeros(1, dtype=int, device=d)
        self.ok = wp.ones(1, dtype=int, device=d)
        self.nonfinite = wp.zeros(1, dtype=int, device=d)
        self.groups = []
        for shape, idxs in groups.items():
            r, c = shape
            tall = r > c
            wr, wc = (c, r) if tall else (r, c)
            n = len(idxs)
            gr = {"idx": idxs, "shape": shape, "tall": int(tall), "n": n, "ratio": 0.2 * math.sqrt(max(r, c)),
                  "X32": wp.zeros((n, wr, wc), dtype=float, device=d), "n2": wp.zeros(n, dtype=float, device=d),
                  "X": [wp.zeros((n, wr, wc), dtype=BF, device=d) for _ in range(2)],
                  "A": wp.zeros((n, wr, wr), dtype=BF, device=d), "Bm": wp.zeros((n, wr, wr), dtype=BF, device=d),
                  "buf": [P.view(self.m, i) for i in idxs], "p": [P.view(P.flat, i) for i in idxs],
                  "g": [P.view(P.grad, i) for i in idxs]}  # fmt: skip
            self.groups.append(gr)

    def step(self):
        P, d = self.P, self.P.device
        self.norm2.zero_()
        sumsq(P.grad, self.norm2)
        if self.skip_nonfinite:
            wp.launch(_finite_flag, dim=1, inputs=[self.norm2, self.ok, self.nonfinite], device=d)
        wp.launch(_adam, dim=P.size, inputs=[P.flat, P.grad, self.m, self.v, self.mask, self.norm2, self.lr_arr, self.lr_idx,
                                             self.t, self.b1, self.b2, self.eps, self.max_norm, self.clip_value, self.ok], device=d)  # fmt: skip
        a, b, c = NS
        for gr in self.groups:
            n = gr["n"]
            for k in range(n):
                wp.launch(_muon_in, dim=gr["shape"], inputs=[gr["g"][k], gr["buf"][k], self.norm2, self.max_norm, self.clip_value,
                                                           self.momentum, self.ok, gr["tall"], gr["X32"][k]], device=d)  # fmt: skip
            gr["n2"].zero_()
            _, wr, wc = gr["X32"].shape
            wp.launch(_fro_sumsq, dim=(n, (wr + 63) // 64, wc), inputs=[gr["X32"], 64, gr["n2"]], device=d)
            X, Xn = gr["X"]
            wp.launch(_fro_scale, dim=gr["X32"].shape, inputs=[gr["X32"], gr["n2"], X], device=d)
            A, Bm = gr["A"], gr["Bm"]
            for _ in range(5):
                linalg.gemm(X, X, A, trans_b=True, record_tape=False)  # A = X X^T
                wp.copy(Bm, A)
                linalg.gemm(A, A, Bm, alpha=c, beta=b, record_tape=False)  # B = b A + c A A
                wp.copy(Xn, X)
                linalg.gemm(Bm, X, Xn, alpha=1.0, beta=a, record_tape=False)  # X = a X + B X
                X, Xn = Xn, X
            for k in range(n):
                wp.launch(_muon_apply, dim=gr["shape"], inputs=[gr["p"][k], X[k], gr["tall"], self.lr_arr, self.lr_idx, gr["ratio"],
                                                              self.ok], device=d)  # fmt: skip
        wp.launch(_tick, dim=1, inputs=[self.t, self.ok], device=d)
        P.refresh_bf16()


@wp.kernel
def _ema(avg: wp.array(dtype=float), live: wp.array(dtype=float), decay: float, first: wp.array(dtype=int)):
    i = wp.tid()
    if first[0] == 0:
        avg[i] = live[i]
    else:
        avg[i] = avg[i] + (1.0 - decay) * (live[i] - avg[i])


def ema(avg, live, decay, n_arr):
    wp.launch(_ema, dim=avg.shape[0], inputs=[avg, live, decay, n_arr], device=avg.device)


# ---------------------------------------------------------------- running normalizers
class RunningNorm:
    """blinkmimic RunningNorm (no_sync form): batch mean and variance merged into running ones until max_count samples.
    State in one flat array [mean (D), var (D), count (1)] so that the policy's normalizers can be averaged with it."""

    def __init__(self, dim, device, max_count=2e8):
        self.D, self.max_count = dim, max_count
        host = np.concatenate([np.zeros(dim), np.ones(dim), np.zeros(1)]).astype(np.float32)
        self.state = wp.array(host, dtype=float, device=device)
        self.sums = wp.zeros(2 * dim, dtype=float, device=device)
        self.device = device

    def update(self, x, rows_per=128):
        """Merge the statistics of the rows of x (M, D) float32."""
        M = x.shape[0]
        chunks = (M + rows_per - 1) // rows_per
        self.sums.zero_()
        wp.launch(_rn_sum, dim=(chunks, self.D), inputs=[x, rows_per, self.sums], device=self.device)
        wp.launch(_rn_dev, dim=(chunks, self.D), inputs=[x, rows_per, M, self.sums], device=self.device)
        wp.launch(_rn_merge, dim=self.D, inputs=[self.state, self.sums, M, self.max_count], device=self.device)
        wp.launch(_rn_count, dim=1, inputs=[self.state, M, self.max_count], device=self.device)


@wp.kernel
def _rn_sum(x: wp.array2d(dtype=float), rows_per: int, sums: wp.array(dtype=float)):
    c, j = wp.tid()
    r0 = c * rows_per
    r1 = wp.min(r0 + rows_per, x.shape[0])
    s = float(0.0)
    for r in range(r0, r1):
        s += x[r, j]
    wp.atomic_add(sums, j, s)


@wp.kernel
def _rn_dev(x: wp.array2d(dtype=float), rows_per: int, M: int, sums: wp.array(dtype=float)):
    c, j = wp.tid()
    D = x.shape[1]
    mu = sums[j] / float(M)
    r0 = c * rows_per
    r1 = wp.min(r0 + rows_per, x.shape[0])
    s = float(0.0)
    for r in range(r0, r1):
        dv = x[r, j] - mu
        s += dv * dv
    wp.atomic_add(sums, D + j, s)


@wp.kernel
def _rn_merge(st: wp.array(dtype=float), sums: wp.array(dtype=float), M: int, max_count: float):
    j = wp.tid()
    D = (st.shape[0] - 1) // 2
    cnt = st[2 * D]
    n = float(M)
    if cnt >= max_count:
        return
    m = sums[j] / n
    v = sums[D + j] / n
    tot = cnt + n
    delta = m - st[j]
    st[j] = st[j] + delta * n / tot
    st[D + j] = (st[D + j] * cnt + v * n + delta * delta * cnt * n / tot) / tot


@wp.kernel
def _rn_count(st: wp.array(dtype=float), M: int, max_count: float):
    D = (st.shape[0] - 1) // 2
    cnt = st[2 * D]
    if cnt < max_count:
        st[2 * D] = cnt + float(M)
