# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Dense GEMM for Warp arrays: cuBLASLt on CUDA devices, NumPy's BLAS on the CPU, Warp kernels otherwise."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import warp as wp

from . import _cublaslt as lt

_DTYPES = {
    wp.float32: (lt.CUDA_R_32F, 4),
    wp.float64: (lt.CUDA_R_64F, 8),
    wp.float16: (lt.CUDA_R_16F, 2),
    wp.bfloat16: (lt.CUDA_R_16BF, 2),
}
_EPILOGUES = {
    (None, False): lt.EPILOGUE_DEFAULT,
    (None, True): lt.EPILOGUE_BIAS,
    ("relu", False): lt.EPILOGUE_RELU,
    ("relu", True): lt.EPILOGUE_RELU_BIAS,
}
_warned = set()
force_fallback = False
"""Tests: run CUDA arrays through the Warp kernels instead of cuBLASLt."""


def is_cublaslt_available() -> bool:
    """Whether :func:`gemm` runs CUDA arrays on cuBLASLt.

    cuBLASLt is loaded on the first call of this function or of :func:`gemm`, from the ``nvidia-cublas`` wheels
    (``pip install warp-nn[cublas]``), a CUDA toolkit or the library search path; when several are installed, the
    newest one that the CUDA driver and GPUs support is used, and ``WARP_CUBLASLT_PATH`` selects one explicitly.
    Without it, :func:`gemm` uses much slower Warp kernels.
    """
    return wp.is_cuda_available() and lt.library() is not None


def cublaslt_version() -> int:
    """Version of the loaded cuBLASLt (e.g. ``130100``), or 0."""
    lib = lt.library() if wp.is_cuda_available() else None
    return lib.version if lib is not None else 0


def _tape():
    runtime = wp._src.context.runtime
    return runtime.tape if runtime is not None else None


def _mat_info(a, trans):
    """``(rows, cols, ld, batch, batch_stride)`` of ``op(a)`` for a 2D or 3D row-major array with contiguous rows."""
    if a.ndim == 2:
        batch, bs = 1, 0
        r, c = a.shape
        ld = a.strides[0] // a.strides[1]
        inner = a.strides[1]
    elif a.ndim == 3:
        batch, bs = a.shape[0], a.strides[0] // a.strides[2]
        r, c = a.shape[1], a.shape[2]
        ld = a.strides[1] // a.strides[2]
        inner = a.strides[2]
    else:
        raise ValueError("gemm() expects 2D or 3D (batched) arrays")
    if inner != _DTYPES[a.dtype][1] or ld < c:
        raise ValueError("gemm() requires arrays with contiguous rows")
    if trans:
        r, c = c, r
    return r, c, ld, batch, bs


def gemm(
    a,
    b,
    out=None,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    trans_a: bool = False,
    trans_b: bool = False,
    bias=None,
    activation: str | None = None,
    bias_grad=None,
    tf32: bool = False,
    autotune: int = 8,
    stream=None,
    record_tape: bool = True,
):
    """Compute ``out = activation(alpha * op(a) @ op(b) + bias) + beta * out``.

    All arrays are row-major with contiguous rows, either 2D ``(rows, cols)`` or 3D ``(batch, rows, cols)``, and on
    the same device. ``a`` and ``b`` have the same dtype (``float16``, ``bfloat16``, ``float32`` or ``float64``); the
    other arrays have the dtype of ``out``: the dtype of the operands or, for mixed precision, ``float32`` with
    ``float16`` or ``bfloat16`` operands (products accumulate in ``float32``, or ``float64`` for ``float64``).

    On CUDA devices the call enqueues one ``cublasLtMatmul`` on the stream, which can be captured in a CUDA graph
    (call it once with the same arrays before capturing: plans and the candidate timing are made outside captures).
    CPU arrays use NumPy's BLAS for ``float32`` and ``float64``; other CPU dtypes, and CUDA devices without cuBLASLt
    (see :func:`is_cublaslt_available`), use generic Warp kernels.

    Args:
        a: Left operand, shape ``(M, K)`` (or ``(K, M)`` if ``trans_a``).
        b: Right operand, shape ``(K, N)`` (or ``(N, K)`` if ``trans_b``).
        out: Output array of shape ``(M, N)``. Allocated if ``None``.
        alpha: Scale of the matrix product.
        beta: Scale of the existing contents of ``out`` (0 overwrites). Not combined with ``activation``.
        trans_a: Use the transpose of ``a``.
        trans_b: Use the transpose of ``b``.
        bias: Optional 1D array of length ``N`` added to each output row (fused epilogue).
        activation: Optional fused activation: ``"relu"``.
        bias_grad: Optional 1D output array of length ``N`` receiving, for a weight-gradient GEMM ``a.T @ b``
            (``trans_a=True``, ``trans_b=False``, no bias or activation), the column sums of ``b`` over the reduction
            dimension (and the batch), i.e. the bias gradient of a linear layer.
        tf32: Allow TF32 tensor cores for ``float32`` operands (cuBLASLt only).
        autotune: Heuristic candidates of cuBLASLt to time on the first non-captured call with ``beta == 0``; the
            fastest is kept. 0 or 1 disables it.
        stream: ``wp.Stream`` to launch on, by default the device's current stream.
        record_tape: Record the adjoint on the active ``wp.Tape`` when ``a``, ``b`` or ``bias`` require gradients
            (needs ``beta=0``, no ``bias_grad`` and matching operand and output dtypes; a fused ReLU masks the output
            gradient with ``out > 0``). Pass ``False`` when the caller records its own backward pass.

    Returns:
        The output array.
    """
    if a.dtype != b.dtype:
        raise TypeError("gemm() operands must have the same dtype")
    if a.dtype not in _DTYPES:
        raise TypeError(f"gemm() unsupported dtype {a.dtype}")
    out_dtype = out.dtype if out is not None else a.dtype
    if out_dtype != a.dtype and not (a.dtype in (wp.float16, wp.bfloat16) and out_dtype == wp.float32):
        raise TypeError(
            f"gemm() output dtype {out_dtype} is not supported with {a.dtype} operands (expected {a.dtype}, or "
            "float32 for float16 and bfloat16 operands)"
        )
    for name, x in (("b", b), ("out", out), ("bias", bias), ("bias_grad", bias_grad)):
        if x is not None:
            if x.device != a.device:
                raise ValueError(f"gemm() array '{name}' is on device {x.device}, expected {a.device}")
            expected = a.dtype if name == "b" else out_dtype
            if x.dtype != expected:
                raise TypeError(f"gemm() array '{name}' has dtype {x.dtype}, expected {expected}")
    M, K, lda, batch, sa = _mat_info(a, trans_a)
    K2, N, ldb, batch_b, sb = _mat_info(b, trans_b)
    if K != K2 or batch != batch_b:
        raise ValueError(f"gemm() shape mismatch: op(a) is ({M},{K}), op(b) is ({K2},{N})")
    tape = _tape() if record_tape else None
    recorded = tape is not None and any(x is not None and x.requires_grad for x in (a, b, bias))
    if out is None:
        shape = (batch, M, N) if a.ndim == 3 else (M, N)
        out = wp.empty(shape, dtype=a.dtype, device=a.device, requires_grad=recorded)
    M_c, N_c, ldc, batch_c, sc = _mat_info(out, False)
    if (M_c, N_c, batch_c) != (M, N, batch):
        raise ValueError(f"gemm() output shape ({batch_c}, {M_c}, {N_c}) does not match the product ({batch}, {M}, {N})")
    if beta != 0.0 and activation is not None:
        raise ValueError("gemm() does not support beta != 0 together with a fused activation")
    if activation not in (None, "relu"):
        raise ValueError(f"gemm() unsupported activation {activation!r} (expected None or 'relu')")
    if bias_grad is not None and (activation is not None or bias is not None or not trans_a or trans_b):
        raise ValueError("gemm() bias_grad requires trans_a=True, trans_b=False and no bias or activation")
    for name, x in (("bias", bias), ("bias_grad", bias_grad)):
        if x is not None and (x.ndim != 1 or x.shape[0] != N):
            raise ValueError(f"gemm() {name} must be a 1D array of length {N}")
    if recorded and (bias_grad is not None or beta != 0.0):
        raise RuntimeError("gemm() can only be recorded on a wp.Tape without bias_grad and with beta=0")
    if recorded and out.dtype != a.dtype:
        raise RuntimeError("gemm() with mixed operand and output dtypes cannot be recorded on a wp.Tape")

    device = a.device
    if device.is_cpu:
        if a.dtype in (wp.float32, wp.float64):
            _numpy_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad)
        else:
            _fallback_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad, K, stream)
    elif force_fallback or not is_cublaslt_available():
        if "fallback" not in _warned:
            _warned.add("fallback")
            warnings.warn(f"warp_nn.linalg.gemm() uses generic Warp kernels, much slower than cuBLASLt: {lt.INSTALL_HINT}", stacklevel=2)
        _fallback_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad, K, stream)
    else:
        stream = stream if stream is not None else device.stream
        if bias_grad is not None and batch > 1:
            # cuBLASLt's BGRADA epilogue covers only the first batch: sum the batched bias gradient separately
            _cublaslt_gemm(a, b, out, alpha, beta, trans_a, trans_b, None, None, None, tf32, autotune, stream,
                           M, N, K, lda, ldb, ldc, batch, sa, sb, sc)
            bias_grad.zero_()
            _colsum(b, bias_grad, stream)
        else:
            _cublaslt_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad, tf32, autotune,
                           stream, M, N, K, lda, ldb, ldc, batch, sa, sb, sc)
    if recorded:
        _record_backward(tape, a, b, out, bias, alpha, trans_a, trans_b, tf32, stream, relu=activation == "relu")
    return out


def _alignment(ptrs, lds):
    """Largest power of two (up to 256 bytes) dividing every pointer and leading dimension in bytes."""
    align = 256
    for p in ptrs:
        if p:
            align = min(align, p & -p)
    for ld in lds:
        if ld:
            align = min(align, ld & -ld)
    return align


def _cublaslt_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad, tf32, autotune, stream,
                   M, N, K, lda, ldb, ldc, batch, sa, sb, sc):
    ab_type, ab_bytes = _DTYPES[a.dtype]
    c_type, c_bytes = _DTYPES[out.dtype]
    f64 = a.dtype == wp.float64
    compute = lt.COMPUTE_64F if f64 else (lt.COMPUTE_32F_FAST_TF32 if tf32 and a.dtype == wp.float32 else lt.COMPUTE_32F)
    scale = lt.CUDA_R_64F if f64 else lt.CUDA_R_32F
    vec = bias_grad if bias_grad is not None else bias
    epilogue = lt.EPILOGUE_BGRADA if bias_grad is not None else _EPILOGUES[(activation, bias is not None)]
    align = _alignment(
        (a.ptr, b.ptr, out.ptr, vec.ptr if vec is not None else 0), (lda * ab_bytes, ldb * ab_bytes, ldc * c_bytes)
    )
    key = (ab_type, c_type, compute, scale, int(trans_a), int(trans_b), M, N, K, lda, ldb, ldc, batch, sa, sb, sc,
           epilogue, c_type, align, int(autotune))
    try:
        plan = lt.plan(a.device, key)
    except lt.Unsupported:
        # e.g. BF16 operands with an FP32 output of leading dimension 1: use the generic Warp kernels for this problem
        _fallback_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad, K, stream)
        return
    plan.run(a.ptr, b.ptr, out.ptr, vec.ptr if vec is not None else None, float(alpha), float(beta), stream)


def _numpy_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad):
    """CPU float32 / float64 through NumPy's BLAS, in place on views of the Warp arrays."""
    A, B, C = a.numpy(), b.numpy(), out.numpy()
    if trans_a:
        A = np.swapaxes(A, -1, -2)
    if trans_b:
        B = np.swapaxes(B, -1, -2)
    result = np.matmul(A, B)
    if alpha != 1.0:
        result *= alpha
    if bias is not None:
        result += bias.numpy()
    if activation == "relu":
        np.maximum(result, 0, out=result)
    if beta != 0.0:
        result += beta * C
    C[...] = result
    if bias_grad is not None:
        bias_grad.numpy()[...] = b.numpy().reshape(-1, b.shape[-1]).sum(axis=0)


# -- generic Warp kernels -----------------------------------------------------------------------------------------

_kernels: dict = {}


def _fallback_kernels(dtype, ndim: int):
    """GEMM and column-sum kernels for ``dtype`` and 2D or 3D (batched) arrays."""
    key = (dtype, ndim)
    if key in _kernels:
        return _kernels[key]
    ACC = wp.float64 if dtype == wp.float64 else wp.float32

    @wp.func
    def epilogue(v: Any, bias_v: Any, has_bias: int, relu: int, beta: Any, old: Any):
        if has_bias != 0:
            v = v + bias_v
        if relu != 0:
            v = wp.max(v, v.dtype(0.0))
        if beta != v.dtype(0.0):
            v = v + beta * old
        return v

    if ndim == 2:

        @wp.kernel(enable_backward=False, module="unique")
        def gemm_kernel(a: wp.array2d[Any], b: wp.array2d[Any], out: wp.array2d[Any], bias: wp.array1d[Any], K: int,
                        trans_a: int, trans_b: int, alpha: float, beta: float, relu: int):
            i, j = wp.tid()
            s = ACC(0.0)
            for k in range(K):
                av = ACC(0.0)
                bv = ACC(0.0)
                if trans_a != 0:
                    av = ACC(a[k, i])
                else:
                    av = ACC(a[i, k])
                if trans_b != 0:
                    bv = ACC(b[j, k])
                else:
                    bv = ACC(b[k, j])
                s += av * bv
            has_bias = int(bias.shape[0] > 0)
            bias_v = ACC(0.0)
            if has_bias != 0:
                bias_v = ACC(bias[j])
            old = ACC(0.0)
            if beta != 0.0:
                old = ACC(out[i, j])
            out[i, j] = out.dtype(epilogue(s * ACC(alpha), bias_v, has_bias, relu, ACC(beta), old))

    else:

        @wp.kernel(enable_backward=False, module="unique")
        def gemm_kernel(a: wp.array3d[Any], b: wp.array3d[Any], out: wp.array3d[Any], bias: wp.array1d[Any], K: int,
                        trans_a: int, trans_b: int, alpha: float, beta: float, relu: int):
            n, i, j = wp.tid()
            s = ACC(0.0)
            for k in range(K):
                av = ACC(0.0)
                bv = ACC(0.0)
                if trans_a != 0:
                    av = ACC(a[n, k, i])
                else:
                    av = ACC(a[n, i, k])
                if trans_b != 0:
                    bv = ACC(b[n, j, k])
                else:
                    bv = ACC(b[n, k, j])
                s += av * bv
            has_bias = int(bias.shape[0] > 0)
            bias_v = ACC(0.0)
            if has_bias != 0:
                bias_v = ACC(bias[j])
            old = ACC(0.0)
            if beta != 0.0:
                old = ACC(out[n, i, j])
            out[n, i, j] = out.dtype(epilogue(s * ACC(alpha), bias_v, has_bias, relu, ACC(beta), old))

    _kernels[key] = gemm_kernel
    return gemm_kernel


def _placeholder(dtype, device):
    key = ("placeholder", dtype, str(device))
    if key not in _kernels:
        _kernels[key] = wp.empty(0, dtype=dtype, device=device)
    return _kernels[key]


def _fallback_gemm(a, b, out, alpha, beta, trans_a, trans_b, bias, activation, bias_grad, K, stream):
    kernel = _fallback_kernels(a.dtype, a.ndim)
    inputs = [a, b, out, bias if bias is not None else _placeholder(out.dtype, a.device), K, int(trans_a),
              int(trans_b), float(alpha), float(beta), int(activation == "relu")]
    wp.launch(kernel, dim=out.shape, inputs=inputs, device=a.device, stream=stream, record_tape=False)
    if bias_grad is not None:
        bias_grad.zero_()
        _colsum(b, bias_grad, stream)


_colsum_kernels: dict = {}
_ROWS_PER_THREAD = 64


def _colsum(d, g, stream=None):
    """``g[j] += sum over all rows (and batches) of d[..., j]``."""
    kernel = _colsum_kernels.get(d.dtype)
    if kernel is None:
        ACC = wp.float64 if d.dtype == wp.float64 else wp.float32

        @wp.kernel(enable_backward=False, module="unique")
        def kernel(x: wp.array2d[Any], out: wp.array1d[Any]):
            r, j = wp.tid()
            s = ACC(0.0)
            r0 = r * _ROWS_PER_THREAD
            for k in range(_ROWS_PER_THREAD):
                i = r0 + k
                if i < x.shape[0]:
                    s += ACC(x[i, j])
            wp.atomic_add(out, j, out.dtype(s))

        _colsum_kernels[d.dtype] = kernel
    d2 = d if d.ndim == 2 else d.reshape((-1, d.shape[-1]))
    blocks = (d2.shape[0] + _ROWS_PER_THREAD - 1) // _ROWS_PER_THREAD
    wp.launch(kernel, dim=(blocks, d2.shape[1]), inputs=[d2, g.flatten()], device=d2.device, stream=stream,
              record_tape=False)


_relu_grad_kernels: dict = {}


def _relu_grad(out, g, stream):
    """``g * (out > 0)``, the gradient of a fused ReLU with respect to its input, in a new array."""
    key = (out.dtype, out.ndim)
    kernel = _relu_grad_kernels.get(key)
    if kernel is None:
        dtype = out.dtype
        if out.ndim == 2:

            @wp.kernel(enable_backward=False, module="unique")
            def kernel(y: wp.array2d[dtype], gy: wp.array2d[dtype], gx: wp.array2d[dtype]):
                i, j = wp.tid()
                gx[i, j] = wp.where(y[i, j] > dtype(0.0), gy[i, j], dtype(0.0))

        else:

            @wp.kernel(enable_backward=False, module="unique")
            def kernel(y: wp.array3d[dtype], gy: wp.array3d[dtype], gx: wp.array3d[dtype]):
                n, i, j = wp.tid()
                gx[n, i, j] = wp.where(y[n, i, j] > dtype(0.0), gy[n, i, j], dtype(0.0))

        _relu_grad_kernels[key] = kernel
    gx = wp.empty(out.shape, dtype=out.dtype, device=out.device)
    wp.launch(kernel, dim=out.shape, inputs=[out, g, gx], device=out.device, stream=stream, record_tape=False)
    return gx


def _record_backward(tape, a, b, out, bias, alpha, trans_a, trans_b, tf32, stream, relu=False):
    """Record the adjoint of ``out = act(alpha * op(a) @ op(b) + bias)`` on ``tape`` (ReLU or identity).

    With ``G`` the gradient of the pre-activation, ``d op(a) = alpha G op(b)^T``, ``d op(b) = alpha op(a)^T G`` and
    ``d bias = colsum(G)``, accumulated into the ``grad`` arrays.
    """

    def backward():
        g = out.grad
        if g is None:
            return
        if relu:
            g = _relu_grad(out, g, stream)
        kw = {"tf32": tf32, "stream": stream, "alpha": alpha, "beta": 1.0, "record_tape": False}
        if a.requires_grad and a.grad is not None:
            if not trans_a:
                gemm(g, b, a.grad, trans_b=not trans_b, **kw)
            else:
                gemm(b, g, a.grad, trans_a=trans_b, trans_b=True, **kw)
        if b.requires_grad and b.grad is not None:
            if not trans_b:
                gemm(a, g, b.grad, trans_a=not trans_a, **kw)
            else:
                gemm(g, a, b.grad, trans_a=True, trans_b=trans_a, **kw)
        if bias is not None and bias.requires_grad and bias.grad is not None:
            _colsum(g, bias.grad, stream)

    tape.record_func(backward, [x for x in (a, b, out, bias) if x is not None and x.requires_grad])
