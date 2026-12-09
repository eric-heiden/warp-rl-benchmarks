# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests of :func:`warp_nn.linalg.gemm`: cuBLASLt and the Warp-kernel fallback on CUDA devices, NumPy and Warp
kernels on the CPU."""

import json
import os

import numpy as np
import pytest
import warp as wp

from warp_nn import linalg
from warp_nn.linalg import _cublaslt, _gemm

wp.init()

BACKENDS = [pytest.param(("cpu", False), id="cpu")]
if wp.is_cuda_available():
    BACKENDS += [pytest.param(("cuda:0", False), id="cuda-cublaslt"), pytest.param(("cuda:0", True), id="cuda-fallback")]


@pytest.fixture(params=BACKENDS)
def device(request):
    name, fallback = request.param
    if name != "cpu" and not fallback and not linalg.is_cublaslt_available():
        pytest.skip("cuBLASLt is not installed")
    _gemm.force_fallback = fallback
    yield wp.get_device(name)
    _gemm.force_fallback = False


def close(actual, expected, tol):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


def test_basic(device):
    rng = np.random.default_rng(0)
    for M, N, K, ta, tb in [(64, 48, 32, False, False), (65, 33, 17, True, False), (40, 24, 16, False, True),
                            (16, 8, 64, True, True)]:
        a = rng.standard_normal((K, M) if ta else (M, K)).astype(np.float32)
        b = rng.standard_normal((N, K) if tb else (K, N)).astype(np.float32)
        out = linalg.gemm(wp.array(a, device=device), wp.array(b, device=device), trans_a=ta, trans_b=tb)
        close(out.numpy(), (a.T if ta else a) @ (b.T if tb else b), 1e-4)


def test_alpha_beta_bias_activation(device):
    rng = np.random.default_rng(1)
    M, N, K = 128, 64, 32
    a, b = rng.standard_normal((M, K)).astype(np.float32), rng.standard_normal((K, N)).astype(np.float32)
    c0 = rng.standard_normal((M, N)).astype(np.float32)
    bias = rng.standard_normal(N).astype(np.float32)
    wa, wb, wc = wp.array(a, device=device), wp.array(b, device=device), wp.array(c0, device=device)
    linalg.gemm(wa, wb, wc, alpha=0.5, beta=2.0)
    close(wc.numpy(), 0.5 * a @ b + 2.0 * c0, 1e-4)
    out = linalg.gemm(wa, wb, bias=wp.array(bias, device=device), activation="relu")
    close(out.numpy(), np.maximum(a @ b + bias, 0.0), 1e-4)
    out = linalg.gemm(wa, wb, activation="relu")
    close(out.numpy(), np.maximum(a @ b, 0.0), 1e-4)


def test_bias_grad(device):
    rng = np.random.default_rng(2)
    B, D, H = 256, 32, 48
    dy = rng.standard_normal((B, D)).astype(np.float32)
    x = rng.standard_normal((B, H)).astype(np.float32)
    gw, gb = wp.zeros((H, D), dtype=float, device=device), wp.zeros(D, dtype=float, device=device)
    linalg.gemm(wp.array(x, device=device), wp.array(dy, device=device), gw, trans_a=True, bias_grad=gb)
    close(gw.numpy(), x.T @ dy, 1e-3)
    close(gb.numpy(), dy.sum(axis=0), 1e-3)
    # batched: per-batch weight gradients, one bias gradient summed over the batch as well
    xb, dyb = rng.standard_normal((3, B, H)).astype(np.float32), rng.standard_normal((3, B, D)).astype(np.float32)
    gwb, gbb = wp.zeros((3, H, D), dtype=float, device=device), wp.zeros(D, dtype=float, device=device)
    linalg.gemm(wp.array(xb, device=device), wp.array(dyb, device=device), gwb, trans_a=True, bias_grad=gbb)
    close(gwb.numpy(), np.swapaxes(xb, 1, 2) @ dyb, 1e-3)
    close(gbb.numpy(), dyb.sum(axis=(0, 1)), 1e-3)


def test_batched_and_misaligned(device):
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal((3, 20, 12)).astype(np.float32), rng.standard_normal((3, 12, 9)).astype(np.float32)
    close(linalg.gemm(wp.array(a, device=device), wp.array(b, device=device)).numpy(), a @ b, 1e-4)
    # operands at 4-byte offsets inside a larger buffer must select alignment-compatible algorithms (TF32 too)
    flat = wp.array(rng.standard_normal(1 + 64 * 32 + 32 * 16).astype(np.float32), device=device)
    wa = wp.array(ptr=flat.ptr + 4, shape=(64, 32), dtype=float, device=device)
    wb = wp.array(ptr=flat.ptr + 4 * (1 + 64 * 32), shape=(32, 16), dtype=float, device=device)
    for tf32 in (False, True):
        close(linalg.gemm(wa, wb, tf32=tf32).numpy(), wa.numpy() @ wb.numpy(), 1e-1 if tf32 else 1e-4)


def test_strided_rows(device):
    """Column slices: rows are contiguous, the leading dimension is larger than the width."""
    rng = np.random.default_rng(9)
    big = rng.standard_normal((64, 48)).astype(np.float32)
    wbig = wp.array(big, device=device)
    w = wp.array(rng.standard_normal((16, 24)).astype(np.float32), device=device)
    out = wp.zeros((64, 40), dtype=float, device=device)
    linalg.gemm(wbig[:, 8:24], w, out[:, 4:28])
    close(out.numpy()[:, 4:28], big[:, 8:24] @ w.numpy(), 1e-4)
    close(out.numpy()[:, :4], 0.0, 0.0)


def test_graph_capture(device):
    if device.is_cpu:
        pytest.skip("CUDA graphs")
    rng = np.random.default_rng(4)
    a, b = rng.standard_normal((96, 64)).astype(np.float32), rng.standard_normal((64, 80)).astype(np.float32)
    wa, wb = wp.array(a, device=device), wp.array(b, device=device)
    out = wp.zeros((96, 80), dtype=float, device=device)
    linalg.gemm(wa, wb, out, beta=1.0)  # plan outside the capture
    out.zero_()
    with wp.ScopedCapture(device) as cap:
        linalg.gemm(wa, wb, out, beta=1.0)
    for _ in range(3):
        wp.capture_launch(cap.graph)
    close(out.numpy(), 3.0 * (a @ b), 1e-3)


@pytest.mark.parametrize("activation", [None, "relu"])
def test_tape_backward(device, activation):
    rng = np.random.default_rng(5)
    M, N, K = 33, 20, 17
    for ta, tb in [(False, False), (True, False), (False, True), (True, True)]:
        an = rng.standard_normal((K, M) if ta else (M, K)).astype(np.float32)
        bn = rng.standard_normal((N, K) if tb else (K, N)).astype(np.float32)
        biasn, gn = rng.standard_normal(N).astype(np.float32), rng.standard_normal((M, N)).astype(np.float32)
        opa, opb = (an.T if ta else an), (bn.T if tb else bn)
        pre = 0.5 * opa @ opb + biasn
        y, dpre = (pre, gn) if activation is None else (np.maximum(pre, 0.0), gn * (pre > 0.0))
        a = wp.array(an, device=device, requires_grad=True)
        b = wp.array(bn, device=device, requires_grad=True)
        bias = wp.array(biasn, device=device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            out = linalg.gemm(a, b, bias=bias, trans_a=ta, trans_b=tb, alpha=0.5, activation=activation)
        out.grad = wp.array(gn, device=device)
        tape.backward()
        close(out.numpy(), y, 1e-4)
        ga, gb = 0.5 * dpre @ opb.T, 0.5 * opa.T @ dpre
        close(a.grad.numpy(), ga.T if ta else ga, 1e-3)
        close(b.grad.numpy(), gb.T if tb else gb, 1e-3)
        close(bias.grad.numpy(), dpre.sum(axis=0), 1e-3)


def test_record_tape_false(device):
    rng = np.random.default_rng(3)
    a = wp.array(rng.standard_normal((8, 5)).astype(np.float32), device=device, requires_grad=True)
    b = wp.array(rng.standard_normal((5, 6)).astype(np.float32), device=device, requires_grad=True)
    tape = wp.Tape()
    with tape:
        out = linalg.gemm(a, b, record_tape=False)
    assert len(tape.launches) == 0 and not out.requires_grad
    close(out.numpy(), a.numpy() @ b.numpy(), 1e-5)


def test_float64_batched(device):
    rng = np.random.default_rng(6)
    a, b, c = rng.standard_normal((3, 10, 6)), rng.standard_normal((3, 5, 6)), rng.standard_normal((3, 10, 5))
    out = wp.array(c, dtype=wp.float64, device=device)
    linalg.gemm(wp.array(a, dtype=wp.float64, device=device), wp.array(b, dtype=wp.float64, device=device), out,
                trans_b=True, alpha=0.25, beta=-1.5)
    close(out.numpy(), 0.25 * a @ b.transpose(0, 2, 1) - 1.5 * c, 1e-12)


def _to_float32(x):
    v = x.numpy()
    if x.dtype == wp.bfloat16 and v.dtype == np.uint16:  # raw bits unless ml_dtypes is installed
        return (v.astype(np.uint32) << 16).view(np.float32)
    return v.astype(np.float32)


def test_mixed_precision(device):
    rng = np.random.default_rng(8)
    for dtype in (wp.float16, wp.bfloat16):
        a, b = rng.standard_normal((48, 32)).astype(np.float32), rng.standard_normal((40, 32)).astype(np.float32)
        bias = rng.standard_normal(40).astype(np.float32)
        wa, wb = wp.array(a, dtype=dtype, device=device), wp.array(b, dtype=dtype, device=device)
        out = wp.zeros((48, 40), dtype=wp.float32, device=device)
        linalg.gemm(wa, wb, out, trans_b=True, bias=wp.array(bias, device=device))
        close(out.numpy(), _to_float32(wa) @ _to_float32(wb).T + bias, 1e-3)
        # 16-bit output
        out16 = wp.zeros((48, 40), dtype=dtype, device=device)
        linalg.gemm(wa, wb, out16, trans_b=True)
        close(_to_float32(out16), _to_float32(wa) @ _to_float32(wb).T, 0.1)
    with pytest.raises(TypeError, match="output dtype"):
        linalg.gemm(wp.zeros((4, 4), device=device), wp.zeros((4, 4), device=device),
                    wp.zeros((4, 4), dtype=wp.float16, device=device))


def test_unsupported_problem(device):
    # cuBLASLt has no algorithm for BF16 operands with an FP32 output of leading dimension 1; gemm() falls back
    rng = np.random.default_rng(9)
    a, b = rng.standard_normal((2, 64, 24)).astype(np.float32), rng.standard_normal((2, 24, 1)).astype(np.float32)
    wa, wb = wp.array(a, dtype=wp.bfloat16, device=device), wp.array(b, dtype=wp.bfloat16, device=device)
    out = wp.zeros((2, 64, 1), dtype=wp.float32, device=device)
    for _ in range(2):  # the second call takes the cached decision
        linalg.gemm(wa, wb, out)
        close(out.numpy(), _to_float32(wa) @ _to_float32(wb), 1e-3)


def test_argument_checks(device):
    a, b = wp.zeros((4, 3), dtype=float, device=device), wp.zeros((3, 2), dtype=float, device=device)
    with pytest.raises(TypeError, match="dtype"):
        linalg.gemm(a, b, wp.zeros((4, 2), dtype=wp.float64, device=device))
    with pytest.raises(ValueError, match="unsupported activation"):
        linalg.gemm(a, b, activation="gelu")
    with pytest.raises(ValueError, match="bias_grad requires trans_a=True"):
        linalg.gemm(a, b, bias_grad=wp.zeros(2, dtype=float, device=device))
    with pytest.raises(ValueError, match="shape"):
        linalg.gemm(a, a)
    with pytest.raises(ValueError, match="bias must be a 1D array"):
        linalg.gemm(a, b, bias=wp.zeros(3, dtype=float, device=device))
    if wp.is_cuda_available():
        other = "cuda:0" if device.is_cpu else "cpu"
        with pytest.raises(ValueError, match="is on device"):
            linalg.gemm(a, wp.zeros((3, 2), dtype=float, device=other))


def test_is_cublaslt_available():
    available = linalg.is_cublaslt_available()
    assert isinstance(available, bool)
    if not wp.is_cuda_available():
        assert not available
    elif available:
        assert linalg.cublaslt_version() > 0


def test_search_order(tmp_path):
    """Installed cuBLASLt libraries are ranked newest first, without loading them."""

    def touch(path, text=""):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)

    site = str(tmp_path / "site-packages")
    wheel12 = os.path.join(site, "nvidia", "cublas", "lib", "libcublasLt.so.12")
    wheel13 = os.path.join(site, "nvidia", "cu13", "lib", "libcublasLt.so.13")
    touch(wheel12)
    touch(wheel13)
    touch(os.path.join(site, "nvidia_cublas_cu12-12.8.4.1.dist-info", "RECORD"), "nvidia/cublas/lib/libcublasLt.so.12,,1\n")
    touch(os.path.join(site, "nvidia_cublas-13.1.0.3.dist-info", "RECORD"), "nvidia/cu13/lib/libcublasLt.so.13,,1\n")
    tk129 = str(tmp_path / "toolkit")
    touch(os.path.join(tk129, "version.json"), json.dumps({"libcublas": {"version": "12.9.1.4"}}))
    touch(os.path.join(tk129, "lib64", "libcublasLt.so.12"))
    tk126 = str(tmp_path / "cuda-12.6")
    touch(os.path.join(tk126, "lib64", "libcublasLt.so.12"))
    system = str(tmp_path / "system")
    touch(os.path.join(system, "libcublasLt.so.12"))
    found = _cublaslt.find_libraries([site], [tk126, tk129], [system])
    assert [v for v, _ in found] == [(13, 1, 0, 3), (12, 9, 1, 4), (12, 8, 4, 1), (12, 6), (12,)]
    assert os.path.realpath(found[0][1]) == os.path.realpath(wheel13)
    assert os.path.realpath(found[2][1]) == os.path.realpath(wheel12)
    assert os.path.dirname(found[4][1]) == system
    assert _cublaslt._parse_version("12.9.1.4.dist-info") == (12, 9, 1, 4)
    assert _cublaslt._parse_version("v12") == ()
