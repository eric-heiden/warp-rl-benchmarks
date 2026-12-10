# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""cuBLASLt through ctypes on PyTorch tensors, for benchmarking: every heuristic candidate of a problem is kept, so the
benchmark can time the top candidate (what a plain call runs) and the best of all of them (autotuning). Supports the
float types of ``warp_nn.linalg``, INT8 operands with INT32 outputs, and cuBLAS's floating-point emulation (FP64 as
fixed point on integer tensor cores, FP32 as BF16x9).

Row-major problems ``C = alpha op(A) op(B) + beta C`` map to cuBLASLt's column-major ``C^T = op(B)^T op(A)^T``.
"""

from __future__ import annotations

import ctypes

import torch
from warp_nn.linalg import _cublaslt as base

# cudaDataType_t
R_32F, R_64F, R_16F, R_16BF, R_8I, R_32I = 0, 1, 2, 14, 3, 10
# cublasComputeType_t
C_32F, C_32F_TF32, C_32F_BF16X9, C_64F, C_64F_EMU, C_32I = 68, 77, 78, 70, 79, 72
DTYPE = {torch.float32: R_32F, torch.float64: R_64F, torch.float16: R_16F, torch.bfloat16: R_16BF,
         torch.int8: R_8I, torch.int32: R_32I}
_DESC_TRANSA, _DESC_TRANSB, _DESC_EMULATION = 3, 4, 38
_EMU_STRATEGY, _EMU_SPECIAL, _EMU_MANTISSA_CONTROL, _EMU_MAX_BITS, _EMU_BIT_OFFSET, _EMU_BITS_PTR = 0, 1, 2, 3, 4, 5
EMU_PERFORMANT, EMU_EAGER, MANTISSA_DYNAMIC, MANTISSA_FIXED = 1, 2, 0, 1
WORKSPACE = 64 << 20
MAX_CANDIDATES = 32

_state: dict = {}


def lib():
    L = base.library()
    if L is None:
        raise RuntimeError("cuBLASLt is not available: " + base.INSTALL_HINT)
    if "emu" not in _state:
        vp, sz = ctypes.c_void_p, ctypes.c_size_t
        for name, args in (
            ("cublasLtEmulationDescCreate", [ctypes.POINTER(vp)]),
            ("cublasLtEmulationDescDestroy", [vp]),
            ("cublasLtEmulationDescSetAttribute", [vp, ctypes.c_int, vp, sz]),
        ):
            fn = getattr(L.lib, name, None)
            if fn is not None:
                fn.restype, fn.argtypes = ctypes.c_int, args
        _state["emu"] = hasattr(L.lib, "cublasLtEmulationDescCreate")
    return L


def set_workspace(nbytes: int) -> None:
    """Size of the workspace cuBLASLt may use (FP64 emulation needs room for its slices of A and B)."""
    global WORKSPACE
    WORKSPACE = int(nbytes)
    _state.pop("workspace", None)


def handle():
    if "workspace" not in _state and "handle" in _state:
        _state["workspace"] = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
    if "handle" not in _state:
        L = lib()
        h = ctypes.c_void_p()
        L.check(L.lib.cublasLtCreate(ctypes.byref(h)), "cublasLtCreate")
        _state["handle"] = h
        _state["workspace"] = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
    return _state["handle"], _state["workspace"]


class LtGemm:
    """One problem: ``c[...] = alpha op(a) op(b) + beta c`` for (batched) row-major PyTorch tensors.

    ``compute`` is a cublasComputeType_t; ``emulation`` (FP64 / FP32 emulation) is ``None``, ``"dynamic"`` or a fixed
    number of retained mantissa bits.
    """

    def __init__(self, a, b, c, *, trans_a=False, trans_b=False, compute=None, emulation=None, alpha=1.0, beta=0.0):
        L = lib()
        self.L = L
        self.h, self.ws = handle()
        batch = a.shape[0] if a.dim() == 3 else 1

        def info(x, trans):
            r, cl = x.shape[-2], x.shape[-1]
            assert x.stride(-1) == 1, "rows must be contiguous"
            ld = x.stride(-2)
            st = x.stride(0) if x.dim() == 3 else 0
            return (cl, r, ld, st) if trans else (r, cl, ld, st)

        m, k, lda, sa = info(a, trans_a)
        k2, n, ldb, sb = info(b, trans_b)
        assert k == k2
        mc, nc, ldc, sc = info(c, False)
        assert (mc, nc) == (m, n)
        self.m, self.n, self.k, self.batch = m, n, k, batch
        ab, ct = DTYPE[a.dtype], DTYPE[c.dtype]
        if compute is None:
            compute = {R_64F: C_64F, R_8I: C_32I}.get(ab, C_32F)
        scale = R_64F if compute in (C_64F, C_64F_EMU) else (R_32I if compute == C_32I else R_32F)
        vp = ctypes.c_void_p
        self.desc = vp()
        L.check(L.lib.cublasLtMatmulDescCreate(ctypes.byref(self.desc), compute, scale), "MatmulDescCreate")
        for attr, value in ((_DESC_TRANSA, 1 if trans_b else 0), (_DESC_TRANSB, 1 if trans_a else 0)):
            v = ctypes.c_int32(value)
            L.check(L.lib.cublasLtMatmulDescSetAttribute(self.desc, attr, ctypes.byref(v), 4), "TRANS")
        self.emu = None
        self.bits = None
        if emulation is not None:
            if not _state.get("emu"):
                raise base.Unsupported("this cuBLASLt has no emulation descriptor")
            self.emu = vp()
            L.check(L.lib.cublasLtEmulationDescCreate(ctypes.byref(self.emu)), "EmulationDescCreate")
            self.bits = torch.full((1,), -2, dtype=torch.int32, device="cuda")
            strategy = EMU_EAGER
            if emulation == "performant":  # cuBLAS decides whether emulation pays, with dynamic mantissa bits
                strategy, emulation = EMU_PERFORMANT, "dynamic"
            settings = [(_EMU_STRATEGY, strategy)]
            if emulation == "dynamic":
                settings.append((_EMU_MANTISSA_CONTROL, MANTISSA_DYNAMIC))
            else:
                settings += [(_EMU_MANTISSA_CONTROL, MANTISSA_FIXED), (_EMU_MAX_BITS, int(emulation))]
            for attr, value in settings:
                v = ctypes.c_int32(value)
                L.check(L.lib.cublasLtEmulationDescSetAttribute(self.emu, attr, ctypes.byref(v), 4), "EmulationAttr")
            p = ctypes.c_void_p(self.bits.data_ptr())
            L.check(L.lib.cublasLtEmulationDescSetAttribute(self.emu, _EMU_BITS_PTR, ctypes.byref(p), 8), "BitsPtr")
            e = ctypes.c_void_p(self.emu.value)
            L.check(L.lib.cublasLtMatmulDescSetAttribute(self.desc, _DESC_EMULATION, ctypes.byref(e), 8), "EMULATION")

        def layout(dtype, rows, cols, ld, stride):
            lay = vp()
            L.check(L.lib.cublasLtMatrixLayoutCreate(ctypes.byref(lay), dtype, rows, cols, ld), "LayoutCreate")
            if batch > 1:
                bc, s = ctypes.c_int32(batch), ctypes.c_int64(stride)
                L.check(L.lib.cublasLtMatrixLayoutSetAttribute(lay, 5, ctypes.byref(bc), 4), "BATCH")
                L.check(L.lib.cublasLtMatrixLayoutSetAttribute(lay, 6, ctypes.byref(s), 8), "STRIDE")
            return lay

        self.la = layout(ab, k if trans_b else n, n if trans_b else k, ldb, sb)
        self.lb = layout(ab, m if trans_a else k, k if trans_a else m, lda, sa)
        self.lc = layout(ct, n, m, ldc, sc)
        pref = vp()
        L.check(L.lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)), "PreferenceCreate")
        ws = ctypes.c_size_t(WORKSPACE)
        L.lib.cublasLtMatmulPreferenceSetAttribute(pref, 1, ctypes.byref(ws), 8)
        results = (base._HeuristicResult * MAX_CANDIDATES)()
        found = ctypes.c_int32(0)
        status = L.lib.cublasLtMatmulAlgoGetHeuristic(
            self.h, self.desc, self.la, self.lb, self.lc, self.lc, pref, MAX_CANDIDATES, results, ctypes.byref(found)
        )
        L.lib.cublasLtMatmulPreferenceDestroy(pref)
        L.check(status, "AlgoGetHeuristic")
        if found.value < 1:
            raise base.Unsupported("no algorithm")
        self.algos = [results[i].algo for i in range(found.value)]
        if scale == R_64F:
            self.al, self.be = ctypes.c_double(alpha), ctypes.c_double(beta)
        elif scale == R_32I:
            self.al, self.be = ctypes.c_int32(int(alpha)), ctypes.c_int32(int(beta))
        else:
            self.al, self.be = ctypes.c_float(alpha), ctypes.c_float(beta)
        self.ptrs = (a.data_ptr(), b.data_ptr(), c.data_ptr())

    def run(self, index: int = 0, stream=None) -> None:
        a, b, c = self.ptrs
        s = (stream or torch.cuda.current_stream()).cuda_stream
        status = self.L.lib.cublasLtMatmul(
            self.h, self.desc, ctypes.byref(self.al), b, self.la, a, self.lb, ctypes.byref(self.be), c, self.lc, c,
            self.lc, ctypes.byref(self.algos[index]), self.ws.data_ptr(), WORKSPACE, s,
        )
        self.L.check(status, "Matmul")

    def retained_bits(self) -> int:
        """Mantissa bits the last emulated call retained (-1: not emulated)."""
        return int(self.bits.item()) if self.bits is not None else -1
