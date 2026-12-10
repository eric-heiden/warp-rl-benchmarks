# SPDX-FileCopyrightText: Copyright (c) 2026 Eric Heiden
# SPDX-License-Identifier: Apache-2.0

"""CUTLASS GEMMs through the CuTe DSL (JIT-compiled in Python, no nvcc), on PyTorch tensors:

* ``tensorop``: the Ampere tensor-core GEMM example (``mma.sync``, multistage ``cp.async``), FP16 / BF16 operands with
  FP32 accumulation, on compute capability 8.0 and newer, with configurable CTA tile and stages;
* ``sm120``: the Blackwell GeForce / RTX PRO dense GEMM example (TMA, warp-specialized), FP16 / BF16, sm_120 only;
* ``sgemm``: the Ampere SIMT FP32 GEMM example.

Shapes are dynamic: one compiled kernel per backend, data types, operand majors and tile configuration serves every
problem size, so autotuning compiles each configuration once.
"""

from __future__ import annotations

import time

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import from_dlpack

from ._cutlass import sgemm as _sg
from ._cutlass import sm120_gemm as _sm120
from ._cutlass import tensorop_gemm as _to

CUTE = {torch.float16: cutlass.Float16, torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}

# (cta tile, atom layout, stages): the tensor-core example's candidates, from small tiles for small problems up
# (tiles with bN < bM compute wrong results in this example and are left out)
TENSOROP_CONFIGS = [
    ((32, 32, 32), (1, 1, 1), 3),
    ((32, 64, 32), (1, 2, 1), 3),
    ((64, 64, 32), (2, 2, 1), 3),
    ((64, 64, 64), (2, 2, 1), 3),
    ((64, 128, 32), (2, 2, 1), 4),
    ((128, 128, 32), (2, 2, 1), 3),
    ((128, 128, 32), (2, 2, 1), 4),
    ((128, 128, 64), (2, 2, 1), 3),
    ((128, 256, 32), (2, 4, 1), 3),
]
# (cta tile, threads, stages) of the SIMT example
SGEMM_CONFIGS = [
    ((64, 64, 8), 64, 3),
    ((64, 64, 8), 128, 3),
    ((128, 64, 8), 128, 3),
    ((128, 128, 8), 256, 3),
]
SM120_CONFIGS = [(64, 64, 64), (64, 128, 64), (128, 64, 64), (128, 128, 64), (128, 256, 64)]

_compiled: dict = {}
stats = {"compile_s": 0.0, "compiles": 0}


def configs(backend: str):
    return {"tensorop": TENSOROP_CONFIGS, "sgemm": SGEMM_CONFIGS, "sm120": SM120_CONFIGS}[backend]


class CutlassGemm:
    """``c = op(a) op(b)`` with a CUTLASS kernel: ``backend`` and one entry of its ``configs``."""

    def __init__(self, a, b, c, trans_a, trans_b, backend: str, config, static: bool = False):
        A = a.t() if trans_a else a  # (M, K)
        Bk = b if not trans_b else b.t()  # (K, N)
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if backend == "tensorop":
            # the example's bmm convention: (L, M, K), (L, K, N), (L, M, N), leading (contiguous) mode marked dynamic
            # batch mode outermost, so that the stride order is unambiguous for transposed operands
            ts = [
                a.unsqueeze(0).permute(0, 2, 1) if trans_a else a.unsqueeze(0),  # (1, M, K)
                b.unsqueeze(0).permute(0, 2, 1) if trans_b else b.unsqueeze(0),  # (1, K, N)
                c.unsqueeze(0),
            ]
            lead = [2 if x.stride(2) == 1 else 1 for x in ts]
            self.tensors = list(_to.mark_dynamic_layout(*ts, *lead, CUTE[a.dtype], CUTE[c.dtype]))
        elif backend == "sgemm":
            ts = [A, Bk.t(), c]  # (M, K), (N, K), (M, N)
            self.tensors = [
                from_dlpack(x, assumed_align=16)
                .mark_layout_dynamic(leading_dim=0 if x.stride(0) == 1 else 1)
                .mark_compact_shape_dynamic(mode=0 if x.stride(0) == 1 else 1, divisibility=4)
                for x in ts
            ]
        else:
            # (M, K, L), (N, K, L), (M, N, L) with the batch mode outermost and the stride order given explicitly
            def mkl(x2d):
                x3 = x2d.unsqueeze(0) if x2d.is_contiguous() else x2d.t().unsqueeze(0).permute(0, 2, 1)
                return x3.permute(1, 2, 0)

            ts = [mkl(A), mkl(Bk.t()), mkl(c)]
            self.tensors = []
            if static:  # one kernel per problem shape (the example's TMA path)
                self.tensors = [from_dlpack(x, assumed_align=16) for x in ts]
            for x in ([] if static else ts):
                lead = 0 if x.stride(0) == 1 else 1
                order = (2, 1, 0) if lead == 0 else (2, 0, 1)  # outermost to innermost
                self.tensors.append(
                    from_dlpack(x, assumed_align=16).mark_compact_shape_dynamic(
                        mode=lead, stride_order=order, divisibility=128 // (8 * x.element_size())
                    )
                )
        majors = tuple(tuple(int(st == 1) for st in x.stride()) for x in ts)  # which mode of each operand is contiguous
        key = (backend, a.dtype, c.dtype, majors, config) + ((tuple(tuple(x.shape) for x in ts),) if static else ())
        fn = _compiled.get(key)
        if fn is None:
            t0 = time.perf_counter()
            if backend == "tensorop":
                tile, atoms, stages = config
                op = _to.TensorOpGemm(CUTE[a.dtype], CUTE[c.dtype], cutlass.Float32, atoms, False, tile, stages)
                fn = cute.compile(_to.bmm, op, *self.tensors, stream)
            elif backend == "sgemm":
                tile, threads, stages = config
                op = _sg.SGemm(tile, stages, threads)
                fn = cute.compile(op, *self.tensors, stream=stream)
            elif backend == "sm120":
                op = _sm120.Sm120GemmKernel(cutlass.Float32, config, 4)
                clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(1)
                fn = cute.compile(op, *self.tensors, clusters, stream)
            else:
                raise ValueError(backend)
            stats["compile_s"] += time.perf_counter() - t0
            stats["compiles"] += 1
            _compiled[key] = fn
        self.fn = fn
        self.backend = backend

    def run(self) -> None:
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        if self.backend == "sgemm":
            self.fn(*self.tensors, stream=stream)
        else:
            self.fn(*self.tensors, stream)
